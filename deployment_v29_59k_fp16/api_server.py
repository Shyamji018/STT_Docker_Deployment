#!/usr/bin/env python3
"""
Production ASR API for Whisper v29 (59K checkpoint) using in-process vLLM.

Direct port of app.py with two changes:
  1. Inference backend: HF Transformers -> vLLM in-process LLM engine
  2. All speech chunks are batched into a single llm.generate() call

Pipeline:
  1. Decode audio -> 16kHz float32
  2. Smart chunk at silence boundaries (if >30s)
  3. Per chunk: Silero VAD filter
  4. Batch all speech chunks -> single vLLM generate -> confidence gate -> postprocess
  5. Join chunk texts, return single string

Run:
  python3 api_server.py
  MODEL_PATH=/app/model PORT=8080 python3 api_server.py
"""

import os
import re
import io
import time
import base64
import logging
import tempfile
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
from pathlib import Path

import numpy as np
import torch
import librosa
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm import SamplingParams
import uuid
import asyncio

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ─── Config ──────────────────────────────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "/app/model")
PORT = int(os.environ.get("PORT", "8080"))

SR = 16000
MAX_GEN_TOKENS = 225

MAX_CHUNK_SEC = 28.0
MIN_CHUNK_SEC = 5.0
SILENCE_THRESHOLD_PERCENTILE = 10
MIN_SILENCE_DURATION_MS = 300
ENERGY_WINDOW_MS = 50

SILERO_PROB_THRESHOLD = 0.50
SILERO_MIN_SPEECH_RATIO = 0.10
MIN_AUDIO_DURATION = 0.3

# vLLM confidence gate: reject chunks with avg_logprob below this value.
# Valid speech: typically -0.01 to -0.60. Noise hallucinations: -0.30 to -2.0.
# -0.80 yields ~5% FP rate on batch2 noise dataset, 0 speech loss on Doubt.
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "-0.80"))
VLLM_GPU_MEMORY_UTILIZATION = min(
    float(os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.85")),
    0.85,
)
# Max simultaneous vLLM chunk jobs (Whisper ~1500 encoder tokens/chunk; cap avoids OOM).
MAX_CONCURRENT_CHUNKS = int(os.environ.get("MAX_CONCURRENT_CHUNKS", "16"))
# Small pool: VAD/ffmpeg off the event loop without PyTorch CPU thread thrashing.
CPU_POOL_WORKERS = int(os.environ.get("CPU_POOL_WORKERS", "4"))
MAX_CONCURRENT_REQUESTS = int(os.environ.get("MAX_CONCURRENT_REQUESTS", "32"))
MIN_NCCL_SHM_MB = float(os.environ.get("MIN_NCCL_SHM_MB", "512"))

MAX_WORDS_PER_SEC = 5.0
HALLUCINATION_TAGS = re.compile(
    r'^\s*\[?\(?(music|no speech|no audio|silence|blank|empty|'
    r'notification sound|instrumental music|no spoken)'
    r'\)?\]?\s*\.?\s*$',
    re.IGNORECASE,
)
HALLUCINATION_LONG_PATTERNS = re.compile(
    r'^the audio (file )?(contains|is|has) (only )?(instrumental|no|silence)',
    re.IGNORECASE,
)

# ─── Globals ─────────────────────────────────────────────────────────────────
silero_model = None
llm = None
sampling_params = None
_inference_sem = None
_request_sem = None
_resolved_tensor_parallel_size = 1
_vad_lock = threading.Lock()
_cpu_executor: ThreadPoolExecutor | None = None


def _configure_cpu_threads():
    """One thread per PyTorch op — avoids 16×VAD × all cores CPU thrashing."""
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


async def run_cpu(func, *args, **kwargs):
    """Run blocking CPU/IO work off the asyncio event loop."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_cpu_executor, lambda: func(*args, **kwargs))


async def with_request_slot(coro):
    """Bound in-flight transcriptions so the event loop stays responsive."""
    async with _request_sem:
        return await coro


def _shm_available_mb() -> float:
    try:
        st = os.statvfs("/dev/shm")
        return (st.f_frsize * st.f_bavail) / (1024 * 1024)
    except OSError:
        return 0.0


def resolve_tensor_parallel_size() -> int:
    """Pick a safe vLLM tensor-parallel size.

    TP>1 uses NCCL and requires a large /dev/shm (Kubernetes often defaults to 64MB).
    If /dev/shm is too small, fall back to TP=1 so the pod still starts.
    """
    requested = int(os.environ.get("TENSOR_PARALLEL_SIZE", "1"))
    visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if visible == 0:
        logger.warning("No CUDA devices visible; using tensor_parallel_size=1")
        return 1

    tp = max(1, min(requested, visible))
    if tp <= 1:
        return 1

    shm_mb = _shm_available_mb()
    if shm_mb < MIN_NCCL_SHM_MB:
        logger.warning(
            f"TENSOR_PARALLEL_SIZE={requested} ignored: /dev/shm free={shm_mb:.0f}MB "
            f"(need >={MIN_NCCL_SHM_MB:.0f}MB for NCCL). Using tensor_parallel_size=1. "
            "For multi-GPU: mount emptyDir medium=Memory sizeLimit=8Gi at /dev/shm."
        )
        return 1

    logger.info(
        f"Using tensor_parallel_size={tp} (visible_gpus={visible}, /dev/shm={shm_mb:.0f}MB)"
    )
    return tp

app = FastAPI(title="Whisper ASR API", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)


# ═════════════════════════════════════════════════════════════════════════════
# Audio loading
# ═════════════════════════════════════════════════════════════════════════════
def load_audio_bytes(audio_bytes: bytes, filename: str = "audio.wav") -> np.ndarray:
    """Load audio bytes -> 16kHz mono float32 via ffmpeg (handles any format)."""
    import soundfile as sf

    file_ext = Path(filename).suffix.lower() or ".wav"
    with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp_in:
        tmp_in.write(audio_bytes)
        tmp_in_path = tmp_in.name
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
        tmp_out_path = tmp_out.name
    try:
        cmd = [
            "ffmpeg", "-y", "-i", tmp_in_path,
            "-vn", "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le",
            tmp_out_path,
        ]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {result.stderr.decode()}")
        audio, _ = sf.read(tmp_out_path)
        if len(audio) == 0:
            raise RuntimeError("ffmpeg produced empty audio output")
    finally:
        for p in (tmp_in_path, tmp_out_path):
            if os.path.exists(p):
                os.remove(p)
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# Smart Silence-Based Chunking (from app.py)
# ═════════════════════════════════════════════════════════════════════════════
def _compute_energy(audio: np.ndarray) -> tuple:
    window_samples = int(SR * ENERGY_WINDOW_MS / 1000)
    hop_samples = window_samples // 2
    energies = []
    for i in range(0, len(audio) - window_samples, hop_samples):
        rms = np.sqrt(np.mean(audio[i:i + window_samples] ** 2))
        energies.append(rms)
    return np.array(energies), hop_samples


def _find_silence_regions(energy: np.ndarray, hop_samples: int) -> list:
    threshold = np.percentile(energy, SILENCE_THRESHOLD_PERCENTILE)
    is_silence = energy < threshold
    min_silence_frames = int(MIN_SILENCE_DURATION_MS / (hop_samples / SR * 1000))
    regions = []
    in_silence = False
    silence_start = 0
    for i, silent in enumerate(is_silence):
        if silent and not in_silence:
            silence_start = i
            in_silence = True
        elif not silent and in_silence:
            if i - silence_start >= min_silence_frames:
                s = silence_start * hop_samples
                e = i * hop_samples
                regions.append((s, e, (s + e) // 2))
            in_silence = False
    if in_silence and len(is_silence) - silence_start >= min_silence_frames:
        s = silence_start * hop_samples
        e = len(is_silence) * hop_samples
        regions.append((s, e, (s + e) // 2))
    return regions


def smart_chunk(audio: np.ndarray) -> list:
    """Split audio into <=MAX_CHUNK_SEC chunks at silence boundaries."""
    max_samples = int(MAX_CHUNK_SEC * SR)
    if len(audio) <= int(30 * SR):
        return [audio]

    energy, hop_samples = _compute_energy(audio)
    silence_regions = _find_silence_regions(energy, hop_samples)
    min_samples = int(MIN_CHUNK_SEC * SR)

    chunks = []
    current_start = 0
    while current_start < len(audio):
        target_end = current_start + max_samples
        if target_end >= len(audio):
            chunks.append(audio[current_start:])
            break
        best_split = None
        best_distance = float('inf')
        search_start = current_start + min_samples
        search_end = min(target_end + int(5 * SR), len(audio))
        for _, _, midpoint in silence_regions:
            if search_start <= midpoint <= search_end:
                distance = abs(midpoint - target_end)
                if distance < best_distance:
                    best_distance = distance
                    best_split = midpoint
        if best_split is None:
            best_split = target_end
        chunks.append(audio[current_start:best_split])
        current_start = best_split

    logger.info(f"Smart chunking: {len(audio)/SR:.1f}s -> {len(chunks)} chunks "
                f"({', '.join(f'{len(c)/SR:.1f}s' for c in chunks)})")
    return chunks


# ═════════════════════════════════════════════════════════════════════════════
# Silero VAD (from app.py)
# ═════════════════════════════════════════════════════════════════════════════
def silero_vad_check(audio_f32: np.ndarray) -> tuple:
    duration = len(audio_f32) / SR
    if duration < MIN_AUDIO_DURATION:
        return False, 0.0
    with _vad_lock:
        audio_tensor = torch.from_numpy(audio_f32).float()
        speech_frames = total_frames = 0
        silero_model.reset_states()
        for i in range(0, len(audio_tensor) - 512, 512):
            prob = silero_model(audio_tensor[i:i + 512], SR).item()
            total_frames += 1
            if prob > SILERO_PROB_THRESHOLD:
                speech_frames += 1
    if total_frames == 0:
        return False, 0.0
    ratio = speech_frames / total_frames
    return ratio >= SILERO_MIN_SPEECH_RATIO, ratio


def vad_extract_speech_segments(audio_f32: np.ndarray,
                                 pad_sec: float = 1.0,
                                 min_seg_sec: float = 0.3,
                                 min_peak_prob: float = 0.90) -> list:
    """Extract high-confidence speech segments from audio using VAD frame probs.

    Only fires as a fallback when the whole-file VAD ratio is too low.
    Uses a strict peak probability filter (default 0.90) to avoid extracting
    noise bursts that happen to cross the base VAD threshold.
    """
    with _vad_lock:
        audio_tensor = torch.from_numpy(audio_f32).float()
        silero_model.reset_states()

        frame_size = 512
        frame_probs = []
        for i in range(0, len(audio_tensor) - frame_size, frame_size):
            prob = silero_model(audio_tensor[i:i + frame_size], SR).item()
            frame_probs.append((i, prob))

    if not frame_probs:
        return []

    # Find contiguous speech regions with their peak probability
    in_speech = False
    seg_start = 0
    peak_prob = 0.0
    raw_segments = []
    for sample_pos, prob in frame_probs:
        if prob > SILERO_PROB_THRESHOLD and not in_speech:
            seg_start = sample_pos
            peak_prob = prob
            in_speech = True
        elif prob > SILERO_PROB_THRESHOLD and in_speech:
            peak_prob = max(peak_prob, prob)
        elif prob <= SILERO_PROB_THRESHOLD and in_speech:
            raw_segments.append((seg_start, sample_pos + frame_size, peak_prob))
            in_speech = False
    if in_speech:
        raw_segments.append((seg_start, frame_probs[-1][0] + frame_size, peak_prob))

    if not raw_segments:
        return []

    # Merge segments close together (within 0.5s gap), keeping max peak
    merge_gap = int(0.5 * SR)
    merged = [list(raw_segments[0])]
    for start, end, peak in raw_segments[1:]:
        prev = merged[-1]
        if start - prev[1] <= merge_gap:
            prev[1] = end
            prev[2] = max(prev[2], peak)
        else:
            merged.append([start, end, peak])

    # Only keep segments where peak VAD probability is very high
    pad_samples = int(pad_sec * SR)
    min_samples = int(min_seg_sec * SR)
    segments = []
    for start, end, peak in merged:
        if peak < min_peak_prob:
            logger.debug(f"VAD segment skipped: {start/SR:.2f}-{end/SR:.2f}s peak={peak:.3f} < {min_peak_prob}")
            continue
        seg_start = max(0, start - pad_samples)
        seg_end = min(len(audio_f32), end + pad_samples)
        seg = audio_f32[seg_start:seg_end]
        if len(seg) >= min_samples:
            segments.append(seg)
            logger.info(f"VAD segment kept: {start/SR:.2f}-{end/SR:.2f}s peak={peak:.3f}")

    if segments:
        total_speech = sum(len(s) / SR for s in segments)
        logger.info(f"VAD segment extraction: {len(segments)} segments, "
                    f"{total_speech:.1f}s speech from {len(audio_f32)/SR:.1f}s audio")

    return segments


# ═════════════════════════════════════════════════════════════════════════════
# Postprocess (from app.py)
# ═════════════════════════════════════════════════════════════════════════════
def postprocess(text: str, audio_duration: float) -> str:
    text = re.sub(r'[\u0900-\u097F]+', '', text).strip()
    if HALLUCINATION_TAGS.match(text):
        return ""
    if HALLUCINATION_LONG_PATTERNS.match(text):
        return ""
    if not text:
        return ""
    if audio_duration > 0:
        wps = len(text.split()) / audio_duration
        if wps > MAX_WORDS_PER_SEC:
            text = text.split("\n")[0].strip()
    words = text.lower().split()
    if len(words) >= 6:
        bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
        if bigrams and len(set(bigrams)) / len(bigrams) < 0.3:
            return ""
    return text.strip()


# ═════════════════════════════════════════════════════════════════════════════
# vLLM batched inference
# ═════════════════════════════════════════════════════════════════════════════
def _build_prompt(audio_f32: np.ndarray):
    """Build a single vLLM prompt for one audio chunk."""
    from vllm.inputs.data import ExplicitEncoderDecoderPrompt
    return ExplicitEncoderDecoderPrompt({
        "encoder_prompt": {
            "prompt": "",
            "multi_modal_data": {"audio": (audio_f32, SR)},
        },
        "decoder_prompt": "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>",
    })


def _extract_logprob(output) -> float:
    """Extract average logprob from a single vLLM output."""
    if not output.outputs or not output.outputs[0].logprobs:
        return -999.0
    log_probs = []
    for token_logprob_dict in output.outputs[0].logprobs:
        if token_logprob_dict:
            top_logprob = next(iter(token_logprob_dict.values()))
            log_probs.append(top_logprob.logprob)
    return float(np.mean(log_probs)) if log_probs else -999.0


async def infer_batch_async(chunks: list) -> list:
    """Run vLLM inference on chunks concurrently using AsyncLLMEngine.

    Returns list of (text, avg_logprob) tuples, one per chunk.
    """
    if not chunks:
        return []

    t0 = time.time()

    async def process_chunk(idx, chunk):
        async with _inference_sem:
            prompt = _build_prompt(chunk)
            request_id = f"req_{uuid.uuid4().hex}_{idx}"

            generator = llm.generate(prompt, sampling_params, request_id)
            final_output = None
            async for output in generator:
                final_output = output

            text = final_output.outputs[0].text.strip() if final_output.outputs else ""
            avg_lp = _extract_logprob(final_output)
            return text, avg_lp

    # Process all chunks concurrently! vLLM will batch them dynamically.
    results = await asyncio.gather(*(process_chunk(i, c) for i, c in enumerate(chunks)))

    infer_ms = (time.time() - t0) * 1000
    total_audio = sum(len(c) / SR for c in chunks)
    logger.info(f"vLLM async batch: {len(chunks)} chunks, "
                f"{total_audio:.1f}s audio, {infer_ms:.0f}ms total inference, RTF={infer_ms/1000/total_audio:.3f}")

    return results


# ═════════════════════════════════════════════════════════════════════════════
# Full Pipeline
# ═════════════════════════════════════════════════════════════════════════════
def _transcribe_sync(audio_f32: np.ndarray) -> dict:
    """CPU + GPU pipeline (sync). Call via run_cpu() from async handlers."""
    t0 = time.time()
    total_duration = len(audio_f32) / SR

    # Step 1: smart chunk at silence boundaries
    chunks = smart_chunk(audio_f32)

    # Step 2: VAD filter -- keep only chunks with speech
    speech_chunks = []
    speech_durations = []
    for chunk in chunks:
        is_speech, vad_ratio = silero_vad_check(chunk)
        if is_speech:
            speech_chunks.append(chunk)
            speech_durations.append(len(chunk) / SR)

    # Step 2b: If no chunks passed VAD, use frame-level VAD to extract
    # just the speech segments. Handles short utterances buried in long
    # noise (e.g. "Hello" at 12s in a 20s noise file).
    if not speech_chunks and total_duration > MIN_AUDIO_DURATION:
        segments = vad_extract_speech_segments(audio_f32)
        for seg in segments:
            speech_chunks.append(seg)
            speech_durations.append(len(seg) / SR)

    if not speech_chunks:
        return {
            "text": "",
            "duration": round(total_duration, 2),
            "latency": round(time.time() - t0, 3),
            "avg_logprob": -999.0,
        }

    # Step 3: GPU inference (async; called from sync via asyncio.run is wrong - keep split)
    return {
        "_prepared": True,
        "speech_chunks": speech_chunks,
        "speech_durations": speech_durations,
        "total_duration": total_duration,
        "t0": t0,
    }


async def transcribe(audio_f32: np.ndarray) -> dict:
    """Full async pipeline: CPU prep in thread pool, GPU via AsyncLLMEngine."""
    prep = await run_cpu(_transcribe_sync, audio_f32)

    if not prep.get("_prepared"):
        return prep

    speech_chunks = prep["speech_chunks"]
    speech_durations = prep["speech_durations"]
    total_duration = prep["total_duration"]
    t0 = prep["t0"]

    if not speech_chunks:
        return {
            "text": "",
            "duration": round(total_duration, 2),
            "latency": round(time.time() - t0, 3),
            "avg_logprob": -999.0,
        }

    batch_results = await infer_batch_async(speech_chunks)

    # Step 4: postprocess + confidence gate per chunk
    texts = []
    chunk_logprobs = []
    for i, (raw_text, avg_logprob) in enumerate(batch_results):
        chunk_dur = speech_durations[i]
        text = postprocess(raw_text, chunk_dur)
        chunk_logprobs.append(avg_logprob)
        if raw_text and not text:
            logger.info(f"Postprocess stripped: raw='{raw_text[:60]}' dur={chunk_dur:.1f}s")

        if text and avg_logprob != -999.0 and avg_logprob < CONFIDENCE_THRESHOLD:
            logger.info(f"Confidence gate rejected: logprob={avg_logprob:.4f} < "
                        f"{CONFIDENCE_THRESHOLD}, text='{text[:50]}'")
            text = ""

        if text:
            texts.append(text)

    final_text = " ".join(texts).strip()
    avg_lp = float(np.mean(chunk_logprobs)) if chunk_logprobs else -999.0

    if final_text:
        logger.info(f"Final accepted text (dur={total_duration:.1f}s, lp={avg_lp:.4f}): '{final_text}'")

    return {
        "text": final_text,
        "duration": round(total_duration, 2),
        "latency": round(time.time() - t0, 3),
        "avg_logprob": round(avg_lp, 4),
    }


# ═════════════════════════════════════════════════════════════════════════════
# Startup
# ═════════════════════════════════════════════════════════════════════════════
@app.on_event("startup")
async def startup():
    global silero_model, llm, sampling_params, _inference_sem, _request_sem
    global _resolved_tensor_parallel_size, _cpu_executor

    _configure_cpu_threads()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    shm_mb = _shm_available_mb()
    logger.info(
        f"Startup: cuda_available={torch.cuda.is_available()} gpu_count={gpu_count} "
        f"/dev/shm_free_mb={shm_mb:.0f}"
    )

    silero_model, _ = torch.hub.load(
        'snakers4/silero-vad', model='silero_vad',
        force_reload=False, trust_repo=True,
    )
    silero_model = silero_model.cpu()
    logger.info("Silero VAD loaded (CPU)")

    _cpu_executor = ThreadPoolExecutor(max_workers=CPU_POOL_WORKERS)
    _resolved_tensor_parallel_size = resolve_tensor_parallel_size()
    _inference_sem = asyncio.Semaphore(MAX_CONCURRENT_CHUNKS)
    _request_sem = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

    args = AsyncEngineArgs(
        model=MODEL_PATH,
        limit_mm_per_prompt={"audio": 1},
        dtype="float16",
        enforce_eager=False,
        tensor_parallel_size=_resolved_tensor_parallel_size,
        gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION,
    )
    llm = AsyncLLMEngine.from_engine_args(args)

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_GEN_TOKENS,
        logprobs=1,
    )

    logger.info(f"vLLM model loaded from {MODEL_PATH}")
    logger.info(f"vLLM tensor_parallel_size={_resolved_tensor_parallel_size}")
    logger.info(f"vLLM gpu_memory_utilization={VLLM_GPU_MEMORY_UTILIZATION:.2f}")
    logger.info(f"vLLM max_concurrent_chunks={MAX_CONCURRENT_CHUNKS}")
    logger.info(f"CPU pool workers={CPU_POOL_WORKERS}")
    logger.info(f"max_concurrent_requests={MAX_CONCURRENT_REQUESTS}")
    logger.info(f"torch_num_threads={torch.get_num_threads()}")
    logger.info(f"ASR API ready on port {PORT} (backend=vllm, async)")


# ═════════════════════════════════════════════════════════════════════════════
# Health endpoints
# ═════════════════════════════════════════════════════════════════════════════
@app.get("/")
async def root():
    return PlainTextResponse("ok")

@app.get("/ping")
async def ping():
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return JSONResponse({"status": "ok"})

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "backend": "vllm",
        "model": MODEL_PATH,
        "tensor_parallel_size": _resolved_tensor_parallel_size,
        "gpu_memory_utilization": VLLM_GPU_MEMORY_UTILIZATION,
        "max_concurrent_chunks": MAX_CONCURRENT_CHUNKS,
        "cpu_pool_workers": CPU_POOL_WORKERS,
        "max_concurrent_requests": MAX_CONCURRENT_REQUESTS,
        "torch_num_threads": torch.get_num_threads(),
        "shm_free_mb": round(_shm_available_mb(), 1),
    }


# ═════════════════════════════════════════════════════════════════════════════
# Transcription endpoints
# ═════════════════════════════════════════════════════════════════════════════
class TranscribeRequest(BaseModel):
    audio: str

class TranscribeResponse(BaseModel):
    text: str

@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_endpoint(req: TranscribeRequest):
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        audio_bytes = base64.b64decode(req.audio)
        audio_f32, _ = await run_cpu(librosa.load, io.BytesIO(audio_bytes), SR)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid audio: {e}")
    result = await with_request_slot(transcribe(audio_f32))
    return TranscribeResponse(text=result["text"])

@app.post("/transcribe/file")
async def transcribe_file(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(None),
    task: Optional[str] = Form(None),
):
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    audio_bytes = await audio.read()
    audio_f32 = await run_cpu(load_audio_bytes, audio_bytes, audio.filename or "audio.wav")
    result = await with_request_slot(transcribe(audio_f32))
    return JSONResponse(result)

@app.post("/transcribe/text")
async def transcribe_text(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(None),
    task: Optional[str] = Form(None),
):
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    audio_bytes = await audio.read()
    audio_f32 = await run_cpu(load_audio_bytes, audio_bytes, audio.filename or "audio.wav")
    result = await with_request_slot(transcribe(audio_f32))
    return PlainTextResponse(result["text"])

@app.post("/invocations")
async def invocations(request: Request):
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" in content_type:
        form = await request.form()
        audio_field = form.get("audio")
        if hasattr(audio_field, "read"):
            audio_bytes = await audio_field.read()
            filename = getattr(audio_field, "filename", "audio.wav")
        elif isinstance(audio_field, bytes):
            audio_bytes = audio_field
            filename = "audio.wav"
        else:
            raise HTTPException(status_code=400, detail="No audio file provided")
        audio_f32 = await run_cpu(load_audio_bytes, audio_bytes, filename)
    else:
        body = await request.body()
        if not body:
            raise HTTPException(status_code=400, detail="Empty request body")
        audio_f32 = await run_cpu(load_audio_bytes, body, "audio_from_body")
    result = await with_request_slot(transcribe(audio_f32))
    return JSONResponse(result)


if __name__ == "__main__":
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=PORT,
        workers=1,
        backlog=int(os.environ.get("UVICORN_BACKLOG", "512")),
    )
