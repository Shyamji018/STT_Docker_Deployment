#!/usr/bin/env python3
"""
Production ASR API for Whisper v29 (59K checkpoint).

Accepts base64-encoded audio from frontend, returns transcription string.
Handles any audio length via smart silence-based chunking (no word repetition).

Pipeline:
  1. Decode audio → 16kHz float32
  2. Smart chunk at silence boundaries (if >30s)
  3. Per chunk: Silero VAD → Whisper → confidence gate → postprocess
  4. Join chunk texts, return single string

Backends:
  - HuggingFace Transformers (default)
  - vLLM (set USE_VLLM=true; run vLLM server separately)

Run:
  python app.py
  MODEL_PATH=./model PORT=8080 python app.py
  USE_VLLM=true VLLM_BASE_URL=http://localhost:8000/v1 python app.py
"""

import os
import re
import io
import time
import base64
import logging
import tempfile

import numpy as np
import torch
import librosa
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ─── Config ───────────────────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "/app/model")
USE_VLLM = os.environ.get("USE_VLLM", "false").lower() == "true"
VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
PORT = int(os.environ.get("PORT", "8080"))

SR = 16000
MAX_GEN_TOKENS = 225

# Smart chunking: split at silence, not fixed overlap
MAX_CHUNK_SEC = 28.0
MIN_CHUNK_SEC = 5.0
SILENCE_THRESHOLD_PERCENTILE = 10
MIN_SILENCE_DURATION_MS = 300
ENERGY_WINDOW_MS = 50

# Silero VAD
SILERO_PROB_THRESHOLD = 0.50
SILERO_MIN_SPEECH_RATIO = 0.10
MIN_AUDIO_DURATION = 0.3

# Confidence gate
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "-11.0"))

# Structural postprocess
MAX_WORDS_PER_SEC = 5.0
HALLUCINATION_TAGS = re.compile(
    r'^\s*\[?\(?(music|no speech|no audio|silence|blank|empty|'
    r'notification sound|instrumental music|no spoken)'
    r'\)?\]?\s*\.?\s*$',
    re.IGNORECASE
)
HALLUCINATION_LONG_PATTERNS = re.compile(
    r'^the audio (file )?(contains|is|has) (only )?(instrumental|no|silence)',
    re.IGNORECASE
)

# ─── Globals ──────────────────────────────────────────────────────
silero_model = None
whisper_model = None
whisper_processor = None
device = None


def load_models():
    global silero_model, whisper_model, whisper_processor, device

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    silero_model, _ = torch.hub.load(
        'snakers4/silero-vad', model='silero_vad',
        force_reload=False, trust_repo=True
    )
    logger.info("Silero VAD loaded")

    if not USE_VLLM:
        from transformers import WhisperProcessor, WhisperForConditionalGeneration
        whisper_processor = WhisperProcessor.from_pretrained(MODEL_PATH)
        whisper_model = WhisperForConditionalGeneration.from_pretrained(
            MODEL_PATH, torch_dtype=torch.float16
        ).to(device)
        whisper_model.eval()
        whisper_model.generation_config.language = None
        whisper_model.generation_config.task = "transcribe"
        whisper_model.generation_config.forced_decoder_ids = None
        whisper_model.generation_config.return_dict_in_generate = True
        whisper_model.generation_config.suppress_tokens = []
        whisper_model.generation_config.begin_suppress_tokens = []
        whisper_model.config.forced_decoder_ids = None
        whisper_model.config.suppress_tokens = []
        logger.info(f"Whisper loaded from {MODEL_PATH} (dtype={next(whisper_model.parameters()).dtype})")
    else:
        logger.info(f"Using vLLM backend at {VLLM_BASE_URL}")


# ─── Smart Silence-Based Chunking ─────────────────────────────────
def _compute_energy(audio: np.ndarray) -> tuple[np.ndarray, int]:
    window_samples = int(SR * ENERGY_WINDOW_MS / 1000)
    hop_samples = window_samples // 2
    energies = []
    for i in range(0, len(audio) - window_samples, hop_samples):
        rms = np.sqrt(np.mean(audio[i:i + window_samples] ** 2))
        energies.append(rms)
    return np.array(energies), hop_samples


def _find_silence_regions(energy: np.ndarray, hop_samples: int) -> list:
    """Returns list of (start_sample, end_sample, midpoint_sample)."""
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


def smart_chunk(audio: np.ndarray) -> list[np.ndarray]:
    """Split audio into <=30s chunks at silence boundaries. No overlap, no repeated words."""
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

    logger.info(f"Smart chunking: {len(audio)/SR:.1f}s → {len(chunks)} chunks "
                f"({', '.join(f'{len(c)/SR:.1f}s' for c in chunks)})")
    return chunks


# ─── Silero VAD ───────────────────────────────────────────────────
def silero_vad_check(audio_f32: np.ndarray) -> tuple[bool, float]:
    duration = len(audio_f32) / SR
    if duration < MIN_AUDIO_DURATION:
        return False, 0.0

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


# ─── Postprocess ──────────────────────────────────────────────────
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


# ─── Whisper Inference ────────────────────────────────────────────
def _infer_chunk_hf(audio_f32: np.ndarray) -> tuple[str, float]:
    feats = whisper_processor(audio_f32, sampling_rate=SR, return_tensors="pt") \
        .input_features.to(device, dtype=torch.float16)
    with torch.no_grad():
        out = whisper_model.generate(
            feats, max_new_tokens=MAX_GEN_TOKENS,
            condition_on_prev_tokens=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        text = whisper_processor.batch_decode(out.sequences, skip_special_tokens=True)[0]
        seq = out.sequences[0]
        log_probs = []
        for i, score in enumerate(out.scores):
            token_id = seq[i + 1].item()
            lp = torch.log_softmax(score[0].float(), dim=-1)
            log_probs.append(lp[token_id].item())
        avg_logprob = float(np.mean(log_probs)) if log_probs else 0.0
    return text, avg_logprob


def _infer_chunk_vllm(audio_f32: np.ndarray) -> tuple[str, float]:
    from openai import OpenAI
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, audio_f32, SR, format='WAV', subtype='PCM_16')
        tmp_path = tmp.name

    try:
        client = OpenAI(api_key="EMPTY", base_url=VLLM_BASE_URL)
        with open(tmp_path, "rb") as f:
            transcription = client.audio.transcriptions.create(
                file=f,
                model=MODEL_PATH,
                response_format="json",
                temperature=0.0,
            )
        return transcription.text, -999.0
    finally:
        os.unlink(tmp_path)


def _infer_chunk(audio_f32: np.ndarray) -> tuple[str, float]:
    if USE_VLLM:
        return _infer_chunk_vllm(audio_f32)
    return _infer_chunk_hf(audio_f32)


# ─── Full Pipeline ────────────────────────────────────────────────
def transcribe(audio_f32: np.ndarray) -> dict:
    t0 = time.time()
    total_duration = len(audio_f32) / SR

    # Step 1: smart chunk at silence boundaries
    chunks = smart_chunk(audio_f32)

    # Step 2: per-chunk pipeline
    texts = []
    for chunk in chunks:
        chunk_dur = len(chunk) / SR

        is_speech, vad_ratio = silero_vad_check(chunk)
        if not is_speech:
            continue

        raw_text, avg_logprob = _infer_chunk(chunk)
        text = postprocess(raw_text, chunk_dur)

        if text and avg_logprob > CONFIDENCE_THRESHOLD and avg_logprob != -999.0:
            text = ""

        if text:
            texts.append(text)

    final_text = " ".join(texts).strip()

    return {
        "text": final_text,
        "duration": round(total_duration, 2),
        "latency": round(time.time() - t0, 3),
    }


# ─── FastAPI ──────────────────────────────────────────────────────
app = FastAPI(title="Whisper ASR API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TranscribeRequest(BaseModel):
    audio: str  # base64-encoded audio


class TranscribeResponse(BaseModel):
    text: str


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_endpoint(req: TranscribeRequest):
    try:
        audio_bytes = base64.b64decode(req.audio)
        audio_f32, _ = librosa.load(io.BytesIO(audio_bytes), sr=SR)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid audio: {e}")

    result = transcribe(audio_f32)
    return TranscribeResponse(text=result["text"])


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "backend": "vllm" if USE_VLLM else "hf",
        "model": MODEL_PATH,
    }


@app.on_event("startup")
async def startup():
    load_models()
    logger.info(f"ASR API ready on port {PORT} (backend={'vllm' if USE_VLLM else 'hf'})")


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=PORT, workers=1)
