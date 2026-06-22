#!/usr/bin/env python3
"""
Production ASR inference server for Whisper v29 (59K checkpoint, fp16).

Pipeline:
  1. Receive base64-encoded WAV audio from frontend
  2. Silero VAD gate (reject silence/noise before Whisper)
  3. Whisper transcription with confidence scoring
  4. Confidence gate (reject hallucinations with avg_logprob > -11.0)
  5. Structural postprocess (Devanagari strip, hallucination tags, WPS, repetition)

Supports two inference backends:
  - HuggingFace Transformers (default)
  - vLLM (set USE_VLLM=true env var, requires vLLM server running separately)

Usage:
  # HF backend (default):
  python inference.py

  # vLLM backend (start vLLM server first, then this API):
  USE_VLLM=true VLLM_BASE_URL=http://localhost:8000/v1 python inference.py

Docker:
  The Dockerfile should expose port 8080 for this API.
  If using vLLM, run vLLM as a sidecar or separate service on port 8000.
"""

import os
import re
import io
import time
import base64
import logging
import tempfile
import asyncio
import threading

import numpy as np
import torch
import librosa
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════
MODEL_PATH = os.environ.get("MODEL_PATH", "/app/model")
USE_VLLM = os.environ.get("USE_VLLM", "false").lower() == "true"
VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
PORT = int(os.environ.get("PORT", "8080"))

SR = 16000
MAX_GEN_TOKENS = 225

# Silero VAD
SILERO_PROB_THRESHOLD = 0.50
SILERO_MIN_SPEECH_RATIO = 0.10
MIN_AUDIO_DURATION = 0.3

# Confidence gate: reject if avg_logprob > threshold
# Hallucinations on noise have high (less negative) logprobs
# Real speech has low (more negative) logprobs
# -11.0 is the safe boundary: 0 speech loss, catches ~8.7% of noise FPs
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

# ═══════════════════════════════════════════════════════════════════
# MODELS (loaded at startup)
# ═══════════════════════════════════════════════════════════════════
silero_model = None
whisper_model = None
whisper_processor = None
device = None
_vad_lock = threading.Lock()
async_vllm_client = None


def load_models():
    global silero_model, whisper_model, whisper_processor, device

    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device} (torch_num_threads={torch.get_num_threads()})")

    # Silero VAD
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
        logger.info(f"Whisper model loaded from {MODEL_PATH} (dtype={next(whisper_model.parameters()).dtype})")
    else:
        from openai import AsyncOpenAI
        global async_vllm_client
        async_vllm_client = AsyncOpenAI(api_key="EMPTY", base_url=VLLM_BASE_URL)
        logger.info(f"Using vLLM backend at {VLLM_BASE_URL} (async client)")


# ═══════════════════════════════════════════════════════════════════
# SILERO VAD
# ═══════════════════════════════════════════════════════════════════
def silero_vad_check(audio_f32: np.ndarray) -> tuple[bool, float, str]:
    duration = len(audio_f32) / SR
    if duration < MIN_AUDIO_DURATION:
        return False, 0.0, f"too_short={duration:.2f}s"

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
        return False, 0.0, "no_frames"

    ratio = speech_frames / total_frames
    return ratio >= SILERO_MIN_SPEECH_RATIO, ratio, f"ratio={ratio:.4f}"


# ═══════════════════════════════════════════════════════════════════
# STRUCTURAL POSTPROCESS
# ═══════════════════════════════════════════════════════════════════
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


# ═══════════════════════════════════════════════════════════════════
# WHISPER INFERENCE
# ═══════════════════════════════════════════════════════════════════
def whisper_infer_hf(audio_f32: np.ndarray) -> tuple[str, float]:
    """HuggingFace Transformers inference with confidence scoring."""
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


def _write_temp_wav(audio_f32: np.ndarray) -> str:
    import soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, audio_f32, SR, format='WAV', subtype='PCM_16')
        return tmp.name


async def whisper_infer_vllm(audio_f32: np.ndarray) -> tuple[str, float]:
    """vLLM inference via reused AsyncOpenAI client (non-blocking HTTP)."""
    tmp_path = await asyncio.to_thread(_write_temp_wav, audio_f32)
    try:
        with open(tmp_path, "rb") as f:
            transcription = await async_vllm_client.audio.transcriptions.create(
                file=f,
                model=MODEL_PATH,
                response_format="json",
                temperature=0.0,
            )
        return transcription.text, -999.0
    finally:
        os.unlink(tmp_path)


async def whisper_infer(audio_f32: np.ndarray) -> tuple[str, float]:
    if USE_VLLM:
        return await whisper_infer_vllm(audio_f32)
    return await asyncio.to_thread(whisper_infer_hf, audio_f32)


# ═══════════════════════════════════════════════════════════════════
# FULL PRODUCTION PIPELINE
# ═══════════════════════════════════════════════════════════════════
def _transcribe_cpu(audio_f32: np.ndarray) -> dict:
    """VAD + postprocess prep (CPU-bound)."""
    t0 = time.time()
    duration = len(audio_f32) / SR

    is_speech, vad_ratio, vad_detail = silero_vad_check(audio_f32)
    if not is_speech:
        return {
            "text": "",
            "duration": round(duration, 2),
            "latency": round(time.time() - t0, 3),
            "vad_passed": False,
            "detail": f"VAD_REJECT({vad_detail})",
        }

    return {
        "_gpu": True,
        "duration": duration,
        "t0": t0,
        "vad_detail": vad_detail,
        "audio_f32": audio_f32,
    }


async def transcribe(audio_f32: np.ndarray) -> dict:
    prep = await asyncio.to_thread(_transcribe_cpu, audio_f32)
    if not prep.get("_gpu"):
        return prep

    duration = prep["duration"]
    t0 = prep["t0"]
    vad_detail = prep["vad_detail"]

    raw_text, avg_logprob = await whisper_infer(prep["audio_f32"])
    text = postprocess(raw_text, duration)

    confidence_rejected = False
    if text and avg_logprob > CONFIDENCE_THRESHOLD and avg_logprob != -999.0:
        text = ""
        confidence_rejected = True

    return {
        "text": text,
        "duration": round(duration, 2),
        "latency": round(time.time() - t0, 3),
        "vad_passed": True,
        "avg_logprob": round(avg_logprob, 2),
        "confidence_rejected": confidence_rejected,
        "detail": f"VAD_PASS({vad_detail})|lp={avg_logprob:.1f}",
    }


# ═══════════════════════════════════════════════════════════════════
# FASTAPI APP
# ═══════════════════════════════════════════════════════════════════
app = FastAPI(title="Whisper ASR API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TranscribeRequest(BaseModel):
    audio: str  # base64-encoded WAV


class TranscribeResponse(BaseModel):
    text: str
    duration: float
    latency: float
    vad_passed: bool
    detail: str = ""


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_endpoint(req: TranscribeRequest):
    try:
        audio_bytes = base64.b64decode(req.audio)
        audio_f32, _ = await asyncio.to_thread(librosa.load, io.BytesIO(audio_bytes), SR)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid audio: {e}")

    result = await transcribe(audio_f32)
    return TranscribeResponse(
        text=result["text"],
        duration=result["duration"],
        latency=result["latency"],
        vad_passed=result["vad_passed"],
        detail=result.get("detail", ""),
    )


@app.get("/health")
async def health():
    return {"status": "ok", "backend": "vllm" if USE_VLLM else "hf", "model": MODEL_PATH}


@app.on_event("startup")
async def startup():
    load_models()
    logger.info(f"Server ready on port {PORT} (backend={'vllm' if USE_VLLM else 'hf'})")


if __name__ == "__main__":
    uvicorn.run("inference:app", host="0.0.0.0", port=PORT, workers=1)
