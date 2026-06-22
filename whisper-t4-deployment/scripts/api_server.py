#!/usr/bin/env python3
"""
Whisper STT API Server using vLLM

FastAPI server that provides:
- POST /transcribe - Transcribe audio file
- POST /transcribe/batch - Batch transcription
- GET /health - Health check
- GET /info - Model info

Usage:
    python api_server.py
    
    # Or with custom settings:
    MODEL_PATH=/path/to/model MAX_TOKENS=440 python api_server.py
"""

import os
import sys
import time
import string
import tempfile
import asyncio
import logging
from typing import Optional, List
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, BackgroundTasks, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Configuration from environment
MODEL_PATH = os.environ.get("MODEL_PATH", "/model")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "440"))
LANGUAGE = os.environ.get("LANGUAGE", "hi")
TASK = os.environ.get("TASK", "transcribe")
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8080"))

# Decoding controls
REPETITION_PENALTY = float(os.environ.get("REPETITION_PENALTY", "1.05"))
FREQUENCY_PENALTY = float(os.environ.get("FREQUENCY_PENALTY", "0.0"))
PRESENCE_PENALTY = float(os.environ.get("PRESENCE_PENALTY", "0.0"))
ENABLE_SUFFIX_TRIM = os.environ.get("ENABLE_SUFFIX_TRIM", "true").lower() == "true"

# Chunking configuration for long audio
ENABLE_CHUNKING = os.environ.get("ENABLE_CHUNKING", "true").lower() == "true"
# If audio duration (seconds) is above this, we switch to chunked decoding
CHUNKING_THRESHOLD_S = float(os.environ.get("CHUNKING_THRESHOLD_S", "35"))
# Target max and min chunk lengths (seconds)
CHUNK_MAX_DURATION_S = float(os.environ.get("CHUNK_MAX_DURATION_S", "30"))
CHUNK_MIN_DURATION_S = float(os.environ.get("CHUNK_MIN_DURATION_S", "10"))
# Silence detection parameters
SILENCE_THRESHOLD_PERCENTILE = int(os.environ.get("SILENCE_THRESHOLD_PERCENTILE", "10"))
MIN_SILENCE_DURATION_MS = int(os.environ.get("MIN_SILENCE_DURATION_MS", "300"))

# vLLM precision and performance settings
VLLM_DTYPE = os.environ.get("VLLM_DTYPE", "float16")  # Match local script
VLLM_GPU_MEMORY = float(os.environ.get("VLLM_GPU_MEMORY", "0.9"))
ENABLE_SUFFIX_TRIM = os.environ.get("ENABLE_SUFFIX_TRIM", "true").lower() == "true"

# Whisper sample rate
WHISPER_SAMPLE_RATE = 16000

# CloudWatch logging support (optional)
ENABLE_CLOUDWATCH_LOGS = os.environ.get("ENABLE_CLOUDWATCH_LOGS", "false").lower() == "true"
CLOUDWATCH_LOG_GROUP = os.environ.get("CLOUDWATCH_LOG_GROUP", "whisper-stt-logs")
CLOUDWATCH_LOG_STREAM = os.environ.get("CLOUDWATCH_LOG_STREAM", None)  # optional, will default to hostname/time
CLOUDWATCH_REGION = os.environ.get("AWS_REGION", os.environ.get("AWS_DEFAULT_REGION", "ap-south-1"))

# Basic logger to stdout so AWS / Docker can capture logs
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("whisper_stt_api")

app = FastAPI(
    title="Whisper STT API (vLLM)",
    description="Speech-to-Text API using Whisper model with vLLM backend",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instance
llm = None
sampling_params = None


def normalize_text(text: str) -> str:
    """Normalize text for WER/CER computation."""
    if text is None:
        return ""
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = " ".join(text.split())
    return text


def trim_repeated_suffix(text: str, max_allowed_repeats: int = 3) -> str:
    """Trim obvious repeated phrases at the end of the transcription."""
    if not text:
        return text

    words = text.split()
    if len(words) < 30:
        return text

    # Look for small n-gram phrases repeated many times at the tail.
    for n in range(3, 10):
        if len(words) < n * (max_allowed_repeats + 1):
            continue

        tail = words[-n:]
        repeats = 1
        idx = len(words) - 2 * n

        while idx >= 0 and words[idx:idx + n] == tail:
            repeats += 1
            idx -= n

        if repeats > max_allowed_repeats:
            keep_len = len(words) - n * (repeats - 1)
            return " ".join(words[:keep_len])

    return text


def load_audio(audio_bytes: bytes, filename: str = "audio.wav") -> tuple:
    """Load audio from bytes and return (numpy array, sample_rate, duration).
    
    Uses ffmpeg with temp file approach for robust format detection,
    since reading from stdin cannot auto-detect formats with wrong extensions.
    """
    import soundfile as sf
    import subprocess

    file_ext = Path(filename).suffix.lower()
    
    # Write bytes to temp file with original extension for format detection
    with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp_in:
        tmp_in.write(audio_bytes)
        tmp_in_path = tmp_in.name
    
    # Output WAV file
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_out:
        tmp_out_path = tmp_out.name

    try:
        # Use ffmpeg to convert from temp file (allows proper format detection)
        cmd = [
            'ffmpeg', '-y', '-i', tmp_in_path,
            '-vn',  # No video
            '-ar', str(WHISPER_SAMPLE_RATE),  # Target sample rate
            '-ac', '1',  # Mono
            '-c:a', 'pcm_s16le',  # 16-bit PCM
            tmp_out_path
        ]
        result = subprocess.run(cmd, capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {result.stderr.decode()}")

        # Read the converted audio
        audio, sr = sf.read(tmp_out_path)
        
        # Verify we got valid audio
        if len(audio) == 0:
            raise RuntimeError("ffmpeg produced empty audio output")
            
    finally:
        # Clean up temp files
        if os.path.exists(tmp_in_path):
            os.remove(tmp_in_path)
        if os.path.exists(tmp_out_path):
            os.remove(tmp_out_path)

    # Convert to mono if stereo
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    # Resample if needed (should already be correct from ffmpeg, but just in case)
    if sr != WHISPER_SAMPLE_RATE:
        import scipy.signal as scipy_signal
        new_length = int(len(audio) * WHISPER_SAMPLE_RATE / sr)
        audio = scipy_signal.resample(audio.astype(np.float32), new_length)
        sr = WHISPER_SAMPLE_RATE

    duration = len(audio) / sr
    return audio.astype(np.float32), sr, duration


async def _transcribe_bytes(audio_bytes: bytes, filename: str, language: str, task: str) -> dict:
    """Core transcription logic that accepts raw audio bytes (used by /invocations)."""
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    lang = language or LANGUAGE
    tsk = task or TASK

    # Load and preprocess audio
    audio_array, sr, duration = load_audio(audio_bytes, filename)
    logger.info(
        "Request (bytes) | file=%s duration_s=%.2f language=%s task=%s",
        filename,
        duration,
        lang,
        tsk,
    )

    decoder_prompt = build_decoder_prompt(lang, tsk)

    chunking_used = False
    num_chunks = 1

    if ENABLE_CHUNKING and duration > CHUNKING_THRESHOLD_S:
        chunks = _chunk_audio(audio_array, sr)
        num_chunks = len(chunks)
        chunking_used = True
        logger.info(
            "Using smart chunking | file=%s duration_s=%.2f num_chunks=%d",
            filename,
            duration,
            num_chunks,
        )

        if not chunks:
            text = ""
            latency = 0.0
        else:
            prompts = []
            for idx, (chunk_array, chunk_dur) in enumerate(chunks):
                logger.info("Chunk %d/%d | duration_s=%.2f", idx + 1, num_chunks, chunk_dur)
                prompts.append(_make_prompt(chunk_array, sr, decoder_prompt))

            start_time = time.time()
            outputs = llm.generate(prompts, sampling_params)
            latency = time.time() - start_time

            texts = []
            for out in outputs:
                t = out.outputs[0].text.strip() if out.outputs else ""
                texts.append(t)

            text = " ".join(texts).strip()
    else:
        prompt = _make_prompt(audio_array, sr, decoder_prompt)
        start_time = time.time()
        outputs = llm.generate([prompt], sampling_params)
        latency = time.time() - start_time
        text = outputs[0].outputs[0].text.strip() if outputs[0].outputs else ""

    if ENABLE_SUFFIX_TRIM:
        trimmed_text = trim_repeated_suffix(text)
        if trimmed_text != text:
            logger.info("Suffix trimming applied (length %d -> %d characters)", len(text), len(trimmed_text))
            text = trimmed_text

    rtf = latency / duration if duration > 0 else 0
    logger.info(
        "Response (bytes) | file=%s duration_s=%.2f latency_s=%.3f rtf=%.4f chunking=%s num_chunks=%d",
        filename,
        duration,
        latency,
        rtf,
        chunking_used,
        num_chunks,
    )

    return {
        "text": text,
        "audio_duration_s": round(duration, 3),
        "latency_s": round(latency, 3),
        "rtf": round(rtf, 4),
        "language": lang,
        "task": tsk,
        "chunking": chunking_used,
        "num_chunks": num_chunks,
    }


def build_decoder_prompt(language: str, task: str, timestamps: bool = False) -> str:
    """Build Whisper decoder prompt."""
    ts = "<|notimestamps|>" if not timestamps else "<|timestamps|>"
    return f"<|startoftranscript|><|{language}|><|{task}|>{ts}"


def _make_prompt(audio_array: np.ndarray, sr: int, decoder_prompt: str):
    """Build ExplicitEncoderDecoderPrompt for a single audio array."""
    from vllm.inputs.data import ExplicitEncoderDecoderPrompt

    return ExplicitEncoderDecoderPrompt(
        {
            "encoder_prompt": {
                "prompt": "",
                "multi_modal_data": {
                    "audio": (audio_array, sr),
                },
            },
            "decoder_prompt": decoder_prompt,
        }
    )


def _chunk_audio(audio_array: np.ndarray, sr: int):
    """Smart chunking using silence-aware logic from smart_chunk_audio.py.

    Returns list of (chunk_array, duration_seconds).
    """
    from smart_chunk_audio import (
        compute_energy as _sc_compute_energy,
        find_silence_regions as _sc_find_silence_regions,
        smart_chunk_audio as _sc_smart_chunk_indices,
    )

    total_len = len(audio_array)
    if total_len == 0:
        return []

    # If already short, return as single chunk
    if total_len <= int(CHUNK_MAX_DURATION_S * sr):
        return [(audio_array, total_len / sr)]

    # 1) Compute energy over windows (same defaults as your script)
    energy, hop_samples = _sc_compute_energy(audio_array, sr, window_ms=50)

    # 2) Detect silence regions
    silence_regions = _sc_find_silence_regions(
        energy,
        hop_samples,
        sr,
        silence_threshold_percentile=SILENCE_THRESHOLD_PERCENTILE,
        min_silence_duration_ms=MIN_SILENCE_DURATION_MS,
    )

    # 3) Get chunk sample indices using your smart logic
    chunk_idx_list = _sc_smart_chunk_indices(
        audio_array,
        sr,
        silence_regions,
        max_duration_s=CHUNK_MAX_DURATION_S,
        min_duration_s=CHUNK_MIN_DURATION_S,
    )

    # 4) Slice audio into chunks
    chunks = []
    for start_sample, end_sample in chunk_idx_list:
        start_sample = max(0, int(start_sample))
        end_sample = min(total_len, int(end_sample))
        if end_sample <= start_sample:
            continue
        chunk = audio_array[start_sample:end_sample]
        duration = (end_sample - start_sample) / sr
        chunks.append((chunk, duration))

    return chunks


@app.on_event("startup")
async def startup_event():
    """Initialize the vLLM model on startup."""
    global llm, sampling_params
    
    print(f"Loading model from: {MODEL_PATH}")
    print(f"Max tokens: {MAX_TOKENS}")
    print(f"Language: {LANGUAGE}")
    print(f"Task: {TASK}")

    logger.info(
        "Startup config | model=%s max_tokens=%d language=%s task=%s "
        "chunking=%s threshold_s=%.1f max_chunk_s=%.1f min_chunk_s=%.1f",
        MODEL_PATH,
        MAX_TOKENS,
        LANGUAGE,
        TASK,
        ENABLE_CHUNKING,
        CHUNKING_THRESHOLD_S,
        CHUNK_MAX_DURATION_S,
        CHUNK_MIN_DURATION_S,
    )
    
    try:
        from vllm import LLM, SamplingParams
        
        llm = LLM(
            model=MODEL_PATH,
            limit_mm_per_prompt={"audio": 1},
            dtype=VLLM_DTYPE,  # Configurable precision
            gpu_memory_utilization=VLLM_GPU_MEMORY,
        )

        sampling_params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            max_tokens=MAX_TOKENS,
            repetition_penalty=REPETITION_PENALTY,
            frequency_penalty=FREQUENCY_PENALTY,
            presence_penalty=PRESENCE_PENALTY,
        )
        
        print("✓ Model loaded successfully!")
        logger.info("Model loaded successfully from %s", MODEL_PATH)
        
        # Optional: attach CloudWatch log handler if enabled and watchtower installed
        if ENABLE_CLOUDWATCH_LOGS:
            try:
                import watchtower
                import boto3

                session = boto3.Session(region_name=CLOUDWATCH_REGION)
                cw_handler = watchtower.CloudWatchLogHandler(
                    boto3_session=session,
                    log_group=CLOUDWATCH_LOG_GROUP,
                    stream_name=CLOUDWATCH_LOG_STREAM,
                    create_log_group=True,
                )
                cw_handler.setLevel(logging.INFO)
                # Attach to both our logger and uvicorn loggers
                logging.getLogger().addHandler(cw_handler)
                logging.getLogger("uvicorn").addHandler(cw_handler)
                logger.info("CloudWatch logging enabled (group=%s)", CLOUDWATCH_LOG_GROUP)
            except Exception as e:
                logger.exception("Failed to enable CloudWatch logging: %s", e)
        
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        logger.exception("Failed to load model from %s", MODEL_PATH)
        raise


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "healthy", "model": MODEL_PATH}


@app.get("/")
async def root():
    return PlainTextResponse("ok")


@app.get("/ping")
async def ping():
    return JSONResponse({"status": "healthy", "model": MODEL_PATH})


@app.get("/info")
async def model_info():
    """Get model information."""
    return {
        "model_path": MODEL_PATH,
        "max_tokens": MAX_TOKENS,
        "language": LANGUAGE,
        "task": TASK,
        "sample_rate": WHISPER_SAMPLE_RATE,
    }


@dataclass
class TranscriptionResult:
    text: str
    text_normalized: str
    audio_duration_s: float
    latency_s: float
    rtf: float


@app.post("/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(None),
    task: Optional[str] = Form(None),
):
    """
    Transcribe a single audio file.
    
    Args:
        audio: Audio file (wav, mp3, flac, etc.)
        language: Language code (default: from env)
        task: 'transcribe' or 'translate' (default: from env)
    
    Returns:
        JSON with transcription result
    """
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Use provided values or defaults
    lang = language or LANGUAGE
    tsk = task or TASK
    
    # Read audio file
    audio_bytes = await audio.read()
    result = await _transcribe_bytes(audio_bytes, audio.filename, lang, tsk)
    text = result.get("text", "")
    latency = result.get("latency_s", 0.0)
    duration = result.get("audio_duration_s", 0.0)
    chunking_used = result.get("chunking", False)
    num_chunks = result.get("num_chunks", 1)

    if ENABLE_SUFFIX_TRIM:
        trimmed_text = trim_repeated_suffix(text)
        if trimmed_text != text:
            logger.info("Suffix trimming applied (length %d -> %d characters)", len(text), len(trimmed_text))
            text = trimmed_text
    
    rtf = latency / duration if duration > 0 else 0
    logger.info(
        "Response /transcribe | file=%s duration_s=%.2f latency_s=%.3f rtf=%.4f chunking=%s num_chunks=%d",
        audio.filename,
        duration,
        latency,
        rtf,
        chunking_used,
        num_chunks,
    )
    
    return {
        "text": text,
        "audio_duration_s": round(duration, 3),
        "latency_s": round(latency, 3),
        "rtf": round(rtf, 4),
        "language": lang,
        "task": tsk,
        "chunking": chunking_used,
        "num_chunks": num_chunks,
    }


@app.post("/transcribe/text")
async def transcribe_text(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(None),
    task: Optional[str] = Form(None),
):
    """
    Transcribe a single audio file and return only the raw transcription string.

    This behaves like /transcribe but returns plain text instead of JSON.
    """
    result = await transcribe(audio=audio, language=language, task=task)
    text = result.get("text", "")
    return PlainTextResponse(text)


@app.post("/invocations")
async def invocations(request: Request):
    """SageMaker-friendly /invocations endpoint.

    Supports:
      - multipart/form-data uploads (audio field)
      - raw audio bytes in request body (Content-Type: audio/* or application/octet-stream)
      - form fields: language, task
    """
    content_type = request.headers.get("content-type", "")
    # Multipart form (file upload)
    if "multipart/form-data" in content_type:
        form = await request.form()
        audio = form.get("audio")
        language = form.get("language") or LANGUAGE
        task = form.get("task") or TASK
        if isinstance(audio, UploadFile):
            result = await transcribe(audio=audio, language=language, task=task)
            return JSONResponse(result)
        else:
            # If audio is a bytes field
            try:
                audio_bytes = await audio.read()
            except Exception:
                audio_bytes = None
            if audio_bytes:
                res = await _transcribe_bytes(audio_bytes, getattr(audio, "filename", "audio"))
                return JSONResponse(res)
            raise HTTPException(status_code=400, detail="No audio file provided")

    # Raw bytes in body
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty request body")

    language = request.query_params.get("language", LANGUAGE)
    task = request.query_params.get("task", TASK)
    result = await _transcribe_bytes(body, "audio_from_body", language, task)
    return JSONResponse(result)


@app.post("/transcribe/batch")
async def transcribe_batch(
    audios: List[UploadFile] = File(...),
    language: Optional[str] = Form(None),
    task: Optional[str] = Form(None),
):
    """
    Transcribe multiple audio files in batch.
    
    Args:
        audios: List of audio files
        language: Language code (default: from env)
        task: 'transcribe' or 'translate' (default: from env)
    
    Returns:
        JSON with list of transcription results
    """
    if llm is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    from vllm.inputs.data import ExplicitEncoderDecoderPrompt
    
    lang = language or LANGUAGE
    tsk = task or TASK
    decoder_prompt = build_decoder_prompt(lang, tsk)
    
    # Load all audio files
    prompts = []
    audio_data = []
    
    for audio_file in audios:
        audio_bytes = await audio_file.read()
        audio_array, sr, duration = load_audio(audio_bytes, audio_file.filename)
        
        prompts.append(ExplicitEncoderDecoderPrompt({
            "encoder_prompt": {
                "prompt": "",
                "multi_modal_data": {
                    "audio": (audio_array, sr),
                },
            },
            "decoder_prompt": decoder_prompt,
        }))
        
        audio_data.append({
            "filename": audio_file.filename,
            "duration": duration,
        })
    
    # Run batch inference
    start_time = time.time()
    outputs = llm.generate(prompts, sampling_params)
    total_latency = time.time() - start_time
    
    # Process results
    results = []
    for i, (out, data) in enumerate(zip(outputs, audio_data)):
        text = out.outputs[0].text.strip() if out.outputs else ""
        per_sample_latency = total_latency / len(audios)
        rtf = per_sample_latency / data["duration"] if data["duration"] > 0 else 0
        
        results.append({
            "filename": data["filename"],
            "text": text,
            "audio_duration_s": round(data["duration"], 3),
            "latency_s": round(per_sample_latency, 3),
            "rtf": round(rtf, 4),
        })
    
    return {
        "results": results,
        "total_latency_s": round(total_latency, 3),
        "batch_size": len(audios),
        "language": lang,
        "task": tsk,
    }


if __name__ == "__main__":
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║           Whisper STT API Server (vLLM Backend)              ║
╠══════════════════════════════════════════════════════════════╣
║  Model: {MODEL_PATH:<50} ║
║  Max Tokens: {MAX_TOKENS:<46} ║
║  Language: {LANGUAGE:<48} ║
║  Task: {TASK:<52} ║
║  Server: http://{HOST}:{PORT:<42} ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level="info",
    )

'''

curl -X POST "http://localhost:8000/transcribe" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "audio=@/home/ubuntu/chaitanya/DoubtAudio.wav" \
  -F "language=hi" \
  -F "task=transcribe" \
  -F "normalize=true"

'''