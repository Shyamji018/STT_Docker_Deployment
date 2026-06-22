# Whisper STT API Server - Inference Pipeline Documentation

## Overview

This document explains the complete inference pipeline of the Whisper Speech-to-Text API Server built on vLLM backend. The server provides real-time transcription for Hindi audio using a fine-tuned Whisper model.

---

## Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                              CLIENT REQUEST                                   │
│  curl -X POST "http://localhost:8000/transcribe/text"                        │
│       -F "audio=@audio_file.wav" -F "language=hi" -F "task=transcribe"       │
└──────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                           FASTAPI SERVER (Port 8000)                          │
│                                                                               │
│  Endpoints:                                                                   │
│    POST /transcribe      → JSON response with metadata                        │
│    POST /transcribe/text → Plain text response                                │
│    POST /transcribe/batch → Batch processing multiple files                   │
│    GET  /health          → Health check                                       │
│    GET  /info            → Model information                                  │
└──────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                         AUDIO PREPROCESSING                                   │
│                                                                               │
│  1. Save uploaded bytes to temp file                                          │
│  2. FFmpeg conversion: any format → 16kHz mono PCM WAV                        │
│  3. Load as numpy float32 array                                               │
└──────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                    SMART CHUNKING (if duration > 35s)                         │
│                                                                               │
│  1. Compute RMS energy (50ms windows)                                         │
│  2. Detect silence regions (10th percentile threshold)                        │
│  3. Split at silence points → 10-30 second chunks                             │
└──────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                          WHISPER PROMPT BUILDING                              │
│                                                                               │
│  Encoder: Audio numpy array + sample rate                                     │
│  Decoder: "<|startoftranscript|><|hi|><|transcribe|><|notimestamps|>"        │
└──────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                           vLLM INFERENCE ENGINE                               │
│                                                                               │
│  Model: checkpoint-49000_fp16 (Fine-tuned Whisper)                            │
│  Backend: vLLM v0.8.0 with XFormers attention (T4 compatible)                 │
│  Precision: float16                                                           │
│  Decoding: Greedy (temperature=0.0)                                           │
└──────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                            POST-PROCESSING                                    │
│                                                                               │
│  1. Join chunk transcriptions (if chunked)                                    │
│  2. Trim repeated suffix hallucinations                                       │
│  3. Return final transcription text                                           │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Detailed Pipeline Steps

### Step 1: Audio Loading (`load_audio` function)

**Purpose:** Convert any audio format to Whisper-compatible input.

**Process:**
1. Receive audio bytes from HTTP multipart form upload
2. Write bytes to temporary file (preserves original extension for format detection)
3. Use FFmpeg to convert to standard format:
   - Sample rate: 16,000 Hz (Whisper requirement)
   - Channels: Mono (single channel)
   - Codec: PCM 16-bit signed little-endian
   - Format: WAV
4. Read converted audio using soundfile library
5. Return numpy float32 array, sample rate, and duration

**FFmpeg Command:**
```bash
ffmpeg -y -i <input_file> -vn -ar 16000 -ac 1 -c:a pcm_s16le <output.wav>
```

**Supported Input Formats:**
- WAV, MP3, FLAC, OGG, OPUS (direct audio)
- M4A, AAC (compressed audio)
- MP4, MKV, AVI, MOV, WebM (video with audio extraction)

---

### Step 2: Chunking Decision

**Threshold:** 35 seconds (`CHUNKING_THRESHOLD_S`)

| Audio Duration | Action |
|----------------|--------|
| ≤ 35 seconds | Single-shot inference |
| > 35 seconds | Smart chunking enabled |

---

### Step 3: Smart Chunking (`_chunk_audio` function)

**Purpose:** Split long audio at natural pause points to avoid cutting words mid-sentence.

**Algorithm:**

1. **Energy Computation:**
   - Window size: 50ms
   - Hop size: 25ms (50% overlap)
   - Metric: RMS (Root Mean Square) energy per window

2. **Silence Detection:**
   - Threshold: 10th percentile of energy values
   - Minimum silence duration: 300ms
   - Output: List of (start_sample, end_sample, midpoint) tuples

3. **Chunk Generation:**
   - Target chunk duration: 10-30 seconds
   - Search for silence points within target window
   - Split at silence midpoint closest to target duration
   - Fallback: Hard split at max duration if no silence found

**Configuration Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_MAX_DURATION_S` | 30s | Maximum chunk length |
| `CHUNK_MIN_DURATION_S` | 10s | Minimum chunk length |
| `SILENCE_THRESHOLD_PERCENTILE` | 10 | Energy percentile for silence |
| `MIN_SILENCE_DURATION_MS` | 300ms | Minimum pause to consider as silence |

---

### Step 4: Whisper Prompt Construction (`_make_prompt` function)

**Structure:** ExplicitEncoderDecoderPrompt for vLLM

```python
{
    "encoder_prompt": {
        "prompt": "",
        "multi_modal_data": {
            "audio": (audio_array, sample_rate)  # numpy float32, 16000
        }
    },
    "decoder_prompt": "<|startoftranscript|><|hi|><|transcribe|><|notimestamps|>"
}
```

**Decoder Prompt Tokens:**

| Token | Purpose |
|-------|---------|
| `<\|startoftranscript\|>` | Signals start of transcription |
| `<\|hi\|>` | Language code (Hindi) |
| `<\|transcribe\|>` | Task type (transcribe vs translate) |
| `<\|notimestamps\|>` | Disable timestamp generation |

---

### Step 5: vLLM Inference

**Model Configuration:**

```python
LLM(
    model="/model",                    # checkpoint-49000_fp16
    limit_mm_per_prompt={"audio": 1},  # One audio per prompt
    dtype="float16",                   # Half precision
    gpu_memory_utilization=0.9         # 90% GPU memory
)
```

**Sampling Parameters:**

| Parameter | Value | Description |
|-----------|-------|-------------|
| `temperature` | 0.0 | Greedy decoding (deterministic) |
| `top_p` | 1.0 | No nucleus sampling |
| `max_tokens` | 440 | Maximum output tokens per chunk |
| `repetition_penalty` | 1.05 | Penalizes repeated tokens |
| `frequency_penalty` | 0.0 | No frequency-based penalty |
| `presence_penalty` | 0.0 | No presence-based penalty |

**vLLM Environment Variables:**

| Variable | Value | Purpose |
|----------|-------|---------|
| `VLLM_ATTENTION_BACKEND` | XFORMERS | T4-compatible attention |
| `VLLM_USE_V1` | 0 | Disable V1 engine (FlashInfer T4 bug) |
| `VLLM_WORKER_MULTIPROC_METHOD` | spawn | Process spawning method |

---

### Step 6: Post-Processing

**Chunk Joining:**
- If audio was chunked: concatenate all chunk transcriptions with spaces
- Preserve chunk order

**Suffix Trimming (`trim_repeated_suffix` function):**
- Detects hallucinated repetitions at end of transcription
- Looks for n-gram phrases (3-10 words) repeated more than 3 times
- Example: "hello world hello world hello world hello world" → "hello world"

---

## API Endpoints

### POST /transcribe

**Request:**
```bash
curl -X POST "http://localhost:8000/transcribe" \
  -H "Content-Type: multipart/form-data" \
  -F "audio=@audio_file.wav" \
  -F "language=hi" \
  -F "task=transcribe"
```

**Response:**
```json
{
  "text": "transcribed text here",
  "audio_duration_s": 45.123,
  "latency_s": 3.456,
  "rtf": 0.0766,
  "language": "hi",
  "task": "transcribe",
  "chunking": true,
  "num_chunks": 2
}
```

### POST /transcribe/text

Same as `/transcribe` but returns plain text only.

**Response:**
```
transcribed text here
```

### POST /transcribe/batch

Process multiple audio files in single request.

**Request:**
```bash
curl -X POST "http://localhost:8000/transcribe/batch" \
  -F "audios=@file1.wav" \
  -F "audios=@file2.wav" \
  -F "language=hi"
```

---

## Performance Metrics

| Metric | Description |
|--------|-------------|
| **RTF** (Real-Time Factor) | `latency / audio_duration` - Lower is better, <1 means faster than real-time |
| **Latency** | Time taken for inference (seconds) |
| **Throughput** | Files processed per second |

---

## Configuration Reference

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | /model | Path to Whisper model |
| `MAX_TOKENS` | 440 | Max output tokens |
| `LANGUAGE` | hi | Default language code |
| `TASK` | transcribe | Default task |
| `HOST` | 0.0.0.0 | Server bind address |
| `PORT` | 8000 | Server port |
| `ENABLE_CHUNKING` | true | Enable smart chunking |
| `CHUNKING_THRESHOLD_S` | 35 | Chunking threshold (seconds) |
| `CHUNK_MAX_DURATION_S` | 30 | Max chunk duration |
| `CHUNK_MIN_DURATION_S` | 10 | Min chunk duration |
| `REPETITION_PENALTY` | 1.05 | Token repetition penalty |
| `VLLM_DTYPE` | float16 | Model precision |
| `VLLM_GPU_MEMORY` | 0.9 | GPU memory utilization |

---

## Docker Deployment

**Build:**
```bash
docker build -t whisper-stt:t4-production .
```

**Run:**
```bash
docker run --gpus all -p 8000:8000 whisper-stt:t4-production
```

**Health Check:**
```bash
curl http://localhost:8000/health
# {"status":"healthy","model":"/model"}
```

---

## Troubleshooting

### Issue: "The audio file contains only instrumental music"

**Cause:** Audio format not detected correctly (e.g., M4A file with .wav extension)

**Solution:** The updated `load_audio` function writes bytes to temp file first, allowing FFmpeg to properly detect the actual format regardless of file extension.

### Issue: Repeated text at end of transcription

**Cause:** Whisper hallucination on long audio

**Solution:** `trim_repeated_suffix` function automatically removes repetitive phrases. Adjust `REPETITION_PENALTY` if needed.

### Issue: Out of memory on long audio

**Cause:** Audio too long for single inference

**Solution:** Smart chunking automatically splits audio >35s into manageable chunks.

---

## File Structure

```
whisper-t4-deployment/
├── Dockerfile                    # Docker image definition
├── build.sh                      # Build script
├── requirements.txt              # Python dependencies
├── checkpoint-49000_fp16/        # Fine-tuned Whisper model
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer_config.json
│   └── ...
├── scripts/
│   ├── api_server.py             # Main API server
│   ├── smart_chunk_audio.py      # Chunking utilities
│   └── local_smart_inference.py  # Local inference script
└── docs/
    └── API_INFERENCE_PIPELINE.md # This document
```

---

## Version Information

- **vLLM Version:** 0.8.0
- **Model:** Fine-tuned Whisper (checkpoint-49000_fp16)
- **Target Hardware:** NVIDIA T4 GPU
- **Precision:** FP16

