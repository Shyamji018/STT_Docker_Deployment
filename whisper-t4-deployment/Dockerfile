# Whisper STT Docker Image for T4 (Production Ready)
# Base: vLLM v0.8.0 (T4 Compatible)
FROM vllm/vllm-openai:v0.8.0 AS base

# Set environment variables for T4 compatibility
ENV DEBIAN_FRONTEND=noninteractive
ENV VLLM_WORKER_MULTIPROC_METHOD=spawn
# Force XFORMERS/SDPA and disable V1 Engine to avoid the FlashInfer T4 bug
ENV VLLM_ATTENTION_BACKEND=XFORMERS
ENV VLLM_USE_V1=0
ENV TOKENIZERS_PARALLELISM=false

# Install system dependencies
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install --no-cache-dir \
    librosa>=0.10.0 \
    soundfile>=0.12.1 \
    jiwer>=3.0.0 \
    fastapi>=0.100.0 \
    uvicorn[standard]>=0.22.0 \
    python-multipart>=0.0.6 \
    aiofiles>=23.0.0 \
    # Optional: CloudWatch logging helper
    watchtower>=2.0.0 \
    boto3>=1.26.0

# Create directories
RUN mkdir -p /app /model /data

# Copy model (baked in)
COPY checkpoint-49000_fp16/ /model/

# Copy application files
COPY scripts/ /app/scripts/

WORKDIR /app
RUN chmod +x /app/scripts/*.py 2>/dev/null || true

# Environment variables
ENV MODEL_PATH=/model
ENV PORT=8080
ENV MAX_TOKENS=440
ENV LANGUAGE=hi
ENV TASK=transcribe
ENV VLLM_DTYPE=float16
ENV VLLM_GPU_MEMORY=0.9
ENV REPETITION_PENALTY=1.0
ENV FREQUENCY_PENALTY=0.0
ENV PRESENCE_PENALTY=0.0
ENV ENABLE_SUFFIX_TRIM=true

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8080/ping || exit 1

ENTRYPOINT []
CMD ["python3", "/app/scripts/api_server.py"]
