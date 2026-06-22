# Whisper v29 STT Docker Image for T4 (vLLM v0.8.0)
FROM vllm/vllm-openai:v0.8.0 AS base

# T4 compatibility
ENV DEBIAN_FRONTEND=noninteractive
ENV VLLM_WORKER_MULTIPROC_METHOD=spawn
ENV VLLM_ATTENTION_BACKEND=XFORMERS
ENV VLLM_USE_V1=0
ENV TOKENIZERS_PARALLELISM=false

# System deps
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Python deps (no watchtower/boto3 -- using groundcover for logging)
RUN pip install --no-cache-dir \
    librosa>=0.10.0 \
    soundfile>=0.12.1 \
    fastapi>=0.100.0 \
    uvicorn[standard]>=0.22.0 \
    python-multipart>=0.0.6

RUN mkdir -p /app /app/model /data

# Bake model weights into image
COPY model/ /app/model/

# Copy server
COPY api_server.py /app/api_server.py

WORKDIR /app

# Runtime config -- only what the code actually reads
ENV MODEL_PATH=/app/model
ENV PORT=8080
ENV TENSOR_PARALLEL_SIZE=1
ENV VLLM_GPU_MEMORY_UTILIZATION=0.85
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV MAX_CONCURRENT_CHUNKS=16
ENV CPU_POOL_WORKERS=4
ENV MAX_CONCURRENT_REQUESTS=32
ENV MIN_NCCL_SHM_MB=512

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8080/ping || exit 1

ENTRYPOINT []
CMD ["python3", "/app/api_server.py"]
