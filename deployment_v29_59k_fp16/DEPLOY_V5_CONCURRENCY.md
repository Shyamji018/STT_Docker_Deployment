# t4-staging-v6 — Concurrent request fix (CPU thread thrashing)

## v6 changes (on top of v5 async offload)

| Setting | v5 | v6 |
|---------|----|----|
| `torch.set_num_threads(1)` | no | yes |
| `CPU_POOL_WORKERS` | 16 | **4** |
| `MAX_CONCURRENT_CHUNKS` | 64 | **16** |
| `MAX_CONCURRENT_REQUESTS` | unlimited | **32** |
| `OMP_NUM_THREADS` | — | **1** |

## Local load test (150 × 2–4s clips, T4)

```
Success: 150/150  Wall: 27.24s  Failed: 0
```

Command:

```bash
python3 deployment_v29_59k_fp16/load_test/run_local_load_test.py \
  --url http://localhost:8080/transcribe/text \
  --audio-dir /tmp/load_test_150 \
  --concurrency 150 --timeout 120
```

---

# t4-staging-v5 — Concurrent request fix

## Root cause

Under 150 concurrent clients, timeouts occurred while GPU sat at ~13% because:

1. **Event loop blocking** — `ffmpeg`, librosa, Silero VAD, and chunking ran synchronously inside `async def` handlers, so Uvicorn could not accept/dequeue new requests while CPU work ran.
2. **GPU starvation** — `MAX_CONCURRENT_CHUNKS=8` capped simultaneous vLLM jobs globally; vLLM continuous batching never saw enough parallel work.

## Fix (in `api_server.py`)

- Dedicated `ThreadPoolExecutor` (`CPU_POOL_WORKERS=16`) + `run_cpu()` for ffmpeg/librosa/VAD/chunking.
- `threading.Lock` around Silero (`reset_states()` is not thread-safe).
- Split pipeline: `_transcribe_sync()` (CPU) → `infer_batch_async()` (GPU).
- Default `MAX_CONCURRENT_CHUNKS=64` (env override).

## Local verification (T4)

- 150 concurrent 1s speech: **150/150 OK**, wall ~9s
- 150 concurrent 2s silence (VAD reject): **150/150 OK**, wall ~14s

## Build & push to staging ECR

```bash
cd /home/ubuntu/chaitanya/deployment_v29_59k_fp16

# Refresh AWS creds for account 646289650353, then:
aws ecr get-login-password --region ap-south-1 | \
  docker login --username AWS --password-stdin \
  646289650353.dkr.ecr.ap-south-1.amazonaws.com

docker build -t whisper-stt:t4-staging-v5 .
docker tag whisper-stt:t4-staging-v5 \
  646289650353.dkr.ecr.ap-south-1.amazonaws.com/whisper-stt:t4-staging-v5
docker push 646289650353.dkr.ecr.ap-south-1.amazonaws.com/whisper-stt:t4-staging-v5
```

## GCP deploy

Point staging to:

`646289650353.dkr.ecr.ap-south-1.amazonaws.com/whisper-stt:t4-staging-v5`

Recommended env:

```yaml
TENSOR_PARALLEL_SIZE: "1"
VLLM_GPU_MEMORY_UTILIZATION: "0.85"
MAX_CONCURRENT_CHUNKS: "64"
CPU_POOL_WORKERS: "16"
```

If TP=2, mount `/dev/shm` with at least 8Gi.

## Post-deploy checks

```bash
curl -s http://stt-model-gcp.allen-stage.in/health | jq .
# Expect max_concurrent_chunks: 64, cpu_pool_workers: 16

python Hinglish/Robust_Training/deployment_v29_59k_fp16/load_test/run_stage_load_test.py \
  --url http://stt-model-gcp.allen-stage.in/transcribe/text \
  --audio-dir /path/to/load_test_150 \
  --concurrency 150 \
  --timeout 120 \
  --output results_v5.json
```

## Changed inference-related files

| File | Role |
|------|------|
| `deployment_v29_59k_fp16/api_server.py` | **Production** (Docker CMD) — async CPU offload + higher chunk concurrency |
| `deployment_v29_59k_fp16/inference.py` | Reference HF/vLLM-sidecar API — AsyncOpenAI + `asyncio.to_thread` |
| `deployment_v29_59k_fp16/Dockerfile` | `MAX_CONCURRENT_CHUNKS=64`, `CPU_POOL_WORKERS=16` |
