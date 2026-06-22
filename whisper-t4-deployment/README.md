# Whisper STT T4 Production Deployment

Production-ready Whisper speech-to-text API optimized for T4 GPUs.

## 🚀 Quick Start

### 1. Build the Image
```bash
./build.sh
```

### 2. Test Locally
```bash
# Run the container
docker run --gpus all -p 8000:8000 whisper-stt:t4-production

# In another terminal, test health
curl http://localhost:8000/health

# Test transcription
curl -X POST "http://localhost:8000/transcribe/text" \
  -H "Content-Type: multipart/form-data" \
  -F "audio=@/path/to/audio.wav" \
  -F "language=hi" \
  -F "task=transcribe"
```

### 3. Save for Transfer
```bash
docker save whisper-stt:t4-production | gzip > whisper-stt-t4-production.tar.gz
```

### 4. Transfer to T4 Machine
```bash
# Copy to T4 machine
scp whisper-stt-t4-production.tar.gz ubuntu@T4_IP:~/

# On T4 machine
docker load -i whisper-stt-t4-production.tar.gz
docker run --gpus all -p 8000:8000 whisper-stt:t4-production
```

## 📁 File Structure

```
whisper-t4-deployment/
├── checkpoint-49000_fp16/     # Whisper model (baked into image)
├── scripts/
│   └── api_server.py         # FastAPI server with vLLM backend
├── Dockerfile                 # T4-optimized container
├── requirements.txt           # Python dependencies
├── build.sh                   # Build script
└── README.md                  # This file
```

## 🔧 Configuration

The image comes pre-configured with optimal settings for T4:

- **Model**: checkpoint-49000_fp16 (baked in)
- **Precision**: float16
- **GPU Memory**: 90% utilization
- **Language**: Hindi (hi)
- **Task**: Transcribe
- **Max Tokens**: 440
- **Repetition Control**: Enabled
- **Smart Chunking**: For long audio

## 🏗️ API Endpoints

- `GET /health` - Health check
- `GET /info` - Model information
- `POST /transcribe` - JSON response with metadata
- `POST /transcribe/text` - Plain text transcription only

## 🔄 Development

To modify the API server:
1. Edit `scripts/api_server.py`
2. Rebuild: `./build.sh`
3. Test locally
4. Save and transfer to T4

## 📊 Performance

- **Expected throughput**: 10-35 requests/second
- **Latency**: ~200-500ms per request
- **GPU Memory**: ~13GB usage on T4
- **Quality**: Matches local HF inference
