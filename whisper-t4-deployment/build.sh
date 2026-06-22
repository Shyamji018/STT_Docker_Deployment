#!/bin/bash

# Build Whisper STT Docker image for T4
echo "Building Whisper STT Docker image for T4..."

docker build -t whisper-stt:t4-production .

echo "✅ Build complete!"
echo "📦 Image: whisper-stt:t4-production"
echo ""
echo "To save for transfer:"
echo "docker save whisper-stt:t4-production | gzip > whisper-stt-t4-production.tar.gz"
echo ""
echo "To run locally:"
echo "docker run --gpus all -p 8000:8000 whisper-stt:t4-production"
