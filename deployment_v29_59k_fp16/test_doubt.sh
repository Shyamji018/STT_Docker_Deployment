#!/bin/bash
# Test all audio files in the Doubt directory against the running server.
# Usage: bash test_doubt.sh [server_url]

SERVER="${1:-http://localhost:8080}"
DOUBT_DIR="/home/ubuntu/chaitanya/Doubt"

echo "========================================"
echo "  Whisper v29 STT - Doubt Dataset Test"
echo "  Server: $SERVER"
echo "========================================"

# Health check
echo -e "\n--- Health Check ---"
curl -s "$SERVER/ping" && echo ""

echo -e "\n--- Transcription Tests ---"
passed=0
failed=0
total=0

for f in "$DOUBT_DIR"/*.wav "$DOUBT_DIR"/*.m4a; do
    [ -f "$f" ] || continue
    total=$((total + 1))
    fname=$(basename "$f")
    echo -e "\n[$total] $fname"

    result=$(curl -s -X POST "$SERVER/transcribe/file" \
        -F "audio=@$f" \
        -F "language=hi" \
        -F "task=transcribe" 2>&1)

    text=$(echo "$result" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('text',''))" 2>/dev/null)
    duration=$(echo "$result" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('audio_duration_s','?'))" 2>/dev/null)
    latency=$(echo "$result" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('latency_s','?'))" 2>/dev/null)
    chunks=$(echo "$result" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('num_chunks','?'))" 2>/dev/null)

    if [ $? -eq 0 ] && [ -n "$duration" ]; then
        echo "  Duration: ${duration}s | Latency: ${latency}s | Chunks: $chunks"
        echo "  Text: ${text:0:120}"
        passed=$((passed + 1))
    else
        echo "  ERROR: $result"
        failed=$((failed + 1))
    fi
done

echo -e "\n========================================"
echo "  Results: $passed passed, $failed failed, $total total"
echo "========================================"
