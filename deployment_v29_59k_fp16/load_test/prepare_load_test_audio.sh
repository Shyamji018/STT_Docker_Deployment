#!/usr/bin/env bash
# Build N clips (2–4s) for concurrent load testing.
set -euo pipefail

OUT_DIR="${1:-/tmp/load_test_150}"
COUNT="${2:-1350}"
SRC="${3:-}"

if [[ -z "$SRC" ]]; then
  SRC=$(find /home/ubuntu/chaitanya/Doubt -name '*.wav' 2>/dev/null | head -1 || true)
fi
if [[ -z "$SRC" || ! -f "$SRC" ]]; then
  echo "Usage: $0 [out_dir] [count] [source_wav]" >&2
  echo "No source .wav found." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR"/clip_*.wav

python3 - "$OUT_DIR" "$COUNT" "$SRC" << 'PY'
import random, subprocess, sys
from pathlib import Path

out = Path(sys.argv[1])
count = int(sys.argv[2])
src = Path(sys.argv[3])

for i in range(1, count + 1):
    dur = round(random.uniform(4.0, 7.0), 2)
    dst = out / f"clip_{i:03d}.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-t", str(dur),
         "-ar", "16000", "-ac", "1", str(dst)],
        capture_output=True, check=True,
    )
print(f"Created {count} clips in {out} from {src.name}")
PY
