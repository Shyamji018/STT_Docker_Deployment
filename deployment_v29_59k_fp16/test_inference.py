#!/usr/bin/env python3
"""Quick test: start the inference server and send a test request."""
import os, sys, time, base64, json, subprocess, signal
import requests
import librosa
import numpy as np

os.environ["MODEL_PATH"] = "/home/ruchirverma/whisper_tests/whisper-base-v29-ckpt59000-fp16"
os.environ["PORT"] = "8081"

SPEECH_FILE = "/home/ruchirverma/whisper_english_test/csv/manual_GT_machine.csv"
EMPTY_DIR = "/home/ruchirverma/whisper_tests/audio_wav_files_20260306/"

import pandas as pd
df = pd.read_csv(SPEECH_FILE)
speech_files = df[df['audio_path'].apply(os.path.exists)]['audio_path'].tolist()[:3]

# Find a few empty files
empty_csv = pd.read_csv("/home/ruchirverma/whisper_tests/audio_wav_files_20260306/all_empty_sarvam_outputs_batch2.csv")
empty_csv['local'] = empty_csv['audio_path'].str.replace(
    "/Users/shyamjitiwari/Documents/Github/output/audio_wav_files_20260306/",
    "/home/ruchirverma/whisper_tests/audio_wav_files_20260306/", regex=False)
empty_files = empty_csv[empty_csv['local'].apply(os.path.exists)]['local'].tolist()[:3]

def audio_to_base64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode()

def test_file(path, label):
    b64 = audio_to_base64(path)
    t0 = time.time()
    r = requests.post("http://localhost:8081/transcribe",
                       json={"audio": b64}, timeout=30)
    elapsed = time.time() - t0
    data = r.json()
    fname = os.path.basename(path)
    print(f"  [{label}] {fname}: text=[{data['text'][:60]}] "
          f"vad={data['vad_passed']} lat={data['latency']:.2f}s "
          f"(total={elapsed:.2f}s)")
    return data

# Start server in background
print("Starting inference server...")
proc = subprocess.Popen(
    [sys.executable, "inference.py"],
    cwd=os.path.dirname(os.path.abspath(__file__)),
    env={**os.environ},
)

# Wait for server to be ready
for i in range(60):
    try:
        r = requests.get("http://localhost:8081/health", timeout=2)
        if r.status_code == 200:
            print(f"Server ready after {i+1}s: {r.json()}")
            break
    except:
        pass
    time.sleep(1)
else:
    print("Server failed to start")
    proc.kill()
    sys.exit(1)

print(f"\n=== SPEECH FILES ({len(speech_files)}) ===")
for f in speech_files:
    test_file(f, "SPEECH")

print(f"\n=== EMPTY FILES ({len(empty_files)}) ===")
for f in empty_files:
    test_file(f, "EMPTY")

proc.send_signal(signal.SIGTERM)
proc.wait(timeout=5)
print("\nDone.")
