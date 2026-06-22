#!/usr/bin/env python3
"""Debug script to compare audio loading methods."""

import sys
import os
import subprocess
import tempfile
import io
import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal
from pathlib import Path

WHISPER_SAMPLE_RATE = 16000


def load_audio_api_style(audio_path: str):
    """Load audio the FIXED way (temp file approach for format detection)."""
    with open(audio_path, 'rb') as f:
        audio_bytes = f.read()
    
    filename = os.path.basename(audio_path)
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
            '-vn',
            '-ar', str(WHISPER_SAMPLE_RATE),
            '-ac', '1',
            '-c:a', 'pcm_s16le',
            tmp_out_path
        ]
        result = subprocess.run(cmd, capture_output=True)
        print(f"  ffmpeg return code: {result.returncode}")
        if result.returncode != 0:
            print(f"  ffmpeg stderr: {result.stderr.decode()}")
        
        audio, sr = sf.read(tmp_out_path)
    finally:
        if os.path.exists(tmp_in_path):
            os.remove(tmp_in_path)
        if os.path.exists(tmp_out_path):
            os.remove(tmp_out_path)

    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    if sr != WHISPER_SAMPLE_RATE:
        new_length = int(len(audio) * WHISPER_SAMPLE_RATE / sr)
        audio = scipy_signal.resample(audio.astype(np.float32), new_length)
        sr = WHISPER_SAMPLE_RATE

    return audio.astype(np.float32), sr


def load_audio_direct(audio_path: str):
    """Load audio directly from file (like smart_chunk_audio.py does)."""
    file_ext = Path(audio_path).suffix.lower()
    
    if file_ext in ['.mp4', '.mkv', '.avi', '.mov', '.webm', '.m4a', '.aac']:
        # Use ffmpeg to convert directly from file
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_path = tmp.name

        try:
            cmd = [
                'ffmpeg', '-y', '-i', audio_path,  # Read from file directly
                '-vn',
                '-ar', str(WHISPER_SAMPLE_RATE),
                '-ac', '1',
                '-c:a', 'pcm_s16le',
                tmp_path
            ]
            result = subprocess.run(cmd, capture_output=True)
            print(f"  ffmpeg return code: {result.returncode}")
            if result.returncode != 0:
                print(f"  ffmpeg stderr: {result.stderr.decode()}")
            
            audio, sr = sf.read(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    else:
        audio, sr = sf.read(audio_path)
    
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    
    if sr != WHISPER_SAMPLE_RATE:
        new_length = int(len(audio) * WHISPER_SAMPLE_RATE / sr)
        audio = scipy_signal.resample(audio.astype(np.float32), new_length)
        sr = WHISPER_SAMPLE_RATE
    
    return audio.astype(np.float32), sr


def analyze_audio(audio: np.ndarray, sr: int, label: str):
    """Print audio statistics."""
    duration = len(audio) / sr
    print(f"\n  {label}:")
    print(f"    Shape: {audio.shape}")
    print(f"    Dtype: {audio.dtype}")
    print(f"    Duration: {duration:.2f}s")
    print(f"    Sample rate: {sr}")
    print(f"    Min: {audio.min():.6f}")
    print(f"    Max: {audio.max():.6f}")
    print(f"    Mean: {audio.mean():.6f}")
    print(f"    Std: {audio.std():.6f}")
    print(f"    RMS: {np.sqrt(np.mean(audio**2)):.6f}")
    
    # Check for issues
    if audio.max() - audio.min() < 0.001:
        print(f"    WARNING: Audio appears silent or near-constant!")
    if np.isnan(audio).any():
        print(f"    WARNING: Audio contains NaN values!")
    if np.isinf(audio).any():
        print(f"    WARNING: Audio contains Inf values!")


def main():
    if len(sys.argv) < 2:
        print("Usage: python debug_audio_load.py <audio_file>")
        sys.exit(1)
    
    audio_path = sys.argv[1]
    
    if not os.path.exists(audio_path):
        print(f"File not found: {audio_path}")
        sys.exit(1)
    
    print(f"\n{'='*60}")
    print(f"Audio file: {audio_path}")
    print(f"File size: {os.path.getsize(audio_path)} bytes")
    print(f"{'='*60}")
    
    # Method 1: API-style loading (via stdin pipe)
    print("\n[1] Loading API-style (bytes via stdin pipe)...")
    try:
        audio_api, sr_api = load_audio_api_style(audio_path)
        analyze_audio(audio_api, sr_api, "API-style")
    except Exception as e:
        print(f"  ERROR: {e}")
        audio_api = None
    
    # Method 2: Direct file loading
    print("\n[2] Loading Direct (file path to ffmpeg)...")
    try:
        audio_direct, sr_direct = load_audio_direct(audio_path)
        analyze_audio(audio_direct, sr_direct, "Direct")
    except Exception as e:
        print(f"  ERROR: {e}")
        audio_direct = None
    
    # Compare
    if audio_api is not None and audio_direct is not None:
        print("\n[3] Comparison:")
        len_diff = abs(len(audio_api) - len(audio_direct))
        print(f"    Length difference: {len_diff} samples")
        
        if len(audio_api) == len(audio_direct):
            diff = np.abs(audio_api - audio_direct)
            print(f"    Max difference: {diff.max():.6f}")
            print(f"    Mean difference: {diff.mean():.6f}")
        else:
            # Compare same duration
            min_len = min(len(audio_api), len(audio_direct))
            diff = np.abs(audio_api[:min_len] - audio_direct[:min_len])
            print(f"    Max difference (first {min_len} samples): {diff.max():.6f}")
            print(f"    Mean difference: {diff.mean():.6f}")
    
    print(f"\n{'='*60}")


if __name__ == "__main__":
    main()

