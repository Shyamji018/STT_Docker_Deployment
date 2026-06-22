#!/usr/bin/env python3
"""
Smart Audio Chunking Script - Splits audio at silence points.

This script intelligently splits audio files at natural silence points
to avoid cutting words mid-sentence, while keeping chunks around 30 seconds.

Usage:
    python smart_chunk_audio.py <input_audio> [options]

Examples:
    python smart_chunk_audio.py /path/to/audio.mp3
    python smart_chunk_audio.py /path/to/audio.mp3 --output-dir ./chunks --max-duration 25
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal as scipy_signal


def get_audio_info(input_file: str) -> dict:
    """Get audio info using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "format=duration:stream=sample_rate,channels",
        "-of", "default=noprint_wrappers=1",
        input_file
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    info = {}
    for line in result.stdout.strip().split('\n'):
        if '=' in line:
            key, value = line.split('=')
            info[key] = value
    return info


def load_audio(input_file: str, target_sr: int = 16000) -> tuple:
    """Load audio and resample to target sample rate."""
    audio, sr = sf.read(input_file)
    
    # Convert to mono
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    
    # Resample if needed
    if sr != target_sr:
        new_length = int(len(audio) * target_sr / sr)
        audio = scipy_signal.resample(audio.astype(np.float32), new_length)
        sr = target_sr
    
    return audio.astype(np.float32), sr


def compute_energy(audio: np.ndarray, sr: int, window_ms: int = 50) -> np.ndarray:
    """
    Compute RMS energy over sliding windows.
    
    Args:
        audio: Audio signal
        sr: Sample rate
        window_ms: Window size in milliseconds
    
    Returns:
        Array of energy values (one per window)
    """
    window_samples = int(sr * window_ms / 1000)
    hop_samples = window_samples // 2  # 50% overlap
    
    energies = []
    for i in range(0, len(audio) - window_samples, hop_samples):
        window = audio[i:i + window_samples]
        rms = np.sqrt(np.mean(window ** 2))
        energies.append(rms)
    
    return np.array(energies), hop_samples


def find_silence_regions(
    energy: np.ndarray,
    hop_samples: int,
    sr: int,
    silence_threshold_percentile: int = 10,
    min_silence_duration_ms: int = 300
) -> list:
    """
    Find regions of silence in the audio.
    
    Args:
        energy: Energy values from compute_energy()
        hop_samples: Hop size used in energy computation
        sr: Sample rate
        silence_threshold_percentile: Percentile of energy to consider as silence
        min_silence_duration_ms: Minimum duration of silence region in ms
    
    Returns:
        List of (start_sample, end_sample, midpoint_sample) for each silence region
    """
    # Dynamic threshold based on audio content
    threshold = np.percentile(energy, silence_threshold_percentile)
    
    # Find silence frames
    is_silence = energy < threshold
    
    # Convert to sample indices
    min_silence_frames = int(min_silence_duration_ms / (hop_samples / sr * 1000))
    
    silence_regions = []
    in_silence = False
    silence_start = 0
    
    for i, silent in enumerate(is_silence):
        if silent and not in_silence:
            silence_start = i
            in_silence = True
        elif not silent and in_silence:
            if i - silence_start >= min_silence_frames:
                start_sample = silence_start * hop_samples
                end_sample = i * hop_samples
                midpoint = (start_sample + end_sample) // 2
                silence_regions.append((start_sample, end_sample, midpoint))
            in_silence = False
    
    # Handle silence at end
    if in_silence and len(is_silence) - silence_start >= min_silence_frames:
        start_sample = silence_start * hop_samples
        end_sample = len(is_silence) * hop_samples
        midpoint = (start_sample + end_sample) // 2
        silence_regions.append((start_sample, end_sample, midpoint))
    
    return silence_regions


def smart_chunk_audio(
    audio: np.ndarray,
    sr: int,
    silence_regions: list,
    max_duration_s: float = 30.0,
    min_duration_s: float = 10.0
) -> list:
    """
    Split audio into chunks at silence points.
    
    Args:
        audio: Audio signal
        sr: Sample rate
        silence_regions: List of silence regions from find_silence_regions()
        max_duration_s: Maximum chunk duration in seconds
        min_duration_s: Minimum chunk duration in seconds
    
    Returns:
        List of (start_sample, end_sample) for each chunk
    """
    max_samples = int(max_duration_s * sr)
    min_samples = int(min_duration_s * sr)
    
    # If audio is short enough, return as single chunk
    if len(audio) <= max_samples:
        return [(0, len(audio))]
    
    chunks = []
    current_start = 0
    
    while current_start < len(audio):
        # Target end point
        target_end = current_start + max_samples
        
        # If we're near the end, just take the rest
        if target_end >= len(audio):
            chunks.append((current_start, len(audio)))
            break
        
        # Find best silence point to split
        best_split = None
        best_distance = float('inf')
        
        # Search window: from min_duration to max_duration + 5 seconds buffer
        search_start = current_start + min_samples
        search_end = min(current_start + max_samples + int(5 * sr), len(audio))
        
        for start_sample, end_sample, midpoint in silence_regions:
            if search_start <= midpoint <= search_end:
                # Prefer splits closer to target_end
                distance = abs(midpoint - target_end)
                if distance < best_distance:
                    best_distance = distance
                    best_split = midpoint
        
        # If no silence found, fall back to hard split at max_duration
        if best_split is None:
            best_split = target_end
        
        chunks.append((current_start, best_split))
        current_start = best_split
    
    return chunks


def save_chunks(
    audio: np.ndarray,
    sr: int,
    chunks: list,
    output_dir: str,
    base_name: str
) -> list:
    """Save audio chunks to files."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    chunk_files = []
    
    for i, (start, end) in enumerate(chunks):
        chunk_audio = audio[start:end]
        chunk_duration = len(chunk_audio) / sr
        
        output_file = output_path / f"{base_name}_chunk{i+1:03d}.wav"
        sf.write(str(output_file), chunk_audio, sr)
        
        chunk_files.append({
            'file': str(output_file),
            'start': start / sr,
            'end': end / sr,
            'duration': chunk_duration
        })
        
        print(f"  ✓ Chunk {i+1}: {start/sr:.1f}s - {end/sr:.1f}s ({chunk_duration:.1f}s) → {output_file.name}")
    
    return chunk_files


def main():
    parser = argparse.ArgumentParser(
        description="Smart audio chunking at silence points"
    )
    parser.add_argument(
        "input_audio",
        help="Path to input audio file"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default=None,
        help="Output directory (default: ./smart_chunks_<filename>)"
    )
    parser.add_argument(
        "--max-duration", "-d",
        type=float,
        default=30.0,
        help="Maximum chunk duration in seconds (default: 30)"
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=10.0,
        help="Minimum chunk duration in seconds (default: 10)"
    )
    parser.add_argument(
        "--silence-threshold",
        type=int,
        default=10,
        help="Silence threshold percentile (default: 10)"
    )
    parser.add_argument(
        "--min-silence-ms",
        type=int,
        default=300,
        help="Minimum silence duration in ms (default: 300)"
    )
    parser.add_argument(
        "--sample-rate", "-r",
        type=int,
        default=16000,
        help="Target sample rate (default: 16000)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show debug information"
    )
    
    args = parser.parse_args()
    
    # Validate input
    if not os.path.exists(args.input_audio):
        print(f"Error: File not found: {args.input_audio}")
        sys.exit(1)
    
    # Set output directory
    if args.output_dir is None:
        input_name = Path(args.input_audio).stem
        args.output_dir = f"./smart_chunks_{input_name}"
    
    print(f"Input: {args.input_audio}")
    
    # Get audio info
    info = get_audio_info(args.input_audio)
    print(f"  Original: {info.get('sample_rate', '?')} Hz, {float(info.get('duration', 0)):.1f}s")
    
    # Load audio
    print(f"\nLoading and resampling to {args.sample_rate} Hz...")
    audio, sr = load_audio(args.input_audio, args.sample_rate)
    print(f"  Duration: {len(audio)/sr:.1f}s ({len(audio)} samples)")
    
    # Compute energy
    print(f"\nAnalyzing audio energy...")
    energy, hop_samples = compute_energy(audio, sr)
    print(f"  Energy frames: {len(energy)}")
    print(f"  Energy range: {energy.min():.4f} - {energy.max():.4f}")
    print(f"  Energy mean: {energy.mean():.4f}")
    
    # Find silence regions
    print(f"\nFinding silence regions (threshold: {args.silence_threshold}th percentile)...")
    silence_regions = find_silence_regions(
        energy, hop_samples, sr,
        silence_threshold_percentile=args.silence_threshold,
        min_silence_duration_ms=args.min_silence_ms
    )
    print(f"  Found {len(silence_regions)} silence regions")
    
    if args.debug and silence_regions:
        print("\n  Silence regions (first 10):")
        for i, (start, end, mid) in enumerate(silence_regions[:10]):
            print(f"    {i+1}. {start/sr:.2f}s - {end/sr:.2f}s (mid: {mid/sr:.2f}s)")
    
    # Smart chunk
    print(f"\nSplitting at silence points (max: {args.max_duration}s, min: {args.min_duration}s)...")
    chunks = smart_chunk_audio(
        audio, sr, silence_regions,
        max_duration_s=args.max_duration,
        min_duration_s=args.min_duration
    )
    print(f"  Created {len(chunks)} chunks")
    
    # Save chunks
    print(f"\nSaving chunks to: {args.output_dir}/")
    print("-" * 50)
    base_name = Path(args.input_audio).stem
    chunk_files = save_chunks(audio, sr, chunks, args.output_dir, base_name)
    
    # Summary
    print("-" * 50)
    durations = [c['duration'] for c in chunk_files]
    print(f"\n✅ Created {len(chunk_files)} chunks")
    print(f"   Duration range: {min(durations):.1f}s - {max(durations):.1f}s")
    print(f"   Average: {np.mean(durations):.1f}s")
    print(f"\nTo transcribe:")
    print(f"   python transcribe_chunks.py {args.output_dir}")


if __name__ == "__main__":
    main()

'''

python smart_chunk_audio.py /Users/shyamjitiwari/Downloads/mp3audio/Chapter1.mp3 --debug

python smart_chunk_audio.py /Users/shyamjitiwari/Downloads/Doubt/DoubtAudio.wav --debug

'''