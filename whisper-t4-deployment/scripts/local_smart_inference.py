import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal as scipy_signal
from transformers import WhisperProcessor, WhisperForConditionalGeneration


# ============================================================
# AUDIO LOADING & RESAMPLING
# ============================================================

def load_audio(input_file: str, target_sr: int = 16000) -> tuple:
    """
    Load audio and resample to target sample rate.
    Supports: wav, mp3, flac, m4a, ogg, mp4 (video with audio)
    Uses ffmpeg for formats not supported by soundfile.
    """
    file_ext = Path(input_file).suffix.lower()
    
    # Video/unsupported formats - use ffmpeg to extract audio
    if file_ext in ['.mp4', '.mkv', '.avi', '.mov', '.webm', '.m4a', '.aac']:
        # Create temp wav file
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_path = tmp.name
        
        try:
            # Extract audio using ffmpeg
            cmd = [
                'ffmpeg', '-y', '-i', input_file,
                '-vn',  # No video
                '-ar', str(target_sr),  # Target sample rate
                '-ac', '1',  # Mono
                '-c:a', 'pcm_s16le',  # 16-bit PCM
                tmp_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"ffmpeg failed: {result.stderr}")
            
            # Read the converted audio
            audio, sr = sf.read(tmp_path)
        finally:
            # Clean up temp file
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    else:
        # Direct read for wav, mp3, flac, ogg
        try:
            audio, sr = sf.read(input_file)
        except Exception as e:
            # Fallback to ffmpeg for any unsupported format
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
                tmp_path = tmp.name
            
            try:
                cmd = [
                    'ffmpeg', '-y', '-i', input_file,
                    '-vn', '-ar', str(target_sr), '-ac', '1',
                    '-c:a', 'pcm_s16le', tmp_path
                ]
                subprocess.run(cmd, capture_output=True, check=True)
                audio, sr = sf.read(tmp_path)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
    
    # Convert to mono if stereo
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    
    # Resample if needed (only if not already done by ffmpeg)
    if sr != target_sr:
        new_length = int(len(audio) * target_sr / sr)
        audio = scipy_signal.resample(audio.astype(np.float32), new_length)
        sr = target_sr
    
    return audio.astype(np.float32), sr


# ============================================================
# SMART CHUNKING AT SILENCE POINTS
# ============================================================

def compute_energy(audio: np.ndarray, sr: int, window_ms: int = 50) -> tuple:
    """Compute RMS energy over sliding windows."""
    window_samples = int(sr * window_ms / 1000)
    hop_samples = window_samples // 2
    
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
    """Find regions of silence in the audio."""
    threshold = np.percentile(energy, silence_threshold_percentile)
    is_silence = energy < threshold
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
    """Split audio into chunks at silence points."""
    max_samples = int(max_duration_s * sr)
    min_samples = int(min_duration_s * sr)
    
    if len(audio) <= max_samples:
        return [(0, len(audio))]
    
    chunks = []
    current_start = 0
    
    while current_start < len(audio):
        target_end = current_start + max_samples
        
        if target_end >= len(audio):
            chunks.append((current_start, len(audio)))
            break
        
        best_split = None
        best_distance = float('inf')
        search_start = current_start + min_samples
        search_end = min(current_start + max_samples + int(5 * sr), len(audio))
        
        for start_sample, end_sample, midpoint in silence_regions:
            if search_start <= midpoint <= search_end:
                distance = abs(midpoint - target_end)
                if distance < best_distance:
                    best_distance = distance
                    best_split = midpoint
        
        if best_split is None:
            best_split = target_end
        
        chunks.append((current_start, best_split))
        current_start = best_split
    
    return chunks


# ============================================================
# MODEL LOADING & TRANSCRIPTION
# ============================================================

def load_model(model_path: str, device: str = "auto", hf_token: str = None):
    """Load Whisper model with device-appropriate precision."""
    if hf_token is None:
        hf_token = os.environ.get("HF_TOKEN")
    
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # Use float32 for MPS to avoid hallucinations, float16 for CUDA/NVIDIA
    dtype = torch.float16 if device == "cuda" else torch.float32
    
    processor = WhisperProcessor.from_pretrained(model_path, token=hf_token)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=dtype,
        token=hf_token
    )
    
    model = model.to(device)
    model.eval()
    
    return processor, model, device


def transcribe_chunk(
    audio: np.ndarray,
    sr: int,
    processor,
    model,
    device: str,
    language: str = "hi"
) -> str:
    """Transcribe a single audio chunk."""
    # Match the model's dtype
    dtype = model.dtype
    
    inputs = processor(
        audio,
        sampling_rate=sr,
        return_tensors="pt"
    ).input_features.to(device, dtype=dtype)
    
    with torch.no_grad():
        generated_ids = model.generate(
            inputs,
            max_new_tokens=440,
            num_beams=1,
            language=language,
            task="transcribe"
        )
    
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text.strip()


# ============================================================
# MAIN TRANSCRIPTION PIPELINE
# ============================================================

def transcribe_audio(
    audio_path: str,
    model_path: str = "Shyamji18/STT-Higlish-151-35Kckpt",
    device: str = "auto",
    hf_token: str = None,
    language: str = "hi",
    max_chunk_duration: float = 30.0,
    min_chunk_duration: float = 10.0,
    silence_threshold: int = 10,
    verbose: bool = True
) -> dict:
    """
    Transcribe audio file with smart chunking.
    
    Returns JSON-compatible dict with segments and timestamps.
    """
    request_id = str(uuid.uuid4())
    
    if verbose:
        print(f"Request ID: {request_id}")
        print(f"Audio: {audio_path}")
    
    # Load audio
    if verbose:
        print("Loading audio...")
    audio, sr = load_audio(audio_path, target_sr=16000)
    total_duration = len(audio) / sr
    
    if verbose:
        print(f"  Duration: {total_duration:.1f}s")
    
    # Compute energy for silence detection
    if verbose:
        print("Analyzing audio...")
    energy, hop_samples = compute_energy(audio, sr)
    
    # Find silence regions
    silence_regions = find_silence_regions(
        energy, hop_samples, sr,
        silence_threshold_percentile=silence_threshold,
        min_silence_duration_ms=300
    )
    
    if verbose:
        print(f"  Found {len(silence_regions)} silence regions")
    
    # Smart chunk
    chunks = smart_chunk_audio(
        audio, sr, silence_regions,
        max_duration_s=max_chunk_duration,
        min_duration_s=min_chunk_duration
    )
    
    if verbose:
        print(f"  Created {len(chunks)} chunks")
    
    # Load model
    if verbose:
        print("Loading model...")
    processor, model, device = load_model(model_path, device, hf_token)
    
    if verbose:
        print(f"  Device: {device}")
        print("\nTranscribing...")
    
    # Transcribe each chunk
    segments = []
    
    for i, (start_sample, end_sample) in enumerate(chunks):
        chunk_audio = audio[start_sample:end_sample]
        start_time = start_sample / sr
        end_time = end_sample / sr
        
        if verbose:
            print(f"  [{i+1}/{len(chunks)}] {start_time:.1f}s - {end_time:.1f}s ", end="")
        
        text = transcribe_chunk(chunk_audio, sr, processor, model, device, language)
        
        if verbose:
            preview = text[:50] + "..." if len(text) > 50 else text
            print(f"→ {preview}")
        
        segments.append({
            "text": text,
            "start": round(start_time, 3),
            "end": round(end_time, 3)
        })
    
    # Build response
    result = {
        "status": "success",
        "request_id": request_id,
        "language": language,
        "num_segments": len(segments),
        "segments": segments,
        "meta": {
            "signal": "None",
            "workflow_id": "None",
            "audio_duration": round(total_duration, 3),
            "model": model_path,
            "device": device
        }
    }
    
    if verbose:
        print(f"\n✅ Transcription complete: {len(segments)} segments")
    
    return result


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Transcribe audio with smart chunking - outputs JSON with timestamps"
    )
    parser.add_argument(
        "audio_file",
        help="Path to audio file (mp3, wav, mp4, flac, m4a, ogg)"
    )
    parser.add_argument(
        "--model-path", "-m",
        default="Shyamji18/STT-Higlish-151-35Kckpt",
        help="HuggingFace model repo or local path"
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output JSON file (default: <audio_name>_transcription.json)"
    )
    parser.add_argument(
        "--language", "-l",
        default="hi",
        help="Language code (default: hi)"
    )
    parser.add_argument(
        "--device", "-d",
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Device (default: auto)"
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="HuggingFace token (default: $HF_TOKEN env var)"
    )
    parser.add_argument(
        "--max-chunk", "-c",
        type=float,
        default=30.0,
        help="Max chunk duration in seconds (default: 30)"
    )
    parser.add_argument(
        "--min-chunk",
        type=float,
        default=10.0,
        help="Min chunk duration in seconds (default: 10)"
    )
    parser.add_argument(
        "--silence-threshold",
        type=int,
        default=10,
        help="Silence threshold percentile (default: 10)"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output"
    )
    
    args = parser.parse_args()
    
    # Validate input
    if not os.path.exists(args.audio_file):
        print(f"Error: File not found: {args.audio_file}")
        sys.exit(1)
    
    # Set output file
    if args.output is None:
        audio_name = Path(args.audio_file).stem
        args.output = f"{audio_name}_transcription.json"
    
    # Transcribe
    result = transcribe_audio(
        audio_path=args.audio_file,
        model_path=args.model_path,
        device=args.device,
        hf_token=args.hf_token,
        language=args.language,
        max_chunk_duration=args.max_chunk,
        min_chunk_duration=args.min_chunk,
        silence_threshold=args.silence_threshold,
        verbose=not args.quiet
    )
    
    # Save JSON
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"\n📄 Saved to: {args.output}")
    
    # Print JSON to stdout as well
    if not args.quiet:
        print("\n" + "=" * 60)
        print("JSON OUTPUT:")
        print("=" * 60)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()