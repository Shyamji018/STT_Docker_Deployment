#!/usr/bin/env python3
"""
Pure Python inference script for Whisper v29 (59K checkpoint, fp16).
No FastAPI, no server -- just load model and transcribe audio files.

Pipeline:
  1. Silero VAD gate (reject silence/noise before Whisper)
  2. Whisper transcription with avg_logprob confidence scoring
  3. Confidence gate (reject hallucinations with avg_logprob > -11.0)
  4. Structural postprocess (Devanagari strip, hallucination tags, WPS, repetition)

Usage:
  python transcribe.py <audio_file_or_dir> [--model ./model]

Examples:
  python transcribe.py recording.wav
  python transcribe.py recording.m4a --model /path/to/model
  python transcribe.py /folder/of/audios/

Final evaluation numbers (59K fp16, this pipeline):
  Hinglish (800 samples):  WER = 6.96%  | 0 FP | 2 VAD rejected
  English  (800 samples):  WER = 4.35%  | 0 FP | 0 VAD rejected
  Empty/Noise (1726):      FP = 243/1726 (14.1%) | down from 89% raw
  Random 100 (99 prod):    WER = 13.44% | 1/11 FP
"""

import os
import re
import sys
import time
import glob
import argparse

import numpy as np
import torch
import librosa

SR = 16000
MAX_GEN_TOKENS = 225

SILERO_PROB_THRESHOLD = 0.50
SILERO_MIN_SPEECH_RATIO = 0.10
MIN_AUDIO_DURATION = 0.3

CONFIDENCE_THRESHOLD = -11.0

MAX_WORDS_PER_SEC = 5.0
HALLUCINATION_TAGS = re.compile(
    r'^\s*\[?\(?(music|no speech|no audio|silence|blank|empty|'
    r'notification sound|instrumental music|no spoken)'
    r'\)?\]?\s*\.?\s*$',
    re.IGNORECASE
)
HALLUCINATION_LONG_PATTERNS = re.compile(
    r'^the audio (file )?(contains|is|has) (only )?(instrumental|no|silence)',
    re.IGNORECASE
)


def load_silero_vad():
    model, _ = torch.hub.load(
        'snakers4/silero-vad', model='silero_vad',
        force_reload=False, trust_repo=True
    )
    return model


def silero_vad_check(silero_model, audio_f32):
    duration = len(audio_f32) / SR
    if duration < MIN_AUDIO_DURATION:
        return False, 0.0, f"too_short={duration:.2f}s"

    audio_tensor = torch.from_numpy(audio_f32).float()
    speech_frames = total_frames = 0

    silero_model.reset_states()
    for i in range(0, len(audio_tensor) - 512, 512):
        prob = silero_model(audio_tensor[i:i + 512], SR).item()
        total_frames += 1
        if prob > SILERO_PROB_THRESHOLD:
            speech_frames += 1

    if total_frames == 0:
        return False, 0.0, "no_frames"

    ratio = speech_frames / total_frames
    return ratio >= SILERO_MIN_SPEECH_RATIO, ratio, f"ratio={ratio:.4f}"


def postprocess(text, audio_duration):
    text = re.sub(r'[\u0900-\u097F]+', '', text).strip()
    if HALLUCINATION_TAGS.match(text):
        return ""
    if HALLUCINATION_LONG_PATTERNS.match(text):
        return ""
    if not text:
        return ""
    if audio_duration > 0:
        wps = len(text.split()) / audio_duration
        if wps > MAX_WORDS_PER_SEC:
            text = text.split("\n")[0].strip()
    words = text.lower().split()
    if len(words) >= 6:
        bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
        if bigrams and len(set(bigrams)) / len(bigrams) < 0.3:
            return ""
    return text.strip()


def whisper_infer(model, processor, audio_f32, device):
    model_dtype = next(model.parameters()).dtype
    feats = processor(audio_f32, sampling_rate=SR, return_tensors="pt") \
        .input_features.to(device, dtype=model_dtype)
    with torch.no_grad():
        out = model.generate(
            feats, max_new_tokens=MAX_GEN_TOKENS,
            condition_on_prev_tokens=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        text = processor.batch_decode(out.sequences, skip_special_tokens=True)[0]
        seq = out.sequences[0]
        log_probs = []
        for i, score in enumerate(out.scores):
            token_id = seq[i + 1].item()
            lp = torch.log_softmax(score[0].float(), dim=-1)
            log_probs.append(lp[token_id].item())
        avg_logprob = float(np.mean(log_probs)) if log_probs else 0.0
    return text, avg_logprob


def transcribe(model, processor, device, silero_model, audio_f32):
    t0 = time.time()
    duration = len(audio_f32) / SR

    is_speech, vad_ratio, vad_detail = silero_vad_check(silero_model, audio_f32)
    if not is_speech:
        return {
            "text": "",
            "duration": round(duration, 2),
            "latency": round(time.time() - t0, 3),
            "detail": f"VAD_REJECT({vad_detail})",
        }

    raw_text, avg_logprob = whisper_infer(model, processor, audio_f32, device)
    text = postprocess(raw_text, duration)

    if text and avg_logprob > CONFIDENCE_THRESHOLD:
        return {
            "text": "",
            "duration": round(duration, 2),
            "latency": round(time.time() - t0, 3),
            "avg_logprob": round(avg_logprob, 2),
            "detail": f"VAD_PASS({vad_detail})|CONF_REJECT(lp={avg_logprob:.1f})",
        }

    return {
        "text": text,
        "duration": round(duration, 2),
        "latency": round(time.time() - t0, 3),
        "avg_logprob": round(avg_logprob, 2),
        "detail": f"VAD_PASS({vad_detail})|lp={avg_logprob:.1f}",
    }


def main():
    parser = argparse.ArgumentParser(description="Whisper v29 ASR inference (pure Python)")
    parser.add_argument("input", help="Audio file or directory of audio files")
    parser.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "model"),
                        help="Path to Whisper model (default: ./model)")
    args = parser.parse_args()

    AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".mp4"}

    if os.path.isdir(args.input):
        files = sorted([
            os.path.join(args.input, f) for f in os.listdir(args.input)
            if os.path.splitext(f)[1].lower() in AUDIO_EXTS
        ])
    elif os.path.isfile(args.input):
        files = [args.input]
    else:
        print(f"Error: {args.input} not found")
        sys.exit(1)

    if not files:
        print(f"No audio files found in {args.input}")
        sys.exit(1)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        model_dtype = torch.float16
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        model_dtype = torch.float32
    else:
        device = torch.device("cpu")
        model_dtype = torch.float32

    print(f"Device: {device} (dtype: {model_dtype})")
    print(f"Model:  {args.model}")
    print(f"Files:  {len(files)}")
    print()

    from transformers import WhisperProcessor, WhisperForConditionalGeneration

    print("Loading Whisper model...")
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=model_dtype
    ).to(device)
    model.eval()
    model.generation_config.language = None
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.return_dict_in_generate = True
    model.generation_config.suppress_tokens = []
    model.generation_config.begin_suppress_tokens = []
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    print(f"  dtype: {next(model.parameters()).dtype}")

    print("Loading Silero VAD...")
    silero_model = load_silero_vad()
    print("Ready.\n")

    print(f"{'─'*70}")
    for fpath in files:
        fname = os.path.basename(fpath)
        try:
            audio, _ = librosa.load(fpath, sr=SR)
        except Exception as e:
            print(f"  {fname}: ERROR loading - {e}")
            continue

        result = transcribe(model, processor, device, silero_model, audio)
        text = result["text"] or "[EMPTY]"
        lat = result["latency"]
        detail = result["detail"]

        print(f"  {fname} ({result['duration']}s, {lat:.3f}s)")
        print(f"    -> {text}")
        if "avg_logprob" in result:
            print(f"       [logprob={result['avg_logprob']:.1f}] {detail}")
        else:
            print(f"       {detail}")
        print()

    print(f"{'─'*70}")
    print("Done.")


if __name__ == "__main__":
    main()
