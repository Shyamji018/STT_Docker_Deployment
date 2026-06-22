#!/usr/bin/env python3
"""
Evaluate Whisper v29 (59K fp16) on a CSV dataset and compute WER.
Uses the exact same production pipeline as inference.py / transcribe.py:
  Silero VAD -> Whisper + confidence gate -> structural postprocess.

No FastAPI, no server. Pure Python.

Usage:
  python evaluate.py --csv /path/to/test.csv --model ./model
  python evaluate.py --csv /path/to/test.csv --audio-col audio_path --gt-col manual_ground_truth
  python evaluate.py --csv /path/to/test.csv --output results.csv
  python evaluate.py --csv "/home/ruchirverma/whisper_english_test/csv/manual_GT_machine.csv" --model "/home/ruchirverma/whisper_tests/whisper-base-v29-ckpt59000-fp16"
CSV format:
  Must have an audio path column and a ground truth column.
  Defaults: audio_col="audio_path", gt_col="manual_ground_truth"
  Empty ground truth = silence/noise sample (measured as FP rate, not WER).
"""

import os
import re
import sys
import csv
import time
import string
import argparse

import numpy as np
import torch
import librosa
import jiwer
from tqdm.auto import tqdm

SR = 16000
MAX_GEN_TOKENS = 225

# ── Silero VAD ──
SILERO_PROB_THRESHOLD = 0.50
SILERO_MIN_SPEECH_RATIO = 0.10
MIN_AUDIO_DURATION = 0.3

# ── Confidence gate ──
CONFIDENCE_THRESHOLD = -11.0

# ── Structural postprocess ──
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

# ── Hinglish normalization ──
HINGLISH_MAP = {
    "kyu": "kyun", "kyoon": "kyun",
    "hai": "hain", "hein": "hain",
    "toh": "to", "phir": "fir",
    "vagarh": "vagaira", "vagairah": "vagaira", "vageira": "vagaira",
    
}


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


def normalize_hinglish(text):
    if text is None or isinstance(text, float):
        return ""
    text = str(text).lower()
    text = re.sub(r'[\u0900-\u097F]+', '', text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = text.split()
    text = " ".join([HINGLISH_MAP.get(w, w) for w in words])
    return re.sub(r"\s+", " ", text).strip()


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


def transcribe_production(model, processor, device, silero_model, audio_f32):
    t0 = time.time()
    duration = len(audio_f32) / SR

    is_speech, vad_ratio, vad_detail = silero_vad_check(silero_model, audio_f32)
    if not is_speech:
        return "", 0.0, time.time() - t0, f"VAD_REJECT({vad_detail})"

    raw_text, avg_logprob = whisper_infer(model, processor, audio_f32, device)
    text = postprocess(raw_text, duration)

    if text and avg_logprob > CONFIDENCE_THRESHOLD:
        return "", avg_logprob, time.time() - t0, f"VAD_PASS({vad_detail})|CONF_REJECT(lp={avg_logprob:.1f})"

    return text, avg_logprob, time.time() - t0, f"VAD_PASS({vad_detail})|lp={avg_logprob:.1f}"


def main():
    parser = argparse.ArgumentParser(description="Evaluate Whisper v29 ASR on CSV dataset")
    parser.add_argument("--csv", required=True, help="Path to CSV file with audio paths and ground truth")
    parser.add_argument("--model", default=os.path.join(os.path.dirname(__file__), "model"),
                        help="Path to Whisper model (default: ./model)")
    parser.add_argument("--audio-col", default="audio_path", help="CSV column for audio file paths")
    parser.add_argument("--gt-col", default="manual_ground_truth", help="CSV column for ground truth text")
    parser.add_argument("--output", default=None, help="Output CSV path for detailed results")
    parser.add_argument("--path-replace", nargs=2, metavar=("OLD", "NEW"), default=None,
                        help="Replace prefix in audio paths (e.g. --path-replace /remote/path /local/path)")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
        model_dtype = torch.float16
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        model_dtype = torch.float32  # MPS fp16 has precision issues with Whisper
    else:
        device = torch.device("cpu")
        model_dtype = torch.float32

    print(f"Device:    {device}")
    print(f"Dtype:     {model_dtype}")
    print(f"Model:     {args.model}")
    print(f"CSV:       {args.csv}")
    print(f"Audio col: {args.audio_col}")
    print(f"GT col:    {args.gt_col}")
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

    # Read CSV
    with open(args.csv, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    print(f"Loaded {len(rows)} rows from CSV\n")

    results = []
    speech_refs, speech_preds = [], []
    empty_total, empty_fp = 0, 0
    skipped = 0

    for row in tqdm(rows, desc="Evaluating"):
        audio_path = row[args.audio_col]
        gt = row.get(args.gt_col, "") or ""

        if args.path_replace:
            audio_path = audio_path.replace(args.path_replace[0], args.path_replace[1])

        if not os.path.exists(audio_path):
            skipped += 1
            continue

        try:
            audio, _ = librosa.load(audio_path, sr=SR)
        except Exception:
            skipped += 1
            continue

        gt_n = normalize_hinglish(gt)
        is_empty = (gt_n == "")

        prod_text, avg_lp, latency, detail = transcribe_production(
            model, processor, device, silero_model, audio
        )
        pred_n = normalize_hinglish(prod_text)

        if is_empty:
            empty_total += 1
            wer_val = 0.0 if pred_n == "" else 1.0
            if pred_n != "":
                empty_fp += 1
        else:
            speech_refs.append(gt_n)
            speech_preds.append(pred_n if pred_n else "")
            wer_val = jiwer.wer(gt_n, pred_n) if pred_n else 1.0

        results.append({
            "audio_path": audio_path,
            "ground_truth": gt,
            "gt_normalized": gt_n,
            "prediction": prod_text,
            "pred_normalized": pred_n,
            "wer": round(wer_val, 4),
            "is_empty": is_empty,
            "avg_logprob": round(avg_lp, 2),
            "latency": round(latency, 3),
            "detail": detail,
        })

    # Compute corpus WER
    corpus_wer = jiwer.wer(speech_refs, speech_preds) if speech_refs else -1
    speech_count = len(speech_refs)

    # Print summary
    print(f"\n{'═'*60}")
    print(f"RESULTS")
    print(f"{'═'*60}")
    print(f"  Total samples:     {len(results)}")
    print(f"  Skipped (missing): {skipped}")
    print(f"  Speech samples:    {speech_count}")
    print(f"  Empty samples:     {empty_total}")
    print()

    if speech_count > 0:
        mean_wer = sum(r["wer"] for r in results if not r["is_empty"]) / speech_count
        print(f"  Corpus WER:        {corpus_wer:.4f} ({corpus_wer*100:.2f}%)")
        print(f"  Mean sample WER:   {mean_wer:.4f} ({mean_wer*100:.2f}%)")
        avg_lat = sum(r["latency"] for r in results if not r["is_empty"]) / speech_count
        print(f"  Avg latency:       {avg_lat:.3f}s")

    if empty_total > 0:
        fp_pct = 100 * empty_fp / empty_total
        print(f"  Empty FP:          {empty_fp}/{empty_total} ({fp_pct:.1f}%)")

    # VAD/confidence rejection stats
    vad_rejected = sum(1 for r in results if "VAD_REJECT" in r["detail"] and not r["is_empty"])
    conf_rejected = sum(1 for r in results if "CONF_REJECT" in r["detail"] and not r["is_empty"])
    if vad_rejected > 0:
        print(f"  VAD rejected (speech): {vad_rejected}")
    if conf_rejected > 0:
        print(f"  Conf rejected (speech): {conf_rejected}")

    print(f"{'═'*60}")

    # Save detailed results
    if args.output:
        output_path = args.output
    else:
        base = os.path.splitext(os.path.basename(args.csv))[0]
        output_path = f"eval_results_{base}.csv"

    with open(output_path, 'w', newline='') as f:
        if results:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
    print(f"\nDetailed results saved to: {output_path}")

    # Print worst predictions for inspection
    speech_results = [r for r in results if not r["is_empty"] and r["wer"] > 0]
    speech_results.sort(key=lambda x: x["wer"], reverse=True)
    if speech_results:
        print(f"\nTop 10 worst predictions:")
        for r in speech_results[:10]:
            print(f"  WER={r['wer']:.2f} | GT: {r['gt_normalized'][:60]}")
            print(f"         | PR: {r['pred_normalized'][:60]}")


if __name__ == "__main__":
    main()
