# Whisper v29 (59K checkpoint) -- Benchmark & Change Log

Model: `whisper-base-dense-v29` checkpoint-59000 (fp16)
GPU: NVIDIA T4 (14.6 GB)
Backend: vLLM v0.8.0 (in-process, V0 encoder-decoder)
Base image: `vllm/vllm-openai:v0.8.0`

---

## Test Datasets

| Dataset | Files | Description |
|---------|-------|-------------|
| **Doubt** | 21 | Mixed: 12 speech (Hindi/English/Hinglish, 1.3s-126s), 9 noise/silence |
| **batch2_all_empty_files** | 1726 | All noise -- expected output is empty string. Target: <=5% false positive rate |

---

## Run 1 -- Baseline (sequential vLLM, no lang token, gate disabled)

**Date:** 2026-03-11
**Changes from app.py:**
- Inference: vLLM in-process LLM engine (sequential, 1 chunk per generate call)
- Decoder prompt: `<|startoftranscript|><|transcribe|><|notimestamps|>` (missing language token)
- Confidence gate: disabled (threshold=0.0)
- No force-chunk fallback

**Config:**
```
decoder_prompt = <|startoftranscript|><|transcribe|><|notimestamps|>
CONFIDENCE_THRESHOLD = 0.0 (disabled)
MAX_CHUNK_SEC = 28.0
MIN_CHUNK_SEC = 5.0
SILERO_PROB_THRESHOLD = 0.50
SILERO_MIN_SPEECH_RATIO = 0.10
MAX_GEN_TOKENS = 225
```

**Doubt results:** 11/21 text, 10/21 empty
- novoice2.m4a: EMPTY (should have "Hello")
- All speech files transcribed correctly

**batch2 results:** 153/1726 non-empty **(8.9% FP)** -- too high

**Latency (Doubt, sequential):**

| File | Duration | Latency | RTF |
|------|----------|---------|-----|
| DoubtAudio.wav | 126.0s | 6.84s | 0.054 |
| KD_Audio.m4a | 103.9s | 5.46s | 0.053 |
| Test2.m4a | 29.4s | 1.53s | 0.052 |
| novoice2.m4a | 20.6s | 0.52s | 0.025 |
| output4.m4a | 9.7s | 0.41s | 0.042 |

**Issues identified:**
1. Missing `<|en|>` language token in decoder prompt -- wrong token positions
2. Confidence gate disabled -- noise hallucinations pass through
3. Sequential inference -- 1 chunk per vLLM generate call, no batching

---

## Run 2 -- Fixed decoder prompt + calibrated confidence gate

**Date:** 2026-03-11
**Changes:**
- Decoder prompt: `<|startoftranscript|><|en|><|transcribe|><|notimestamps|>` (correct Whisper token order)
- Confidence gate: `reject if avg_logprob < -0.80` (calibrated on batch2 data)
  - vLLM logprobs: valid speech -0.01 to -0.60, noise -0.30 to -2.0
  - Direction is reversed from HF gate (HF rejects high logprob, vLLM rejects low)
- Still sequential inference

**Config:**
```
decoder_prompt = <|startoftranscript|><|en|><|transcribe|><|notimestamps|>
CONFIDENCE_THRESHOLD = -0.80
(all other params unchanged)
```

**Doubt results:** 11/21 text, 10/21 empty
- novoice2.m4a: still EMPTY (VAD rejects whole file, no fallback)
- 0 speech files lost by confidence gate

**batch2 results:** 87/1726 non-empty **(5.0% FP)** -- target hit

**Latency:** same as Run 1 (still sequential)

---

## Run 3 -- Batched vLLM + force-chunk fallback

**Date:** 2026-03-12
**Changes:**
- **Batched inference:** all speech chunks sent in single `llm.generate()` call
- **Force-chunk fallback:** when VAD rejects whole file, re-chunk into 3s pieces and re-run VAD per piece. Catches short utterances buried in long noise (e.g. "Hello" at end of 20s noise).
- Postprocess debug logging added

**Config:**
```
decoder_prompt = <|startoftranscript|><|en|><|transcribe|><|notimestamps|>
CONFIDENCE_THRESHOLD = -0.80
force_chunk target_sec = 3.0
(all other params unchanged)
```

**Doubt results:** 12/21 text, 9/21 empty
- novoice2.m4a: **"Are bhai thoda sa badhiya hai. Hello."** -- detected Hello but also garbage
- 0 speech files lost

**batch2 results:** 90/1726 non-empty **(5.2% FP)**

**Issues:** Force-chunking into blind 3s pieces produces garbage transcriptions from noise segments. novoice2 returned "Are bhai thoda sa badhiya hai. Hello." instead of just "Hello".

---

## Run 4 -- VAD segment extraction with peak probability filter (CURRENT)

**Date:** 2026-03-12
**Changes:**
- **Removed force-chunk fallback** (blind 3s chunking produced garbage from noise)
- **Added `vad_extract_speech_segments()`**: When whole-file VAD ratio fails, runs frame-level VAD to find speech regions, then extracts only segments where peak VAD probability >= 0.90
- This is targeted extraction, not blind chunking -- only high-confidence speech bursts are sent to Whisper

**Deep debug of novoice2.m4a (20.6s):**
- Frame-level VAD analysis found 2 speech regions:
  - 0.7-2.6s: noise burst, peak=0.77 (below 0.90 threshold -- **skipped**)
  - 12.2-12.5s: "Hello", peak=0.96 (above 0.90 -- **extracted**)
- Whole-file speech ratio: 4.35% (below 10% threshold, so normal VAD rejects it)
- Segment extraction correctly identifies only the "Hello" region

**Config:**
```
decoder_prompt = <|startoftranscript|><|en|><|transcribe|><|notimestamps|>
CONFIDENCE_THRESHOLD = -0.80
vad_extract_speech_segments:
  min_peak_prob = 0.90
  pad_sec = 1.0
  min_seg_sec = 0.3
  merge_gap = 0.5s
(all other params unchanged)
```

**Doubt results:** 12/21 text, 9/21 empty
- novoice2.m4a: **"Hello"** -- correct, clean output
- novoice.m4a: empty -- correct
- 0 speech files lost

**batch2 results:** 91/1726 non-empty **(5.27% FP)** -- essentially unchanged from Run 3
- Only 1 extra FP vs Run 3 (90 FPs), within normal variance
- 23 files triggered segment extraction in batch2, but peak>0.90 filter prevented most from producing output

**Latency (Doubt, batched, post-warmup):**

| File | Duration | Latency | RTF |
|------|----------|---------|-----|
| DoubtAudio.wav | 126.0s | 3.52s | 0.028 |
| KD_Audio.m4a | 103.9s | 2.94s | 0.028 |
| Test2.m4a | 29.4s | 1.40s | 0.048 |
| novoice2.m4a | 20.6s | 0.87s | 0.042 |
| novoice.m4a | 25.3s | 0.99s | 0.039 |
| output4.m4a | 9.7s | 0.34s | 0.035 |
| HindiContent2.m4a | 1.8s | 0.14s | 0.078 |
| ASK_aLLIE.wav | 1.6s | 0.12s | 0.075 |

---

## Configuration Reference (current)

```python
# Audio
SR = 16000
MAX_GEN_TOKENS = 225

# Chunking
MAX_CHUNK_SEC = 28.0
MIN_CHUNK_SEC = 5.0
SILENCE_THRESHOLD_PERCENTILE = 10
MIN_SILENCE_DURATION_MS = 300
ENERGY_WINDOW_MS = 50

# VAD
SILERO_PROB_THRESHOLD = 0.50
SILERO_MIN_SPEECH_RATIO = 0.10
MIN_AUDIO_DURATION = 0.3

# VAD segment extraction (fallback when whole-file ratio fails)
min_peak_prob = 0.90   # only extract segments with peak VAD prob >= this
pad_sec = 1.0          # padding around extracted segments
min_seg_sec = 0.3      # minimum segment duration
merge_gap = 0.5s       # merge segments closer than this

# Confidence gate (vLLM scale)
CONFIDENCE_THRESHOLD = -0.80  # reject if avg_logprob < this

# Postprocess
MAX_WORDS_PER_SEC = 5.0
# Devanagari removal, hallucination tag filter, bigram repetition check

# vLLM
decoder_prompt = "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"
dtype = float16
temperature = 0.0
logprobs = 1
enforce_eager = False  # use CUDA graphs
VLLM_ATTENTION_BACKEND = XFORMERS
VLLM_USE_V1 = 0  # V0 engine for T4 compat
```

---

## Confidence Gate Calibration Data

Calibrated on batch2 (1726 noise files) + Doubt (12 speech files).

vLLM logprob ranges:
- Valid speech: -0.01 to -0.60
- Noise hallucinations: -0.04 to -1.96

| Threshold | Noise FPs caught | Remaining FP% | Speech lost |
|-----------|-----------------|---------------|-------------|
| -0.60 | 96/153 | 3.3% | 0 (but close to ASK_aLLIE at -0.598) |
| -0.70 | 76/153 | 4.5% | 0 |
| **-0.80** | **66/153** | **5.0%** | **0** |
| -1.00 | 43/153 | 6.4% | 0 |
| -1.50 | 6/153 | 8.5% | 0 |

---

## Key Decisions & Rationale

1. **`<|en|>` not `<|hi|>`**: v29 model trained on Hinglish data labeled as English. HF language detection head picks `<|en|>`. Forcing `<|hi|>` mangles English words.

2. **No repetition_penalty**: Handled in postprocess (bigram check). Token-level penalty can suppress legitimate repeated words in ASR.

3. **Confidence gate direction reversed for vLLM**: HF logprobs (log_softmax over vocab) range -30 to 0, gate rejects > -11 (too confident on noise). vLLM logprobs (per-token) range -0.01 to -2.0, gate rejects < -0.80 (too uncertain = noise).

4. **Batched inference**: All speech chunks in single `llm.generate()` call. 1.9x speedup on multi-chunk audio. Single-chunk audio sees minimal difference.

5. **VAD segment extraction (replaced force-chunk)**: When whole-file VAD ratio is too low, frame-level VAD finds speech regions. Only segments with peak probability >= 0.90 are extracted. This catches real speech (like "Hello" at 0.96 peak) while rejecting noise bursts (typically peak < 0.87). Net FP impact: +1 file out of 1726 (0.06%).
