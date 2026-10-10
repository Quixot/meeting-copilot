# Milestone 12A: Russian STT baseline

The subsequent controlled terminology experiment is documented in [Russian hotword A/B](russian_stt_hotwords.md). Preserve the baseline output and reuse the same corpus for that run.

This is an offline experiment using the existing `meeting-copilot-stt-benchmark` harness. Production STT profiles, hybrid VAD, retrieval, embeddings and suggestions are unchanged. No Russian production profile is introduced. The benchmark validates every WAV before loading the model and does not apply VAD to these recorded utterances.

The controlled configuration is `large-v3-turbo`, CUDA, `int8_float16`, language `ru`, beam size 1, `condition_on_previous_text=false`, `vad_filter=false`, no hotwords and no initial prompt. Run it manually after preparing the recordings. Model loading may download uncached weights; provision/cache them deliberately before attempting an offline run. `HF_HUB_OFFLINE=1` in the command below requires cached model files.

## Local corpus preparation (WSL2)

Use the existing native Linux Python environment:

```bash
cd /mnt/c/dev/meeting-copilot/backend
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/meeting-copilot-backend"
mkdir -p data/stt_benchmark_ru/raw data/stt_benchmark_ru/wav data/stt_benchmark_ru/results
cp -n data/stt_benchmark_ru/manifest.example.jsonl data/stt_benchmark_ru/manifest.jsonl

for sample in ru_1 ru_2 ru_3 ru_it_1 ru_it_2 ru_it_3 ru_it_4 ru_code_1 ru_code_2 ru_code_3 ru_code_4; do
  cp -n "/mnt/c/Users/alexa/Documents/Sound Recordings/$sample.wav" \
    "data/stt_benchmark_ru/raw/$sample.wav" || break
done

for sample in ru_1 ru_2 ru_3 ru_it_1 ru_it_2 ru_it_3 ru_it_4 ru_code_1 ru_code_2 ru_code_3 ru_code_4; do
  ffmpeg -n -i "data/stt_benchmark_ru/raw/$sample.wav" \
    -vn -ac 1 -ar 16000 -c:a pcm_s16le "data/stt_benchmark_ru/wav/$sample.wav" || break
done
```

These commands assume the eleven source recordings have the stated `.wav` filenames. If Sound Recorder created `.m4a` files, change the source extension in the copy and ffmpeg input commands; keep normalized output filenames as `.wav`. `cp -n` and `ffmpeg -n` preserve existing files. Install/use ffmpeg in WSL2 separately if unavailable. WAV validation requires mono, 16 kHz, signed 16-bit uncompressed PCM; metric calculation never resamples audio.

The corpus contains `raw/`, `wav/`, `manifest.jsonl` and `results/`. Only `manifest.example.jsonl` is tracked; local audio, the active manifest and generated reports are ignored. Each JSONL row uses the existing fields `id`, `audio` (relative to the manifest), `category`, `reference`, `expected_speech`, `expected_for_reasoning`, and optional `technical_terms`. All eleven rows expect speech. The default source is microphone. Category counts are `ru=3`, `ru_it=4`, `ru_code=4`. Quality Gate outcomes are diagnostic only; they do not exclude speech samples from WER/CER.

## Validation and manual baseline

Validate all eleven inputs without model loading or inference:

```bash
uv run meeting-copilot-stt-benchmark run \
  --manifest data/stt_benchmark_ru/manifest.jsonl \
  --output data/stt_benchmark_ru/results/large-v3-turbo-cuda-int8-float16-ru.json \
  --model large-v3-turbo --device cuda --compute-type int8_float16 --language ru \
  --dry-run
```

Run the single baseline under the existing CUDA library wrapper:

```bash
HF_HUB_OFFLINE=1 ./scripts/run-backend-gpu.sh -- meeting-copilot-stt-benchmark run \
  --manifest data/stt_benchmark_ru/manifest.jsonl \
  --output data/stt_benchmark_ru/results/large-v3-turbo-cuda-int8-float16-ru.json \
  --model large-v3-turbo --device cuda --compute-type int8_float16 --language ru
```

Render a readable report from saved JSON without rerunning inference:

```bash
uv run meeting-copilot-stt-benchmark report \
  data/stt_benchmark_ru/results/large-v3-turbo-cuda-int8-float16-ru.json \
  | tee data/stt_benchmark_ru/results/large-v3-turbo-cuda-int8-float16-ru.txt
```

Send back the JSON and text reports. No model comparison is required for this first baseline. Preserve original recordings locally to investigate any recognition errors.

## Scoring and interpretation

WER/CER use NFKC Unicode normalization, case folding, ordinary punctuation removal, whitespace collapse, and Russian `ё`/`е` equivalence. CER excludes spaces, following the existing harness. Russian is never transliterated. Raw reference/hypothesis and normalized text are retained in JSON.

Technical-term matching preserves Latin versus Cyrillic characters, compares case-insensitively with NFKC, and uses the existing compact punctuation/spacing matcher (so `Fast API` can match `FastAPI`). Translated or phonetically Cyrillicized terms do not match their Latin references. Recall is matched term occurrences divided by expected term occurrences, with separate per-sample match/miss lists. The `ru_code` category's technical-term recall is exactly English technical-term recall for code-switch samples because its term lists contain only the supplied English/Latin terms. No additional metric is invented.

The report includes overall and per-category WER, CER, technical-term recall, mean/median/p95 RTF, total audio/inference time, global model load time and global first transcription latency. Per-category timing summaries reuse the existing aggregation; model load is shared for the run, and the global first transcription is the actual cold first sample. Sample details include raw reference/hypothesis, WER/CER, matched/missed terms, Whisper diagnostics and RTF. `benchmark_version` remains 1; category metrics are an additive report field. Older saved metrics remain as recorded; rerun metrics consistently before making comparisons that involve Russian `ё`.

If Russian quality is satisfactory but code-switch term recall is weak, a later controlled experiment can test explicit terminology hints. If overall Russian quality is weak, compare another multilingual model using the same corpus/settings in a separate milestone. Language detection can be evaluated later; the primary baseline must explicitly use `ru`. No production multilingual rollout should precede review of this baseline.
