# Voice isolation experiment

Compare the existing dictation path with the same path fed isolated audio. Use all 30 local recordings, 821 reference words, and 560.57 seconds of audio. Test Parakeet v2 F16 from `de2958d` and the default Moonshine Base INT8.

## Decision

No-go for integration. Upstream Hush increased errors in both transcribers and improved no recording's segmented score. Hugging Face returned HTTP 401 for the Trelis runtime and weights. The exact model needs an approved account before its local accuracy and cost can be measured. [Trelis model access](https://huggingface.co/Trelis/voice-isolator)

Trelis reports a gain on calls with background speech, from 20.6% to 16.6% word error rate. It reports a regression on VOiCES room recordings with TV, babble, or music, from 2.9% to 4.5%. [Trelis public benchmarks](https://huggingface.co/Trelis/voice-isolator#public-benchmarks)

## Local results

| Transcriber | Input | Whole errors / 821 | Segmented errors / 821 | Warm transcription | Estimated serial time | Peak transcription RAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Parakeet v2 F16 | Original | 14 (1.71%) | 14 (1.71%) | 7.14 s | 7.14 s | 379 MiB |
| Parakeet v2 F16 | Hush | 66 (8.04%) | 71 (8.65%) | 6.98 s | 37.63 s | 378 MiB |
| Moonshine Base INT8 | Original | 47 (5.72%) | 15 (1.83%) | 15.99 s | 15.99 s | 825 MiB |
| Moonshine Base INT8 | Hush | 144 (17.54%) | 134 (16.32%) | 14.38 s | 45.03 s | 760 MiB |

Hush alone took 30.65 seconds, or 55 ms per second of audio, and peaked at 75.4 MiB in its standalone process. The median recording took 0.86 seconds to isolate. Estimated serial time adds isolation to warm transcription and excludes startup, WAV I/O, and the app's other audio processing. Peak transcription RAM excludes the separate Hush process.

Strict segmented errors, which count case and punctuation, increased from 49 to 110 for Parakeet and from 40 to 181 for Moonshine. Hush worsened segmented accuracy on 10 Parakeet recordings and 20 Moonshine recordings.

The Rust accuracy test reproduced all 4 sets of error counts. Parakeet passed the 2% gate on original audio. Moonshine's original whole-recording score exceeded 2%. Both tests with Hush exceeded 2% in both modes.

## Method

- The original files are 16 kHz mono. Hush preserves the sample count and writes float32 WAVs in a new directory. The existing `--wav` and `--wav --segmented` paths then apply the app's usual audio and text processing.
- The benchmark alternates the order of the original and isolated inputs per recording. It uses `tools/bench-wer.sh` with 3 warm passes. Transcription time sums the fastest encode and decode times per recording. `tests/wer.rs` checks whole and segmented word error rates against the same 2% gate.
- Transcription uses cores 2 through 5 of an Intel i5-8400. Parakeet runs on a GTX 1080 with the pinned `transcribe.cpp` runtime. Moonshine runs on the CPU. The Parakeet GGUF fixes its precision at F16. The benchmark's `int8` option selects Moonshine weights.
- Hush loads once and resets its state for each independent pass. Its timing is the sum of per-recording medians over 3 passes on 1 core. The timing excludes startup and WAV I/O. The standalone process peak includes Python. Timing excludes model delay and live push-to-talk behavior.
- The recordings have no labeled background-speech condition. The longest clip is 56.4 seconds. The segmented run covers release and pause splits.

## Reproduce Hush preparation

Use the [Hush native runtime and wrapper](https://github.com/pulp-vision/Hush/tree/9f6414e91461a8f4bdf9840c0cdcdcb7da986339/deployment) and [Hush weights](https://huggingface.co/weya-ai/hush/tree/a55d932cbf6344d284ac985f21e7f6e5bc4d38a5). The Hush runtime uses its default attenuation limit. This preparation retains the native filter's delay.

```sh
run=docs/experiments/voice-isolator
hush_rev=https://raw.githubusercontent.com/pulp-vision/Hush/9f6414e91461a8f4bdf9840c0cdcdcb7da986339
mkdir -p "$run/hush"
curl -fLsS "$hush_rev/deployment/lib/libweya_nc.so" -o "$run/hush/libweya_nc.so"
curl -fLsS "$hush_rev/deployment/examples/python/weya_nc.py" -o "$run/hush/weya_nc.py"
curl -fLsS https://huggingface.co/weya-ai/hush/resolve/a55d932cbf6344d284ac985f21e7f6e5bc4d38a5/onnx/advanced_dfnet16k_model_best_onnx.tar.gz \
  -o "$run/hush/hush.tar.gz"
taskset -c 0 /usr/bin/time -v -o "$run/hush-time.txt" \
  uv run --no-project --python 3.12 --with numpy==2.4.4 --with soundfile==0.13.1 \
  python tools/prepare-hush-benchmark.py "$run/hush" samples/my-samples "$run/hush-samples" \
  > "$run/hush-timing.tsv"
```

Use `MY_VOICE_WER_SAMPLES` for the accuracy test, or `SAMPLES` for the benchmark. See [the test commands](README.md).

## Run Trelis after access approval

Use the [publisher's instructions](https://huggingface.co/Trelis/voice-isolator) to download revision `5ad778240872ee10f7baebe74d36ed9053159e84`. Run `enhance.py` on each WAV into a new directory and copy `expected.txt` alongside the outputs. Point the same test and benchmark at that directory.
