# Voice isolation experiment

Compare the existing dictation path with the same path fed isolated audio. Use all 30 local recordings, 821 reference words, and 560.57 seconds of audio. Test Parakeet v2 F16 from `de2958d` and the default Moonshine Base INT8.

## Decision

No-go for default dictation. Trelis raised Parakeet's segmented error count from 14 to 18 across 821 words, crossing the 2% limit. It saved 1 segmented Moonshine error and added about 0.81 seconds of batch processing on the median recording. The recordings have no labeled competing speech.

Trelis reports a gain on calls with background speech, from 20.6% to 16.6% word error rate. It reports a regression on VOiCES room recordings with TV, babble, or music, from 2.9% to 4.5%. [Trelis public benchmarks](https://huggingface.co/Trelis/voice-isolator#public-benchmarks)

## Local results

| Transcriber | Input | Whole errors / 821 | Segmented errors / 821 | Warm transcription | Estimated serial time | Peak transcription RAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Parakeet v2 F16 | Original | 14 (1.71%) | 14 (1.71%) | 7.33 s | 7.33 s | 378 MiB |
| Parakeet v2 F16 | Trelis | 18 (2.19%) | 18 (2.19%) | 7.41 s | 35.43 s | 378 MiB |
| Parakeet v2 F16 | Hush | 66 (8.04%) | 71 (8.65%) | 6.98 s | 37.63 s | 378 MiB |
| Moonshine Base INT8 | Original | 47 (5.72%) | 15 (1.83%) | 17.53 s | 17.53 s | 824 MiB |
| Moonshine Base INT8 | Trelis | 277 (33.74%) | 14 (1.71%) | 21.57 s | 49.58 s | 825 MiB |
| Moonshine Base INT8 | Hush | 144 (17.54%) | 134 (16.32%) | 14.38 s | 45.03 s | 760 MiB |

Trelis took 28.02 seconds, or 50 ms per second of audio, and peaked at 72.6 MiB in its standalone process. Hush took 30.65 seconds and peaked at 75.4 MiB. The median recording took 0.81 seconds with Trelis and 0.86 seconds with Hush.

Estimated serial time adds isolation to warm transcription. It excludes startup, WAV I/O, and the app's other audio processing. Peak transcription RAM excludes the separate isolation process. The original-audio timing comes from the Trelis paired run. The Hush rows come from the earlier Hush paired run.

Trelis worsened 2 Parakeet recordings and improved 1 Moonshine recording in segmented mode. On the 56.4-second recording, Moonshine's whole-recording errors rose from 34 to 265. Its segmented score was 2 errors with either input.

Strict segmented errors count case and punctuation. Parakeet scored 49 on original audio, 54 with Trelis, and 110 with Hush. Moonshine scored 40, 35, and 181. Hush worsened segmented accuracy on 10 Parakeet recordings and 20 Moonshine recordings.

The Rust accuracy tests reproduced the benchmark's error counts. Parakeet passed the 2% limit on original audio and exceeded it with Trelis. Moonshine exceeded the limit in whole-recording mode with both inputs. Both Hush tests exceeded 2% in both modes.

## Method

- The original files are 16 kHz mono. Both isolators preserve the sample count and write float32 WAVs in new directories. The existing `--wav` and `--wav --segmented` paths then apply the app's usual audio and text processing.
- The benchmark alternates the order of the original and isolated inputs per recording. It uses `tools/bench-wer.sh` with 3 warm passes. Transcription time sums the fastest encode and decode times per recording. `tests/wer.rs` checks whole and segmented word error rates against the same 2% gate.
- Transcription uses cores 2 through 5 of an Intel i5-8400. Parakeet runs on a GTX 1080 with the pinned `transcribe.cpp` runtime. Moonshine runs on the CPU. The Parakeet GGUF fixes its precision at F16. The benchmark's `int8` option selects Moonshine weights.
- Both isolators use the same native runtime. The benchmark loads the selected weights once and resets the stream for each independent pass. Isolation time sums per-recording medians over 3 passes on 1 core. The timing excludes startup and WAV I/O. The standalone process peak includes Python.
- The Trelis weights, native library, and Python files match the publisher's manifest. The manifest has an older README digest. The first and longest isolated recordings match the publisher's `enhance.py` sample for sample.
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

## Reproduce Trelis preparation

Download the pinned Trelis release with an approved Hugging Face login. Use the Hush runtime and wrapper downloaded above. The runtime binaries match byte for byte. [Trelis package](https://huggingface.co/Trelis/voice-isolator)

```sh
run=docs/experiments/voice-isolator
uvx --from huggingface-hub==0.36.2 hf download Trelis/voice-isolator \
  --revision 5ad778240872ee10f7baebe74d36ed9053159e84 --local-dir "$run/trelis"
cmp "$run/hush/libweya_nc.so" "$run/trelis/libweya_nc.so"
taskset -c 0 /usr/bin/time -v -o "$run/trelis-time.txt" \
  uv run --no-project --python 3.12 --with numpy==2.4.4 --with soundfile==0.13.1 \
  python tools/prepare-hush-benchmark.py "$run/hush" samples/my-samples "$run/trelis-samples" \
  --weights "$run/trelis/voice-isolator.tar.gz" > "$run/trelis-timing.tsv"
```
