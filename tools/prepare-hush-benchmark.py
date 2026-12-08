"""Prepare a parallel WAV directory with the Hush native runtime."""

import argparse
import sys
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np
import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "bundle",
        type=Path,
        help="Folder with weya_nc.py and libweya_nc.so",
    )
    parser.add_argument("samples", type=Path, help="Source WAVs and expected.txt")
    parser.add_argument(
        "output",
        type=Path,
        help="New directory for isolated WAVs and expected.txt",
    )
    parser.add_argument("--weights", type=Path, help="Override the Hush model archive")
    args = parser.parse_args()

    sys.path.insert(0, str(args.bundle.resolve()))
    from weya_nc import WeyaModel

    expected = (args.samples / "expected.txt").read_bytes()
    recordings = [
        line.split(maxsplit=1)[0]
        for line in expected.decode().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not recordings or len(set(recordings)) != len(recordings):
        raise ValueError("expected.txt must list at least one WAV and no duplicates")
    if any(
        Path(name).name != name or Path(name).suffix != ".wav" for name in recordings
    ):
        raise ValueError("expected.txt must list WAV filenames without directories")
    args.output.mkdir(parents=True)

    print("file\taudio_s\tisolation_wall_s\tisolation_cpu_s", flush=True)
    weights = args.weights or args.bundle / "hush.tar.gz"
    with WeyaModel(args.bundle / "libweya_nc.so", weights) as model:
        for name in recordings:
            samples, rate = sf.read(args.samples / name, dtype="float32")
            if rate != 16_000 or samples.ndim != 1 or not samples.size:
                raise ValueError(f"{name} must be a nonempty 16 kHz mono WAV")

            wall_times, cpu_times = [], []
            with model.create_session() as session:
                frame_length = session.frame_length
                padded = np.pad(samples, (0, -samples.size % frame_length))
                frames = padded.reshape(-1, frame_length)
                isolated = np.empty_like(frames)
                for _ in range(3):
                    session.reset()
                    start_wall, start_cpu = perf_counter(), process_time()
                    for source, destination in zip(frames, isolated, strict=True):
                        destination[:] = session.process_frame(source)
                    wall_times.append(perf_counter() - start_wall)
                    cpu_times.append(process_time() - start_cpu)

            output = isolated.ravel()[: samples.size]
            if not np.isfinite(output).all():
                raise ValueError(f"{name} contains invalid Hush output samples")
            sf.write(args.output / name, output, rate, subtype="FLOAT")
            print(
                f"{name}\t{samples.size / rate:.6f}\t"
                f"{median(wall_times):.6f}\t{median(cpu_times):.6f}",
                flush=True,
            )

    (args.output / "expected.txt").write_bytes(expected)


if __name__ == "__main__":
    main()
