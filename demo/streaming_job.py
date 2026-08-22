#!/usr/bin/env python3
"""A job that streams live memory telemetry instead of just failing at the end.

Memory usage climbs steadily toward the instance's VRAM limit. If nothing
intervenes, it actually crashes with a real OOM once it exceeds the limit —
same as train_job.py. The difference is this one gives live, readable
signal *before* the crash, so a predictor watching the stream can act
proactively instead of reactively.
"""
import argparse
import sys
import time

PEAK_MEMORY_GB = 40.0   # where memory usage will top out if uninterrupted
RAMP_SECONDS = 8.0      # how long it takes to climb from ~0 to PEAK_MEMORY_GB
TICK_SECONDS = 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-vram-gb", type=float, required=True)
    args = parser.parse_args()

    print(f"[stream_job] starting on instance with {args.gpu_vram_gb}GB VRAM", flush=True)

    elapsed = 0.0
    while elapsed < RAMP_SECONDS:
        time.sleep(TICK_SECONDS)
        elapsed += TICK_SECONDS
        memory_gb = PEAK_MEMORY_GB * (elapsed / RAMP_SECONDS)
        print(f"[stream_job] t={elapsed:.1f}s memory={memory_gb:.2f}GB/{args.gpu_vram_gb:.1f}GB", flush=True)

        if memory_gb >= args.gpu_vram_gb:
            print(
                f"RuntimeError: CUDA out of memory. Tried to allocate "
                f"{memory_gb - args.gpu_vram_gb + 2:.2f} GiB. GPU has a total capacity of "
                f"{args.gpu_vram_gb:.1f} GiB.",
                file=sys.stderr, flush=True,
            )
            sys.exit(1)

    print("[stream_job] training complete.", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
