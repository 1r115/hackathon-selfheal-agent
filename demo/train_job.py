#!/usr/bin/env python3
"""A deliberately-failing "training job" used to demo the self-healing agent.

Simulates a GPU workload that needs REQUIRED_VRAM_GB of VRAM. If the instance
it's running on (--gpu-vram-gb) doesn't have enough, it fails with a
realistic CUDA-style out-of-memory error. Rerun with more VRAM and it
succeeds. This gives the demo a deterministic, repeatable failure/fix loop
without needing real GPU hardware on stage.
"""
import argparse
import sys
import time

REQUIRED_VRAM_GB = 40  # what this "model" actually needs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-vram-gb", type=int, required=True,
                         help="VRAM available on the instance this job is running on")
    args = parser.parse_args()

    print(f"[train_job] starting on instance with {args.gpu_vram_gb}GB VRAM")
    print(f"[train_job] loading model checkpoint...")
    time.sleep(0.4)
    print(f"[train_job] allocating activation buffers...")
    time.sleep(0.4)

    if args.gpu_vram_gb < REQUIRED_VRAM_GB:
        print(
            f"RuntimeError: CUDA out of memory. Tried to allocate "
            f"{REQUIRED_VRAM_GB - args.gpu_vram_gb + 2}.00 GiB. "
            f"GPU has a total capacity of {args.gpu_vram_gb}.00 GiB of which "
            f"0.31 GiB is free. Process has {args.gpu_vram_gb - 1}.69 GiB memory in use.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"[train_job] step 1/1 loss=0.842")
    print(f"[train_job] training complete.")
    sys.exit(0)


if __name__ == "__main__":
    main()
