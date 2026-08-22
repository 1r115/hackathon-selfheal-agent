#!/usr/bin/env python3
"""Self-healing compute agent — CLI entry point.

    python agent/cli.py heal      reactive: run to completion, heal on crash
    python agent/cli.py predict   proactive: stream telemetry, heal before the crash

Both modes share the same Gemma/Gemini/RunPod/policy/memory machinery —
this is one tool with two modes, not two different tools.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(
        prog="selfheal",
        description="Self-healing compute agent (Gemma local triage + Gemini cloud planning).",
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser("heal", help="Reactive: run the job, heal on crash.")
    subparsers.add_parser("predict", help="Proactive: stream telemetry, heal before the crash.")
    fleet_parser = subparsers.add_parser("fleet", help="Watch multiple jobs concurrently.")
    fleet_parser.add_argument("--jobs", type=int, default=3, help="Number of concurrent jobs to watch.")

    args = parser.parse_args()

    if args.mode == "heal":
        from orchestrator import heal_loop
        heal_loop()
    elif args.mode == "predict":
        from predictive_orchestrator import heal_predictively
        heal_predictively()
    elif args.mode == "fleet":
        from fleet import heal_fleet
        heal_fleet(n_jobs=args.jobs)


if __name__ == "__main__":
    main()
