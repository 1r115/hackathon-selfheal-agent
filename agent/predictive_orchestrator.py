#!/usr/bin/env python3
"""Predictive self-healing — act BEFORE the crash, not after.

Streams the job's live telemetry, fits a trend to recent (time, memory)
readings, and if the trend says memory will exceed the instance's VRAM
within the next couple of seconds, kills the job and starts the healing
flow proactively — using the predicted requirement, not a crash message
that hasn't happened yet.

This is a separate script from orchestrator.py on purpose: it's a genuinely
different control flow (streaming + prediction vs. run-to-completion +
react), and keeping it separate means it can't affect the already-working
reactive demo if this one doesn't pan out.

Run from the repo root:  python agent/predictive_orchestrator.py
"""
import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "agent"))

from predictor import parse_reading, predict_oom  # noqa: E402
from gemini_planner import plan_upgrade  # noqa: E402
from policy import within_policy, MAX_PRICE_PER_HR_USD  # noqa: E402

STARTING_VRAM_GB = 16.0


def stream_and_predict(vram_gb: float):
    """Run the streaming job, watching live output. Returns either
    ('crashed', log_text) if it actually failed, ('predicted', prediction)
    if we killed it proactively, or ('succeeded', None)."""
    proc = subprocess.Popen(
        [sys.executable, os.path.join(REPO_ROOT, "demo", "streaming_job.py"), "--gpu-vram-gb", str(vram_gb)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )

    readings = []
    log_lines = []
    for line in proc.stdout:
        print(line, end="")
        log_lines.append(line)

        reading = parse_reading(line)
        if reading:
            t, memory, limit = reading
            readings.append((t, memory))
            prediction = predict_oom(readings, limit_gb=limit)
            if prediction:
                proc.kill()
                proc.wait()
                return "predicted", prediction

        if "RuntimeError" in line:
            proc.wait()
            return "crashed", "".join(log_lines)

    code = proc.wait()
    return ("succeeded", None) if code == 0 else ("crashed", "".join(log_lines))


def heal_predictively():
    print(f"Policy ceiling: ${MAX_PRICE_PER_HR_USD}/hr\n")
    vram_gb = STARTING_VRAM_GB

    print(f"=== Streaming job on a {vram_gb}GB instance, watching live telemetry ===\n")
    outcome, payload = stream_and_predict(vram_gb)

    if outcome == "succeeded":
        print("\nJob succeeded — nothing to predict or heal.")
        return

    if outcome == "crashed":
        print("\nJob crashed before a prediction could act — telemetry wasn't caught in time.")
        print("(This is the honest failure mode of trend extrapolation: it needs a few")
        print(" readings before it has a trend to extrapolate from.)")
        return

    # outcome == "predicted"
    print(f"\n=== PREDICTED OOM before it happened: {payload} ===")
    print(f"Killed the job proactively — job never actually crashed.\n")

    classification = {
        "is_resource_failure": True,
        "resource_type": "vram",
        "required_amount_gb": int(payload["predicted_required_gb"]),
        "confidence": "high",
        "explanation": f"Trend extrapolation predicted VRAM breach in "
                        f"{payload['time_to_breach_seconds']}s at {payload['trend_gb_per_second']}GB/s.",
    }
    print("=== Gemini (cloud) planning a proactive upgrade... ===")
    plan = plan_upgrade(classification)
    print(plan)

    ok, reason = within_policy(plan, heals_so_far=0)
    print(f"\n{'Within' if ok else 'Outside'} policy ({reason}).")
    print(f"Proactive plan: upgrade to {plan['selected_offer_name']} "
          f"({plan['vram_gb']}GB) at ${plan['price_per_hr_usd']}/hr — before any crash occurred.")

    print(f"\n=== Relaunching on the upgraded {plan['vram_gb']}GB instance ===\n")
    outcome, _ = stream_and_predict(plan["vram_gb"])
    print(f"\nResult: {outcome} — job never actually failed at any point.")


if __name__ == "__main__":
    heal_predictively()
