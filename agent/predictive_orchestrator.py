#!/usr/bin/env python3
"""Predictive self-healing — act BEFORE the crash when possible, react to it
when prediction misses. One continuous loop, not two separate strategies.

Streams the job's live telemetry and fits a trend to recent readings. If the
trend says VRAM will be exceeded soon, kills the job proactively. If the
trend doesn't catch it in time and the job actually crashes, falls back to
the same reactive diagnosis cascade the CLI's `heal` mode uses - prediction
never being a dead end that just gives up. Either way, once healed, the loop
keeps watching on the upgraded resource instead of stopping.

Run from the repo root:  python agent/predictive_orchestrator.py
"""
import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "agent"))

from predictor import parse_reading, predict_oom  # noqa: E402
from prefilter import classify_fast  # noqa: E402
from gemma_classifier import classify_failure  # noqa: E402
from gemini_planner import plan_upgrade, classify_with_gemini  # noqa: E402
from policy import within_policy, MAX_PRICE_PER_HR_USD, MAX_AUTO_HEALS_PER_JOB  # noqa: E402
from memory import signature_for, lookup, remember  # noqa: E402
from notifier import send_approval_request, wait_for_phone_approval  # noqa: E402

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


def classify_reactively(log_text: str) -> dict:
    """Same cascade the CLI's `heal` mode uses: classical pre-filter first,
    Gemma if not confident, Gemini as a second opinion if Gemma isn't either."""
    classification = classify_fast(log_text)
    if classification:
        return classification
    classification = classify_failure(log_text)
    if classification.get("confidence") != "high":
        classification = classify_with_gemini(log_text)
    return classification


def heal_predictively():
    print(f"Policy: auto-heal up to {MAX_AUTO_HEALS_PER_JOB}x, ceiling ${MAX_PRICE_PER_HR_USD}/hr\n")
    vram_gb = STARTING_VRAM_GB
    heals_so_far = 0

    while True:
        attempt = heals_so_far + 1
        print(f"=== Attempt {attempt}: watching on a {vram_gb}GB instance ===\n")
        outcome, payload = stream_and_predict(vram_gb)

        if outcome == "succeeded":
            verdict = "no healing needed" if attempt == 1 else f"healed after {heals_so_far} upgrade(s)"
            print(f"\nJob succeeded - {verdict}.")
            return

        if outcome == "predicted":
            print(f"\n=== Predicted OOM before it happened: {payload} ===")
            print("Killed the job proactively - it never actually crashed.\n")
            classification = {
                "is_resource_failure": True,
                "resource_type": "vram",
                "required_amount_gb": int(payload["predicted_required_gb"]),
                "confidence": "high",
                "explanation": f"Trend extrapolation predicted VRAM breach in "
                                f"{payload['time_to_breach_seconds']}s at {payload['trend_gb_per_second']}GB/s.",
            }
        else:  # outcome == "crashed": prediction didn't catch it in time - react to the real crash instead
            print("\n=== Prediction didn't catch it in time - job actually crashed. Reacting to it. ===")
            classification = classify_reactively(payload)
            print(classification)
            if not classification.get("is_resource_failure"):
                print("\nNot a resource problem - a bigger GPU won't fix it. Stopping.")
                return

        signature = signature_for(classification)
        remembered_plan = lookup(signature)
        if remembered_plan:
            print(f"\nRecognized this failure before (signature: {signature}) - reusing known fix.")
            plan = remembered_plan
        else:
            print("\nGemini (cloud) planning a fix...")
            plan = plan_upgrade(classification)
            print(plan)

        print(f"  Upgrade to: {plan['selected_offer_name']} ({plan['vram_gb']}GB VRAM) "
              f"at ${plan['price_per_hr_usd']}/hr")

        ok, reason = within_policy(plan, heals_so_far)
        if ok:
            print(f"Within policy ({reason}) - auto-upgrading, no prompt.")
        else:
            print(f"Outside policy ({reason}) - requesting human approval.")
            since = time.time()
            send_approval_request(plan, reason)
            phone_result = wait_for_phone_approval(since_epoch=since)
            if phone_result is True:
                print("[notifier] Approved from phone.")
            else:
                if phone_result is None:
                    print("[notifier] No phone response in time - falling back to terminal.")
                answer = input("Approve this upgrade anyway? [y/N] ").strip().lower()
                if answer != "y":
                    print("Not approved. Stopping without spending anything.")
                    return

        remember(signature, plan)
        vram_gb = plan["vram_gb"]
        heals_so_far += 1
        print()


if __name__ == "__main__":
    heal_predictively()
