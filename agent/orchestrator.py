#!/usr/bin/env python3
"""Self-healing compute agent — long-running orchestration loop.

    run job -> fails -> Gemma (local) classifies the failure
            -> low confidence? -> Gemini (cloud) gives a second opinion
            -> seen this exact failure before? -> reuse the known fix instantly
            -> otherwise -> Gemini (cloud) plans an upgrade using real RunPod pricing
            -> within policy? -> auto-upgrade and rerun, no prompt
            -> outside policy? -> push a phone approval request, fall back to terminal
            -> job now succeeds -> remember the fix, stream an incident postmortem

The agent doesn't ask permission per action — it operates autonomously
inside a budget/rate-limit a human approved once, up front (agent/policy.py).
That's the same shape as any real autoscaler: bounded autonomy, not a
per-decision checkpoint, and not unbounded spending either.

Run from the repo root:  python agent/orchestrator.py
"""
import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "agent"))

from prefilter import classify_fast  # noqa: E402
from gemma_classifier import classify_failure  # noqa: E402
from gemini_planner import plan_upgrade, classify_with_gemini, stream_postmortem  # noqa: E402
from policy import within_policy, MAX_PRICE_PER_HR_USD, MAX_AUTO_HEALS_PER_JOB  # noqa: E402
from notifier import send_approval_request, wait_for_phone_approval  # noqa: E402
from memory import signature_for, lookup, remember  # noqa: E402

STARTING_VRAM_GB = 16


def run_job(vram_gb: int) -> tuple[int, str]:
    result = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "demo", "train_job.py"), "--gpu-vram-gb", str(vram_gb)],
        capture_output=True, text=True,
    )
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    return result.returncode, (result.stdout + "\n" + result.stderr)


def heal_loop():
    print(f"Policy: auto-heal up to {MAX_AUTO_HEALS_PER_JOB}x, ceiling ${MAX_PRICE_PER_HR_USD}/hr\n")

    vram_gb = STARTING_VRAM_GB
    heals_so_far = 0
    # carried across iterations so a later successful attempt can credit the fix that caused it
    last_signature, last_classification, last_plan = None, None, None

    while True:
        attempt = heals_so_far + 1
        print(f"=== Attempt {attempt}: running job on a {vram_gb}GB instance ===\n")
        code, log = run_job(vram_gb)

        if code == 0:
            if attempt == 1:
                print("\nJob succeeded on the first try — nothing to heal.")
                return
            remember(last_signature, last_plan)
            print(f"\nHealed after {heals_so_far} auto-upgrade(s) — remembered for next time "
                  f"(signature: {last_signature}).")
            print("\n--- Incident postmortem (Gemini, streamed live) ---\n")
            stream_postmortem(last_classification, last_plan)
            return

        classification = classify_fast(log)
        if classification:
            print("\n=== Classical pre-filter recognized this instantly (no LLM call) ===")
            print(classification)
        else:
            print("\n=== Job failed. Gemma (local) triaging... ===")
            classification = classify_failure(log)
            print(classification)

            if classification.get("confidence") != "high":
                print("\nGemma isn't confident — escalating to Gemini for a second opinion...")
                classification = classify_with_gemini(log)
                print(classification)

        if not classification.get("is_resource_failure"):
            print("\nNot a resource problem — a bigger GPU won't fix it. Stopping.")
            return

        signature = signature_for(classification)
        remembered_plan = lookup(signature)
        if remembered_plan:
            print(f"\n=== Recognized this failure before (signature: {signature}) — "
                  f"reusing known fix, skipping Gemini ===")
            plan = remembered_plan
        else:
            print("\n=== Resource failure confirmed. Gemini (cloud) planning an upgrade... ===")
            plan = plan_upgrade(classification)
            print(plan)

        print("\n--- Proposed plan ---")
        print(f"  Upgrade to: {plan['selected_offer_name']} ({plan['vram_gb']}GB VRAM)")
        print(f"  Price:      ${plan['price_per_hr_usd']}/hr")
        print(f"  Why:        {plan['reasoning']}")

        ok, reason = within_policy(plan, heals_so_far)
        if ok:
            print(f"\nWithin policy ({reason}) — auto-upgrading, no prompt.")
        else:
            print(f"\nOutside policy ({reason}) — requesting human approval.")
            since = time.time()
            send_approval_request(plan, reason)
            phone_result = wait_for_phone_approval(since_epoch=since)
            if phone_result is True:
                print("[notifier] Approved from phone.")
            else:
                if phone_result is None:
                    print("[notifier] No phone response in time — falling back to terminal.")
                answer = input("Approve this upgrade anyway? [y/N] ").strip().lower()
                if answer != "y":
                    print("Not approved. Stopping without spending anything.")
                    return

        last_signature, last_classification, last_plan = signature, classification, plan
        vram_gb = plan["vram_gb"]
        heals_so_far += 1
        print()


if __name__ == "__main__":
    heal_loop()
