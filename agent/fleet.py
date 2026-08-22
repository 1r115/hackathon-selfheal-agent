"""Watch a fleet of jobs concurrently, not one at a time.

A separate entry point from orchestrator.py on purpose — it reuses the same
building blocks (classify, plan, policy, memory) but runs several
independent heal-loops in parallel via threads, one per job. Real
concurrency, not a simulation: each thread makes its own Gemma/Gemini/RunPod
calls and writes to the same SQLite incident memory, which is exactly what
the earlier concurrent-writer stress test on memory.py was proving out for.

Threads, not asyncio: everything underneath (subprocess calls, HTTP requests
to Gemini/RunPod/ntfy) is synchronous. Rewriting that to async would be a
much bigger change for the same practical result — threads give real
concurrency here without touching any of the already-working reactive or
predictive orchestrators.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "agent"))

from prefilter import classify_fast  # noqa: E402
from gemma_classifier import classify_failure  # noqa: E402
from gemini_planner import plan_upgrade, classify_with_gemini  # noqa: E402
from policy import within_policy  # noqa: E402
from memory import signature_for, lookup, remember  # noqa: E402

STARTING_VRAM_GB = 16


def _run_job(vram_gb: int) -> tuple[int, str]:
    result = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "demo", "train_job.py"), "--gpu-vram-gb", str(vram_gb)],
        capture_output=True, text=True,
    )
    return result.returncode, (result.stdout + "\n" + result.stderr)


def heal_one(job_id: str) -> str:
    """Same shape as orchestrator.heal_loop, but prefixed output and no
    interactive/phone-approval path — a fleet run assumes everything stays
    within policy; anything that would need human approval is reported,
    not blocked on, so one job can't stall the whole fleet."""
    tag = f"[{job_id}]"
    vram_gb = STARTING_VRAM_GB
    heals_so_far = 0

    while True:
        code, log = _run_job(vram_gb)
        if code == 0:
            verdict = "no healing needed" if heals_so_far == 0 else f"healed after {heals_so_far} upgrade(s)"
            print(f"{tag} succeeded — {verdict}")
            return "succeeded"

        classification = classify_fast(log)
        if not classification:
            classification = classify_failure(log)
            if classification.get("confidence") != "high":
                classification = classify_with_gemini(log)

        if not classification.get("is_resource_failure"):
            print(f"{tag} failed for a non-resource reason — stopping")
            return "non_resource_failure"

        signature = signature_for(classification)
        plan = lookup(signature)
        source = "memory"
        if not plan:
            plan = plan_upgrade(classification)
            source = "Gemini"

        ok, reason = within_policy(plan, heals_so_far)
        if not ok:
            print(f"{tag} needs approval outside policy ({reason}) — flagging, not blocking the fleet")
            return "needs_human_approval"

        print(f"{tag} upgrading to {plan['selected_offer_name']} (${plan['price_per_hr_usd']}/hr, via {source})")
        vram_gb = plan["vram_gb"]
        heals_so_far += 1
        remember(signature, plan)


def heal_fleet(n_jobs: int) -> None:
    print(f"Watching {n_jobs} jobs concurrently...\n")
    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        futures = {pool.submit(heal_one, f"job-{i+1}"): f"job-{i+1}" for i in range(n_jobs)}
        results = {}
        for future in as_completed(futures):
            job_id = futures[future]
            results[job_id] = future.result()

    print(f"\n=== Fleet summary ===")
    for job_id in sorted(results):
        print(f"  {job_id}: {results[job_id]}")


if __name__ == "__main__":
    heal_fleet(n_jobs=3)
