"""Incident memory — "remember what worked last time."

A human who's hit the same failure before doesn't re-derive the fix from
scratch; they remember. This keeps a small local log of failure signature ->
plan that worked, so a repeat failure gets fixed instantly without another
round trip to Gemini.
"""
import json
import os
import time

MEMORY_PATH = os.path.join(os.path.dirname(__file__), "incident_memory.json")


def signature_for(classification: dict) -> str:
    """A stable fingerprint for 'this kind of failure', not the exact log text."""
    resource_type = classification.get("resource_type", "unknown")
    amount = classification.get("required_amount_gb") or 0
    # bucket to the nearest 10GB so near-identical failures still match
    bucket = int(round(float(amount) / 10.0)) * 10
    return f"{resource_type}:{bucket}gb"


def _load() -> dict:
    if not os.path.exists(MEMORY_PATH):
        return {}
    with open(MEMORY_PATH) as f:
        return json.load(f)


def lookup(signature: str) -> dict | None:
    memory = _load()
    entry = memory.get(signature)
    return entry["plan"] if entry else None


def remember(signature: str, plan: dict) -> None:
    memory = _load()
    memory[signature] = {"plan": plan, "learned_at": time.time()}
    with open(MEMORY_PATH, "w") as f:
        json.dump(memory, f, indent=2)


if __name__ == "__main__":
    sig = signature_for({"resource_type": "vram", "required_amount_gb": 42})
    print("signature:", sig)
    print("known before:", lookup(sig))
    remember(sig, {"selected_offer_name": "H100 80GB PCIe", "price_per_hr_usd": 2.79, "vram_gb": 80})
    print("known after:", lookup(sig))
