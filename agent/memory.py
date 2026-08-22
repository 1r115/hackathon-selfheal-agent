"""Incident memory — "remember what worked last time."

A human who's hit the same failure before doesn't re-derive the fix from
scratch; they remember. This keeps a small log of failure signature -> plan
that worked, so a repeat failure gets fixed instantly without another round
trip to Gemini.

Backed by SQLite rather than a single JSON file specifically so multiple
jobs/processes can read and write concurrently without racing each other —
SQLite serializes writes itself, so this is safe under concurrent access in
a way a plain read-modify-write JSON file is not. Public functions
(signature_for/lookup/remember) are unchanged, so nothing else in the agent
needed to change for this swap.
"""
import json
import os
import sqlite3
import time

DB_PATH = os.path.join(os.path.dirname(__file__), "incident_memory.db")


def _connect() -> sqlite3.Connection:
    # busy_timeout makes concurrent writers wait for the lock instead of
    # failing immediately — the actual concurrency-safety mechanism here.
    conn = sqlite3.connect(DB_PATH, timeout=5.0)
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS incidents ("
        "  signature TEXT PRIMARY KEY,"
        "  plan_json TEXT NOT NULL,"
        "  learned_at REAL NOT NULL"
        ")"
    )
    return conn


def signature_for(classification: dict) -> str:
    """A stable fingerprint for 'this kind of failure', not the exact log text."""
    resource_type = classification.get("resource_type", "unknown")
    amount = classification.get("required_amount_gb") or 0
    # bucket to the nearest 10GB so near-identical failures still match
    bucket = int(round(float(amount) / 10.0)) * 10
    return f"{resource_type}:{bucket}gb"


def lookup(signature: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT plan_json FROM incidents WHERE signature = ?", (signature,)
        ).fetchone()
    return json.loads(row[0]) if row else None


def remember(signature: str, plan: dict) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO incidents (signature, plan_json, learned_at) VALUES (?, ?, ?) "
            "ON CONFLICT(signature) DO UPDATE SET plan_json = excluded.plan_json, "
            "learned_at = excluded.learned_at",
            (signature, json.dumps(plan), time.time()),
        )


if __name__ == "__main__":
    sig = signature_for({"resource_type": "vram", "required_amount_gb": 42})
    print("signature:", sig)
    print("known before:", lookup(sig))
    remember(sig, {"selected_offer_name": "H100 80GB PCIe", "price_per_hr_usd": 2.79, "vram_gb": 80})
    print("known after:", lookup(sig))
