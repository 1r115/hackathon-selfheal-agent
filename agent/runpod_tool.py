"""Tool wrapper around RunPod's public GraphQL API for live GPU offers.

Used by the Gemini planner as a function-call target: given a VRAM
requirement, return real, currently-priced GPU options to upgrade to.

Falls back to a small static fixture if RUNPOD_API_KEY isn't set or the API
is unreachable, so the demo never hard-fails on network/key issues.
"""
import os

import requests

RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"

_QUERY = """
query GpuTypes {
  gpuTypes {
    id
    displayName
    memoryInGb
    secureCloud
    communityCloud
    lowestPrice(input: { gpuCount: 1 }) {
      uninterruptablePrice
    }
  }
}
"""

_FIXTURE_OFFERS = [
    {"id": "NVIDIA A100 80GB PCIe", "name": "A100 80GB PCIe", "vram_gb": 80, "price_per_hr_usd": 1.64},
    {"id": "NVIDIA H100 80GB PCIe", "name": "H100 80GB PCIe", "vram_gb": 80, "price_per_hr_usd": 2.79},
    {"id": "NVIDIA RTX A6000", "name": "RTX A6000", "vram_gb": 48, "price_per_hr_usd": 0.79},
    {"id": "NVIDIA L40", "name": "L40", "vram_gb": 48, "price_per_hr_usd": 0.99},
]


def list_gpu_offers(min_vram_gb: int = 0) -> list[dict]:
    """Return real (or fixture) GPU offers with at least min_vram_gb VRAM, cheapest first."""
    api_key = os.environ.get("RUNPOD_API_KEY", "").strip()
    offers = _fetch_live_offers(api_key) if api_key else None
    if offers is None:
        offers = _FIXTURE_OFFERS

    matching = [o for o in offers if o["vram_gb"] >= min_vram_gb]
    matching.sort(key=lambda o: o["price_per_hr_usd"])
    return matching


def _fetch_live_offers(api_key: str) -> list[dict] | None:
    try:
        resp = requests.post(
            f"{RUNPOD_GRAPHQL_URL}?api_key={api_key}",
            json={"query": _QUERY},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()["data"]["gpuTypes"]
    except Exception:
        return None

    offers = []
    for gpu in data:
        price = (gpu.get("lowestPrice") or {}).get("uninterruptablePrice")
        if price is None:
            continue
        offers.append({
            "id": gpu["id"],
            "name": gpu["displayName"],
            "vram_gb": gpu["memoryInGb"],
            "price_per_hr_usd": round(price, 4),
        })
    return offers or None


if __name__ == "__main__":
    import json
    print(json.dumps(list_gpu_offers(min_vram_gb=40), indent=2))
