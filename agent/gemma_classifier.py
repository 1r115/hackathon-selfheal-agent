"""Local, edge-side failure classification using Gemma 4 via Ollama.

Runs on the same machine as the job. Looks at raw stdout/stderr from a failed
run and decides, fast and locally, whether this looks like a resource
(VRAM/GPU) inadequacy problem worth escalating to the cloud-side planner —
or just an ordinary code bug that no amount of extra hardware will fix.
"""
import json
import re

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "gemma4:e2b"

PROMPT_TEMPLATE = """You are a local log-triage assistant running on the same \
machine as a failed job. Read the job output below and decide whether the \
failure is caused by insufficient GPU resources (VRAM, GPU count) as \
opposed to an ordinary software bug.

Respond with ONLY a JSON object, no other text, matching exactly this shape:
{{
  "is_resource_failure": true or false,
  "resource_type": "vram" or "gpu_count" or "none",
  "required_amount_gb": integer or null,
  "confidence": "low" or "medium" or "high",
  "explanation": "one short sentence"
}}

Job output:
---
{log_text}
---
JSON:"""


def classify_failure(log_text: str) -> dict:
    prompt = PROMPT_TEMPLATE.format(log_text=log_text.strip()[-4000:])
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
        },
        timeout=60,
    )
    response.raise_for_status()
    raw = response.json().get("response", "")
    return _parse_json(raw)


def _parse_json(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise ValueError(f"Gemma did not return parseable JSON: {raw!r}")


if __name__ == "__main__":
    sample = (
        "RuntimeError: CUDA out of memory. Tried to allocate 26.00 GiB. "
        "GPU has a total capacity of 16.00 GiB of which 0.31 GiB is free."
    )
    print(json.dumps(classify_failure(sample), indent=2))
