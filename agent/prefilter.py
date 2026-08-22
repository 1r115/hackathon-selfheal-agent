"""Load the trained classical pre-filter and use it to skip the LLM cascade
for obvious cases.

If confident, returns a classification dict in the same shape Gemma/Gemini
produce, so the orchestrator can't tell the difference. If not confident,
returns None and the orchestrator falls through to Gemma as normal.
"""
import os
import re

import joblib

MODEL_PATH = os.path.join(os.path.dirname(__file__), "prefilter_model.joblib")
CONFIDENCE_THRESHOLD = 0.75

_ALLOCATE_PATTERN = re.compile(r"allocate ([\d.]+)\s*Gi?B", re.IGNORECASE)
_model = None


def _get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def classify_fast(log_text: str) -> dict | None:
    model = _get_model()
    tail = log_text.strip()[-500:]  # classical model only needs the error line, not the whole log
    pred = model.predict([tail])[0]
    confidence = model.predict_proba([tail])[0][pred]

    if confidence < CONFIDENCE_THRESHOLD:
        return None  # not confident enough — let the LLM cascade handle it

    if pred == 0:
        return {
            "is_resource_failure": False,
            "resource_type": "none",
            "required_amount_gb": None,
            "confidence": "high",
            "explanation": f"Classical pre-filter (p={confidence:.2f}): doesn't look like a resource failure.",
        }

    match = _ALLOCATE_PATTERN.search(tail)
    required_gb = int(float(match.group(1))) if match else None
    if required_gb is None:
        return None  # confident it's a resource failure but can't extract an amount — hand off to Gemma

    return {
        "is_resource_failure": True,
        "resource_type": "vram",
        "required_amount_gb": required_gb,
        "confidence": "high",
        "explanation": f"Classical pre-filter (p={confidence:.2f}): lexically matches known OOM patterns.",
    }


if __name__ == "__main__":
    print(classify_fast("RuntimeError: CUDA out of memory. Tried to allocate 26.00 GiB."))
    print(classify_fast("KeyError: 'batch_size' not found"))
