"""Predictive diagnostics — watch live telemetry, extrapolate the trend, act
before the crash instead of after it.

Parses lines like "[stream_job] t=2.0s memory=10.00GB/16.0GB" as they
stream, fits a simple linear trend to the last few (time, memory) readings,
and extrapolates whether/when memory will exceed the instance's limit. This
is genuine (if simple) predictive statistics, not just a keyword rule — it's
watching a trend, not reading a final error message.
"""
import re

import numpy as np

LINE_PATTERN = re.compile(r"t=([\d.]+)s memory=([\d.]+)GB/([\d.]+)GB")

MIN_READINGS_BEFORE_PREDICTING = 3
LOOKAHEAD_SECONDS = 1.0  # predict a failure this many seconds before it would happen


def parse_reading(line: str) -> tuple[float, float, float] | None:
    match = LINE_PATTERN.search(line)
    if not match:
        return None
    t, memory, limit = match.groups()
    return float(t), float(memory), float(limit)


def predict_oom(readings: list[tuple[float, float]], limit_gb: float) -> dict | None:
    """Given (time, memory) readings so far, extrapolate a linear trend.

    Returns a prediction dict if it looks like memory will exceed the limit
    within LOOKAHEAD_SECONDS, else None (not enough signal yet, or trending
    fine).
    """
    if len(readings) < MIN_READINGS_BEFORE_PREDICTING:
        return None

    times = np.array([t for t, _ in readings])
    mem = np.array([m for _, m in readings])

    # simple linear fit: memory(t) = slope * t + intercept
    slope, intercept = np.polyfit(times, mem, 1)
    if slope <= 0:
        return None  # not climbing, no reason to predict a failure

    predicted_breach_t = (limit_gb - intercept) / slope
    now = times[-1]
    time_to_breach = predicted_breach_t - now
    if time_to_breach < 0 or time_to_breach > LOOKAHEAD_SECONDS:
        return None  # already past (shouldn't happen) or too far out to act on yet

    predicted_peak_needed = slope * (now + LOOKAHEAD_SECONDS * 2) + intercept

    return {
        "predicted": True,
        "time_to_breach_seconds": round(float(time_to_breach), 2),
        "predicted_required_gb": round(float(predicted_peak_needed), 1),
        "trend_gb_per_second": round(float(slope), 2),
    }


if __name__ == "__main__":
    # Fabricated readings mimicking a job climbing toward a 16GB limit
    sample = [(0.5, 2.5), (1.0, 5.0), (1.5, 7.5)]
    print(predict_oom(sample, limit_gb=16.0))
