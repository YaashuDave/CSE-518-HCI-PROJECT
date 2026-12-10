"""Standard HCI evaluation metrics.

* Fitts' law / ISO 9241-411 effective throughput (Soukoreff & MacKenzie, 2004)
* System Usability Scale (Brooke, 1996)
* NASA Task Load Index, raw / unweighted (Hart, 2006)
"""
from __future__ import annotations

import math

import numpy as np

# -------------------------------------------------------------------- Fitts


def projected_error(start, target, click) -> float:
    """Signed distance of the click from the target centre, projected onto
    the task axis (start -> target). Positive = overshoot."""
    start, target, click = (np.asarray(v, dtype=float) for v in (start, target, click))
    axis = target - start
    n = np.linalg.norm(axis)
    if n == 0:
        return 0.0
    return float((click - target) @ (axis / n))


def effective_amplitude(start, target, click) -> float:
    start, target = np.asarray(start, float), np.asarray(target, float)
    return float(np.linalg.norm(target - start) + projected_error(start, target, click))


def throughput(trials) -> dict:
    """Effective throughput for one condition (one A x W sequence).

    ``trials``: iterable of dicts with keys ``start``, ``target``, ``click``
    (x, y tuples) and ``mt`` (movement time, seconds).
    Returns dict with ``TP`` (bits/s), ``IDe``, ``We``, ``Ae``, ``MT``.
    """
    trials = list(trials)
    if len(trials) < 2:
        raise ValueError("need at least two trials")
    dx = np.array([projected_error(t["start"], t["target"], t["click"]) for t in trials])
    ae = np.array([effective_amplitude(t["start"], t["target"], t["click"]) for t in trials])
    mt = np.array([t["mt"] for t in trials], dtype=float)
    we = 4.133 * float(np.std(dx, ddof=1))
    a_e = float(np.mean(ae))
    ide = math.log2(a_e / we + 1.0) if we > 0 else float("nan")
    m = float(np.mean(mt))
    return {"TP": ide / m, "IDe": ide, "We": we, "Ae": a_e, "MT": m, "n": len(trials)}


def nominal_id(A: float, W: float) -> float:
    return math.log2(A / W + 1.0)


def fitts_regression(ids, mts) -> dict:
    """Least-squares MT = a + b * ID. Returns a, b (s/bit) and R^2."""
    ids, mts = np.asarray(ids, float), np.asarray(mts, float)
    b, a = np.polyfit(ids, mts, 1)
    pred = a + b * ids
    ss_res = float(np.sum((mts - pred) ** 2))
    ss_tot = float(np.sum((mts - mts.mean()) ** 2))
    return {"a": float(a), "b": float(b), "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")}


def iso_target_order(n: int) -> list[int]:
    """ISO 9241-411 multi-directional sequence: successive targets lie
    (almost) opposite each other on the circle."""
    if n % 2 == 0:
        raise ValueError("use an odd number of targets")
    return [(i * (n + 1) // 2) % n for i in range(n + 1)]


def circle_targets(n: int, amplitude: float, centre) -> list[tuple[float, float]]:
    cx, cy = centre
    r = amplitude / 2.0
    return [(cx + r * math.sin(2 * math.pi * k / n), cy - r * math.cos(2 * math.pi * k / n)) for k in range(n)]


# ----------------------------------------------------------- questionnaires

SUS_ITEMS = [
    "I think that I would like to use this system frequently.",
    "I found the system unnecessarily complex.",
    "I thought the system was easy to use.",
    "I think that I would need the support of a technical person to be able to use this system.",
    "I found the various functions in this system were well integrated.",
    "I thought there was too much inconsistency in this system.",
    "I would imagine that most people would learn to use this system very quickly.",
    "I found the system very cumbersome to use.",
    "I felt very confident using the system.",
    "I needed to learn a lot of things before I could get going with this system.",
]

TLX_SCALES = [
    ("mental", "Mental demand", "How mentally demanding was the task?"),
    ("physical", "Physical demand", "How physically demanding was the task?"),
    ("temporal", "Temporal demand", "How hurried or rushed was the pace of the task?"),
    ("performance", "Performance", "How successful were you in accomplishing the task? (0 = perfect, 100 = failure)"),
    ("effort", "Effort", "How hard did you have to work to accomplish your level of performance?"),
    ("frustration", "Frustration", "How insecure, discouraged, irritated, stressed and annoyed were you?"),
]

# Project-specific 7-point items covering the dimensions named in the proposal.
LIKERT_ITEMS = [
    ("ease", "The technique was easy to use."),
    ("accuracy", "I could select targets accurately."),
    ("responsiveness", "The cursor responded quickly to my movements."),
    ("control", "I felt in control of the cursor at all times."),
    ("clarity", "It was always clear which input mode was active and what would happen next."),
    ("fatigue", "The technique was physically comfortable (no arm or eye fatigue)."),
]


def sus_score(responses) -> float:
    """``responses``: 10 answers on a 1..5 scale, in questionnaire order."""
    r = list(responses)
    if len(r) != 10 or any(not 1 <= v <= 5 for v in r):
        raise ValueError("SUS needs 10 responses in 1..5")
    total = sum((v - 1) if i % 2 == 0 else (5 - v) for i, v in enumerate(r))
    return total * 2.5


def sus_grade(score: float) -> str:
    """Adjective rating (Bangor, Kortum & Miller, 2009)."""
    for limit, label in ((85.6, "Excellent"), (72.6, "Good"), (52.0, "OK"), (25.0, "Poor")):
        if score >= limit:
            return label
    return "Worst imaginable"


def raw_tlx(scales: dict) -> float:
    vals = [float(scales[k]) for k, _, _ in TLX_SCALES]
    if any(not 0 <= v <= 100 for v in vals):
        raise ValueError("TLX ratings must be in 0..100")
    return float(np.mean(vals))
