"""Parametric synthetic hand landmarks + human-movement models.

Used by the unit tests and the simulation studies to drive the *real*
interaction code (``touchless.hand``) with controlled inputs: hand position,
size (distance to camera), pinch aperture, pose and tracking noise.
"""
from __future__ import annotations

import numpy as np

# Canonical right hand, wrist at origin, fingers pointing up (image y grows down).
_TEMPLATE = np.array([
    (0.00, 0.00),                                                    # 0 wrist
    (-0.35, -0.15), (-0.60, -0.35), (-0.75, -0.60), (-0.85, -0.85),  # 1-4 thumb
    (-0.30, -0.95), (-0.33, -1.35), (-0.35, -1.60), (-0.36, -1.85),  # 5-8 index
    (-0.05, -1.00), (-0.05, -1.45), (-0.05, -1.72), (-0.05, -1.98),  # 9-12 middle
    (0.18, -0.95), (0.20, -1.35), (0.21, -1.58), (0.22, -1.80),      # 13-16 ring
    (0.38, -0.85), (0.42, -1.15), (0.44, -1.33), (0.46, -1.50),      # 17-20 pinky
])
_PALM_IDS = [0, 5, 9, 13, 17]
_FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}


def _palm_scale(t):
    d = lambda a, b: np.linalg.norm(t[a] - t[b])
    return (d(0, 5) + d(0, 17) + d(5, 17) + d(0, 9)) / 4.0


TEMPLATE_SCALE = _palm_scale(_TEMPLATE)


def make_hand(palm=(0.5, 0.5), size=0.12, pinch=1.0, pose="open", middle_pinch=None, rng=None, noise=0.0):
    """Return (21, 3) landmarks in normalised image coordinates.

    palm   : desired palm centre (mean of wrist + 4 MCPs)
    size   : palm size in image units (bigger = closer to the camera)
    pinch  : thumb-index distance / palm size (~1 open, < 0.2 pinched)
    pose   : "open" | "fist" | "two" | "point"
    middle_pinch : if given, thumb-middle distance / palm size (thumb goes to middle finger)
    noise  : std of i.i.d. Gaussian landmark noise (image units)
    """
    t = _TEMPLATE.copy()
    folded = {"open": [], "fist": ["index", "middle", "ring", "pinky"],
              "two": ["ring", "pinky"], "point": ["middle", "ring", "pinky"]}[pose]
    for name in folded:
        mcp, pip, dip, tip = _FINGERS[name]
        base = t[mcp]
        t[pip] = base + (0.0, -0.20)
        t[dip] = base + (0.05, -0.05)
        t[tip] = base + (0.05, 0.12)
    ps = TEMPLATE_SCALE
    if middle_pinch is not None:
        tip = t[12]
        t[4] = tip + np.array([-0.6, 0.8]) * middle_pinch * ps
    else:
        tip = t[8]
        t[4] = tip + np.array([-0.6, 0.8]) * pinch * ps
    t[3] = (t[2] + t[4]) / 2.0
    k = size / ps
    pts = t * k
    pts += np.asarray(palm) - pts[_PALM_IDS].mean(axis=0)
    out = np.zeros((21, 3))
    out[:, :2] = pts
    if noise > 0:
        rng = rng or np.random.default_rng()
        out[:, :2] += rng.normal(0, noise, size=(21, 2))
    return out


def minimum_jerk(p0, p1, T, t):
    """Flash & Hogan (1985) minimum-jerk reaching trajectory."""
    tau = np.clip(t / T, 0.0, 1.0)
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    return np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * s


def fitts_mt(A, W, a=0.25, b=0.18):
    """Movement time from Fitts' law (Shannon formulation), seconds."""
    return a + b * np.log2(A / W + 1.0)
