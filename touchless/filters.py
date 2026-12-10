"""Signal filters for noisy tracking data.

``OneEuroFilter`` implements the 1-Euro filter (Casiez, Roussel & Vogel,
"1-Euro Filter: A Simple Speed-based Low-pass Filter for Noisy Input in
Interactive Systems", CHI 2012). It adapts its cutoff frequency to the
signal's speed: heavy smoothing while the hand is (nearly) still -> low
jitter for precise selection, light smoothing during fast movement -> low lag.

``ExponentialSmoother`` reproduces the fixed-alpha smoothing of the legacy
prototype and is kept only as an evaluation baseline.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Vector 1-Euro filter. Works on scalars or numpy arrays of any shape.

    The adaptive cutoff is driven by the *magnitude* of the (smoothed)
    velocity vector, so x and y are filtered consistently.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("cutoff frequencies must be positive")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    def reset(self, x=None, t: float | None = None) -> None:
        self._x = None if x is None else np.asarray(x, dtype=float).copy()
        self._dx = None if x is None else np.zeros_like(self._x)
        self._t = t

    @property
    def value(self):
        return None if self._x is None else self._x.copy()

    def __call__(self, x, t: float):
        x = np.asarray(x, dtype=float)
        if self._x is None or self._t is None:
            self.reset(x, t)
            return x.copy()
        dt = t - self._t
        if dt <= 0:                      # duplicate / out-of-order timestamp
            return self._x.copy()
        dx = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1.0 - a_d) * self._dx
        speed = float(np.linalg.norm(self._dx))
        cutoff = self.min_cutoff + self.beta * speed
        a = _alpha(cutoff, dt)
        self._x = a * x + (1.0 - a) * self._x
        self._t = t
        return self._x.copy()


class ExponentialSmoother:
    """Fixed-alpha exponential smoothing (legacy baseline)."""

    def __init__(self, alpha: float = 0.2):
        self.alpha = float(alpha)
        self._x = None

    def reset(self, x=None, t=None) -> None:
        self._x = None if x is None else np.asarray(x, dtype=float).copy()

    def __call__(self, x, t: float = 0.0):
        x = np.asarray(x, dtype=float)
        if self._x is None:
            # The legacy code started from (0, 0); we start from the first
            # sample to keep the baseline fair.
            self._x = x.copy()
        else:
            self._x = self._x + (x - self._x) * self.alpha
        return self._x.copy()


class PassThrough:
    """No filtering (raw tracker output) - evaluation baseline."""

    def reset(self, x=None, t=None) -> None:
        pass

    def __call__(self, x, t: float = 0.0):
        return np.asarray(x, dtype=float).copy()


class FixationFilter:
    """Gaze stabiliser based on fixations (dispersion / I-DT family).

    Eyes do not glide: they rest (fixations) and jump (saccades). Webcam iris
    estimates are noisy, so following every sample makes the cursor flicker.
    Instead:

    * a short running median removes single-frame spikes;
    * while samples stay inside an ellipse (``radius`` = (rx, ry)) around the
      current fixation, the output is the *mean* of that fixation's samples, so
      noise averages out and the cursor holds still;
    * ``confirm`` consecutive samples outside the ellipse mark a saccade and the
      output jumps to the new location.

    The ellipse is taller than wide because webcam *vertical* gaze is much
    weaker (the eyelid covers the iris): in live recordings the vertical iris
    signal changed only ~2x its noise across the whole screen height, versus
    clean steps horizontally. Units are normalised screen coordinates.
    """

    def __init__(self, radius=(0.05, 0.30), confirm: int = 3, window: int = 60, median: int = 5):
        r = np.broadcast_to(np.asarray(radius, dtype=float), (2,))
        self._scale = 1.0 / r                     # work in units where the ellipse is a unit circle
        self.confirm, self.window = confirm, window
        self._med = deque(maxlen=max(1, median))
        self.reset()

    def reset(self, x=None, t=None) -> None:
        self._med.clear()
        self._buf = deque(maxlen=self.window)
        self._out = []
        self.anchor = None
        if x is not None:
            x = np.asarray(x, dtype=float) * self._scale
            self._buf.append(x)
            self.anchor = x.copy()

    def __call__(self, x, t: float = 0.0):
        self._med.append(np.asarray(x, dtype=float) * self._scale)
        p = np.median(np.stack(self._med), axis=0)
        if self.anchor is None:
            self._buf.append(p)
            self.anchor = p.copy()
        elif np.linalg.norm(p - self.anchor) <= 1.0:
            self._buf.append(p)
            self._out = []
            self.anchor = np.mean(np.stack(self._buf), axis=0)
        else:
            self._out.append(p)
            if len(self._out) >= self.confirm:          # saccade: start a new fixation
                self._buf = deque(self._out, maxlen=self.window)
                self.anchor = np.mean(np.stack(self._buf), axis=0)
                self._out = []
        return self.anchor / self._scale
