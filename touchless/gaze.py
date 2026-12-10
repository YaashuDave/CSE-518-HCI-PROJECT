"""Gaze input: iris-based eye features, user calibration, blink and dwell
selection.

The legacy prototype used the dlib-based *GazeTracking* package: HOG face
detection + 68 landmarks + an intensity threshold to find the pupil. That
needed an external 100 MB model file, ran at a few frames per second and was
very sensitive to lighting. This module instead uses MediaPipe FaceMesh with
``refine_landmarks=True`` which directly provides sub-pixel iris centres
(landmarks 468-477) together with eyelid and eye-corner landmarks.

Pipeline per frame::

    face landmarks -> EyeFeatures (iris position in eye frame + head pose proxy)
                   -> GazeMapper  (2nd-order polynomial ridge regression,
                                   fitted by a 9-point calibration)
                   -> 1-Euro filter -> GazeController (blink / dwell selection)
"""
from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np

from .config import GazeConfig
from .filters import FixationFilter, OneEuroFilter
from .hand import Intent

# --- MediaPipe FaceMesh indices (subject's right eye appears on image left) --
R_OUTER, R_INNER, R_IRIS = 33, 133, 468
L_INNER, L_OUTER, L_IRIS = 362, 263, 473
R_EAR = (33, 160, 158, 133, 153, 144)     # p1..p6 for the eye aspect ratio
L_EAR = (362, 385, 387, 263, 373, 380)
NOSE_TIP = 1


def eye_aspect_ratio(pts) -> float:
    """Soukupova & Cech (2016) eye aspect ratio from 6 eye landmarks."""
    p1, p2, p3, p4, p5, p6 = (np.asarray(p, dtype=float) for p in pts)
    w = np.linalg.norm(p1 - p4)
    if w < 1e-9:
        return 0.0
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * w))


@dataclass
class EyeFeatures:
    vector: np.ndarray     # feature vector used by the gaze mapper
    ear: float             # mean eye aspect ratio (blink detection)
    iris_px: tuple         # iris centres (normalised image coords) for drawing

    @staticmethod
    def from_landmarks(lm, aspect: float = 1.0) -> "EyeFeatures":
        """``lm``: (478, 2|3) FaceMesh landmarks in normalised image coords;
        ``aspect`` = frame width / height (distances are aspect-corrected)."""
        raw = np.asarray(lm, dtype=float)[:, :2]
        lm = raw * np.array([aspect, 1.0])

        def eye(outer, inner, iris):
            a, b = lm[outer], lm[inner]
            # orient the eye axis left->right in the image for both eyes
            if a[0] > b[0]:
                a, b = b, a
            w = np.linalg.norm(b - a)
            u = (b - a) / max(w, 1e-9)
            n = np.array([-u[1], u[0]])            # perpendicular (points down)
            rel = lm[iris] - (a + b) / 2.0
            return float(rel @ u / w), float(rel @ n / w), w

        hr, vr, wr = eye(R_OUTER, R_INNER, R_IRIS)
        hl, vl, wl = eye(L_OUTER, L_INNER, L_IRIS)
        h, v = (hr + hl) / 2.0, (vr + vl) / 2.0

        # Head-pose proxies: nose tip relative to the eye-corner midpoint,
        # normalised by inter-ocular distance (yaw, pitch), plus face position.
        eyes_mid = (lm[R_OUTER] + lm[L_OUTER]) / 2.0
        iod = max(np.linalg.norm(lm[L_OUTER] - lm[R_OUTER]), 1e-9)
        yaw = (lm[NOSE_TIP][0] - eyes_mid[0]) / iod
        pitch = (lm[NOSE_TIP][1] - eyes_mid[1]) / iod

        ear = (eye_aspect_ratio(lm[list(R_EAR)]) + eye_aspect_ratio(lm[list(L_EAR)])) / 2.0
        vec = np.array([h, v, yaw, pitch, eyes_mid[0] / aspect, eyes_mid[1]])
        return EyeFeatures(vector=vec, ear=ear, iris_px=(tuple(raw[R_IRIS]), tuple(raw[L_IRIS])))


def _poly_terms(X: np.ndarray, degree: int = 1) -> np.ndarray:
    """Calibration model terms: linear in the two iris features only.

    Chosen on real webcam data (evaluation/live_check.py, 9 calibration + 9
    held-out validation points): a full quadratic over all 6 features fitted
    the calibration points to 65 px but missed new points by ~700 px (worse
    than always predicting the screen centre); adding head-pose features
    still gave ~550 px; iris-only linear gave ~340 px (~3-4 deg).
    """
    cols = [np.ones(len(X)), X[:, 0], X[:, 1]]
    if degree >= 2:
        cols += [X[:, 0] ** 2, X[:, 1] ** 2]
    return np.stack(cols, axis=1)


class GazeMapper:
    """Polynomial ridge regression from eye features to screen position."""

    def __init__(self, degree: int = 1, ridge_lambda: float = 2.0):
        self.degree = degree
        self.ridge_lambda = ridge_lambda
        self.mu = None
        self.sigma = None
        self.W = None
        self.fit_error = None          # mean training error (normalised units)

    @property
    def calibrated(self) -> bool:
        return self.W is not None

    def _design(self, X):
        Z = (np.atleast_2d(X) - self.mu) / self.sigma
        return _poly_terms(Z, self.degree)

    def fit(self, X, Y) -> float:
        X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
        if len(X) < 10:
            raise ValueError("not enough calibration samples")
        self.mu = X.mean(axis=0)
        self.sigma = X.std(axis=0) + 1e-9
        A = self._design(X)
        reg = self.ridge_lambda * np.eye(A.shape[1])
        reg[0, 0] = 0.0                      # do not penalise the intercept
        self.W = np.linalg.solve(A.T @ A + reg, A.T @ Y)
        self.fit_error = float(np.mean(np.linalg.norm(A @ self.W - Y, axis=1)))
        return self.fit_error

    def predict(self, x) -> np.ndarray:
        if not self.calibrated:
            # Uncalibrated fallback: a generic linear map of iris position.
            x = np.asarray(x, dtype=float)
            return np.clip(np.array([0.5 + (x[0]) * 6.0, 0.5 + (x[1] - 0.02) * 10.0]), 0, 1)
        return np.clip((self._design(x) @ self.W)[0], 0.0, 1.0)

    # -------------------------------------------------------------- persist
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"degree": self.degree, "ridge_lambda": self.ridge_lambda,
                       "mu": self.mu.tolist(), "sigma": self.sigma.tolist(),
                       "W": self.W.tolist(), "fit_error": self.fit_error}, fh)

    @classmethod
    def load(cls, path: str) -> "GazeMapper":
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        m = cls(d["degree"], d["ridge_lambda"])
        m.mu, m.sigma, m.W = np.array(d["mu"]), np.array(d["sigma"]), np.array(d["W"])
        m.fit_error = d.get("fit_error")
        # a calibration saved by an older model version has a different number of
        # terms: refuse it (the caller then starts uncalibrated) instead of crashing
        if m.W.shape[0] != m._design(m.mu).shape[1]:
            raise ValueError("calibration file was made by an incompatible model version")
        return m


class BlinkDetector:
    """EAR-based blink detector with a robust personal baseline and hysteresis.

    Live testing showed two failure modes of a naive adaptive baseline:
    face-mesh misfits briefly report impossible EAR values (> 1), which drag an
    averaging baseline up until normal open eyes look "closed" forever. Hence:

    * implausible samples (EAR outside 0..``max_plausible``) are ignored;
    * the baseline is a high percentile of the last few seconds of valid
      samples (robust to blinks and outliers, adapts in both directions);
    * a watchdog re-opens the detector if "closed" lasts longer than
      ``watchdog_s`` (no deliberate blink is that long; it was a glitch).
    """

    def __init__(self, closed_ratio: float = 0.62, open_ratio: float = 0.78, window: int = 150,
                 max_plausible: float = 0.45, watchdog_s: float = 4.0):
        self.closed_ratio, self.open_ratio = closed_ratio, open_ratio
        self.max_plausible, self.watchdog_s = max_plausible, watchdog_s
        self._window = deque(maxlen=window)
        self.reset()

    def reset(self) -> None:
        self._window.clear()
        self.baseline = None
        self.closed = False
        self.closed_since = None

    def update(self, ear: float, t: float):
        """Returns ``(is_closed, finished_blink_duration_or_None)``."""
        if ear is None or not np.isfinite(ear) or ear < 0 or ear > self.max_plausible:
            return self.closed, None                       # tracking glitch: keep the current state
        self._window.append(ear)
        if len(self._window) >= 10:
            self.baseline = float(np.percentile(self._window, 80))
        elif self.baseline is None or ear > self.baseline:
            self.baseline = ear
        finished = None
        if not self.closed:
            if ear < self.closed_ratio * self.baseline:
                self.closed, self.closed_since = True, t
        elif ear > self.open_ratio * self.baseline:
            self.closed = False
            finished = t - self.closed_since
        elif t - self.closed_since > self.watchdog_s:
            self.closed = False                            # stuck: recover without a click
            self._window.clear()
        return self.closed, finished

    def closed_for(self, t: float) -> float:
        return (t - self.closed_since) if self.closed and self.closed_since is not None else 0.0


class GazeController:
    """Turns eye features into cursor intents (pointing + selection)."""

    def __init__(self, cfg: GazeConfig, mapper: GazeMapper | None = None):
        self.cfg = cfg
        self.mapper = mapper or GazeMapper(ridge_lambda=cfg.ridge_lambda)
        if cfg.stabilizer == "fixation":
            self.filter = FixationFilter(cfg.fixation_radius, cfg.fixation_confirm, cfg.fixation_window)
        else:
            f = cfg.filter
            self.filter = OneEuroFilter(f.min_cutoff, f.beta, f.d_cutoff)
        self.blink = BlinkDetector(cfg.ear_closed_ratio, cfg.ear_open_ratio)
        self.history: deque = deque(maxlen=64)
        self.reset()

    def reset(self) -> None:
        self.filter.reset()
        self.blink.reset()
        self.history.clear()
        self.cursor = None
        self._dwell_anchor = None
        self._dwell_since = None
        self._refractory_until = 0.0
        self._frozen = None

    def _rollback(self, t: float):
        target = t - self.cfg.blink_rollback_s
        best = None
        for ht, hp in self.history:
            if ht <= target:
                best = hp
            else:
                break
        if best is None and self.history:
            best = self.history[0][1]
        return None if best is None else np.array(best)

    def update(self, feats: EyeFeatures, t: float) -> Intent:
        cfg = self.cfg
        intent = Intent(state="gaze")
        closed, finished = self.blink.update(feats.ear, t)

        if closed:
            # Eyes closing corrupt the iris estimate -> freeze at pre-blink point.
            if self._frozen is None:
                self._frozen = self._rollback(t)
                if self._frozen is None:
                    self._frozen = self.cursor
            intent.target = None if self._frozen is None else self._frozen.copy()
            if cfg.click == "blink":
                intent.state = "blink"
                intent.progress = min(1.0, self.blink.closed_for(t) / cfg.blink_click_min_s)
            return intent

        if finished is not None:
            if (cfg.click == "blink" and cfg.blink_click_min_s <= finished <= cfg.blink_click_max_s
                    and self._frozen is not None):
                intent.actions.append(("click", tuple(self._frozen)))
                intent.state = "blink-click"
            # re-seed the filter after the eyes re-open
            if self._frozen is not None:
                self.filter.reset(self._frozen, t)
            self._frozen = None
            intent.target = None if self.cursor is None else self.cursor.copy()
            return intent

        raw = self.mapper.predict(feats.vector)
        self.cursor = self.filter(raw, t)
        self.history.append((t, self.cursor.copy()))
        intent.target = self.cursor.copy()

        if cfg.click == "dwell":
            if t < self._refractory_until:
                self._dwell_anchor, self._dwell_since = self.cursor.copy(), t
            elif self._dwell_anchor is None or np.linalg.norm(self.cursor - self._dwell_anchor) > cfg.dwell_radius:
                self._dwell_anchor, self._dwell_since = self.cursor.copy(), t
            else:
                elapsed = t - self._dwell_since
                intent.progress = min(1.0, elapsed / cfg.dwell_time_s)
                intent.state = "dwell"
                if elapsed >= cfg.dwell_time_s:
                    intent.actions.append(("click", tuple(self._dwell_anchor)))
                    self._refractory_until = t + cfg.dwell_refractory_s
                    self._dwell_anchor, self._dwell_since = None, None
        return intent


class FaceTracker:
    """Thin wrapper around MediaPipe FaceMesh with iris refinement."""

    def __init__(self, cfg: GazeConfig):
        import mediapipe as mp
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )

    def process(self, rgb) -> np.ndarray | None:
        res = self._mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        return np.array([(p.x, p.y) for p in res.multi_face_landmarks[0].landmark], dtype=float)

    def close(self) -> None:
        self._mesh.close()


def calibration_targets(n: int = 9, margin: float = 0.1) -> list[tuple[float, float]]:
    """Grid of calibration targets in normalised screen coordinates."""
    k = int(round(np.sqrt(n)))
    xs = np.linspace(margin, 1 - margin, k)
    ys = np.linspace(margin, 1 - margin, k)
    pts = [(float(x), float(y)) for y in ys for x in xs]
    # centre first (easy start), then the remaining points
    pts.sort(key=lambda p: (abs(p[0] - 0.5) + abs(p[1] - 0.5)) > 1e-6)
    return pts


DEFAULT_CALIBRATION_PATH = os.path.join(os.path.expanduser("~"), ".touchless", "gaze_calibration.json")
