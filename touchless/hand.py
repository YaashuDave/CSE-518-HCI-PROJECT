"""Hand input: landmark features, palm-to-screen mapping and the gesture
state machine.

Everything except :class:`HandTracker` is pure Python/numpy and operates on
a ``(21, 2|3)`` array of MediaPipe hand landmarks in normalised image
coordinates. That keeps the interaction logic unit-testable and lets the
evaluation scripts drive it with synthetic or recorded data.

Gesture vocabulary (kept deliberately small for learnability):

=====================  ======================================================
Open hand              move the cursor (palm centre)
Thumb + index pinch    click (release without moving) / drag (move while pinched)
Thumb + middle pinch   right click
Index + middle "V"     scroll (move hand up/down from the start point)
Fist                   clutch (relative mapping only): cursor freezes while re-positioning
=====================  ======================================================
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import FilterConfig, HandConfig
from .filters import OneEuroFilter

# MediaPipe hand landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20
PALM_IDS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
FINGERS = {
    "index": (INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_PIP, RING_TIP),
    "pinky": (PINKY_PIP, PINKY_TIP),
}


def _d(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


@dataclass
class HandFeatures:
    palm: np.ndarray               # (2,) palm centre, normalised image coords
    scale: float                   # palm size, normalised image units
    pinch_index: float             # thumb-index distance / palm size
    pinch_middle: float            # thumb-middle distance / palm size
    extended: dict                 # finger name -> bool
    pose: str                      # "open" | "fist" | "two" | "point"

    @staticmethod
    def from_landmarks(lm, aspect: float = 1.0) -> "HandFeatures":
        """``aspect`` = frame width / height. MediaPipe normalises x by width and
        y by height, so distances are computed in aspect-corrected units."""
        lm = np.asarray(lm, dtype=float)[:, :2]
        palm = lm[list(PALM_IDS)].mean(axis=0)
        lm = lm * np.array([aspect, 1.0])
        # Palm size from several bone lengths: robust to in-plane rotation and
        # proportional to the hand's distance from the camera.
        scale = (_d(lm[WRIST], lm[INDEX_MCP]) + _d(lm[WRIST], lm[PINKY_MCP])
                 + _d(lm[INDEX_MCP], lm[PINKY_MCP]) + _d(lm[WRIST], lm[MIDDLE_MCP])) / 4.0
        scale = max(scale, 1e-6)
        wrist = lm[WRIST]
        extended = {
            name: _d(wrist, lm[tip]) > 1.15 * _d(wrist, lm[pip])
            for name, (pip, tip) in FINGERS.items()
        }
        n_ext = sum(extended.values())
        if n_ext == 0:
            pose = "fist"
        elif extended["index"] and extended["middle"] and not extended["ring"] and not extended["pinky"]:
            pose = "two"
        elif extended["index"] and n_ext == 1:
            pose = "point"
        else:
            pose = "open"
        return HandFeatures(
            palm=palm,
            scale=scale,
            pinch_index=_d(lm[THUMB_TIP], lm[INDEX_TIP]) / scale,
            pinch_middle=_d(lm[THUMB_TIP], lm[MIDDLE_TIP]) / scale,
            extended=extended,
            pose=pose,
        )


class PalmMapper:
    """Maps a (filtered) palm position to a normalised screen position."""

    def __init__(self, cfg: HandConfig):
        self.cfg = cfg
        self._last_palm = None
        self._last_t = None

    def reset(self) -> None:
        self._last_palm = None
        self._last_t = None

    def absolute(self, palm) -> np.ndarray:
        (x0, x1), (y0, y1) = self.cfg.box_x, self.cfg.box_y
        p = np.array([(palm[0] - x0) / (x1 - x0), (palm[1] - y0) / (y1 - y0)])
        return np.clip(p, 0.0, 1.0)

    def relative(self, palm, t: float, cursor) -> np.ndarray:
        """Trackpad-style mapping with speed-dependent gain (pointer acceleration)."""
        palm = np.asarray(palm, dtype=float)
        if self._last_palm is None or self._last_t is None or t <= self._last_t:
            self._last_palm, self._last_t = palm, t
            return np.asarray(cursor, dtype=float)
        delta = palm - self._last_palm
        speed = float(np.linalg.norm(delta)) / (t - self._last_t)
        k = min(1.0, speed / self.cfg.relative_speed_ref)
        gain = self.cfg.relative_gain_min + k * (self.cfg.relative_gain_max - self.cfg.relative_gain_min)
        self._last_palm, self._last_t = palm, t
        return np.clip(np.asarray(cursor, dtype=float) + gain * delta, 0.0, 1.0)


@dataclass
class Intent:
    """What the input layer wants the OS cursor to do this frame."""
    target: np.ndarray | None = None          # normalised screen position, None = hold
    actions: list = field(default_factory=list)   # [("click",(x,y)), ("down",(x,y)), ("up",(x,y)), ("right_click",(x,y)), ("scroll", n)]
    state: str = "idle"                       # human-readable state for the HUD
    progress: float = 0.0                     # 0..1 feedforward (pinch closure / dwell)


class HandController:
    """Turns per-frame hand features into cursor intents.

    States: ``hover`` -> (pinch) -> ``pinch`` -> (move) -> ``drag``
    plus ``scroll`` and ``clutch`` poses.
    """

    def __init__(self, cfg: HandConfig, filt: FilterConfig):
        self.cfg = cfg
        self.filt_cfg = filt
        self.mapper = PalmMapper(cfg)
        self.filter = OneEuroFilter(filt.min_cutoff, filt.beta, filt.d_cutoff)
        self.history: deque = deque(maxlen=64)   # (t, cursor) for click rollback
        self.reset()

    # ------------------------------------------------------------------ utils
    def reset(self, cursor=None) -> None:
        self.state = "hover"
        self.anchor = None
        self.filter.reset()
        self.mapper.reset()
        self.history.clear()
        self.cursor = None if cursor is None else np.asarray(cursor, dtype=float)
        self._pinch_frames = 0
        self._release_frames = 0
        self._right_frames = 0
        self._right_latched = False
        self._pose = "open"
        self._pose_candidate = "open"
        self._pose_since = 0.0
        self._scroll_anchor_y = None
        self._scroll_accum = 0.0
        self._last_t = None
        self._pinch_detect_pos = None
        self._pinch_t0 = 0.0
        self._pinch_latched = False
        self._first_t = None
        self._right_since = None

    def _rollback_point(self, t: float) -> np.ndarray:
        """Cursor position at the moment the pinch *started closing*.

        Within the last ``rollback_s`` seconds we look for the frame with the
        widest thumb-finger aperture - the onset of the closing motion - and
        return where the cursor was at that moment. Any palm drift caused by
        closing the fingers is thereby discarded.
        """
        window = [(ht, hp, hr) for ht, hp, hr in self.history if ht >= t - self.cfg.rollback_s]
        if not window:
            return np.array(self.history[-1][1] if self.history else self.cursor, dtype=float)
        best = max(window, key=lambda h: (h[2], -h[0]))   # widest aperture, earliest on ties
        return np.array(best[1], dtype=float)

    def _stable_pose(self, pose: str, t: float) -> str:
        if pose != self._pose_candidate:
            self._pose_candidate, self._pose_since = pose, t
        if pose != self._pose and t - self._pose_since >= self.cfg.pose_dwell_s:
            self._pose = pose
        return self._pose

    # ------------------------------------------------------------------ main
    def update(self, f: HandFeatures, t: float, current_cursor=None) -> Intent:
        cfg = self.cfg
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        if self._first_t is None:
            self._first_t = t
        # Grace period after the hand appears: a hand entering the view often
        # passes through pinch-like poses (live test: a right click fired the
        # instant the hand was acquired). Track it, but don't act yet.
        settled = t - self._first_t >= cfg.acquire_grace_s

        if self.cursor is None:
            self.cursor = np.asarray(current_cursor if current_cursor is not None else (0.5, 0.5), dtype=float)

        palm = self.filter(f.palm, t)
        if cfg.mapping == "relative":
            mapped = self.mapper.relative(palm, t, self.cursor)
        else:
            mapped = self.mapper.absolute(palm)

        pose = self._stable_pose(f.pose, t)
        intent = Intent()
        progress = float(np.clip((cfg.pinch_open_ref - f.pinch_index) / (cfg.pinch_open_ref - cfg.pinch_on), 0, 1))

        # ---- pinch hysteresis + debounce (thumb must be closer to index than to middle)
        if f.pinch_index < cfg.pinch_on and f.pinch_index <= f.pinch_middle:
            self._pinch_frames += 1
        else:
            self._pinch_frames = 0
        if f.pinch_index > cfg.pinch_off:
            self._release_frames += 1
        else:
            self._release_frames = 0
        pinch_start = self._pinch_frames >= cfg.pinch_min_frames and settled
        pinch_end = self._release_frames >= cfg.pinch_min_frames
        if pinch_end:
            self._pinch_latched = False          # fingers opened: a new pinch may start

        if self.state in ("hover", "clutch", "scroll"):
            # right click: thumb-middle pinch while index stays apart
            right = f.pinch_middle < cfg.pinch_on and f.pinch_middle < 0.75 * f.pinch_index
            self._right_frames = self._right_frames + 1 if right else 0
            # right click must be *held* briefly: a relaxed thumb often brushes the
            # middle finger (live test: 3-4 unintended right clicks per session)
            if right and self._right_since is None:
                self._right_since = t
            elif not right:
                self._right_since = None
            right_held = (self._right_since is not None and t - self._right_since >= cfg.right_click_hold_s
                          and settled)
            if self._right_latched and f.pinch_middle > cfg.pinch_off:
                self._right_latched = False

            if pinch_start and self.state != "scroll" and not self._pinch_latched:
                self.state = "pinch"
                self.anchor = self._rollback_point(t)
                self._pinch_detect_pos = mapped.copy()
                self._pinch_t0 = t
                self.cursor = self.anchor.copy()
            elif right_held and not self._right_latched and self.state == "hover":
                self._right_latched = True
                pt = self._rollback_point(t)
                self.cursor = pt
                intent.actions.append(("right_click", tuple(pt)))
            elif right and not self._right_latched and self.state == "hover":
                self.cursor = self._rollback_point(t)          # hold still while the right-pinch is held
                progress = min(1.0, (t - self._right_since) / cfg.right_click_hold_s)
            elif pose == "two":
                if self.state != "scroll":
                    self.state = "scroll"
                    self._scroll_anchor_y = palm[1]
                    self._scroll_accum = 0.0
                off = palm[1] - self._scroll_anchor_y
                mag = max(0.0, abs(off) - cfg.scroll_deadzone)
                # hand up (smaller y) -> scroll content up (positive wheel)
                self._scroll_accum += -np.sign(off) * mag * cfg.scroll_gain * dt
                notches = int(self._scroll_accum)
                if notches:
                    self._scroll_accum -= notches
                    intent.actions.append(("scroll", notches))
                progress = min(1.0, mag / 0.15)
            elif pose == "fist" and cfg.mapping == "relative":
                # clutch only matters for trackpad-style mapping; in absolute mode a
                # loosely closed resting hand must not freeze the cursor (live testing)
                self.state = "clutch"
                self.mapper.reset()
            else:
                self.state = "hover"
                self.cursor = mapped

        elif self.state == "pinch":
            if pinch_end:
                intent.actions.append(("click", tuple(self.anchor)))
                self.state = "hover"
            elif t - self._pinch_t0 > cfg.pinch_cancel_s:
                # held still too long: a resting hand, not a click
                self.state = "hover"
                self._pinch_latched = True
                self.cursor = mapped
            elif np.linalg.norm(mapped - self._pinch_detect_pos) > cfg.drag_start_dist:
                intent.actions.append(("down", tuple(self.anchor)))
                self.state = "drag"
                self.cursor = mapped
            else:
                self.cursor = self.anchor.copy()
            progress = 1.0

        elif self.state == "drag":
            self.cursor = mapped
            if pinch_end:
                intent.actions.append(("up", tuple(self.cursor)))
                self.state = "hover"
            progress = 1.0

        if self.state == "hover" and cfg.mapping == "relative":
            self.cursor = mapped
        self.history.append((t, self.cursor.copy(), f.pinch_index))
        intent.target = self.cursor.copy()
        intent.state = self.state
        intent.progress = progress
        return intent

    def lost(self) -> Intent:
        """Hand temporarily lost: hold the cursor, release any drag safely."""
        intent = Intent(target=None, state="lost")
        if self.state == "drag" and self.cursor is not None:
            intent.actions.append(("up", tuple(self.cursor)))
        if self.state != "hover":
            self.state = "hover"
        self.filter.reset()
        self.mapper.reset()
        self._pinch_frames = self._release_frames = 0
        return intent


class HandTracker:
    """Thin wrapper around MediaPipe Hands (imported lazily)."""

    def __init__(self, cfg: HandConfig):
        import mediapipe as mp
        self._mp = mp
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=cfg.model_complexity,
            min_detection_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )

    def process(self, rgb) -> np.ndarray | None:
        res = self._hands.process(rgb)
        if not res.multi_hand_landmarks:
            return None
        lms = res.multi_hand_landmarks[0].landmark
        return np.array([(p.x, p.y, p.z) for p in lms], dtype=float)

    def close(self) -> None:
        self._hands.close()
