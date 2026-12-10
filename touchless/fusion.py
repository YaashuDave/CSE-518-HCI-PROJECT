"""Mode arbitration between hand and gaze input.

The legacy prototype switched modes on *every* frame in which the hand
detector missed the hand, which makes the cursor jump between hand and gaze
control whenever detection flickers for a single frame. Here each input has a
debounced *presence* signal with separate acquire/release times (temporal
hysteresis), and switches are logged so they can be counted in evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import FusionConfig

HAND, GAZE, NONE = "hand", "gaze", "none"


class DebouncedPresence:
    """Boolean signal with temporal hysteresis.

    Turns *on* once the input has been present for ``acquire_s`` (detection
    gaps shorter than ``gap_s`` do not restart the count) and *off* once it
    has been absent for ``release_s``.
    """

    def __init__(self, acquire_s: float, release_s: float, gap_s: float = 0.15):
        self.acquire_s, self.release_s, self.gap_s = acquire_s, release_s, gap_s
        self.reset()

    def update(self, present: bool, t: float) -> bool:
        self.present_now = present
        if present:
            gap = t - self._absent_since if self._absent_since is not None else 0.0
            if self._run_start is None or gap > self.gap_s:
                self._run_start = t
            self._absent_since = None
            self._last_seen = t
            if not self.active and t - self._run_start >= self.acquire_s:
                self.active = True
        else:
            if self._absent_since is None:
                self._absent_since = t
            if self.active and t - self._absent_since >= self.release_s:
                self.active = False
        return self.active

    def reset(self) -> None:
        self.active = False
        self.present_now = False
        self._last_seen = None
        self._run_start = None
        self._absent_since = None


@dataclass
class ModeSwitch:
    t: float
    old: str
    new: str


class ModeManager:
    def __init__(self, cfg: FusionConfig):
        self.cfg = cfg
        self.hand = DebouncedPresence(cfg.hand_acquire_s, cfg.hand_release_s)
        self.face = DebouncedPresence(cfg.face_acquire_s, cfg.face_release_s)
        self.mode = NONE
        self.lock = cfg.lock
        self.switches: list[ModeSwitch] = []

    def set_lock(self, lock: str) -> None:
        if lock not in ("auto", "hand", "gaze"):
            raise ValueError(lock)
        self.lock = lock

    def update(self, hand_present: bool, face_present: bool, t: float) -> str:
        hand_on = self.hand.update(hand_present, t)
        face_on = self.face.update(face_present, t)
        if self.lock == "hand":
            new = HAND if hand_on else NONE
        elif self.lock == "gaze":
            new = GAZE if face_on else NONE
        else:
            new = HAND if hand_on else (GAZE if face_on else NONE)
        if new != self.mode:
            self.switches.append(ModeSwitch(t, self.mode, new))
            self.mode = new
        return self.mode

    @property
    def hand_in_grace(self) -> bool:
        """Hand still owns the cursor but is momentarily not detected."""
        return self.mode == HAND and not self.hand.present_now
