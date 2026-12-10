"""The interaction engine: camera frame -> trackers -> mode arbitration ->
controllers -> OS cursor.

``Engine.step`` is synchronous and side-effect free apart from the cursor
backend, so it can be driven by the live camera thread (``Engine.start``),
by benchmarks, or by tests with a :class:`~touchless.cursor.RecordingCursor`.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import AppConfig
from .cursor import CursorBackend
from .fusion import GAZE, HAND, NONE, ModeManager
from .gaze import (DEFAULT_CALIBRATION_PATH, EyeFeatures, FaceTracker, GazeController,
                   GazeMapper)
from .hand import HandController, HandFeatures, HandTracker, Intent

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
                    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
                    (17, 18), (18, 19), (19, 20)]


@dataclass
class Snapshot:
    """Immutable view of the engine state for the UI (thread-safe hand-off)."""
    t: float = 0.0
    mode: str = NONE
    lock: str = "auto"
    paused: bool = False
    calibrating: bool = False
    state: str = "idle"
    progress: float = 0.0
    cursor_px: tuple = (0, 0)
    hand_visible: bool = False
    face_visible: bool = False
    gaze_calibrated: bool = False
    gaze_click: str = "blink"
    fps: float = 0.0
    latency_ms: float = 0.0
    last_action: str = ""
    last_action_t: float = 0.0
    message: str = ""
    preview: np.ndarray | None = field(default=None, repr=False)


class SessionLogger:
    def __init__(self, log_dir: str | None):
        self._fh = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            path = os.path.join(log_dir, time.strftime("session_%Y%m%d_%H%M%S.jsonl"))
            self._fh = open(path, "w", encoding="utf-8")
            self.path = path

    def log(self, kind: str, **data) -> None:
        if self._fh:
            self._fh.write(json.dumps({"t": time.time(), "kind": kind, **data}) + "\n")

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


class Engine:
    def __init__(self, cfg: AppConfig, cursor: CursorBackend, calibration_path: str = DEFAULT_CALIBRATION_PATH):
        self.cfg = cfg
        self.cursor = cursor
        self.screen = cursor.screen_size()
        self.hand_tracker = HandTracker(cfg.hand)
        self.face_tracker = FaceTracker(cfg.gaze) if cfg.gaze.enabled else None
        self.hand = HandController(cfg.hand, cfg.hand_filter)
        mapper = GazeMapper(ridge_lambda=cfg.gaze.ridge_lambda)
        self.calibration_path = calibration_path
        if calibration_path and os.path.exists(calibration_path):
            try:
                mapper = GazeMapper.load(calibration_path)
            except Exception:
                pass
        self.gaze = GazeController(cfg.gaze, mapper)
        self.modes = ModeManager(cfg.fusion)
        self.logger = SessionLogger(cfg.log_dir)

        self.paused = False
        self.want_preview = cfg.show_panel
        self.last_hand_lm = self.last_eye = None
        self.last_aspect = 4 / 3
        self._frame_idx = 0
        self._face_present = False
        self._hand_was_seen = False
        self._cursor_norm = self._px_to_norm(cursor.position())
        self._handoff = None              # (t_start, p_start)
        self._fps_ema = 0.0
        self._last_step_t = None
        self._lat_ema = 0.0
        self._last_action = ("", 0.0)
        self._message = ""

        # calibration state (driven by the UI thread)
        self._calib_lock = threading.Lock()
        self.calibrating = False
        self._calib_target = None
        self._calib_samples: list = []

        self._snapshot = Snapshot()
        self._snap_lock = threading.Lock()
        self._thread = None
        self._running = False

    # ----------------------------------------------------------- coordinates
    def _px_to_norm(self, p):
        return np.array([p[0] / max(1, self.screen[0] - 1), p[1] / max(1, self.screen[1] - 1)])

    def _norm_to_px(self, p):
        return int(round(p[0] * (self.screen[0] - 1))), int(round(p[1] * (self.screen[1] - 1)))

    # -------------------------------------------------------------- control
    def toggle_pause(self) -> bool:
        self.paused = not self.paused
        if self.paused and self.hand.state == "drag":
            self.cursor.up()
            self.hand.state = "hover"
        self.logger.log("pause", paused=self.paused)
        return self.paused

    def set_lock(self, lock: str) -> None:
        self.modes.set_lock(lock)
        self.logger.log("lock", lock=lock)

    def cycle_lock(self) -> str:
        order = ["auto", "hand", "gaze"]
        nxt = order[(order.index(self.modes.lock) + 1) % 3]
        self.set_lock(nxt)
        return nxt

    def set_gaze_click(self, technique: str) -> None:
        self.cfg.gaze.click = technique

    # ---------------------------------------------------------- calibration
    def begin_calibration(self) -> None:
        with self._calib_lock:
            self.calibrating = True
            self._calib_samples = []
            self._calib_target = None

    def set_calibration_target(self, target) -> None:
        with self._calib_lock:
            self._calib_target = None if target is None else tuple(target)

    def end_calibration(self, cancel: bool = False) -> dict:
        with self._calib_lock:
            self.calibrating = False
            samples, self._calib_samples = self._calib_samples, []
            self._calib_target = None
        if cancel:
            return {"ok": False, "reason": "cancelled"}
        targets = {s[1] for s in samples}
        if len(samples) < 30 or len(targets) < 5:
            return {"ok": False, "reason": "Face/eyes not visible enough - please retry."}
        X = np.array([s[0] for s in samples])
        Y = np.array([s[1] for s in samples])
        mapper = GazeMapper(ridge_lambda=self.cfg.gaze.ridge_lambda)
        mapper.fit(X, Y)
        # per-target error on the averaged samples (what the user experiences)
        errs = []
        for tgt in targets:
            mask = np.all(Y == np.array(tgt), axis=1)
            pred = mapper.predict(X[mask].mean(axis=0))
            errs.append(np.linalg.norm((pred - np.array(tgt)) * np.array(self.screen)))
        self.gaze.mapper = mapper
        self.gaze.reset()
        if self.calibration_path:
            try:
                mapper.save(self.calibration_path)
            except OSError:
                pass
        res = {"ok": True, "samples": len(samples), "mean_error_px": float(np.mean(errs)),
               "max_error_px": float(np.max(errs))}
        self.logger.log("calibration", **res)
        return res

    # ------------------------------------------------------------- the loop
    def step(self, frame_bgr, t: float) -> Snapshot:
        cfg = self.cfg
        self._frame_idx += 1
        if cfg.camera.mirror:
            frame_bgr = cv2.flip(frame_bgr, 1)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        aspect = frame_bgr.shape[1] / frame_bgr.shape[0]

        hand_lm = self.hand_tracker.process(rgb)

        # Face mesh only when gaze may be needed; at a low rate otherwise
        # (keeps face presence fresh for quick hand->gaze hand-over).
        face_lm = None
        if self.face_tracker is not None:
            need_face = (self.calibrating or self.modes.lock == "gaze"
                         or (self.modes.lock == "auto" and self.modes.mode != HAND))
            if need_face or self._frame_idx % 6 == 0:
                face_lm = self.face_tracker.process(rgb)
                self._face_present = face_lm is not None

        eye = EyeFeatures.from_landmarks(face_lm, aspect) if face_lm is not None else None
        self.last_hand_lm, self.last_eye, self.last_aspect = hand_lm, eye, aspect     # for evaluation tooling
        if self.calibrating and eye is not None:
            with self._calib_lock:
                if self._calib_target is not None and eye.ear > 0.15:
                    self._calib_samples.append((eye.vector, self._calib_target))

        old_mode = self.modes.mode
        mode = self.modes.update(hand_lm is not None, self._face_present, t)
        if mode != old_mode:
            self._on_mode_switch(old_mode, mode, t)

        intent: Intent | None = None
        if not self.paused and not self.calibrating:
            if mode == HAND:
                if hand_lm is not None:
                    intent = self.hand.update(HandFeatures.from_landmarks(hand_lm, aspect), t, self._cursor_norm)
                    self._hand_was_seen = True
                elif self._hand_was_seen:
                    intent = self.hand.lost()
                    self._hand_was_seen = False
            elif mode == GAZE and eye is not None:
                intent = self.gaze.update(eye, t)
            if intent is not None:
                self._apply(intent, t)

        # ---- metrics
        now = time.perf_counter()
        if self._last_step_t is not None:
            inst = 1.0 / max(1e-6, now - self._last_step_t)
            self._fps_ema = inst if self._fps_ema == 0 else 0.9 * self._fps_ema + 0.1 * inst
        self._last_step_t = now
        lat = (now - t) * 1000.0
        self._lat_ema = lat if self._lat_ema == 0 else 0.9 * self._lat_ema + 0.1 * lat

        snap = Snapshot(
            t=t, mode=mode, lock=self.modes.lock, paused=self.paused, calibrating=self.calibrating,
            state=("paused" if self.paused else intent.state if intent else
                   ("lost" if mode == HAND else "idle")),
            progress=intent.progress if intent else 0.0,
            cursor_px=self._norm_to_px(self._cursor_norm),
            hand_visible=hand_lm is not None, face_visible=self._face_present,
            gaze_calibrated=self.gaze.mapper.calibrated, gaze_click=cfg.gaze.click,
            fps=self._fps_ema, latency_ms=self._lat_ema,
            last_action=self._last_action[0], last_action_t=self._last_action[1],
            message=self._message,
            preview=self._render_preview(frame_bgr, hand_lm, eye, mode) if self.want_preview else None,
        )
        with self._snap_lock:
            self._snapshot = snap
        return snap

    def _on_mode_switch(self, old: str, new: str, t: float) -> None:
        self.logger.log("mode", old=old, new=new)
        if old == HAND:
            lost = self.hand.lost()
            for act in lost.actions:
                self._do_action(act, t)
        if new == HAND:
            self.hand.reset(cursor=self._cursor_norm)
            self._hand_was_seen = False
        elif new == GAZE:
            self.gaze.reset()
        self._handoff = (t, self._cursor_norm.copy())

    def _apply(self, intent: Intent, t: float) -> None:
        if intent.target is not None:
            target = np.asarray(intent.target, dtype=float)
            if self._handoff is not None:
                t0, p0 = self._handoff
                u = (t - t0) / max(1e-6, self.cfg.fusion.handoff_s)
                if u >= 1.0:
                    self._handoff = None
                else:
                    s = u * u * (3 - 2 * u)            # smoothstep
                    target = p0 + (target - p0) * s
            self._cursor_norm = target
            if not self.cfg.dry_run:
                self.cursor.move(*self._norm_to_px(target))
        for act in intent.actions:
            self._do_action(act, t)

    def _do_action(self, act, t: float) -> None:
        kind, arg = act
        self._last_action = (kind, t)
        self.logger.log("action", action=kind, mode=self.modes.mode)
        if self.cfg.dry_run:
            return
        if kind == "scroll":
            self.cursor.scroll(arg)
            return
        x, y = self._norm_to_px(arg)
        self.cursor.move(x, y)
        if kind == "click":
            self.cursor.click("left")
        elif kind == "right_click":
            self.cursor.click("right")
        elif kind == "down":
            self.cursor.down("left")
        elif kind == "up":
            self.cursor.up("left")

    # -------------------------------------------------------------- preview
    def _render_preview(self, frame, hand_lm, eye, mode, size=(320, 240)):
        img = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        w, h = size
        (x0, x1), (y0, y1) = self.cfg.hand.box_x, self.cfg.hand.box_y
        box_col = (180, 140, 40) if mode != HAND else (200, 200, 0)
        if self.cfg.hand.mapping == "absolute":
            cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), box_col, 1, cv2.LINE_AA)
        if hand_lm is not None:
            pts = [(int(p[0] * w), int(p[1] * h)) for p in hand_lm]
            for a, b in HAND_CONNECTIONS:
                cv2.line(img, pts[a], pts[b], (230, 230, 230), 1, cv2.LINE_AA)
            for p in pts:
                cv2.circle(img, p, 2, (0, 200, 255), -1, cv2.LINE_AA)
            palm = HandFeatures.from_landmarks(hand_lm).palm
            cv2.circle(img, (int(palm[0] * w), int(palm[1] * h)), 6, (0, 255, 255), 2, cv2.LINE_AA)
        if eye is not None:
            for ip in eye.iris_px:
                cv2.circle(img, (int(ip[0] * w), int(ip[1] * h)), 3, (80, 255, 80), -1, cv2.LINE_AA)
        return img

    # --------------------------------------------------------------- thread
    @property
    def snapshot(self) -> Snapshot:
        with self._snap_lock:
            return self._snapshot

    def start(self, camera) -> None:
        self._camera = camera
        self._running = True
        self._thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        seq = -1
        last_stats = time.perf_counter()
        while self._running:
            frame, t, seq = self._camera.read(seq)
            if frame is None:
                continue
            try:
                snap = self.step(frame, t)
            except Exception as exc:          # keep the UI alive, surface the error
                self._message = f"error: {exc}"
                continue
            if time.perf_counter() - last_stats > 1.0:
                last_stats = time.perf_counter()
                self.logger.log("stats", fps=round(snap.fps, 2), latency_ms=round(snap.latency_ms, 2),
                                mode=snap.mode)

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self.hand.state == "drag" and not self.cfg.dry_run:
            self.cursor.up()
        self.hand_tracker.close()
        if self.face_tracker:
            self.face_tracker.close()
        self.logger.close()
