"""System performance benchmark: legacy prototype vs. redesigned pipeline.

All numbers are *measured* on the machine running the script:

1. Cursor-injection cost per call (PyAutoGUI default vs. PAUSE=0 vs. Win32).
2. Per-frame processing time of both pipelines on identical frames that
   contain a face and a hand (public MediaPipe / OpenCV sample images,
   letter-boxed to the camera resolution).
3. Webcam capture rate.

Usage::

    python -m evaluation.benchmark --images DIR [--dlib-model shape_predictor_68_face_landmarks.dat]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "evaluation", "results")


def letterbox(img, w, h):
    ih, iw = img.shape[:2]
    k = min(w / iw, h / ih)
    img = cv2.resize(img, (int(iw * k), int(ih * k)))
    out = np.zeros((h, w, 3), np.uint8)
    y, x = (h - img.shape[0]) // 2, (w - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out


def stats(ms):
    ms = np.asarray(ms)
    return {"median_ms": float(np.median(ms)), "mean_ms": float(ms.mean()), "p95_ms": float(np.percentile(ms, 95)),
            "max_fps": float(1000.0 / np.median(ms)), "n": int(len(ms))}


# ----------------------------------------------------------------- cursor
def bench_cursor(n_fast=2000, n_slow=30):
    import pyautogui
    res = {}
    x, y = pyautogui.position()
    pyautogui.PAUSE = 0.1
    t = []
    for _ in range(n_slow):
        t0 = time.perf_counter(); pyautogui.moveTo(x, y); t.append((time.perf_counter() - t0) * 1000)
    res["pyautogui_default"] = stats(t)
    pyautogui.PAUSE = 0
    t = []
    for _ in range(n_fast):
        t0 = time.perf_counter(); pyautogui.moveTo(x, y, _pause=False); t.append((time.perf_counter() - t0) * 1000)
    res["pyautogui_pause0"] = stats(t)
    if sys.platform == "win32":
        from touchless.cursor import Win32Cursor
        c = Win32Cursor()
        x, y = c.position()
        t = []
        for _ in range(n_fast):
            t0 = time.perf_counter(); c.move(x, y); t.append((time.perf_counter() - t0) * 1000)
        res["win32_setcursorpos"] = stats(t)
    pyautogui.PAUSE = 0.1
    return res


# --------------------------------------------------------------- pipelines
def bench_new(frames, lock, complexity, preview, repeats):
    from touchless.config import AppConfig
    from touchless.cursor import RecordingCursor
    from touchless.engine import Engine
    cfg = AppConfig()
    cfg.fusion.lock = lock
    cfg.hand.model_complexity = complexity
    cfg.show_panel = preview
    eng = Engine(cfg, RecordingCursor(), calibration_path=None)
    eng.want_preview = preview
    t, out = 0.0, []
    for f in frames:
        for i in range(repeats):
            t += 1 / 30
            t0 = time.perf_counter()
            eng.step(f, t)
            dt = (time.perf_counter() - t0) * 1000
            if i >= 5:                       # skip detector warm-up on a new image
                out.append(dt)
    eng.stop()
    return stats(out)


def make_legacy_gaze(model_path, legacy_dir):
    """Instantiate the first prototype's dlib GazeTracking with an explicit model path."""
    sys.path.insert(0, os.path.join(legacy_dir, "GazeTracking"))
    import dlib
    from gaze_tracking.gaze_tracking import GazeTracking
    from gaze_tracking.calibration import Calibration
    g = GazeTracking.__new__(GazeTracking)
    g.frame = g.eye_left = g.eye_right = None
    g.calibration = Calibration()
    g._face_detector = dlib.get_frontal_face_detector()
    g._predictor = dlib.shape_predictor(model_path)
    return g


def bench_legacy(frames, model_path, legacy_dir, repeats):
    """Re-creates one iteration of the first prototype's main loop
    (minus the pyautogui call, which is measured separately)."""
    import mediapipe as mp
    gaze = make_legacy_gaze(model_path, legacy_dir)
    hands = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
    draw = mp.solutions.drawing_utils
    out = []
    for f in frames:
        big = cv2.resize(f, (1280, 720))          # legacy requested 1280x720 frames
        for i in range(repeats):
            t0 = time.perf_counter()
            frame = cv2.flip(big, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            gaze.refresh(frame)
            frame = gaze.annotated_frame()
            res = hands.process(rgb)
            if res.multi_hand_landmarks:
                draw.draw_landmarks(frame, res.multi_hand_landmarks[0], mp.solutions.hands.HAND_CONNECTIONS)
            else:
                gaze.horizontal_ratio(); gaze.vertical_ratio(); gaze.is_blinking()
            cv2.resize(frame, (400, 280))
            dt = (time.perf_counter() - t0) * 1000
            if i >= 5:
                out.append(dt)
    hands.close()
    return stats(out)


def bench_camera(seconds=4.0):
    from touchless.camera import CameraStream
    try:
        cam = CameraStream(0, 640, 480, 30)
    except RuntimeError as exc:
        return {"error": str(exc)}
    time.sleep(1.0)
    seq, n, t0 = -1, 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        f, _, seq = cam.read(seq)
        if f is not None:
            n += 1
    cam.release()
    return {"fps": n / seconds}


def machine_info():
    info = {"platform": platform.platform(), "python": platform.python_version(), "processor": platform.processor()}
    try:
        import mediapipe
        info["mediapipe"] = mediapipe.__version__
    except Exception:
        pass
    info["opencv"] = cv2.__version__
    info["cpu_count"] = os.cpu_count()
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder with test images containing a face and a hand")
    ap.add_argument("--dlib-model", default=None, help="shape_predictor_68_face_landmarks.dat for the baseline")
    ap.add_argument("--legacy-dir", default=None, help="folder with the first prototype's code (GazeTracking/) for the baseline")
    ap.add_argument("--repeats", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(RESULTS, "benchmark.json"))
    a = ap.parse_args(argv)

    from touchless.cursor import make_dpi_aware
    make_dpi_aware()
    paths = sorted(p for p in glob.glob(os.path.join(a.images, "*")) if p.lower().endswith((".jpg", ".png")))
    frames = [letterbox(cv2.imread(p), 640, 480) for p in paths]
    print(f"{len(frames)} test frames")
    res = {"machine": machine_info(), "images": [os.path.basename(p) for p in paths]}

    print("cursor injection ..."); res["cursor"] = bench_cursor()
    print("camera ..."); res["camera"] = bench_camera()
    res["new"] = {}
    for lock in ("hand", "gaze"):
        for cx in (0, 1):
            key = f"{lock}_mode_complexity{cx}"
            print("new pipeline", key); res["new"][key] = bench_new(frames, lock, cx, False, a.repeats)
    print("new pipeline with preview"); res["new"]["hand_mode_complexity0_preview"] = bench_new(frames, "hand", 0, True, a.repeats)
    if a.dlib_model and a.legacy_dir and os.path.exists(a.dlib_model):
        print("baseline pipeline ..."); res["legacy"] = bench_legacy(frames, a.dlib_model, a.legacy_dir, max(10, a.repeats // 2))
    else:
        old = os.path.join(RESULTS, "benchmark.json")
        if os.path.exists(old):
            with open(old, encoding="utf-8") as fh:
                prev = json.load(fh).get("legacy")
            if prev:
                res["legacy"] = prev          # keep the previously measured baseline
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
