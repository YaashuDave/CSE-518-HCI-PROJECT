"""Command-line entry point: ``python -m touchless [options]``."""
from __future__ import annotations

import argparse
import sys
import time

from .config import AppConfig


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="touchless",
                                description="Hybrid gaze-and-gesture touchless cursor control.")
    p.add_argument("--mode", choices=["auto", "hand", "gaze"], default="auto",
                   help="auto = hand when visible, gaze otherwise (default); or lock one modality")
    p.add_argument("--mapping", choices=["absolute", "relative"], default="absolute",
                   help="hand-to-cursor mapping (absolute palm position or trackpad-like)")
    p.add_argument("--gaze-click", choices=["blink", "dwell"], default="blink",
                   help="selection technique in gaze mode")
    p.add_argument("--no-gaze", action="store_true", help="disable eye tracking entirely")
    p.add_argument("--calibrate", action="store_true", help="run gaze calibration at start-up")
    p.add_argument("--camera", type=int, default=0, help="camera index")
    p.add_argument("--model-complexity", type=int, choices=[0, 1], default=0,
                   help="MediaPipe hand model: 0 = lite/faster, 1 = full")
    p.add_argument("--no-overlay", action="store_true", help="hide the cursor halo")
    p.add_argument("--no-panel", action="store_true", help="headless: no window (Ctrl+C to stop)")
    p.add_argument("--dry-run", action="store_true", help="track and visualise without moving the OS cursor")
    p.add_argument("--log-dir", default=None, help="write a JSONL interaction log to this directory")
    return p.parse_args(argv)


def build_config(a: argparse.Namespace) -> AppConfig:
    cfg = AppConfig()
    cfg.fusion.lock = a.mode
    cfg.hand.mapping = a.mapping
    cfg.hand.model_complexity = a.model_complexity
    cfg.gaze.click = a.gaze_click
    cfg.gaze.enabled = not a.no_gaze
    cfg.camera.index = a.camera
    cfg.show_overlay = not a.no_overlay and not a.no_panel
    cfg.show_panel = not a.no_panel
    cfg.dry_run = a.dry_run
    cfg.log_dir = a.log_dir
    return cfg


def main(argv=None) -> int:
    a = parse_args(argv)
    cfg = build_config(a)

    from .cursor import default_backend, make_dpi_aware
    make_dpi_aware()
    from .camera import CameraStream
    from .engine import Engine

    print("Loading trackers ...", flush=True)
    engine = Engine(cfg, default_backend())
    try:
        camera = CameraStream(cfg.camera.index, cfg.camera.width, cfg.camera.height, cfg.camera.fps)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    engine.start(camera)
    print("Running. Open hand = move, pinch = click, V = scroll; lower your hand for gaze mode (close eyes ~1 s = click).")

    try:
        if cfg.show_panel:
            import tkinter as tk
            from .ui import ControlPanel
            root = tk.Tk()
            panel = ControlPanel(root, engine, show_overlay=cfg.show_overlay)
            if a.calibrate:
                root.after(500, panel.calibrate)
            root.after(30, panel.tick)
            root.mainloop()
        else:
            while True:
                time.sleep(1.0)
                s = engine.snapshot
                print(f"\r{s.mode:5s} {s.state:12s} {s.fps:5.1f} fps {s.latency_ms:5.1f} ms", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        camera.release()
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
