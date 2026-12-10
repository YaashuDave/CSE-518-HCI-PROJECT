"""Tkinter user interface: control panel, cursor halo and gaze calibration.

Visual feedback is the main usability refinement over the legacy prototype,
whose only feedback was text inside a small webcam window. The *cursor halo*
is drawn around the pointer itself - where the user is already looking - and
communicates:

* active input mode   - ring colour (teal = hand, amber = gaze, grey = paused)
* feedforward         - an arc that fills as the pinch closes / dwell elapses /
                        a deliberate blink is held, so users can predict when a
                        click will fire (and abort before it does)
* confirmation        - a filled flash when a click is issued
* state               - thick ring while dragging, arrows while scrolling
"""
from __future__ import annotations

import sys
import time
import tkinter as tk

from .engine import Engine, Snapshot
from .fusion import GAZE, HAND
from .gaze import calibration_targets

BG = "#111827"
FG = "#e5e7eb"
MUTED = "#9ca3af"
HAND_COL = "#14b8a6"
GAZE_COL = "#f59e0b"
IDLE_COL = "#6b7280"
CLICK_COL = "#22c55e"
KEY = "#ff00fe"          # transparent colour key for the halo window

MODE_TEXT = {HAND: "HAND", GAZE: "GAZE", "none": "NO INPUT"}
LEGEND = ("Open hand: move  |  Pinch: click / drag\n"
          "Thumb+middle pinch: right click\n"
          "V-sign: scroll  |  Cover camera: release cursor\n"
          "No hand: gaze mode  |  Long blink: click")


def _mode_colour(s: Snapshot) -> str:
    if s.paused or s.calibrating:
        return IDLE_COL
    return {HAND: HAND_COL, GAZE: GAZE_COL}.get(s.mode, IDLE_COL)


def _make_click_through(win: tk.Toplevel) -> None:
    """Win32: let mouse events pass through the halo window."""
    if sys.platform != "win32":
        return
    import ctypes
    win.update_idletasks()
    try:
        hwnd = int(win.wm_frame(), 16)
    except Exception:
        hwnd = ctypes.windll.user32.GetParent(win.winfo_id())
    GWL_EXSTYLE = -20
    style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    style |= 0x80000 | 0x20 | 0x80 | 0x08000000   # LAYERED | TRANSPARENT | TOOLWINDOW | NOACTIVATE
    ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)


def _work_area(sw: int, sh: int) -> tuple[int, int]:
    """(right, bottom) of the desktop work area, excluding the task bar."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        r = wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(r), 0):   # SPI_GETWORKAREA
            return r.right, r.bottom
    return sw, sh - 60


class CursorHalo:
    SIZE = 120

    def __init__(self, root: tk.Tk):
        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        if sys.platform == "win32":
            self.win.attributes("-transparentcolor", KEY)
        self.canvas = tk.Canvas(self.win, width=self.SIZE, height=self.SIZE, bg=KEY, highlightthickness=0)
        self.canvas.pack()
        self.win.geometry(f"{self.SIZE}x{self.SIZE}+0+0")
        _make_click_through(self.win)
        self._visible = True

    def update(self, s: Snapshot) -> None:
        show = s.mode in (HAND, GAZE) and not s.calibrating
        if show != self._visible:
            (self.win.deiconify if show else self.win.withdraw)()
            self._visible = show
            if show:
                _make_click_through(self.win)
        if not show:
            return
        c, S = self.canvas, self.SIZE
        x, y = s.cursor_px
        self.win.geometry(f"+{x - S // 2}+{y - S // 2}")
        c.delete("all")
        col = _mode_colour(s)
        m, r = S // 2, 24
        width = 6 if s.state == "drag" else 3
        c.create_oval(m - r, m - r, m + r, m + r, outline=col, width=width)
        if s.progress > 0.02 and s.state not in ("drag", "lost"):
            arc_col = CLICK_COL if s.progress >= 0.999 else col
            R = r + 8
            c.create_arc(m - R, m - R, m + R, m + R, start=90, extent=-359.9 * s.progress,
                         style=tk.ARC, outline=arc_col, width=5)
        age = time.perf_counter() - s.last_action_t
        if s.last_action in ("click", "right_click") and age < 0.3:
            rr = int(10 + 30 * age / 0.3)
            c.create_oval(m - rr, m - rr, m + rr, m + rr, fill=CLICK_COL, outline="")
        if s.state == "scroll":
            c.create_polygon(m, m - r - 22, m - 8, m - r - 10, m + 8, m - r - 10, fill=col)
            c.create_polygon(m, m + r + 22, m - 8, m + r + 10, m + 8, m + r + 10, fill=col)
        if s.state == "clutch":
            c.create_line(m - 8, m - 8, m + 8, m + 8, fill=col, width=3)
            c.create_line(m - 8, m + 8, m + 8, m - 8, fill=col, width=3)
        if s.state == "lost":
            c.create_text(m, m, text="?", fill=col, font=("Segoe UI", 16, "bold"))


class CalibrationScreen:
    """Full-screen 9-point gaze calibration with an animated, shrinking
    target (draws the eyes to the target's centre)."""

    def __init__(self, root: tk.Tk, engine: Engine, on_done):
        self.root, self.engine, self.on_done = root, engine, on_done
        cfg = engine.cfg.gaze
        self.targets = calibration_targets(cfg.calibration_points)
        self.settle, self.collect = cfg.calibration_settle_s, cfg.calibration_collect_s
        self.win = tk.Toplevel(root)
        self.win.attributes("-fullscreen", True)
        self.win.attributes("-topmost", True)
        self.win.configure(bg="black")
        self.canvas = tk.Canvas(self.win, bg="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.win.bind("<Escape>", lambda e: self._finish(cancel=True))
        self.win.bind("<space>", lambda e: self._start())
        self.win.focus_force()
        self.idx, self.t0, self.running, self.done = 0, 0.0, False, False
        self.W = self.win.winfo_screenwidth()
        self.H = self.win.winfo_screenheight()
        self.canvas.create_text(self.W // 2, self.H // 2,
                                text="Gaze calibration\n\nFollow the dot with your eyes and keep your head still.\n"
                                     "Press SPACE to start, ESC to cancel.",
                                fill=FG, font=("Segoe UI", 22), justify="center")

    def _start(self):
        if self.running or self.done:
            return
        self.running = True
        self.engine.begin_calibration()
        self.idx, self.t0 = 0, time.perf_counter()
        self._tick()

    def _tick(self):
        if self.done:
            return
        if self.idx >= len(self.targets):
            self._finish()
            return
        tx, ty = self.targets[self.idx]
        el = time.perf_counter() - self.t0
        self.engine.set_calibration_target((tx, ty) if el >= self.settle else None)
        x, y = tx * self.W, ty * self.H
        frac = min(1.0, el / (self.settle + self.collect))
        r = 28 - 20 * min(1.0, el / self.settle)
        c = self.canvas
        c.delete("all")
        c.create_oval(x - r, y - r, x + r, y + r, fill="#f59e0b", outline="")
        c.create_oval(x - 3, y - 3, x + 3, y + 3, fill="black", outline="")
        c.create_text(self.W // 2, self.H - 40, text=f"Point {self.idx + 1} / {len(self.targets)}",
                      fill=MUTED, font=("Segoe UI", 14))
        if frac >= 1.0:
            self.idx += 1
            self.t0 = time.perf_counter()
        self.root.after(16, self._tick)

    def _finish(self, cancel: bool = False):
        if self.done:
            return
        self.done = True
        res = self.engine.end_calibration(cancel=cancel or not self.running)
        c = self.canvas
        c.delete("all")
        if res.get("ok"):
            msg = (f"Calibration complete\n\nmean error {res['mean_error_px']:.0f} px "
                   f"(max {res['max_error_px']:.0f} px) from {res['samples']} samples")
        else:
            msg = f"Calibration not saved\n\n{res.get('reason', '')}"
        c.create_text(self.W // 2, self.H // 2, text=msg, fill=FG, font=("Segoe UI", 22), justify="center")
        self.root.after(1800 if res.get("ok") else 1200, self._close)
        self.on_done(res)

    def _close(self):
        self.win.destroy()


class ControlPanel:
    def __init__(self, root: tk.Tk, engine: Engine, show_overlay: bool = True):
        self.root, self.engine = root, engine
        root.title("Touchless Control")
        root.configure(bg=BG)
        root.attributes("-topmost", True)
        root.resizable(False, False)

        self.badge = tk.Label(root, text="", font=("Segoe UI", 15, "bold"), fg="white", bg=IDLE_COL,
                              padx=10, pady=4)
        self.badge.pack(fill="x", padx=8, pady=(8, 4))
        # reserve the preview area now so the window size is known before the first frame
        self._blank = tk.PhotoImage(width=320, height=240)
        self.preview = tk.Label(root, bg="black", image=self._blank)
        self.preview.pack(padx=8)
        self.status = tk.Label(root, text="", font=("Segoe UI", 10), fg=FG, bg=BG, justify="left", anchor="w")
        self.status.pack(fill="x", padx=8, pady=(4, 0))
        self.metrics = tk.Label(root, text="", font=("Consolas", 9), fg=MUTED, bg=BG, anchor="w")
        self.metrics.pack(fill="x", padx=8)

        btns = tk.Frame(root, bg=BG)
        btns.pack(fill="x", padx=8, pady=6)
        mk = dict(font=("Segoe UI", 10), relief="flat", bg="#374151", fg=FG, activebackground="#4b5563",
                  activeforeground=FG, padx=6, pady=3)
        self.pause_btn = tk.Button(btns, text="Pause [Space]", command=self.toggle_pause, **mk)
        self.pause_btn.pack(side="left", expand=True, fill="x", padx=2)
        self.lock_btn = tk.Button(btns, text="Mode: auto [M]", command=self.cycle_lock, **mk)
        self.lock_btn.pack(side="left", expand=True, fill="x", padx=2)
        btns2 = tk.Frame(root, bg=BG)
        btns2.pack(fill="x", padx=8)
        tk.Button(btns2, text="Calibrate gaze [C]", command=self.calibrate, **mk).pack(
            side="left", expand=True, fill="x", padx=2)
        self.click_btn = tk.Button(btns2, text="", command=self.toggle_gaze_click, **mk)
        self.click_btn.pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(btns2, text="Quit [Q]", command=self.quit, **mk).pack(side="left", expand=True, fill="x", padx=2)
        tk.Label(root, text=LEGEND, font=("Segoe UI", 8), fg=MUTED, bg=BG, justify="left").pack(
            fill="x", padx=8, pady=(6, 8))

        for key, fn in (("<space>", self.toggle_pause), ("m", self.cycle_lock), ("c", self.calibrate),
                        ("q", self.quit), ("<Escape>", self.quit)):
            root.bind(key, lambda e, f=fn: f())
        root.protocol("WM_DELETE_WINDOW", self.quit)

        root.update_idletasks()
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        # bottom-right corner of the work area (above the task bar), any DPI scaling
        right, bottom = _work_area(sw, sh)
        pad = max(16, sh // 60)
        title_bar = int(root.winfo_fpixels("0.4i"))
        root.geometry(f"+{right - root.winfo_reqwidth() - pad}+"
                      f"{max(0, bottom - root.winfo_reqheight() - title_bar - pad)}")
        self.halo = CursorHalo(root) if show_overlay else None
        self.calib = None
        self._photo = None
        self._last_preview = 0.0
        self._calib_msg = ""
        self._closing = False

    # --------------------------------------------------------------- actions
    def toggle_pause(self):
        self.engine.toggle_pause()

    def cycle_lock(self):
        self.engine.cycle_lock()

    def toggle_gaze_click(self):
        self.engine.set_gaze_click("dwell" if self.engine.cfg.gaze.click == "blink" else "blink")

    def calibrate(self):
        if self.calib is None or self.calib.done:
            self.calib = CalibrationScreen(self.root, self.engine, self._calib_done)

    def _calib_done(self, res):
        self._calib_msg = (f"Gaze calibrated: mean error {res['mean_error_px']:.0f}px" if res.get("ok")
                           else f"Calibration: {res.get('reason')}")

    def quit(self):
        self._closing = True
        self.root.quit()

    # ---------------------------------------------------------------- render
    def tick(self):
        if self._closing:
            return
        s = self.engine.snapshot
        if self.halo:
            self.halo.update(s)
        now = time.perf_counter()
        if now - self._last_preview > 1 / 24:
            self._last_preview = now
            self._render_panel(s)
        self.root.after(15, self.tick)

    def _render_panel(self, s: Snapshot):
        label = "PAUSED" if s.paused else ("CALIBRATING" if s.calibrating else MODE_TEXT.get(s.mode, s.mode))
        self.badge.config(text=f"{label}  ·  {s.state}", bg=_mode_colour(s))
        if s.preview is not None:
            from PIL import Image, ImageTk
            rgb = s.preview[:, :, ::-1]
            self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.preview.config(image=self._photo)
        hand = "visible" if s.hand_visible else "-"
        face = "visible" if s.face_visible else "-"
        cal = "calibrated" if s.gaze_calibrated else "NOT calibrated (press C)"
        msg = self._calib_msg or s.message
        self.status.config(text=f"Hand: {hand}    Face: {face}\nGaze: {cal}" + (f"\n{msg}" if msg else ""))
        self.metrics.config(text=f"{s.fps:5.1f} fps   latency {s.latency_ms:5.1f} ms")
        self.pause_btn.config(text="Resume [Space]" if s.paused else "Pause [Space]")
        self.lock_btn.config(text=f"Mode: {s.lock} [M]")
        self.click_btn.config(text=f"Gaze click: {s.gaze_click}")
