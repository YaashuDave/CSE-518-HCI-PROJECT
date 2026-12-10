"""Guided live validation with a real user (single-participant evaluation).

Runs the real engine on the live webcam (the OS cursor is never moved: a
recording backend captures every click) and walks the user through timed
tasks. Every frame's raw landmarks are recorded, so the *legacy* logic can be
replayed on exactly the same data, giving a real old-vs-new comparison.

Tasks (~8 min)
  steady     hold the open hand still           -> cursor jitter (raw / legacy filter / 1-Euro)
  sweep      sweep the hand left-right          -> lag of each filter
  pinch      cued pinches at normal distance    -> click precision / recall, click displacement
  pinch_far  cued pinches ~1 m from the camera  -> distance robustness
  hold       cued long pinch-holds              -> repeated (unintended) clicks
  presence   keep the hand up for 30 s          -> real detection dropouts, mode switches
  reading    read with normal blinking, no hand -> false blink clicks (Midas touch)
  blink      cued deliberate ~1 s blinks        -> blink-click recognition
  gaze       9-point calibration + 9 validation targets -> gaze accuracy (px)

Usage:  python -m evaluation.live_check            (Space = start/next, S = skip, Esc = finish & save)
        python -m evaluation.live_check --analyse evaluation/results/live/live_XXXX.npz
"""
from __future__ import annotations

import argparse
import json
import os
import time
import tkinter as tk

import numpy as np

from touchless.config import AppConfig, FilterConfig, GazeConfig, HandConfig
from touchless.filters import ExponentialSmoother, OneEuroFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "evaluation", "results", "live")
LEGACY_HZ = 5.6

READING = ("Touchless interaction provides an alternative to mouse, keyboard and touchscreen input in situations "
           "where physical contact is inconvenient, inaccessible or undesirable - assistive technology, sterile "
           "environments, public kiosks and smart displays. Read this text calmly and blink as you normally would. "
           "Do not try to suppress or force blinks. The system should NOT click while you are just reading. "
           "If you finish, start again from the top until the timer runs out.")

TASKS = [
    dict(key="steady", title="Hold still", lock="hand", duration=10,
         text="Raise your open hand inside the cyan box and hold it as still as you comfortably can."),
    dict(key="sweep", title="Sweep", lock="hand", duration=12,
         text="Move your open hand smoothly left and right across the whole box, about one sweep per second."),
    dict(key="pinch", title="Pinch (normal distance)", lock="hand", duration=40,
         cues=[2.5 + 2.5 * i for i in range(15)], cue_len=1.2, cue_text="PINCH & RELEASE",
         text="Sit at your normal distance (~50-60 cm). Hold your hand up in the box with fingers OPEN and the thumb "
              "away from the index finger. At each cue, quickly touch thumb tip to index tip and open again (a 'tap'). "
              "The green PINCH light shows what the system sees."),
    dict(key="pinch_far", title="Pinch (far)", lock="hand", duration=28,
         cues=[2.5 + 2.5 * i for i in range(10)], cue_len=1.2, cue_text="PINCH & RELEASE",
         text="Move back to about 1 m from the camera (keep the hand visible). Same as before: open hand, quick "
              "thumb-to-index tap at each cue."),
    dict(key="hold", title="Pinch and hold", lock="hand", duration=28,
         cues=[2.5 + 5 * i for i in range(5)], cue_len=3.0, cue_text="PINCH & HOLD",
         text="Back to normal distance, hand open. When the cue appears, pinch and KEEP holding until it disappears "
              "(3 s), then open again. (Checks that holding does not fire repeated clicks.)"),
    dict(key="presence", title="Keep your hand up", lock="auto", duration=30,
         text="Keep your hand up in view for 30 s. Move it around naturally, turn it a little, but don't lower it."),
    dict(key="handoff", title="Switching hand <-> gaze", lock="auto", duration=44,
         cues=[3.0 + 5 * i for i in range(8)], cue_len=1.5,
         cue_texts=["HAND DOWN", "HAND UP"] * 4,
         text="Look at the screen. Start with your hand UP in the box. Follow the cues: lower your hand completely "
              "out of view on HAND DOWN, raise it back into the box on HAND UP. Keep looking at the screen."),
    dict(key="reading", title="Read (no hand)", lock="gaze", duration=60, reading=True,
         text="Lower your hand completely. Read the text below and blink normally for 60 s."),
    dict(key="blink", title="Deliberate blinks", lock="gaze", duration=42,
         cues=[2.0 + 4 * i for i in range(10)], cue_len=1.0, cue_text="CLOSE EYES ~1 s",
         text="Hand down. When the cue appears, close your eyes for about one second, then open them."),
    dict(key="gaze", title="Gaze accuracy", lock="gaze", duration=0, gaze=True,
         text="Gaze calibration (follow the dot), then look at 9 more dots as they appear. Keep your head still."),
]


# ============================================================== recording
class Recorder:
    def __init__(self, engine, cursor):
        self.e, self.cursor = engine, cursor
        self.t, self.mode, self.state, self.cur = [], [], [], []
        self.hand, self.ear, self.face, self.task = [], [], [], []
        self.eyevec = []
        self.current = ""
        self.marks = {}            # task -> dict(start, end, cues=[abs times])
        orig = engine.step

        def step(frame, t):
            snap = orig(frame, t)
            self.t.append(t)
            self.mode.append(snap.mode)
            self.state.append(snap.state)
            self.cur.append(snap.cursor_px)
            lm = engine.last_hand_lm
            self.hand.append(np.full((21, 3), np.nan) if lm is None else lm)
            self.ear.append(np.nan if engine.last_eye is None else engine.last_eye.ear)
            self.eyevec.append(np.full(6, np.nan) if engine.last_eye is None else engine.last_eye.vector)
            self.face.append(snap.face_visible)
            self.task.append(self.current)
            return snap
        engine.step = step

    def arrays(self):
        ev = self.cursor.events
        return dict(t=np.array(self.t), mode=np.array(self.mode), state=np.array(self.state),
                    cursor=np.array(self.cur, float), hand=np.array(self.hand), ear=np.array(self.ear), eyevec=np.array(self.eyevec).reshape(-1, 6),
                    face=np.array(self.face), task=np.array(self.task),
                    ev_t=np.array([e[0] for e in ev]), ev_kind=np.array([e[1] for e in ev]),
                    ev_pos=np.array([e[3] for e in ev], float).reshape(-1, 2),
                    marks=json.dumps(self.marks), screen=np.array(self.cursor.size),
                    aspect=self.e.last_aspect, extra=json.dumps(getattr(self, "extra", {})))


# =============================================================== analysis
def _mask(d, task):
    return d["task"] == task


def _palm_px(d, idx):
    """Raw (unfiltered) palm -> screen px through the interaction box."""
    cfg = HandConfig()
    lm = d["hand"][idx]
    palm = lm[:, [0, 5, 9, 13, 17], :2].mean(axis=1)
    (x0, x1), (y0, y1) = cfg.box_x, cfg.box_y
    p = np.stack([(palm[:, 0] - x0) / (x1 - x0), (palm[:, 1] - y0) / (y1 - y0)], axis=1).clip(0, 1)
    return p * (d["screen"] - 1)


def _replay_filter(t, raw_px, f, screen):
    """Filter parameters are defined in normalised units -> filter there, report px."""
    scale = np.asarray(screen, float) - 1
    return np.array([f(x / scale, ti) for x, ti in zip(raw_px, t)]) * scale


def _rms_jitter(x, win: int = 15):
    """High-frequency jitter: RMS deviation from a centred 0.5 s moving average,
    so slow drift of a hand that is 'held still' is not counted as jitter."""
    x = np.asarray(x, float)
    if len(x) <= win:
        return float("nan")
    k = np.ones(win) / win
    smooth = np.stack([np.convolve(x[:, i], k, mode="valid") for i in range(2)], axis=1)
    h = win // 2
    resid = x[h:h + len(smooth)] - smooth
    return float(np.sqrt(np.mean(np.sum(resid ** 2, axis=1))))


def _lag_ms(t, ref, sig):
    """Delay of sig behind ref (x coordinate) by cross-correlation."""
    dt = float(np.median(np.diff(t)))
    a, b = ref[:, 0] - ref[:, 0].mean(), sig[:, 0] - sig[:, 0].mean()
    best, best_k = -np.inf, 0
    for k in range(0, min(40, len(a) // 3)):
        c = float(np.dot(a[: len(a) - k], b[k:]))
        if c > best:
            best, best_k = c, k
    return best_k * dt * 1000.0


def _legacy_pinch_events(t, hand, hz=LEGACY_HZ):
    """Legacy rule (abs. thumb-index distance < 0.04, 0.6 s cooldown), run at the legacy frame rate."""
    out, last, nxt = [], -1e9, -1e9
    for ti, lm in zip(t, hand):
        if ti < nxt or np.isnan(lm[0, 0]):
            continue
        nxt = ti + 1.0 / hz
        if np.hypot(*(lm[8, :2] - lm[4, :2])) < 0.04 and ti - last > 0.6:
            out.append(ti)
            last = ti
    return np.array(out)


def _current_pinch_events(t, hand, aspect):
    """Replay the *current* HandController on recorded landmarks (the code may have
    improved since the session was recorded). Returns press times."""
    from touchless.hand import HandController, HandFeatures
    ctrl = HandController(HandConfig(), FilterConfig())
    times, seen = [], False
    for ti, lm in zip(t, hand):
        if np.isnan(lm[0, 0]):
            if seen:
                ctrl.lost()
            continue
        seen = True
        for kind, _p in ctrl.update(HandFeatures.from_landmarks(lm, aspect), ti).actions:
            if kind in ("click", "down"):
                times.append(ti)
    return np.array(times)


def _score(cues, cue_win, events, t0, t1):
    events = events[(events >= t0) & (events <= t1)]
    hit, extra = 0, 0
    used = np.zeros(len(events), bool)
    for c in cues:
        inwin = np.where((events >= c) & (events <= c + cue_win) & ~used)[0]
        if len(inwin):
            hit += 1
            used[inwin[0]] = True
    extra = int((~used).sum())
    n = len(cues)
    prec = hit / (hit + extra) if hit + extra else 1.0
    rec = hit / n if n else 1.0
    return {"cues": n, "detected": hit, "extra_clicks": extra, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def analyse(d) -> dict:
    marks = json.loads(str(d["marks"]))
    t = d["t"]
    res = {"frames": int(len(t))}
    if len(t) > 10:
        dt = np.diff(t)
        res["fps_median"] = float(1.0 / np.median(dt[dt > 0]))
    press = np.isin(d["ev_kind"], ["click", "down"])
    ev_t = d["ev_t"][press]
    ev_pos = d["ev_pos"][press]
    has_hand = ~np.isnan(d["hand"][:, 0, 0])

    def window(key):
        m = marks.get(key)
        if not m or m.get("end") is None:
            return None
        return m, d["task"] == key

    # ---- jitter
    w = window("steady")
    if w:
        m, sel = w
        idx = np.where(sel & has_hand & (t >= m["start"] + 2.0))[0]
        if len(idx) > 30:
            raw = _palm_px(d, idx)
            ts = t[idx]
            fc = FilterConfig()
            res["steady"] = {
                "frames": int(len(idx)),
                "jitter_raw_px": _rms_jitter(raw),
                "jitter_legacy_ema_px": _rms_jitter(_replay_filter(ts, raw, ExponentialSmoother(0.2), d["screen"])[10:]),
                "jitter_one_euro_px": _rms_jitter(_replay_filter(ts, raw, OneEuroFilter(fc.min_cutoff, fc.beta), d["screen"])[10:]),
                "jitter_live_cursor_px": _rms_jitter(d["cursor"][idx]),
            }
    # ---- lag
    w = window("sweep")
    if w:
        m, sel = w
        idx = np.where(sel & has_hand)[0]
        if len(idx) > 60:
            raw, ts = _palm_px(d, idx), t[idx]
            fc = FilterConfig()
            eu = _replay_filter(ts, raw, OneEuroFilter(fc.min_cutoff, fc.beta), d["screen"])
            ema = _replay_filter(ts, raw, ExponentialSmoother(0.2), d["screen"])
            res["sweep"] = {
                "lag_one_euro_ms": _lag_ms(ts, raw, eu), "lag_legacy_ema_ms": _lag_ms(ts, raw, ema),
                "err_one_euro_px": float(np.mean(np.linalg.norm(eu - raw, axis=1))),
                "err_legacy_ema_px": float(np.mean(np.linalg.norm(ema - raw, axis=1))),
                "hand_detected_fraction": float(has_hand[sel].mean()),
            }
    # ---- pinch tasks
    for key, win in (("pinch", 2.0), ("pinch_far", 2.0), ("hold", 3.5)):
        w = window(key)
        if not w:
            continue
        m, sel = w
        t0, t1 = m["start"], m["end"]
        cues = np.array(m["cues"])
        new = _score(cues, win, ev_t, t0, t1)
        leg = _score(cues, win, _legacy_pinch_events(t[sel], d["hand"][sel]), t0, t1)
        cur_t = _current_pinch_events(t[sel], d["hand"][sel], float(d["aspect"]))
        r = {"new": _score(cues, win, cur_t, t0, t1), "new_as_recorded": new, "legacy_replay": leg}
        if key != "hold":
            # click displacement: where the click landed vs. where the cursor rested before the cue
            offs_new, offs_no_rb = [], []
            fc = FilterConfig()
            idx_all = np.where(sel & has_hand)[0]
            raw_all = _palm_px(d, idx_all) if len(idx_all) else np.zeros((0, 2))
            eu_all = (_replay_filter(t[idx_all], raw_all, OneEuroFilter(fc.min_cutoff, fc.beta), d["screen"])
                      if len(idx_all) else raw_all)
            for c in cues:
                pre = np.where((t[idx_all] >= c - 0.6) & (t[idx_all] < c))[0]
                k = np.where((ev_t >= c) & (ev_t <= c + win))[0]
                if len(pre) < 3 or not len(k):
                    continue
                rest = np.median(eu_all[pre], axis=0)
                offs_new.append(np.linalg.norm(ev_pos[k[0]] - rest))
                j = np.searchsorted(t[idx_all], ev_t[k[0]]) - 1
                if j >= 0:
                    offs_no_rb.append(np.linalg.norm(eu_all[j] - rest))
            if offs_new:
                r["click_offset_px_median"] = float(np.median(offs_new))
                r["click_offset_without_rollback_px_median"] = float(np.median(offs_no_rb)) if offs_no_rb else None
        hs = d["hand"][sel]
        sizes = []
        for lm in hs:
            if not np.isnan(lm[0, 0]):
                l2 = lm[:, :2] * np.array([float(d["aspect"]), 1.0])
                sizes.append(np.linalg.norm(l2[0] - l2[9]))
        r["median_palm_size"] = float(np.median(sizes)) if sizes else None
        res[key] = r
    # ---- presence / mode stability
    w = window("presence")
    if w:
        m, sel = w
        det = has_hand[sel]
        modes = d["mode"][sel]
        new_sw = int(np.sum((modes[:-1] == "hand") & (modes[1:] != "hand")))
        # legacy: hand->eye switch on every frame the detector misses, at the legacy frame rate
        ts = t[sel]
        keep, nxt = [], -1e9
        for i, ti in enumerate(ts):
            if ti >= nxt:
                keep.append(i)
                nxt = ti + 1 / LEGACY_HZ
        dl = det[keep]
        leg_sw = int(np.sum(dl[:-1] & ~dl[1:]))
        mins = (m["end"] - m["start"]) / 60
        res["presence"] = {"detection_rate": float(det.mean()), "dropout_rate": float(1 - det.mean()),
                           "new_switches_per_min": new_sw / mins, "legacy_replay_switches_per_min": leg_sw / mins}
    # ---- intended hand <-> gaze switching
    w = window("handoff")
    if w:
        m, sel = w
        ts, modes, det = t[sel], d["mode"][sel], has_hand[sel]
        want = ["gaze", "hand"] * 4                       # mode expected after each cue
        cues = m["cues"]
        sw_t = [ts[i] for i in range(1, len(ts)) if modes[i] != modes[i - 1]]
        lat, extra_new = [], 0
        for k, c in enumerate(cues):
            nxt = cues[k + 1] if k + 1 < len(cues) else m["end"]
            hit = [ts[i] - c for i in range(1, len(ts)) if c <= ts[i] < nxt and modes[i] == want[k]
                   and modes[i - 1] != want[k]]
            if hit:
                lat.append(hit[0])
        expected = len(cues)
        extra_new = max(0, len([x for x in sw_t if x >= cues[0]]) - expected)
        # legacy: mode = hand if detected this frame else eyes, at the legacy frame rate
        keep, nxt_t = [], -1e9
        for i, ti in enumerate(ts):
            if ti >= nxt_t:
                keep.append(i)
                nxt_t = ti + 1 / LEGACY_HZ
        dl, tl = det[keep], ts[keep]
        leg_sw = [tl[i] for i in range(1, len(dl)) if dl[i] != dl[i - 1] and tl[i] >= cues[0]]
        res["handoff"] = {"cues": expected, "switches_completed": len(lat),
                          "switch_latency_median_s": float(np.median(lat)) if lat else None,
                          "extra_switches_new": int(extra_new),
                          "legacy_replay_switches": len(leg_sw),
                          "extra_switches_legacy": int(max(0, len(leg_sw) - expected))}
    # ---- blinks
    from evaluation.simulate import legacy_blink_clicks
    from touchless.gaze import BlinkDetector
    gc = GazeConfig()
    for key in ("reading", "blink"):
        w = window(key)
        if not w:
            continue
        m, sel = w
        ts, ear = t[sel], d["ear"][sel]
        ok = ~np.isnan(ear)
        det = BlinkDetector(gc.ear_closed_ratio, gc.ear_open_ratio)
        closed, durations = [], []
        for ti, e in zip(ts[ok], ear[ok]):
            c, fin = det.update(e, ti)
            closed.append(c)
            if fin is not None:
                durations.append(fin)
        closed = np.array(closed)
        clicks = ev_t[(ev_t >= m["start"]) & (ev_t <= m["end"])]
        # legacy double-blink rule on the same eye-closure signal, at the legacy frame rate
        tt = ts[ok]
        keep, nxt = [], -1e9
        for i, ti in enumerate(tt):
            if ti >= nxt:
                keep.append(i)
                nxt = ti + 1 / LEGACY_HZ
        leg = np.array(legacy_blink_clicks(tt[keep], closed[keep])) if len(keep) else np.array([])
        mins = (m["end"] - m["start"]) / 60
        det2, cc = BlinkDetector(gc.ear_closed_ratio, gc.ear_open_ratio), []
        for ti, e in zip(ts[ok], ear[ok]):
            _, fin = det2.update(e, ti)
            if fin is not None and gc.blink_click_min_s <= fin <= gc.blink_click_max_s:
                cc.append(ti)
        cur_clicks = np.array(cc)
        r = {"face_tracked_fraction": float(ok.mean()) if len(ok) else 0.0, "blinks_detected": len(durations),
             "blink_rate_per_min": len(durations) / mins,
             "blink_duration_median_s": float(np.median(durations)) if durations else None}
        if key == "reading":
            r.update(new_false_clicks_per_min=len(cur_clicks) / mins,
                     new_as_recorded_false_clicks_per_min=len(clicks) / mins,
                     legacy_replay_false_clicks_per_min=len(leg) / mins)
        else:
            cues = np.array(m["cues"])
            r["new"] = _score(cues, 4.0, cur_clicks, m["start"], m["end"])
            r["new_as_recorded"] = _score(cues, 4.0, clicks, m["start"], m["end"])
            r["legacy_replay_note"] = ("legacy needs a double blink, so single deliberate blinks are not a fair "
                                       "comparison; see 'reading' for its false-click rate")
        res[key] = r
    extra = json.loads(str(d["extra"])) if "extra" in d else {}
    if extra.get("gaze"):
        res["gaze"] = extra["gaze"]
    return res


# ===================================================================== UI
class LiveCheck:
    def __init__(self, root, engine, recorder, out_path, only=None):
        self.root, self.e, self.rec, self.out_path = root, engine, recorder, out_path
        self.only = set(only or [t["key"] for t in TASKS])
        self.i, self.phase = 0, "intro"
        root.title("Touchless - live validation")
        root.configure(bg="#111827")
        k = max(1.0, root.winfo_fpixels("1i") / 96.0)
        root.geometry(f"{int(980 * k)}x{int(780 * k)}+40+40")
        mk = dict(bg="#111827", fg="#e5e7eb")
        self.title = tk.Label(root, font=("Segoe UI", 20, "bold"), **mk)
        self.title.pack(pady=(14, 4))
        self.text = tk.Label(root, font=("Segoe UI", 13), wraplength=int(900 * k), justify="left", **mk)
        self.text.pack(padx=20)
        self.cue = tk.Label(root, font=("Segoe UI", 40, "bold"), bg="#111827", fg="#2dd4bf")
        self.cue.pack(pady=6)
        self.light = tk.Label(root, text="", font=("Segoe UI", 14, "bold"), bg="#111827", fg="#22c55e")
        self.light.pack()
        self.preview = tk.Label(root, bg="black")
        self.preview.pack()
        self.status = tk.Label(root, font=("Consolas", 11), **{**mk, "fg": "#9ca3af"})
        self.status.pack(pady=6)
        self.reading = tk.Label(root, font=("Georgia", 15), wraplength=int(900 * k), justify="left",
                                bg="#f9fafb", fg="#111827", padx=16, pady=12)
        root.attributes("-topmost", True)          # never get lost behind other windows
        root.bind("<space>", lambda e: self.space())
        root.bind("s", lambda e: self.skip())
        root.bind("<Escape>", lambda e: self.finish())
        self._photo = None
        self.show_intro()
        self.tick()

    @property
    def task(self):
        return TASKS[self.i]

    def show_intro(self):
        while self.i < len(TASKS) and self.task["key"] not in self.only:
            self.i += 1
        if self.i >= len(TASKS):
            self.finish()
            return
        T = self.task
        self.phase = "intro"
        self.e.set_lock(T["lock"])
        sel = [x["key"] for x in TASKS if x["key"] in self.only]
        self.title.config(text=f"{sel.index(T['key']) + 1}/{len(sel)}  {T['title']}")
        self.text.config(text=T["text"] + "\n\nPress SPACE to start  ·  S to skip  ·  ESC to finish")
        self.cue.config(text="")
        self.reading.pack_forget()

    def space(self):
        if self.phase == "intro":
            if self.task.get("gaze"):
                self.run_gaze()
            else:
                self.start()
        elif self.phase == "done":
            self.i += 1
            self.show_intro()

    def skip(self):
        if self.phase in ("intro", "done"):
            self.i += 1
            self.show_intro()

    def start(self):
        T = self.task
        self.phase = "run"
        self.t0 = time.perf_counter()
        self.rec.current = T["key"]
        self.rec.marks[T["key"]] = {"start": self.t0, "end": None,
                                    "cues": [self.t0 + c for c in T.get("cues", [])]}
        self.text.config(text=T["text"])
        if T.get("reading"):
            self.reading.config(text=READING)
            self.reading.pack(padx=20, pady=6)

    def end_task(self):
        T = self.task
        self.rec.marks[T["key"]]["end"] = time.perf_counter()
        self.rec.current = ""
        self.phase = "done"
        self.cue.config(text="")
        self.reading.pack_forget()
        remaining = [x for x in TASKS[self.i + 1:] if x["key"] in self.only]
        if not remaining:
            self.text.config(text="All tasks done - saving results ...")
            self.root.after(800, self.finish)
        else:
            self.text.config(text="Done. Press SPACE for the next task.")

    def tick(self):
        s = self.e.snapshot
        if self.phase == "run":
            T = self.task
            el = time.perf_counter() - self.t0
            cue = ""
            for k, c in enumerate(T.get("cues", [])):
                if c <= el < c + T.get("cue_len", 1.0):
                    cue = T["cue_texts"][k] if "cue_texts" in T else T["cue_text"]
            self.cue.config(text=cue)
            self.status.config(text=f"{T['duration'] - el:4.0f} s left   |   mode {s.mode:5s}  state {s.state:10s}  "
                                    f"{s.fps:4.1f} fps  {s.latency_ms:4.1f} ms")
            if el >= T["duration"]:
                self.end_task()
        else:
            self.status.config(text=f"mode {s.mode}  hand {'yes' if s.hand_visible else '-'}  "
                                    f"face {'yes' if s.face_visible else '-'}  {s.fps:4.1f} fps  {s.latency_ms:4.1f} ms")
        self.light.config(text="● PINCH" if s.state in ("pinch", "drag") else
                          ("● EYES CLOSED" if s.state == "blink" else ""))
        if s.preview is not None:
            from PIL import Image, ImageTk
            k = max(1.0, self.root.winfo_fpixels("1i") / 96.0) * 1.4
            img = Image.fromarray(s.preview[:, :, ::-1]).resize((int(320 * k), int(240 * k)))
            self._photo = ImageTk.PhotoImage(img)
            self.preview.config(image=self._photo)
        self.root.after(30, self.tick)

    # ---------------------------------------------------------------- gaze
    def run_gaze(self):
        from touchless.ui import CalibrationScreen
        self.phase = "run"
        self.rec.current = "gaze"
        CalibrationScreen(self.root, self.e, self._after_calibration)

    def _after_calibration(self, res):
        self.calib_res = res
        if not res.get("ok"):
            self.rec.extra = {**getattr(self.rec, "extra", {}), "gaze": {"calibration": res}}
            self.root.after(1500, self.end_task)
            return
        self.root.after(2000, self._validate)

    def _validate(self):
        from touchless.gaze import calibration_targets
        rng = np.random.default_rng(7)
        pts = [(float(x), float(y)) for x, y in rng.uniform(0.15, 0.85, size=(9, 2))]
        win = tk.Toplevel(self.root)
        win.attributes("-fullscreen", True)
        win.attributes("-topmost", True)
        c = tk.Canvas(win, bg="black", highlightthickness=0)
        c.pack(fill="both", expand=True)
        W, H = win.winfo_screenwidth(), win.winfo_screenheight()
        samples, state = [], {"k": 0, "t0": time.perf_counter(), "buf": []}

        def step():
            k = state["k"]
            if k >= len(pts):
                win.destroy()
                errs = [s["error_px"] for s in samples if s["error_px"] is not None]
                self.rec.extra = {**getattr(self.rec, "extra", {}), "gaze": {
                    "calibration": self.calib_res, "validation_points": samples,
                    "mean_error_px": float(np.mean(errs)) if errs else None,
                    "median_error_px": float(np.median(errs)) if errs else None,
                    "mean_error_pct_of_width": float(np.mean(errs) / W * 100) if errs else None}}
                self.end_task()
                return
            x, y = pts[k][0] * W, pts[k][1] * H
            el = time.perf_counter() - state["t0"]
            c.delete("all")
            c.create_oval(x - 10, y - 10, x + 10, y + 10, fill="#f59e0b", outline="")
            c.create_text(W / 2, H - 40, text=f"look at the dot  {k + 1}/9", fill="#9ca3af", font=("Segoe UI", 14))
            s = self.e.snapshot
            if el > 0.8 and s.mode == "gaze" and s.state == "gaze":
                state["buf"].append(s.cursor_px)
            if el > 2.0:
                b = np.array(state["buf"], float)
                err = float(np.linalg.norm(np.median(b, axis=0) - (x, y))) if len(b) >= 5 else None
                samples.append({"target": (x, y), "n": int(len(b)), "error_px": err})
                state.update(k=k + 1, t0=time.perf_counter(), buf=[])
            win.after(16, step)
        step()

    # -------------------------------------------------------------- finish
    def finish(self):
        if self.phase == "run" and self.rec.current:
            m = self.rec.marks.get(self.rec.current)
            if m is not None and m.get("end") is None:
                m["end"] = time.perf_counter()
            self.rec.current = ""
        self.root.quit()


def report(res: dict) -> str:
    def g(d, *ks, fmt="{:.2f}"):
        for k in ks:
            if not isinstance(d, dict) or k not in d or d[k] is None:
                return "–"
            d = d[k]
        return fmt.format(d)
    L = ["## Live single-user validation (real webcam data)", "",
         "One participant (the developer), real webcam, guided tasks (`python -m evaluation.live_check`). The legacy "
         "logic is *replayed on the same recorded landmarks*, so old and new are compared on identical input. "
         "n = 1: these numbers validate the simulation trends; they are not a usability study.", "",
         f"Processing rate during the session: {g(res, 'fps_median', fmt='{:.1f}')} fps.", "",
         "| Measure | Legacy logic (replayed) | New system |", "|---|---|---|",
         f"| Cursor jitter at rest (px RMS; raw = {g(res, 'steady', 'jitter_raw_px', fmt='{:.1f}')}) | "
         f"{g(res, 'steady', 'jitter_legacy_ema_px', fmt='{:.1f}')} | {g(res, 'steady', 'jitter_one_euro_px', fmt='{:.1f}')} |",
         f"| Cursor lag while sweeping (ms) | {g(res, 'sweep', 'lag_legacy_ema_ms', fmt='{:.0f}')} | "
         f"{'< 33 (under 1 frame)' if g(res, 'sweep', 'lag_one_euro_ms', fmt='{:.0f}') == '0' else g(res, 'sweep', 'lag_one_euro_ms', fmt='{:.0f}')} |",
         f"| Tracking error while sweeping (px) | {g(res, 'sweep', 'err_legacy_ema_px', fmt='{:.0f}')} | "
         f"{g(res, 'sweep', 'err_one_euro_px', fmt='{:.0f}')} |",
         f"| Pinch clicks, normal distance (F1) | {g(res, 'pinch', 'legacy_replay', 'f1')} | {g(res, 'pinch', 'new', 'f1')} |",
         f"| Pinch clicks, ~1 m (F1) | {g(res, 'pinch_far', 'legacy_replay', 'f1')} | {g(res, 'pinch_far', 'new', 'f1')} |",
         f"| Extra clicks during 5 × 3 s pinch-holds | {g(res, 'hold', 'legacy_replay', 'extra_clicks', fmt='{:d}')} | "
         f"{g(res, 'hold', 'new', 'extra_clicks', fmt='{:d}')} |",
         f"| Click displacement from rest position (px, median) | {g(res, 'pinch', 'click_offset_without_rollback_px_median', fmt='{:.1f}')} (no rollback) | "
         f"{g(res, 'pinch', 'click_offset_px_median', fmt='{:.1f}')} |",
         f"| Unintended hand→gaze switches / min (dropout {g(res, 'presence', 'dropout_rate', fmt='{:.1%}')}) | "
         f"{g(res, 'presence', 'legacy_replay_switches_per_min', fmt='{:.1f}')} | {g(res, 'presence', 'new_switches_per_min', fmt='{:.1f}')} |",
         f"| Intended hand/gaze switches completed (of {g(res, 'handoff', 'cues', fmt='{:d}')}); median switch time | "
         f"– | {g(res, 'handoff', 'switches_completed', fmt='{:d}')}; {g(res, 'handoff', 'switch_latency_median_s', fmt='{:.2f}')} s |",
         f"| Extra (unintended) switches during the switching task | {g(res, 'handoff', 'extra_switches_legacy', fmt='{:d}')} | "
         f"{g(res, 'handoff', 'extra_switches_new', fmt='{:d}')} |",
         f"| False blink clicks / min while reading ({g(res, 'reading', 'blink_rate_per_min', fmt='{:.0f}')} blinks/min) | "
         f"{g(res, 'reading', 'legacy_replay_false_clicks_per_min')} | {g(res, 'reading', 'new_false_clicks_per_min')} |",
         f"| Deliberate blinks recognised | n/a (needs double blink) | {g(res, 'blink', 'new', 'recall', fmt='{:.0%}')} |",
         f"| Gaze error after calibration (px, mean) | – | {g(res, 'gaze', 'mean_error_px', fmt='{:.0f}')} "
         f"({g(res, 'gaze', 'mean_error_pct_of_width', fmt='{:.1f}')} % of screen width) |", ""]
    return "\n".join(L)


def combine(spec_path: str) -> str:
    """Merge the valid tasks of several sessions (selection + reasons in
    ``sessions.json``) into one results table, re-analysed with the current code."""
    with open(spec_path, encoding="utf-8") as fh:
        spec = json.load(fh)
    cache, res = {}, {}
    for task, sel in spec["tasks"].items():
        sid = sel["session"]
        if sid not in cache:
            d = dict(np.load(os.path.join(OUT, f"live_{sid}.npz"), allow_pickle=False))
            cache[sid] = analyse(d)
        if task in cache[sid]:
            res[task] = cache[sid][task]
    res["fps_median"] = float(np.median([r["fps_median"] for r in cache.values() if "fps_median" in r]))
    if "gaze" in spec:
        res["gaze"] = spec["gaze"]
    with open(os.path.join(OUT, "live_combined.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=float)
    md = report(res)
    md = md.replace("| Pinch clicks, ~1 m (F1) | – | – |\n", "")
    lines = ["", "**Sessions used** (`evaluation/results/live/sessions.json`):", ""]
    for task, sel in spec["tasks"].items():
        lines.append(f"* {task}: session {sel['session']} – {sel['why']}")
    for task, why in spec.get("not_valid", {}).items():
        lines.append(f"* {task}: **not measured** – {why}")
    if "gaze" in spec:
        g = spec["gaze"]
        lines.append(f"* gaze: {g['source']} (the previous model measured live: {g['live_error_previous_model_px']:.0f} px)")
    return md + "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analyse", help="re-analyse a saved .npz recording")
    ap.add_argument("--combine", help="sessions.json: merge valid tasks of several sessions into LIVE_RESULTS.md")
    ap.add_argument("--tasks", nargs="+", choices=[t["key"] for t in TASKS], help="run only these tasks")
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    if a.combine:
        md = combine(a.combine)
        with open(os.path.join(OUT, "LIVE_RESULTS.md"), "w", encoding="utf-8") as fh:
            fh.write(md)
        import sys
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        print(md)
        return
    if a.analyse:
        d = dict(np.load(a.analyse, allow_pickle=False))
        res = analyse(d)
        path = a.analyse.replace(".npz", ".json")
    else:
        from touchless.camera import CameraStream
        from touchless.cursor import RecordingCursor, default_backend, make_dpi_aware
        from touchless.engine import Engine
        make_dpi_aware()
        size = default_backend().screen_size()
        cursor = RecordingCursor(size=size)
        cfg = AppConfig()
        cfg.show_panel = True
        print("Loading trackers ...")
        engine = Engine(cfg, cursor, calibration_path=None)
        rec = Recorder(engine, cursor)
        cam = CameraStream(cfg.camera.index, cfg.camera.width, cfg.camera.height, cfg.camera.fps)
        engine.start(cam)
        root = tk.Tk()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        LiveCheck(root, engine, rec, OUT, only=a.tasks)
        try:
            root.mainloop()
        finally:
            engine.stop()
            cam.release()
        d = rec.arrays()
        path = os.path.join(OUT, f"live_{stamp}.npz")
        np.savez_compressed(path, **d)
        res = analyse(d)
        path = path.replace(".npz", ".json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=float)
    md = report(res)
    with open(os.path.join(OUT, "LIVE_RESULTS.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(md)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
