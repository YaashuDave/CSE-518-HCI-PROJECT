"""Model-based simulation studies (ablations of each design decision).

Each study drives the *real* interaction code in ``touchless`` (and a faithful
re-implementation of the legacy logic) with synthetic input whose properties
are controlled and swept. This isolates the effect of one design decision at
a time, which a small user study cannot do. All assumptions are listed in
``ASSUMPTIONS`` and written to the results file; results are therefore
*model predictions*, complementing (not replacing) the user study.

Studies
  S1  pointer filtering: jitter vs. lag (raw / legacy EMA / 1-Euro), incl. parameter sweep
  S2  end-to-end target selection (closed-loop simulated user, Heisenberg pinch drift)
  S3  pinch detection across user-camera distance (precision / recall / F1)
  S4  mode-switch stability under hand-detection dropouts
  S5  blink selection: Midas-touch false clicks vs. intended-command success

Usage:  python -m evaluation.simulate [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from evaluation.synthetic import fitts_mt, make_hand, minimum_jerk
from touchless.config import FilterConfig, FusionConfig, GazeConfig, HandConfig
from touchless.filters import ExponentialSmoother, OneEuroFilter, PassThrough
from touchless.fusion import HAND, ModeManager
from touchless.gaze import BlinkDetector
from touchless.hand import HandController, HandFeatures

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "evaluation", "results")
SCREEN = np.array([1920.0, 1080.0])
NEW_HZ = 30.0

ASSUMPTIONS = {
    "screen_px": [1920, 1080],
    "new_pipeline_rate_hz": "30 (camera-bound; measured processing 8-12 ms/frame)",
    "legacy_pipeline_rate_hz": "measured in benchmark.json (processing + 100 ms pyautogui pause)",
    "landmark_noise_sd": "0.003 image units per landmark (~2 px at 640 px), swept 0.001-0.008",
    "hand_size": "palm size 0.12 image units (~60 cm from camera); swept 0.05-0.22 in S3",
    "pinch_palm_drift": "palm centre shifts 0.012 +- 0.004 image units while the pinch closes (~120 ms), swept in S2",
    "reach_model": "minimum-jerk trajectories, MT from Fitts' law a=0.25 s, b=0.18 s/bit",
    "selection_model": "user pinches once the displayed cursor is on the target and steady, or after 3 s",
    "natural_blinks": "17/min Poisson, duration lognormal median 0.20 s (sigma 0.35), 8% occur as quick double blinks",
    "intended_blink_commands": "legacy double-blink: blinks 0.20+-0.05 s, gap 0.20+-0.07 s; new: 'close eyes ~1 s' -> 0.80+-0.20 s",
    "detection_dropouts": "Markov dropouts with mean burst length 2 frames, rate swept 0-20%",
}


def legacy_rate():
    p = os.path.join(RESULTS, "benchmark.json")
    try:
        with open(p, encoding="utf-8") as fh:
            b = json.load(fh)
        return 1000.0 / (b["legacy"]["median_ms"] + b["cursor"]["pyautogui_default"]["median_ms"])
    except Exception:
        return 5.6


BOX = HandConfig()


def box_map(palm):
    (x0, x1), (y0, y1) = BOX.box_x, BOX.box_y
    return np.clip([(palm[0] - x0) / (x1 - x0), (palm[1] - y0) / (y1 - y0)], 0, 1)


def box_inverse(p):
    (x0, x1), (y0, y1) = BOX.box_x, BOX.box_y
    return np.array([x0 + p[0] * (x1 - x0), y0 + p[1] * (y1 - y0)])


def palm_noise(rng, sd):
    """Noise of the palm centre = mean of 5 noisy landmarks."""
    return rng.normal(0, sd / np.sqrt(5), 2)


# ===================================================================== S1
def s1_filters(rng, noise_sd=0.003, quick=False):
    """Jitter at rest and tracking error during reaches, same 30 Hz input."""
    hz = NEW_HZ
    dt = 1 / hz

    def evaluate(make_filter, n_rep):
        jit, lag = [], []
        for _ in range(n_rep):
            f = make_filter()
            # stationary 3 s
            p = rng.uniform(0.35, 0.65, 2)
            out = []
            for i in range(int(3 * hz)):
                out.append(box_map(f(p + palm_noise(rng, noise_sd), i * dt)))
            out = np.array(out[int(hz):]) * SCREEN
            jit.append(float(np.sqrt(np.mean(np.sum((out - out.mean(0)) ** 2, axis=1)))))
            # reach of 0.25 image units in 0.5 s
            f = make_filter()
            p0 = rng.uniform(0.3, 0.4, 2)
            p1 = p0 + 0.25 * np.array([np.cos(a := rng.uniform(0, 2 * np.pi)), np.sin(a)]) * np.array([1, 0.6])
            T = 0.5
            errs = []
            for i in range(int(0.3 * hz)):
                f(p0 + palm_noise(rng, noise_sd), i * dt)
            t0 = 0.3
            for i in range(int(T * hz)):
                t = i * dt
                true = minimum_jerk(p0, p1, T, t)
                est = f(true + palm_noise(rng, noise_sd), t0 + t)
                errs.append(np.linalg.norm((box_map(est) - box_map(true)) * SCREEN))
            lag.append(float(np.mean(errs)))
        return float(np.mean(jit)), float(np.mean(lag))

    n = 15 if quick else 40
    res = {"main": {}, "sweep_ema": [], "sweep_euro": []}
    res["main"]["raw"] = evaluate(PassThrough, n)
    res["main"]["legacy_ema_0.2"] = evaluate(lambda: ExponentialSmoother(0.2), n)
    fc = FilterConfig()
    res["main"]["one_euro"] = evaluate(lambda: OneEuroFilter(fc.min_cutoff, fc.beta, fc.d_cutoff), n)
    for a in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        j, l = evaluate(lambda: ExponentialSmoother(a), n // 2)
        res["sweep_ema"].append({"alpha": a, "jitter_px": j, "lag_px": l})
    for mc in (0.1, 0.2, 0.4, 0.7, 1.0, 2.0):
        for beta in (0.0, 5.0, 20.0, 40.0, 80.0, 150.0):
            j, l = evaluate(lambda: OneEuroFilter(mc, beta), n // 3)
            res["sweep_euro"].append({"min_cutoff": mc, "beta": beta, "jitter_px": j, "lag_px": l})
    res["main"] = {k: {"jitter_px": v[0], "lag_px": v[1]} for k, v in res["main"].items()}
    # noise-level sensitivity
    res["noise_sweep"] = []
    for sd in (0.001, 0.002, 0.004, 0.008):
        row = {"noise_sd": sd}
        row["legacy_ema_0.2"] = evaluate(lambda: ExponentialSmoother(0.2), n // 3)[0]
        row["one_euro"] = evaluate(lambda: OneEuroFilter(fc.min_cutoff, fc.beta), n // 3)[0]
        row["raw"] = evaluate(PassThrough, n // 3)[0]
        res["noise_sweep"].append(row)
    return res


# ===================================================================== S2
class LegacyHandPipeline:
    """Faithful model of the first prototype's hand-mode logic."""

    def __init__(self):
        self.prev = None
        self.last_click = -1e9

    def step(self, lm, t):
        palm = lm[[0, 5, 9, 13, 17], :2].mean(axis=0)
        target = palm * SCREEN                      # full-frame mapping
        self.prev = target if self.prev is None else self.prev + (target - self.prev) * 0.2
        click = None
        if np.hypot(*(lm[8, :2] - lm[4, :2])) < 0.04 and t - self.last_click > 0.6:
            click = self.prev.copy()
            self.last_click = t
        return self.prev.copy(), click


class NewHandPipeline:
    def __init__(self, rollback=True, filt="euro"):
        cfg = HandConfig()
        if not rollback:
            cfg.rollback_s = 0.0
        self.ctrl = HandController(cfg, FilterConfig())
        if filt == "ema":
            self.ctrl.filter = ExponentialSmoother(0.2)

    def step(self, lm, t):
        it = self.ctrl.update(HandFeatures.from_landmarks(lm), t)
        click = None
        for kind, pos in it.actions:
            if kind == "click":
                click = np.array(pos) * SCREEN
        return it.target * SCREEN, click


def s2_selection(rng, widths=(16, 24, 32, 48, 64), n_trials=150, drift=0.012, noise_sd=0.003,
                 legacy_hz=5.6, variants=None):
    """Closed-loop selection of circular targets with diameter W (px)."""
    variants = variants or {
        "legacy": (lambda: LegacyHandPipeline(), legacy_hz, "frame"),
        "new": (lambda: NewHandPipeline(), NEW_HZ, "box"),
        "new_no_rollback": (lambda: NewHandPipeline(rollback=False), NEW_HZ, "box"),
        "new_ema_filter": (lambda: NewHandPipeline(filt="ema"), NEW_HZ, "box"),
    }
    out = {}
    for name, (factory, hz, mapping) in variants.items():
        dt = 1 / hz
        rows = []
        for W in widths:
            hits, times = 0, []
            for _ in range(n_trials):
                pipe = factory()
                start = rng.uniform(0.15, 0.85, 2)
                tgt = rng.uniform(0.15, 0.85, 2)
                inv = (lambda p: p) if mapping == "frame" else box_inverse
                p_start, p_tgt = inv(start), inv(tgt)
                A = np.linalg.norm((tgt - start) * SCREEN)
                T = fitts_mt(max(A, W), W)
                motor = rng.normal(0, 0.15 * W / SCREEN[0] * (0.56 if mapping == "box" else 1.0), 2)
                p_aim = p_tgt + motor
                t, phase, steady_since, pinch_t0 = 0.0, "settle", None, None
                d_dir = np.array([rng.normal(0.2, 0.4), 1.0])
                d_dir /= np.linalg.norm(d_dir)
                d_mag = max(0.0, rng.normal(drift, drift / 3))
                click = None
                cursor = None
                while t < 6.0:
                    if phase == "settle":
                        palm, ap = p_start, 1.0
                        if t >= 0.4:
                            phase, t_move = "reach", t
                    elif phase == "reach":
                        palm, ap = minimum_jerk(p_start, p_aim, T, t - t_move), 1.0
                        if t - t_move >= T:
                            phase = "home"
                    elif phase == "home":
                        palm, ap = p_aim, 1.0
                        on = cursor is not None and np.linalg.norm(cursor - tgt * SCREEN) <= W / 2
                        steady_since = (steady_since or t) if on else None
                        if (steady_since is not None and t - steady_since >= 0.15) or t - t_move > 3.0:
                            phase, pinch_t0 = "pinch", t
                    else:  # pinch: thumb closes over 120 ms, palm drifts, hold, release
                        u = min(1.0, (t - pinch_t0) / 0.12)
                        palm = p_aim + d_dir * d_mag * u
                        ap = 1.0 - 0.92 * u if t - pinch_t0 < 0.35 else 1.0
                    lm = make_hand(palm=palm, pinch=ap, noise=noise_sd, rng=rng)
                    cursor, c = pipe.step(lm, t)
                    if c is not None and phase == "pinch":
                        click = c
                        break
                    t += dt
                if click is not None and np.linalg.norm(click - tgt * SCREEN) <= W / 2:
                    hits += 1
                times.append(t - 0.4 if click is not None else 6.0)
            rows.append({"W": W, "hit_rate": hits / n_trials, "time_s": float(np.mean(times))})
        out[name] = rows
    return out


# ===================================================================== S3
def pinch_sequence(rng, size, hz, duration=60.0, noise_sd=0.003):
    """Open-hand periods with natural aperture variation + intended pinches."""
    events, t = [], 1.0
    while t < duration - 2:
        hold = float(rng.choice([rng.uniform(0.12, 0.3), rng.uniform(0.6, 1.5)], p=[0.7, 0.3]))
        events.append((t, t + hold))
        t += hold + rng.uniform(1.0, 2.5)
    frames = []
    n = int(duration * hz)
    phase = rng.uniform(0, 2 * np.pi)
    for i in range(n):
        tt = i / hz
        ap = 0.75 + 0.25 * np.sin(2 * np.pi * 0.3 * tt + phase)       # relaxed hand, varying aperture
        for s, e in events:
            if s - 0.1 <= tt < s:
                ap = ap + (0.08 - ap) * (tt - (s - 0.1)) / 0.1
            elif s <= tt < e:
                ap = 0.08 + abs(rng.normal(0, 0.03))
        frames.append((tt, make_hand(palm=(0.5, 0.45), size=size, pinch=ap, noise=noise_sd, rng=rng)))
    return events, frames


def score_clicks(events, clicks):
    matched, fp = set(), 0
    for c in clicks:
        hit = [k for k, (s, e) in enumerate(events) if s - 0.05 <= c <= e + 0.25]
        if hit and hit[0] not in matched:
            matched.add(hit[0])
        else:
            fp += 1
    tp = len(matched)
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / len(events) if events else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "false_clicks": fp}


def s3_pinch(rng, legacy_hz, sizes=(0.05, 0.07, 0.09, 0.12, 0.16, 0.22), reps=3):
    res = {"legacy": [], "new": []}
    for size in sizes:
        acc = {"legacy": [], "new": []}
        for _ in range(reps):
            ev, frames = pinch_sequence(rng, size, NEW_HZ)
            ctrl = HandController(HandConfig(), FilterConfig())
            clicks = [t for t, lm in frames for a in ctrl.update(HandFeatures.from_landmarks(lm), t).actions
                      if a[0] in ("click", "down")]
            acc["new"].append(score_clicks(ev, clicks))
            # legacy runs at its own (slower) frame rate
            step = max(1, int(round(NEW_HZ / legacy_hz)))
            leg = LegacyHandPipeline()
            clicks = [t for t, lm in frames[::step] if leg.step(lm, t)[1] is not None]
            acc["legacy"].append(score_clicks(ev, clicks))
        for k in res:
            res[k].append({"size": size, **{m: float(np.mean([r[m] for r in acc[k]]))
                                             for m in ("precision", "recall", "f1", "false_clicks")}})
    return res


# ===================================================================== S4
def dropout_stream(rng, n, rate, burst=2.0):
    if rate <= 0:
        return np.ones(n, bool)
    p_end = 1 / burst
    p_start = rate * p_end / (1 - rate)
    out, missing = np.ones(n, bool), False
    for i in range(n):
        missing = (rng.random() >= p_end) if missing else (rng.random() < p_start)
        out[i] = not missing
    return out


def s4_modes(rng, legacy_hz, rates=(0.0, 0.02, 0.05, 0.1, 0.2), minutes=2.0):
    res = []
    for r in rates:
        n_new = int(minutes * 60 * NEW_HZ)
        det = dropout_stream(rng, n_new, r)
        m = ModeManager(FusionConfig())
        for i, d in enumerate(det):
            m.update(bool(d), True, i / NEW_HZ)
        new_sw = sum(1 for s in m.switches if s.old == HAND)
        n_leg = int(minutes * 60 * legacy_hz)
        det_l = dropout_stream(rng, n_leg, r)
        leg_sw = int(np.sum(det_l[:-1] & ~det_l[1:]))     # hand->eye switches
        res.append({"dropout_rate": r, "legacy_switches_per_min": leg_sw / minutes,
                    "new_switches_per_min": new_sw / minutes})
    return res


# ===================================================================== S5
def sample_closed(intervals, hz, t_end):
    t = np.arange(0, t_end, 1 / hz)
    closed = np.zeros(len(t), bool)
    for s, e in intervals:
        closed |= (t >= s) & (t < e)
    return t, closed


def legacy_blink_clicks(t, closed):
    """legacy rule: double blink (each 0.1-0.6 s, end-to-end interval < 0.4 s)."""
    clicks, det, start, last_end = [], False, 0.0, -1e9
    for ti, c in zip(t, closed):
        if c and not det:
            det, start = True, ti
        elif not c and det:
            det = False
            d = ti - start
            if 0.1 < d < 0.6:
                if ti - last_end < 0.4:
                    clicks.append(ti); last_end = 0
                else:
                    last_end = ti
    return clicks


def new_blink_clicks(t, closed, cfg=GazeConfig()):
    det = BlinkDetector(cfg.ear_closed_ratio, cfg.ear_open_ratio)
    clicks = []
    for ti, c in zip(t, closed):
        _, fin = det.update(0.08 if c else 0.30, ti)
        if fin is not None and cfg.blink_click_min_s <= fin <= cfg.blink_click_max_s:
            clicks.append(ti)
    return clicks


def natural_blinks(rng, duration):
    out, t = [], 0.0
    while True:
        t += rng.exponential(60 / 17)
        if t > duration:
            return out
        d = float(np.clip(rng.lognormal(np.log(0.2), 0.35), 0.07, 0.5))
        out.append((t, t + d))
        if rng.random() < 0.08:
            s = t + d + rng.uniform(0.08, 0.25)
            out.append((s, s + float(np.clip(rng.lognormal(np.log(0.18), 0.3), 0.07, 0.4))))
            t = s


def s5_blinks(rng, legacy_hz, minutes=30.0, n_cmd=300):
    dur = minutes * 60
    nb = natural_blinks(rng, dur)
    res = {}
    for name, hz, fn in (("legacy", legacy_hz, legacy_blink_clicks), ("new", NEW_HZ, new_blink_clicks)):
        t, c = sample_closed(nb, hz, dur)
        fp = len(fn(t, c)) / minutes
        ok = 0
        for _ in range(n_cmd):
            if name == "legacy":
                d1 = max(0.05, rng.normal(0.20, 0.05)); g = max(0.05, rng.normal(0.20, 0.07))
                d2 = max(0.05, rng.normal(0.20, 0.05))
                iv = [(1.0, 1.0 + d1), (1.0 + d1 + g, 1.0 + d1 + g + d2)]
            else:
                d = max(0.05, rng.normal(0.80, 0.20))
                iv = [(1.0, 1.0 + d)]
            off = rng.uniform(0, 1 / hz)                      # random phase vs. camera frames
            t, c = sample_closed([(s + off, e + off) for s, e in iv], hz, 4.0)
            ok += len(fn(t, c)) >= 1
        res[name] = {"false_clicks_per_min": fp, "command_success": ok / n_cmd}
    res["natural_blinks_per_min"] = len(nb) / minutes
    return res


# ===================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=518)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    lhz = legacy_rate()
    out = {"assumptions": ASSUMPTIONS, "legacy_rate_hz": lhz, "seed": a.seed}
    t0 = time.time()
    print(f"legacy loop rate {lhz:.2f} Hz")
    print("S1 filters ..."); out["s1_filters"] = s1_filters(rng, quick=a.quick)
    print("S2 selection ..."); out["s2_selection"] = s2_selection(rng, n_trials=60 if a.quick else 150, legacy_hz=lhz)
    print("S2 drift sweep ...")
    out["s2_drift_sweep"] = []
    for d in (0.0, 0.006, 0.012, 0.02):
        r = s2_selection(rng, widths=(24,), n_trials=40 if a.quick else 100, drift=d, legacy_hz=lhz,
                         variants={"new": (lambda: NewHandPipeline(), NEW_HZ, "box"),
                                   "new_no_rollback": (lambda: NewHandPipeline(rollback=False), NEW_HZ, "box")})
        out["s2_drift_sweep"].append({"drift": d, **{k: v[0]["hit_rate"] for k, v in r.items()}})
    print("S3 pinch ..."); out["s3_pinch"] = s3_pinch(rng, lhz, reps=2 if a.quick else 3)
    print("S4 modes ..."); out["s4_modes"] = s4_modes(rng, lhz)
    print("S5 blinks ..."); out["s5_blinks"] = s5_blinks(rng, lhz)
    out["runtime_s"] = time.time() - t0
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "simulation.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"done in {out['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
