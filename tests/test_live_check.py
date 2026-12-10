"""Live-check analysis on a synthetic session recording (no camera)."""
import json

import numpy as np

from evaluation.live_check import analyse, report
from evaluation.synthetic import make_hand
from touchless.config import FilterConfig, HandConfig
from touchless.hand import HandController, HandFeatures

HZ = 30.0


def test_live_analysis_end_to_end():
    rng = np.random.default_rng(0)
    T, hands, ears, tasks, modes, cursors, events = [], [], [], [], [], [], []
    marks, t = {}, 100.0
    ctrl = HandController(HandConfig(), FilterConfig())

    def add(task, dur, cues=(), cue_len=1.0, hand=True, sweep=False, blinks=()):
        nonlocal t
        start = t
        marks[task] = {"start": start, "end": start + dur, "cues": [start + c for c in cues]}
        for i in range(int(dur * HZ)):
            el = i / HZ
            palm = (0.5 + (0.2 * np.sin(2 * np.pi * el) if sweep else 0), 0.45)
            ap = 0.1 if any(c <= el < c + cue_len for c in cues) and hand else 1.0
            lm = make_hand(palm=palm, pinch=ap, noise=0.003, rng=rng) if hand else np.full((21, 3), np.nan)
            ear = 0.08 if any(b <= el < b + d for b, d in blinks) else 0.3
            if hand:
                for kind, pos in ctrl.update(HandFeatures.from_landmarks(lm), t).actions:
                    events.append((t, kind, pos))
            elif ear < 0.2 and blinks and any(abs(el - (b + d)) < 0.5 / HZ for b, d in blinks if d > 0.5):
                events.append((t, "click", (0.5, 0.5)))
            T.append(t); hands.append(lm); ears.append(ear if not hand else np.nan); tasks.append(task)
            modes.append("hand" if hand else "gaze"); cursors.append((960, 540))
            t += 1 / HZ

    add("steady", 10)
    add("sweep", 12, sweep=True)
    add("pinch", 20, cues=[2 + 2.5 * i for i in range(7)])
    add("hold", 18, cues=[2 + 5 * i for i in range(3)], cue_len=3.0)
    add("presence", 30)
    add("reading", 60, hand=False, blinks=[(3 * i + 1, 0.2) for i in range(18)])
    d = dict(t=np.array(T), mode=np.array(modes), state=np.array(["x"] * len(T)), cursor=np.array(cursors, float),
             hand=np.array(hands), ear=np.array(ears), face=np.ones(len(T), bool), task=np.array(tasks),
             ev_t=np.array([e[0] for e in events]), ev_kind=np.array([e[1] for e in events]),
             ev_pos=np.array([np.array(e[2]) * (1919, 1079) for e in events], float).reshape(-1, 2),
             marks=json.dumps(marks), screen=np.array([1920, 1080]), aspect=1.0, extra=json.dumps({}))
    res = analyse(d)
    assert res["steady"]["jitter_one_euro_px"] < res["steady"]["jitter_raw_px"]
    assert res["sweep"]["lag_legacy_ema_ms"] > res["sweep"]["lag_one_euro_ms"]
    assert res["pinch"]["new"]["recall"] == 1.0 and res["pinch"]["new"]["extra_clicks"] == 0
    assert res["hold"]["new"]["extra_clicks"] == 0
    assert res["hold"]["legacy_replay"]["extra_clicks"] > 0          # legacy repeats clicks while held
    assert res["presence"]["new_switches_per_min"] == 0
    assert res["reading"]["blinks_detected"] >= 15
    assert "Live single-user validation" in report(res)
