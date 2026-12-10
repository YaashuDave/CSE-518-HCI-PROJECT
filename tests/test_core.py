"""Unit tests for the interaction logic (no camera or OS cursor needed)."""
import math

import numpy as np
import pytest

from evaluation.synthetic import make_hand
from touchless.config import FilterConfig, FusionConfig, GazeConfig, HandConfig
from touchless.filters import ExponentialSmoother, FixationFilter, OneEuroFilter
from touchless.fusion import GAZE, HAND, NONE, DebouncedPresence, ModeManager
from touchless.gaze import BlinkDetector, GazeController, GazeMapper, calibration_targets, eye_aspect_ratio
from touchless.hand import HandController, HandFeatures

DT = 1 / 30


# ------------------------------------------------------------------ filters
def test_one_euro_reduces_jitter_at_rest():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.0, beta=6.0)
    raw = 0.5 + rng.normal(0, 0.005, size=(300, 2))
    out = np.array([f(x, i * DT) for i, x in enumerate(raw)])
    assert out[50:].std(axis=0).mean() < 0.5 * raw[50:].std(axis=0).mean()


def test_one_euro_tracks_fast_motion_with_less_lag_than_heavy_ema():
    f, ema = OneEuroFilter(1.0, 6.0), ExponentialSmoother(0.2)
    xs = np.linspace(0, 1, 30)                     # 1 screen-width per second
    e1 = [abs(f(np.array([x]), i * DT)[0] - x) for i, x in enumerate(xs)]
    e2 = [abs(ema(np.array([x]))[0] - x) for x in xs]
    assert np.mean(e1[10:]) < np.mean(e2[10:])


def test_fixation_filter_holds_still_then_follows_saccade():
    """Live finding: webcam gaze flickers; the stabiliser must hold still during a
    fixation (esp. vertically) yet jump quickly to a new fixation."""
    rng = np.random.default_rng(4)
    f = FixationFilter((0.05, 0.30), confirm=3, window=60)
    fix1 = np.array([0.3, 0.5]) + rng.normal(0, [0.015, 0.08], size=(60, 2))     # noisy, mostly vertical
    out1 = np.array([f(p) for p in fix1])
    steps = np.linalg.norm(np.diff(out1[10:], axis=0), axis=1)
    assert np.percentile(steps, 90) < 0.01                       # no visible flicker
    fix2 = np.array([0.7, 0.5]) + rng.normal(0, [0.015, 0.08], size=(30, 2))
    out2 = np.array([f(p) for p in fix2])
    assert abs(out2[8][0] - 0.7) < 0.05                          # jumped within ~8 frames (~0.27 s)


def test_one_euro_ignores_duplicate_timestamps():
    f = OneEuroFilter()
    f(np.array([0.0]), 1.0)
    assert f(np.array([1.0]), 1.0)[0] == 0.0


def test_one_euro_rejects_bad_params():
    with pytest.raises(ValueError):
        OneEuroFilter(min_cutoff=0)


# ------------------------------------------------------------ hand features
@pytest.mark.parametrize("pose", ["open", "fist", "two", "point"])
def test_pose_classification(pose):
    assert HandFeatures.from_landmarks(make_hand(pose=pose)).pose == pose


@pytest.mark.parametrize("size", [0.06, 0.12, 0.22])
def test_pinch_ratio_is_distance_invariant(size):
    f = HandFeatures.from_landmarks(make_hand(size=size, pinch=0.15))
    assert f.pinch_index == pytest.approx(0.15, abs=0.01)


def test_aspect_correction():
    lm = make_hand(size=0.12, pinch=0.5)
    squashed = lm.copy()
    squashed[:, 0] = 0.5 + (squashed[:, 0] - 0.5) / (4 / 3)      # what a 4:3 frame reports
    f = HandFeatures.from_landmarks(squashed, aspect=4 / 3)
    assert f.pinch_index == pytest.approx(0.5, abs=0.02)


# ---------------------------------------------------------- hand controller
def run(ctrl, frames, t0=0.0):
    intents = []
    for i, lm in enumerate(frames):
        intents.append(ctrl.update(HandFeatures.from_landmarks(lm), t0 + i * DT))
    return intents


def actions(intents):
    return [a for it in intents for a in it.actions]


def make_ctrl(**kw):
    return HandController(HandConfig(**kw), FilterConfig())


def test_absolute_mapping_reaches_screen_edges():
    ctrl = make_ctrl()
    it = run(ctrl, [make_hand(palm=(0.2, 0.15))] * 30)[-1]
    assert np.allclose(it.target, [0, 0], atol=1e-3)
    ctrl = make_ctrl()
    it = run(ctrl, [make_hand(palm=(0.8, 0.7))] * 30)[-1]
    assert np.allclose(it.target, [1, 1], atol=1e-3)


def test_pinch_release_is_one_click():
    ctrl = make_ctrl()
    seq = [make_hand(pinch=1.0)] * 10 + [make_hand(pinch=0.1)] * 30 + [make_hand(pinch=1.0)] * 10
    acts = actions(run(ctrl, seq))
    assert [a[0] for a in acts] == ["click"]       # holding the pinch must NOT repeat clicks


def test_pinch_hysteresis_prevents_chatter():
    ctrl = make_ctrl()
    # oscillate around the "on" threshold but never beyond "off"
    seq = [make_hand(pinch=1.0)] * 5 + [make_hand(pinch=p) for p in ([0.2] * 3 + [0.33] * 3) * 4] + [make_hand(pinch=1.0)] * 5
    assert [a[0] for a in actions(run(ctrl, seq))] == ["click"]


def test_single_noisy_frame_does_not_click():
    ctrl = make_ctrl()
    seq = [make_hand(pinch=1.0)] * 10 + [make_hand(pinch=0.1)] + [make_hand(pinch=1.0)] * 10
    assert actions(run(ctrl, seq)) == []


def test_click_rollback_compensates_pinch_induced_drift():
    ctrl = make_ctrl()
    seq = [make_hand(palm=(0.5, 0.45))] * 30
    # closing the pinch drags the palm down by 2% of the frame over 4 frames
    for k, p in enumerate([0.8, 0.6, 0.4, 0.2, 0.1, 0.1, 0.1]):
        seq.append(make_hand(palm=(0.5, 0.45 + 0.005 * min(k + 1, 4)), pinch=p))
    seq += [make_hand(palm=(0.5, 0.47), pinch=1.0)] * 5
    acts = actions(run(ctrl, seq))
    click = [a for a in acts if a[0] == "click"][0]
    intended = ctrl.mapper.absolute((0.5, 0.45))
    assert np.linalg.norm(np.array(click[1]) - intended) < 0.01


def test_pinch_and_move_is_drag():
    ctrl = make_ctrl()
    seq = [make_hand(palm=(0.4, 0.4))] * 10
    seq += [make_hand(palm=(0.4 + 0.01 * k, 0.4), pinch=0.1) for k in range(20)]
    seq += [make_hand(palm=(0.6, 0.4), pinch=1.0)] * 5
    kinds = [a[0] for a in actions(run(ctrl, seq))]
    assert kinds == ["down", "up"]


def test_right_click_with_thumb_middle_pinch():
    ctrl = make_ctrl()
    seq = [make_hand()] * 10 + [make_hand(middle_pinch=0.1)] * 15 + [make_hand()] * 10
    assert [a[0] for a in actions(run(ctrl, seq))] == ["right_click"]


def test_v_pose_scrolls_and_freezes_cursor():
    ctrl = make_ctrl()
    seq = [make_hand(palm=(0.5, 0.5))] * 10 + [make_hand(palm=(0.5, 0.5), pose="two")] * 10
    seq += [make_hand(palm=(0.5, 0.35), pose="two")] * 30            # hand raised -> scroll up
    intents = run(ctrl, seq)
    scrolls = [a[1] for a in actions(intents) if a[0] == "scroll"]
    assert scrolls and all(n > 0 for n in scrolls)
    assert intents[-1].state == "scroll"
    assert np.allclose(intents[-1].target, intents[15].target)


def test_fist_clutch_freezes_cursor_in_relative_mode():
    ctrl = make_ctrl(mapping="relative")
    seq = [make_hand(palm=(0.5, 0.5))] * 15 + [make_hand(palm=(0.5 + 0.005 * k, 0.5), pose="fist") for k in range(20)]
    intents = run(ctrl, seq)
    assert intents[-1].state == "clutch"
    assert np.linalg.norm(intents[-1].target - intents[14].target) < 0.03


def test_resting_closed_hand_does_not_freeze_absolute_cursor():
    """Live finding: users rest with a loosely closed hand (classified as a fist)."""
    ctrl = make_ctrl()
    seq = [make_hand(palm=(0.5, 0.45))] * 10 + [make_hand(palm=(0.4 + 0.01 * k, 0.45), pose="fist") for k in range(20)]
    it = run(ctrl, seq)
    assert it[-1].state == "hover" and it[-1].target[0] > it[12].target[0] + 0.1


def test_long_still_pinch_is_rest_not_click():
    """Live finding: a resting hand with thumb on index looks like a held pinch."""
    ctrl = make_ctrl()
    seq = [make_hand(palm=(0.5, 0.45))] * 10 + [make_hand(palm=(0.5, 0.45), pinch=0.15)] * 90
    seq += [make_hand(palm=(0.5 + 0.005 * k, 0.45), pinch=0.15) for k in range(20)]
    intents = run(ctrl, seq)
    assert intents[-1].state == "hover"                      # cursor follows the hand again
    assert intents[-1].target[0] > intents[60].target[0] + 0.05
    seq2 = [make_hand(palm=(0.5, 0.45), pinch=1.0)] * 10      # opening the hand afterwards ...
    assert actions(run(ctrl, seq2, t0=100 * DT)) == []        # ... must not click


def test_lost_hand_releases_drag():
    ctrl = make_ctrl()
    seq = [make_hand(palm=(0.4, 0.4))] * 10 + [make_hand(palm=(0.4 + 0.01 * k, 0.4), pinch=0.1) for k in range(15)]
    run(ctrl, seq)
    assert ctrl.state == "drag"
    assert [a[0] for a in ctrl.lost().actions] == ["up"]


def test_relative_mapping_moves_by_delta():
    ctrl = make_ctrl(mapping="relative")
    seq = [make_hand(palm=(0.5, 0.5))] * 10 + [make_hand(palm=(0.5 + 0.004 * k, 0.5)) for k in range(20)]
    it = run(ctrl, seq)
    assert it[-1].target[0] > 0.55 and abs(it[-1].target[1] - 0.5) < 0.01


# --------------------------------------------------------------------- gaze
def test_ear_open_vs_closed():
    open_eye = [(0, 0), (1, -0.3), (2, -0.3), (3, 0), (2, 0.3), (1, 0.3)]
    closed = [(0, 0), (1, -0.03), (2, -0.03), (3, 0), (2, 0.03), (1, 0.03)]
    assert eye_aspect_ratio(open_eye) == pytest.approx(0.2)
    assert eye_aspect_ratio(closed) < 0.05


def test_gaze_mapper_recovers_iris_mapping():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, size=(400, 6))
    Y = np.stack([0.5 + 0.3 * X[:, 0], 0.5 + 0.3 * X[:, 1]], axis=1)
    m = GazeMapper()
    m.fit(X, Y + rng.normal(0, 0.002, Y.shape))
    assert m.fit_error < 0.02
    assert np.allclose(m.predict(X[0]), Y[0], atol=0.03)


def test_gaze_mapper_ignores_head_pose_features():
    """Real-data finding: head-pose features caused over-fitting; only iris is used."""
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, size=(200, 6))
    Y = np.stack([0.5 + 0.3 * X[:, 0], 0.5 + 0.3 * X[:, 1]], axis=1)
    m = GazeMapper()
    m.fit(X, Y)
    x = X[0].copy()
    x[2:] += 5.0                                     # large head-pose change
    assert np.allclose(m.predict(x), m.predict(X[0]))


def test_gaze_mapper_save_load(tmp_path):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 6))
    m = GazeMapper()
    m.fit(X, rng.uniform(size=(50, 2)))
    p = tmp_path / "cal.json"
    m.save(str(p))
    m2 = GazeMapper.load(str(p))
    assert np.allclose(m.predict(X[3]), m2.predict(X[3]))


def test_calibration_targets_grid():
    pts = calibration_targets(9)
    assert len(pts) == 9 and pts[0] == (0.5, 0.5)


def blink_sequence(durations, gap=1.0, open_ear=0.3, closed_ear=0.08):
    seq, t = [], 0.0
    for d in durations:
        for _ in range(int(gap / DT)):
            seq.append((t, open_ear)); t += DT
        for _ in range(int(round(d / DT))):
            seq.append((t, closed_ear)); t += DT
    for _ in range(int(gap / DT)):
        seq.append((t, open_ear)); t += DT
    return seq


def test_blink_detector_measures_duration():
    det = BlinkDetector()
    found = [d for t, e in blink_sequence([0.2, 0.6]) for _, d in [det.update(e, t)] if d is not None]
    assert len(found) == 2
    assert found[0] == pytest.approx(0.2, abs=0.05) and found[1] == pytest.approx(0.6, abs=0.05)


class _Feat:
    def __init__(self, ear, vec=(0, 0, 0, 0, 0.5, 0.4)):
        self.ear, self.vector = ear, np.array(vec, float)


def test_only_deliberate_blinks_click():
    ctrl = GazeController(GazeConfig(click="blink"))
    acts = []
    for t, e in blink_sequence([0.15, 0.25, 0.6, 0.2, 3.5]):   # natural, natural, deliberate, natural, too long
        acts += ctrl.update(_Feat(e), t).actions
    assert [a[0] for a in acts] == ["click"]


def test_blink_detector_survives_tracking_glitches():
    """Live finding: face-mesh misfits report EAR > 1, which corrupted a naive baseline."""
    det = BlinkDetector()
    t, found = 0.0, []
    seq = [0.27] * 60 + [1.2] * 200 + [0.27] * 60 + [0.06] * 25 + [0.27] * 60     # glitch, then a 0.8 s blink
    for e in seq:
        closed, d = det.update(e, t)
        if d is not None:
            found.append(d)
        t += DT
    assert not det.closed and len(found) == 1 and found[0] == pytest.approx(0.83, abs=0.1)


def test_blink_detector_watchdog_recovers():
    det = BlinkDetector()
    t = 0.0
    for e in [0.27] * 60 + [0.05] * 200:          # 'closed' for 6.7 s: impossible as a blink
        det.update(e, t)
        t += DT
    assert not det.closed


def test_dwell_click_fires_once_per_fixation():
    ctrl = GazeController(GazeConfig(click="dwell", dwell_time_s=0.5, dwell_refractory_s=10))
    acts = []
    for i in range(60):
        acts += ctrl.update(_Feat(0.3), i * DT).actions
    assert [a[0] for a in acts] == ["click"]


# ------------------------------------------------------------------- fusion
def test_debounced_presence():
    p = DebouncedPresence(0.2, 0.5)
    assert not p.update(True, 0.0)
    assert p.update(True, 0.25)
    assert p.update(False, 0.3)          # still in grace period
    assert not p.update(False, 0.85)


def test_mode_manager_ignores_detection_flicker():
    m = ModeManager(FusionConfig())
    t = 0.0
    for i in range(300):
        hand = not (i % 7 == 0)          # hand missed in 1 of 7 frames
        m.update(hand, True, t)
        t += DT
    assert m.mode == HAND
    assert len(m.switches) <= 2          # none -> gaze -> hand


def test_mode_manager_falls_back_to_gaze_then_none():
    m = ModeManager(FusionConfig())
    t = 0.0
    for _ in range(30):
        m.update(True, True, t); t += DT
    assert m.mode == HAND
    for _ in range(30):
        m.update(False, True, t); t += DT
    assert m.mode == GAZE
    for _ in range(30):
        m.update(False, False, t); t += DT
    assert m.mode == NONE


def test_mode_lock():
    m = ModeManager(FusionConfig(lock="gaze"))
    t = 0.0
    for _ in range(30):
        m.update(True, True, t); t += DT
    assert m.mode == GAZE
