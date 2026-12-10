import math

import numpy as np
import pytest

from evaluation.metrics import (circle_targets, fitts_regression, iso_target_order, projected_error,
                                raw_tlx, sus_grade, sus_score, throughput)


def test_sus_extremes_and_midpoint():
    assert sus_score([5, 1] * 5) == 100.0
    assert sus_score([1, 5] * 5) == 0.0
    assert sus_score([3] * 10) == 50.0
    assert sus_grade(80) == "Good"


def test_sus_validates():
    with pytest.raises(ValueError):
        sus_score([3] * 9)


def test_raw_tlx():
    assert raw_tlx({k: 50 for k in ["mental", "physical", "temporal", "performance", "effort", "frustration"]}) == 50


def test_projected_error_sign():
    assert projected_error((0, 0), (100, 0), (110, 5)) == pytest.approx(10)     # overshoot
    assert projected_error((0, 0), (100, 0), (95, 0)) == pytest.approx(-5)      # undershoot


def test_throughput_matches_hand_computation():
    rng = np.random.default_rng(0)
    trials = [{"start": (0, 0), "target": (400, 0), "click": (400 + e, 0), "mt": 1.0}
              for e in rng.normal(0, 10, 200)]
    r = throughput(trials)
    sd = np.std([t["click"][0] - 400 for t in trials], ddof=1)
    assert r["We"] == pytest.approx(4.133 * sd)
    assert r["TP"] == pytest.approx(math.log2(r["Ae"] / r["We"] + 1), rel=1e-9)


def test_fitts_regression_perfect_fit():
    ids = np.array([1, 2, 3, 4.0])
    r = fitts_regression(ids, 0.2 + 0.15 * ids)
    assert r["a"] == pytest.approx(0.2) and r["b"] == pytest.approx(0.15) and r["r2"] == pytest.approx(1.0)


def test_iso_order_alternates_across_circle():
    order = iso_target_order(13)
    assert len(order) == 14 and order[0] == order[-1] == 0 and len(set(order[:-1])) == 13
    pts = circle_targets(13, 400, (500, 500))
    d = [math.dist(pts[a], pts[b]) for a, b in zip(order, order[1:])]
    assert min(d) > 0.95 * 400
