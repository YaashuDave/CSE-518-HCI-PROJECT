"""End-to-end check of the study tooling on *synthetic* data (pipeline test only)."""
import csv

import numpy as np

from evaluation.analyze import analyse
from evaluation.fitts_task import FIELDS
from evaluation.metrics import circle_targets, iso_target_order, nominal_id
from evaluation.questionnaire import fieldnames
from evaluation.study import balanced_latin_square


def test_balanced_latin_square_counterbalances_first_position():
    techs = ["mouse", "hand", "gaze", "hybrid"]
    rows = [balanced_latin_square(techs, r) for r in range(4)]
    assert all(sorted(r) == sorted(techs) for r in rows)
    assert len({r[0] for r in rows}) == 4


def _fake_fitts(path, pid, tech, rng, skill):
    rows = []
    for ci, (A, W) in enumerate([(380, 40), (380, 80), (760, 40), (760, 80)]):
        pts = circle_targets(13, A, (960, 540))
        order = iso_target_order(13)
        for k in range(1, 14):
            frm, tgt = pts[order[k - 1]], pts[order[k]]
            cx, cy = tgt[0] + rng.normal(0, W / 5), tgt[1] + rng.normal(0, W / 5)
            hit = (cx - tgt[0]) ** 2 + (cy - tgt[1]) ** 2 <= (W / 2) ** 2
            rows.append(dict(participant=pid, technique=tech, condition=ci, A=A, W=W, ID=nominal_id(A, W), trial=k,
                             from_x=frm[0], from_y=frm[1], target_x=tgt[0], target_y=tgt[1], click_x=cx, click_y=cy,
                             mt_s=(0.3 + 0.2 * nominal_id(A, W)) * skill, hit=int(hit), timeout=0, reentries=0,
                             timestamp=0))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def test_analysis_runs_on_synthetic_data(tmp_path):
    rng = np.random.default_rng(0)
    data, out = tmp_path / "data", tmp_path / "out"
    data.mkdir()
    q = []
    for p in range(4):
        for tech, skill in (("mouse", 1.0), ("hand", 2.0), ("gaze", 2.6)):
            _fake_fitts(data / f"fitts_P{p}_{tech}.csv", f"P{p}", tech, rng, skill * rng.uniform(0.9, 1.1))
            row = {k: 3 for k in fieldnames()}
            row.update(participant=f"P{p}", technique=tech, sus_score=60 + 10 * rng.random(), tlx_raw=40,
                       comment="")
            q.append(row)
    with open(data / "questionnaire.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames())
        w.writeheader()
        w.writerows(q)
    res = analyse(str(data), str(out))
    tp = res["pointing"]
    assert tp["mouse"]["TP"] > tp["hand"]["TP"] > tp["gaze"]["TP"]
    assert "friedman" in res["stats_TP"]
    assert (out / "user_study.md").exists() and (out / "throughput.png").exists()
