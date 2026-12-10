"""Drives the real Tk pointing task with synthetic clicks (no OS mouse involved)."""
import csv
import glob
import math

import pytest

tk = pytest.importorskip("tkinter")


def test_fitts_task_records_trials(tmp_path):
    from evaluation.fitts_task import FittsTask
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    task = FittsTask(root, "T1", "mouse", [0.35], [60], 9, 8.0, False, str(tmp_path), seed=1)

    def click(x, y):
        task.on_click(type("E", (), {"x": x, "y": y})())

    # START button
    click(task.W / 2, task.H * 0.78)
    assert task.state == "run"
    for k in range(len(task.order)):
        tx, ty = task.targets[task.order[task.k]]
        miss = k == 4
        click(tx + (task.Wt if miss else 3), ty)
    assert task.state == "between"
    click(task.W / 2, task.H * 0.78)          # finish
    rows = list(csv.DictReader(open(glob.glob(str(tmp_path / "fitts_*.csv"))[0])))
    assert len(rows) == 9
    assert sum(int(r["hit"]) for r in rows) == 8
    d = math.dist((float(rows[0]["from_x"]), float(rows[0]["from_y"])),
                  (float(rows[0]["target_x"]), float(rows[0]["target_y"])))
    assert d > 0.9 * task.A
