"""ISO 9241-411 multi-directional pointing task (Tkinter, full screen).

Works with any pointing technique that drives the OS cursor (mouse, the
touchless hand/gaze modes, ...). For each amplitude x width condition the
participant clicks 13 circular targets arranged on a ring, always selecting
the highlighted one; successive targets lie opposite each other.

Usage::

    python -m evaluation.fitts_task --participant P01 --technique hand

Output: ``evaluation/data/fitts_<participant>_<technique>_<time>.csv``
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import time
import tkinter as tk

from evaluation.metrics import circle_targets, iso_target_order, nominal_id, throughput

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "evaluation", "data")

BG, FG, MUTED = "#1f2937", "#f3f4f6", "#6b7280"
ACTIVE, HIT, MISS = "#2a78d6", "#1baf7a", "#e34948"
FIELDS = ["participant", "technique", "condition", "A", "W", "ID", "trial", "from_x", "from_y", "target_x",
          "target_y", "click_x", "click_y", "mt_s", "hit", "timeout", "reentries", "timestamp"]


class FittsTask:
    def __init__(self, root, participant, technique, amplitudes, widths, n_targets, timeout_s, practice, out_dir,
                 seed=None):
        self.root, self.participant, self.technique = root, participant, technique
        self.n, self.timeout_s, self.out_dir = n_targets, timeout_s, out_dir
        root.attributes("-fullscreen", True)
        root.configure(bg=BG)
        self.W, self.H = root.winfo_screenwidth(), root.winfo_screenheight()
        self.c = tk.Canvas(root, bg=BG, highlightthickness=0, cursor="crosshair")
        self.c.pack(fill="both", expand=True)
        conds = [(int(a * self.H), w) for a in amplitudes for w in widths]
        random.Random(seed if seed is not None else f"{participant}-{technique}").shuffle(conds)
        if practice:
            conds.insert(0, (int(amplitudes[0] * self.H), max(widths)))
        self.conds, self.practice = conds, practice
        self.ci = -1
        self.rows, self.summary = [], []
        self.c.bind("<Button-1>", self.on_click)
        self.c.bind("<Motion>", self.on_motion)
        root.bind("<Escape>", lambda e: self.finish(aborted=True))
        self.state = "intro"
        self.intro()

    # ------------------------------------------------------------- screens
    def message(self, text, sub=""):
        self.c.delete("all")
        self.c.create_text(self.W / 2, self.H * 0.28, text=text, fill=FG, font=("Segoe UI", 26), justify="center",
                           anchor="s")
        if sub:
            self.c.create_text(self.W / 2, self.H * 0.34, text=sub, fill="#d1d5db", font=("Segoe UI", 15),
                               justify="center", anchor="n")
        r = 60
        self.c.create_oval(self.W / 2 - r, self.H * 0.78 - r, self.W / 2 + r, self.H * 0.78 + r, fill=ACTIVE,
                           outline="", tags="go")
        self.c.create_text(self.W / 2, self.H * 0.78, text="START", fill="white", font=("Segoe UI", 16, "bold"),
                           tags="go")

    def intro(self):
        self.message(f"Pointing task - technique: {self.technique.upper()}",
                     "Click the BLUE circle as quickly and accurately as possible.\n"
                     "Each click moves the blue circle to the opposite side.\n"
                     "Misses count - do not try to correct them, just continue.\n\n"
                     "Select START to begin.")

    def next_condition(self):
        self.ci += 1
        if self.ci >= len(self.conds):
            self.finish()
            return
        self.A, self.Wt = self.conds[self.ci]
        self.targets = circle_targets(self.n, self.A, (self.W / 2, self.H / 2))
        self.order = iso_target_order(self.n)
        self.k = 0                     # index into order; first click (k=0) only starts the sequence
        self.cond_rows = []
        self.state = "run"
        self.inside = False
        self.reentries = 0
        self.draw()

    def draw(self, flash=None):
        self.c.delete("all")
        r = self.Wt / 2
        for i, (x, y) in enumerate(self.targets):
            self.c.create_oval(x - r, y - r, x + r, y + r, outline=MUTED, width=1)
        tx, ty = self.targets[self.order[self.k]]
        self.c.create_oval(tx - r, ty - r, tx + r, ty + r, fill=ACTIVE, outline="")
        label = "practice" if (self.practice and self.ci == 0) else f"block {self.ci + (0 if self.practice else 1)}"
        self.c.create_text(20, 20, anchor="nw", fill=MUTED, font=("Segoe UI", 12),
                           text=f"{label} / {len(self.conds) - (1 if self.practice else 0)}   "
                                f"target {self.k}/{self.n}   ESC = abort")
        if flash:
            x, y, col = flash
            self.c.create_oval(x - 5, y - 5, x + 5, y + 5, fill=col, outline="")
        self.t_shown = time.perf_counter()
        if hasattr(self, "_to"):
            self.root.after_cancel(self._to)
        if self.k > 0:
            self._to = self.root.after(int(self.timeout_s * 1000), self.on_timeout)

    # -------------------------------------------------------------- events
    def on_motion(self, e):
        if self.state != "run":
            return
        tx, ty = self.targets[self.order[self.k]]
        ins = (e.x - tx) ** 2 + (e.y - ty) ** 2 <= (self.Wt / 2) ** 2
        if ins and not self.inside:
            self.reentries += 1
        self.inside = ins

    def on_click(self, e):
        if self.state in ("intro", "between"):
            if "go" in self.c.gettags(self.c.find_closest(e.x, e.y)[0]):
                self.next_condition()
            return
        if self.state != "run":
            return
        self.register(e.x, e.y, timeout=False)

    def on_timeout(self):
        if self.state == "run":
            self.register(None, None, timeout=True)

    def register(self, x, y, timeout):
        now = time.perf_counter()
        tgt = self.targets[self.order[self.k]]
        if self.k == 0:                               # starting click on the first target
            hit = x is not None and (x - tgt[0]) ** 2 + (y - tgt[1]) ** 2 <= (self.Wt / 2) ** 2
            if not hit:
                return
            self.prev_click, self.prev_t = (x, y), now
            self.k = 1
            self.reentries, self.inside = 0, False
            self.draw()
            return
        frm = self.targets[self.order[self.k - 1]]
        hit = (not timeout) and (x - tgt[0]) ** 2 + (y - tgt[1]) ** 2 <= (self.Wt / 2) ** 2
        row = {
            "participant": self.participant, "technique": self.technique,
            "condition": "practice" if (self.practice and self.ci == 0) else self.ci,
            "A": self.A, "W": self.Wt, "ID": round(nominal_id(self.A, self.Wt), 4), "trial": self.k,
            "from_x": round(frm[0], 1), "from_y": round(frm[1], 1),
            "target_x": round(tgt[0], 1), "target_y": round(tgt[1], 1),
            "click_x": "" if timeout else x, "click_y": "" if timeout else y,
            "mt_s": round(now - self.prev_t, 4), "hit": int(hit), "timeout": int(timeout),
            "reentries": max(0, self.reentries - (1 if hit else 0)), "timestamp": time.time(),
        }
        self.cond_rows.append(row)
        self.prev_t = now
        self.reentries, self.inside = 0, False
        self.k += 1
        if self.k >= len(self.order):
            self.end_condition()
        else:
            self.draw(flash=None if timeout else (x, y, HIT if hit else MISS))

    def end_condition(self):
        if hasattr(self, "_to"):
            self.root.after_cancel(self._to)
        practice = self.practice and self.ci == 0
        if not practice:
            self.rows.extend(self.cond_rows)
            self.save()
        valid = [r for r in self.cond_rows if not r["timeout"]]
        errs = sum(1 - r["hit"] for r in self.cond_rows) / len(self.cond_rows)
        tp = ""
        if len(valid) >= 3:
            tr = [{"start": (r["from_x"], r["from_y"]), "target": (r["target_x"], r["target_y"]),
                   "click": (r["click_x"], r["click_y"]), "mt": r["mt_s"]} for r in valid]
            tp = f"throughput {throughput(tr)['TP']:.2f} bits/s   "
        self.state = "between"
        done = self.ci + 1 >= len(self.conds)
        self.message("Practice finished" if practice else f"Block {self.ci + (0 if self.practice else 1)} done",
                     f"{tp}errors {errs * 100:.0f}%\n\n" + ("Select START to finish." if done else
                                                             "Rest if you like. Select START to continue."))

    def save(self):
        os.makedirs(self.out_dir, exist_ok=True)
        if not hasattr(self, "path"):
            self.path = os.path.join(self.out_dir, f"fitts_{self.participant}_{self.technique}_"
                                                   f"{time.strftime('%Y%m%d_%H%M%S')}.csv")
        with open(self.path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(self.rows)

    def finish(self, aborted=False):
        if self.rows:
            self.save()
            print(f"saved {len(self.rows)} trials to {self.path}")
        if aborted:
            print("aborted")
        self.root.destroy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant", required=True)
    ap.add_argument("--technique", required=True, help="e.g. mouse, hand, gaze, hybrid")
    ap.add_argument("--amplitudes", type=float, nargs="+", default=[0.35, 0.7],
                    help="ring diameters as fractions of screen height")
    ap.add_argument("--widths", type=int, nargs="+", default=[40, 80], help="target diameters in px")
    ap.add_argument("--targets", type=int, default=13)
    ap.add_argument("--timeout", type=float, default=8.0, help="seconds before a trial counts as a timeout error")
    ap.add_argument("--no-practice", action="store_true")
    ap.add_argument("--out-dir", default=DATA)
    a = ap.parse_args(argv)
    from touchless.cursor import make_dpi_aware
    make_dpi_aware()
    root = tk.Tk()
    FittsTask(root, a.participant, a.technique, a.amplitudes, a.widths, a.targets, a.timeout,
              not a.no_practice, a.out_dir)
    root.mainloop()


if __name__ == "__main__":
    main()
