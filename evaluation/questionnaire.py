"""Post-condition questionnaire: SUS + raw NASA-TLX + project-specific items.

Usage::

    python -m evaluation.questionnaire --participant P01 --technique hand

Appends one row to ``evaluation/data/questionnaire.csv``.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
import tkinter as tk
from tkinter import messagebox

from evaluation.metrics import LIKERT_ITEMS, SUS_ITEMS, TLX_SCALES, raw_tlx, sus_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "evaluation", "data")
BG, FG, MUTED, CARD = "#f9fafb", "#111827", "#6b7280", "#ffffff"


def fieldnames():
    return (["participant", "technique", "timestamp"] + [f"sus_{i + 1}" for i in range(10)] + ["sus_score"]
            + [f"tlx_{k}" for k, _, _ in TLX_SCALES] + ["tlx_raw"] + [f"lik_{k}" for k, _ in LIKERT_ITEMS]
            + ["comment"])


class Questionnaire:
    def __init__(self, root, participant, technique, out_path):
        self.root, self.participant, self.technique, self.out_path = root, participant, technique, out_path
        root.title(f"Questionnaire - {participant} - {technique}")
        root.configure(bg=BG)
        k = max(1.0, root.winfo_fpixels("1i") / 96.0)          # respect display scaling
        root.geometry(f"{int(900 * k)}x{int(min(860 * k, root.winfo_screenheight() * 0.9))}")
        canvas = tk.Canvas(root, bg=BG, highlightthickness=0)
        sb = tk.Scrollbar(root, orient="vertical", command=canvas.yview)
        self.f = tk.Frame(canvas, bg=BG)
        self.f.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.f, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        root.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))

        self.h(f"Technique: {technique.upper()}", 16)
        self.h("Part 1 - System Usability Scale (1 = strongly disagree, 5 = strongly agree)", 12)
        self.sus = [self.scale_row(f"{i + 1}. {q}", 1, 5) for i, q in enumerate(SUS_ITEMS)]
        self.h("Part 2 - NASA Task Load Index (0 = very low, 100 = very high)", 12)
        self.tlx = {}
        for key, name, q in TLX_SCALES:
            row = tk.Frame(self.f, bg=CARD, padx=8, pady=4)
            row.pack(fill="x", padx=12, pady=2)
            tk.Label(row, text=f"{name}: {q}", bg=CARD, fg=FG, wraplength=820, justify="left",
                     font=("Segoe UI", 10)).pack(anchor="w")
            v = tk.IntVar(value=-1)
            s = tk.Scale(row, from_=0, to=100, resolution=5, orient="horizontal", length=820, variable=v,
                         bg=CARD, highlightthickness=0, showvalue=True)
            s.set(50)
            v.set(-1)                          # unanswered until the slider is touched
            s.bind("<ButtonRelease-1>", lambda e, var=v, sc=s: var.set(sc.get()))
            self.tlx[key] = (v, s)
        self.h("Part 3 - About this technique (1 = strongly disagree, 7 = strongly agree)", 12)
        self.lik = {k: self.scale_row(q, 1, 7) for k, q in LIKERT_ITEMS}
        self.h("Comments (optional)", 12)
        self.comment = tk.Text(self.f, height=4, width=100, font=("Segoe UI", 10))
        self.comment.pack(padx=12, pady=4, anchor="w")
        tk.Button(self.f, text="Submit", command=self.submit, font=("Segoe UI", 12, "bold"), bg="#2a78d6",
                  fg="white", relief="flat", padx=20, pady=6).pack(pady=16)

    def h(self, text, size):
        tk.Label(self.f, text=text, bg=BG, fg=FG, font=("Segoe UI", size, "bold")).pack(anchor="w", padx=12,
                                                                                       pady=(14, 4))

    def scale_row(self, text, lo, hi):
        row = tk.Frame(self.f, bg=CARD, padx=8, pady=4)
        row.pack(fill="x", padx=12, pady=2)
        tk.Label(row, text=text, bg=CARD, fg=FG, wraplength=820, justify="left", font=("Segoe UI", 10)).pack(
            anchor="w")
        v = tk.IntVar(value=0)
        opts = tk.Frame(row, bg=CARD)
        opts.pack(anchor="w")
        for k in range(lo, hi + 1):
            tk.Radiobutton(opts, text=str(k), variable=v, value=k, bg=CARD, font=("Segoe UI", 10)).pack(
                side="left", padx=10)
        return v

    def submit(self):
        sus = [v.get() for v in self.sus]
        tlx = {k: v.get() for k, (v, _) in self.tlx.items()}
        lik = {k: v.get() for k, v in self.lik.items()}
        missing = sum(x == 0 for x in sus) + sum(x < 0 for x in tlx.values()) + sum(x == 0 for x in lik.values())
        if missing:
            messagebox.showwarning("Incomplete", f"{missing} question(s) not answered yet "
                                                 "(TLX sliders must be moved at least once).")
            return
        row = {"participant": self.participant, "technique": self.technique, "timestamp": time.time(),
               **{f"sus_{i + 1}": x for i, x in enumerate(sus)}, "sus_score": sus_score(sus),
               **{f"tlx_{k}": x for k, x in tlx.items()}, "tlx_raw": raw_tlx(tlx),
               **{f"lik_{k}": x for k, x in lik.items()}, "comment": self.comment.get("1.0", "end").strip()}
        save_row(self.out_path, row)
        messagebox.showinfo("Thank you", f"Saved. (SUS = {row['sus_score']:.1f})")
        self.root.destroy()


def save_row(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames())
        if new:
            w.writeheader()
        w.writerow(row)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--participant", required=True)
    ap.add_argument("--technique", required=True)
    ap.add_argument("--out", default=os.path.join(DATA, "questionnaire.csv"))
    a = ap.parse_args(argv)
    root = tk.Tk()
    Questionnaire(root, a.participant, a.technique, a.out)
    root.mainloop()


if __name__ == "__main__":
    main()
