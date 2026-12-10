"""Figures for the research report that come from the live webcam recordings.

Writes PDF (vector) figures to report/figures/:
  live_pinch.pdf - thumb-index aperture during the cued pinch task, with the clicks
                   fired by the first-prototype logic and by the current system
  live_gaze.pdf  - iris position (horizontal / vertical) while fixating validation dots

Usage:  python -m evaluation.paper_figures
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from evaluation.live_check import _current_pinch_events, _legacy_pinch_events  # noqa: E402
from touchless.config import HandConfig  # noqa: E402
from touchless.hand import HandFeatures  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE = os.path.join(ROOT, "evaluation", "results", "live")
OUT = os.path.join(ROOT, "report", "figures")
PNG = os.path.join(ROOT, "evaluation", "results", "figures")
NEW, LEGACY, INK2, GRID = "#2a78d6", "#eb6834", "#52514e", "#ecebe8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#c3c2b7",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def _load(sid):
    return dict(np.load(os.path.join(LIVE, f"live_{sid}.npz")))


def pinch_figure(sid="20261123_220636"):
    d = _load(sid)
    marks = json.loads(str(d["marks"]))
    m = marks["pinch"]
    sel = np.where(d["task"] == "pinch")[0]
    t, hand, asp = d["t"][sel], d["hand"][sel], float(d["aspect"])
    t0 = m["start"]
    ratio = np.array([HandFeatures.from_landmarks(lm, asp).pinch_index if not np.isnan(lm[0, 0]) else np.nan
                      for lm in hand])
    cur = _current_pinch_events(t, hand, asp)
    leg = _legacy_pinch_events(t, hand)
    cfg = HandConfig()
    fig, ax = plt.subplots(figsize=(7.0, 2.1))
    for c in m["cues"]:
        ax.axvspan(c - t0, c - t0 + 1.2, color="#f3e3b5", lw=0)
    ax.plot(t - t0, ratio, color="#333333", lw=0.9, label="thumb–index distance / palm size")
    ax.axhline(cfg.pinch_on, color=INK2, ls=":", lw=0.8)
    ax.axhline(cfg.pinch_off, color=INK2, ls="--", lw=0.6)
    ax.text(40.3, cfg.pinch_on, "on", va="center", fontsize=7, color=INK2)
    ax.text(40.3, cfg.pinch_off, "off", va="center", fontsize=7, color=INK2)
    ax.plot(leg - t0, np.full(len(leg), 1.32), "v", color=LEGACY, ms=4, label=f"first prototype: {len(leg)} clicks")
    ax.plot(cur - t0, np.full(len(cur), 1.45), "v", color=NEW, ms=4, label=f"current system: {len(cur)} clicks")
    ax.set_xlim(0, 40)
    ax.set_ylim(-0.05, 1.55)
    ax.set_xlabel("time (s); shaded = pinch cue")
    ax.set_ylabel("aperture ratio")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 1.32), ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "live_pinch.pdf"))
    fig.savefig(os.path.join(PNG, "live_pinch.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def gaze_figure(sid="20261123_221144", onset=2.35):
    d = _load(sid)
    r = json.load(open(os.path.join(LIVE, f"live_{sid}.json"), encoding="utf-8"))
    sel = np.where(d["task"] == "gaze")[0]
    ts, st, E = d["t"][sel], d["state"][sel], d["eyevec"][sel]
    W, H = d["screen"]
    idle = np.where(st == "idle")[0]
    v0 = ts[idle[-1]] + onset
    ok = (ts >= v0 - 0.3) & (ts < v0 + 9 * 2.02) & ~np.isnan(E[:, 0])
    tt = ts[ok] - v0
    tg = [np.array(p["target"]) / (W, H) for p in r["gaze"]["validation_points"]]
    fig, axs = plt.subplots(2, 1, figsize=(7.0, 2.6), sharex=True)
    for ax, col, lab, k in ((axs[0], NEW, "iris horizontal", 0), (axs[1], LEGACY, "iris vertical", 1)):
        ax.plot(tt, E[ok][:, k], color=col, lw=0.8)
        for j in range(9):
            ax.axvline(j * 2.02, color=GRID, lw=0.8, zorder=0)
        ax.set_ylabel(lab, fontsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        means = [np.nanmean(E[ok][(tt >= j * 2.02 + 0.6) & (tt < j * 2.02 + 1.9)][:, k]) for j in range(9)]
        corr = np.corrcoef(means, [g[k] for g in tg])[0, 1]
        ax.set_title(f"correlation of fixation means with target {'x' if k == 0 else 'y'}: r = {corr:.2f}",
                     loc="right", fontsize=7, color=INK2, pad=2)
    axs[1].set_xlabel("time (s); vertical lines = a new validation dot appears")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "live_gaze.pdf"))
    fig.savefig(os.path.join(PNG, "live_gaze.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    pinch_figure()
    gaze_figure()
    print(f"wrote figures to {OUT}")


if __name__ == "__main__":
    main()
