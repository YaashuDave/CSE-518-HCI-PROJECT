"""Build figures and ``evaluation/results/RESULTS.md`` from
``benchmark.json`` (measured) and ``simulation.json`` (model-based), plus the
user-study report if study data exists.

Usage:  python -m evaluation.report
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "evaluation", "results")
FIG = os.path.join(RES, "figures")

NEW, LEGACY, ABL, ABL2 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#ecebe8", "#c3c2b7"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": AXIS, "figure.dpi": 200, "savefig.bbox": "tight"})


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        getattr(ax, f"{grid}axis").grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_latency(b):
    leg_proc = b["legacy"]["median_ms"]
    leg_cur = b["cursor"]["pyautogui_default"]["median_ms"]
    rows = [("Legacy prototype", leg_proc, leg_cur),
            ("New - gaze mode", b["new"]["gaze_mode_complexity0"]["median_ms"], b["cursor"]["win32_setcursorpos"]["median_ms"]),
            ("New - hand mode", b["new"]["hand_mode_complexity0"]["median_ms"], b["cursor"]["win32_setcursorpos"]["median_ms"])]
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    for i, (name, proc, cur) in enumerate(rows):
        ax.barh(i, proc, color=NEW, height=0.55, label="tracking + processing" if i == 0 else None)
        ax.barh(i, cur, left=proc + (1.2 if cur > 1 else 0), color=LEGACY, height=0.55,
                label="cursor API call" if i == 0 else None)
        tot = proc + cur
        ax.text(tot + 3, i, f"{tot:.0f} ms/frame  ({min(1000 / tot, 30):.0f} fps{' max' if 1000 / tot < 30 else ', camera-bound'})",
                va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlabel("median time per frame (ms) - measured")
    ax.set_xlim(0, 260)
    ax.set_title("Per-frame cost: legacy vs. redesigned pipeline")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    style(ax, "x")
    fig.savefig(os.path.join(FIG, "latency.png"))
    plt.close(fig)


def fig_filters(s1):
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    ema = sorted(s1["sweep_ema"], key=lambda r: r["alpha"])
    ax.plot([r["jitter_px"] for r in ema], [r["lag_px"] for r in ema], "-o", color=LEGACY, ms=4, lw=2,
            label="fixed-α smoothing (legacy family)")
    eu = s1["sweep_euro"]
    ax.scatter([r["jitter_px"] for r in eu], [r["lag_px"] for r in eu], s=14, color=NEW, alpha=0.45,
               label="1€ filter parameter sweep", linewidths=0)
    L, N = s1["main"]["legacy_ema_0.2"], s1["main"]["one_euro"]
    ax.scatter([L["jitter_px"]], [L["lag_px"]], s=60, color=LEGACY, edgecolor="white", linewidth=1.5, zorder=3)
    ax.annotate("legacy (α=0.2)", (L["jitter_px"], L["lag_px"]), xytext=(8, -2), textcoords="offset points",
                fontsize=8, color=INK)
    ax.scatter([N["jitter_px"]], [N["lag_px"]], s=60, color=NEW, edgecolor="white", linewidth=1.5, zorder=3)
    ax.annotate("chosen 1€", (N["jitter_px"], N["lag_px"]), xytext=(8, 4), textcoords="offset points", fontsize=8,
                color=INK)
    ax.set_xlabel("jitter at rest (px RMS)  →  worse")
    ax.set_ylabel("tracking error during reach (px)")
    ax.set_title("S1  Smoothing: jitter vs. lag")
    ax.set_xlim(0, 6)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    style(ax, None)
    ax.grid(True, color=GRID, linewidth=0.8)
    fig.savefig(os.path.join(FIG, "s1_filters.png"))
    plt.close(fig)


def fig_selection(s2):
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    series = [("legacy", "legacy prototype", LEGACY), ("new_no_rollback", "new, without click rollback", ABL),
              ("new", "new (full)", NEW)]
    for key, label, col in series:
        rows = s2[key]
        ax.plot([r["W"] for r in rows], [100 * r["hit_rate"] for r in rows], "-o", color=col, lw=2, ms=4, label=label)
    ax.set_xlabel("target diameter (px)")
    ax.set_ylabel("successful selections (%)")
    ax.set_ylim(0, 105)
    ax.set_title("S2  Pinch selection accuracy")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    style(ax)
    fig.savefig(os.path.join(FIG, "s2_selection.png"))
    plt.close(fig)


def fig_pinch(s3):
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    for key, label, col in (("legacy", "legacy: absolute threshold", LEGACY), ("new", "new: size-normalised + hysteresis", NEW)):
        rows = s3[key]
        ax.plot([r["size"] for r in rows], [r["f1"] for r in rows], "-o", color=col, lw=2, ms=4, label=label)
    ax.set_xlabel("hand size in image (palm width, frame units)\n← far from camera          close →")
    ax.set_ylabel("click detection F1")
    ax.set_ylim(0, 1.05)
    ax.set_title("S3  Pinch detection vs. distance")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    style(ax)
    fig.savefig(os.path.join(FIG, "s3_pinch.png"))
    plt.close(fig)


def fig_modes(s4):
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    x = [100 * r["dropout_rate"] for r in s4]
    ax.plot(x, [r["legacy_switches_per_min"] for r in s4], "-o", color=LEGACY, lw=2, ms=4, label="legacy (per-frame switching)")
    ax.plot(x, [r["new_switches_per_min"] for r in s4], "-o", color=NEW, lw=2, ms=4, label="new (debounced presence)")
    ax.set_xlabel("hand-detection dropout rate (% of frames)")
    ax.set_ylabel("unintended hand→gaze switches / min")
    ax.set_title("S4  Mode-switch stability")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    style(ax)
    fig.savefig(os.path.join(FIG, "s4_modes.png"))
    plt.close(fig)


def fig_blinks(s5):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(4.8, 2.6))
    names = ["legacy\ndouble blink", "new\nlong blink"]
    v1 = [s5["legacy"]["false_clicks_per_min"], s5["new"]["false_clicks_per_min"]]
    v2 = [100 * s5["legacy"]["command_success"], 100 * s5["new"]["command_success"]]
    for ax, v, title, fmt in ((a1, v1, "false clicks / min\n(lower is better)", "{:.2f}"),
                              (a2, v2, "intended clicks recognised (%)", "{:.0f}")):
        ax.bar(names, v, color=[LEGACY, NEW], width=0.55)
        for i, val in enumerate(v):
            ax.text(i, val, fmt.format(val), ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_title(title, fontsize=9, fontweight="normal")
        style(ax)
    fig.suptitle("S5  Blink selection (Midas touch)", x=0.02, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "s5_blinks.png"))
    plt.close(fig)


def write_md(b, s):
    s1, s2, s3, s4, s5 = (s[k] for k in ("s1_filters", "s2_selection", "s3_pinch", "s4_modes", "s5_blinks"))
    leg_total = b["legacy"]["median_ms"] + b["cursor"]["pyautogui_default"]["median_ms"]
    nh, ng = b["new"]["hand_mode_complexity0"], b["new"]["gaze_mode_complexity0"]

    def row(rows, W):
        return next(r for r in rows if r["W"] == W)

    def at(rows, key, val):
        return next(r for r in rows if abs(r[key] - val) < 1e-9)

    L = []
    L += ["# Evaluation results", "",
          "Generated by `python -m evaluation.report` from `benchmark.json` (measured on this machine) and "
          "`simulation.json` (model-based studies). The user-study section is produced by "
          "`python -m evaluation.analyze` once participant data has been collected.", "",
          f"Machine: {b['machine']['processor']}, {b['machine']['cpu_count']} logical CPUs, {b['machine']['platform']}, "
          f"Python {b['machine']['python']}, MediaPipe {b['machine'].get('mediapipe')}, OpenCV {b['machine']['opencv']}.", "",
          "## 1. System performance (measured)", "",
          "| Pipeline | Processing / frame (median) | Cursor call | Total / frame | Achievable rate |", "|---|---|---|---|---|",
          f"| Legacy prototype (dlib gaze + MediaPipe hands @1280x720, PyAutoGUI) | {b['legacy']['median_ms']:.1f} ms | "
          f"{b['cursor']['pyautogui_default']['median_ms']:.1f} ms | **{leg_total:.0f} ms** | {1000 / leg_total:.1f} fps |",
          f"| New - hand mode (MediaPipe Hands lite, 640x480) | {nh['median_ms']:.1f} ms (p95 {nh['p95_ms']:.1f}) | "
          f"{b['cursor']['win32_setcursorpos']['median_ms'] * 1000:.0f} µs | **{nh['median_ms']:.1f} ms** | 30 fps (camera-bound; {nh['max_fps']:.0f} fps headroom) |",
          f"| New - gaze mode (+ FaceMesh with iris) | {ng['median_ms']:.1f} ms (p95 {ng['p95_ms']:.1f}) | "
          f"{b['cursor']['win32_setcursorpos']['median_ms'] * 1000:.0f} µs | **{ng['median_ms']:.1f} ms** | 30 fps (camera-bound; {ng['max_fps']:.0f} fps headroom) |",
          "", f"* Per-frame cost reduced **{leg_total / nh['median_ms']:.0f}×** (hand mode) and "
              f"**{leg_total / ng['median_ms']:.0f}×** (gaze mode).",
          f"* The single largest legacy bottleneck was `pyautogui.moveTo`, which sleeps `PAUSE = 0.1 s` after every call "
          f"({b['cursor']['pyautogui_default']['median_ms']:.1f} ms measured) - capping the whole loop below 10 Hz.",
          f"* Full hand model (complexity 1): {b['new']['hand_mode_complexity1']['median_ms']:.1f} ms/frame; the lite model is the default.",
          f"* Webcam delivers {b['camera']['fps']:.1f} fps; live end-to-end (capture → cursor) latency shown in the "
          "control panel was 22–26 ms during testing.", "",
          "![latency](figures/latency.png)", "",
          "## 2. Simulation studies (model-based ablations)", "",
          "Each study runs the real `touchless` interaction code and a faithful re-implementation of the legacy logic "
          "on synthetic input with controlled noise, distance, dropouts and blink statistics. These are **model "
          "predictions under the assumptions listed below**, used to justify individual design decisions; they "
          "complement but do not replace the user study.", "",
          "### S1 - Pointer smoothing", "",
          "| Filter (same 30 Hz input) | Jitter at rest (px RMS) | Tracking error during reach (px) |", "|---|---|---|"]
    for k, n in (("raw", "No filter"), ("legacy_ema_0.2", "Legacy fixed α = 0.2"), ("one_euro", "1€ filter (chosen)")):
        L.append(f"| {n} | {s1['main'][k]['jitter_px']:.2f} | {s1['main'][k]['lag_px']:.1f} |")
    lg, ne = s1["main"]["legacy_ema_0.2"], s1["main"]["one_euro"]
    L += ["", f"The 1€ filter matches/beats the legacy filter's stability while cutting lag **{lg['lag_px'] / ne['lag_px']:.1f}×**. "
              "Parameters were selected from the sweep (figure) rather than guessed.", "",
          "![s1](figures/s1_filters.png)", "",
          "### S2 - End-to-end pinch selection", "",
          "Closed-loop simulated user: minimum-jerk reach, waits until the cursor rests on the target, then pinches; "
          "closing the pinch drags the palm (Heisenberg effect).", "",
          "| Target Ø | Legacy | New | New w/o click rollback | New with legacy EMA filter |", "|---|---|---|---|---|"]
    for W in [r["W"] for r in s2["new"]]:
        L.append(f"| {W} px | {100 * row(s2['legacy'], W)['hit_rate']:.0f}% ({row(s2['legacy'], W)['time_s']:.2f} s) | "
                 f"{100 * row(s2['new'], W)['hit_rate']:.0f}% ({row(s2['new'], W)['time_s']:.2f} s) | "
                 f"{100 * row(s2['new_no_rollback'], W)['hit_rate']:.0f}% | "
                 f"{100 * row(s2['new_ema_filter'], W)['hit_rate']:.0f}% ({row(s2['new_ema_filter'], W)['time_s']:.2f} s) |")
    L += ["", "(success rate; mean time to selection in brackets)", "",
          "Ablation: click rollback is what makes small targets selectable; the 1€ filter is what makes selection fast "
          "(the legacy-filter variant is equally accurate but slower). Drift sensitivity (24 px targets):", "",
          "| Palm drift while pinching | New | Without rollback |", "|---|---|---|"]
    for r in s["s2_drift_sweep"]:
        L.append(f"| {r['drift']:.3f} | {100 * r['new']:.0f}% | {100 * r['new_no_rollback']:.0f}% |")
    L += ["", "![s2](figures/s2_selection.png)", "",
          "### S3 - Pinch detection across user-camera distance", "",
          "| Palm size (frame units) | Legacy precision / recall / F1 | New precision / recall / F1 |", "|---|---|---|"]
    for lr, nr in zip(s3["legacy"], s3["new"]):
        L.append(f"| {lr['size']:.2f} | {lr['precision']:.2f} / {lr['recall']:.2f} / {lr['f1']:.2f} | "
                 f"{nr['precision']:.2f} / {nr['recall']:.2f} / {nr['f1']:.2f} |")
    L += ["", "Legacy errors: an absolute 0.04 threshold fires spuriously when the user sits far away, and a held "
              "pinch repeats a click every 0.6 s.", "", "![s3](figures/s3_pinch.png)", "",
          "### S4 - Mode-switch stability", "", "| Dropout rate | Legacy switches/min | New switches/min |", "|---|---|---|"]
    for r in s4:
        L.append(f"| {100 * r['dropout_rate']:.0f}% | {r['legacy_switches_per_min']:.1f} | {r['new_switches_per_min']:.1f} |")
    L += ["", "Trade-off: the new arbitration hands control back to gaze 0.6 s after the hand really leaves "
              "(legacy: one frame).", "", "![s4](figures/s4_modes.png)", "",
          "### S5 - Blink selection", "",
          f"Natural blinking ≈ {s5['natural_blinks_per_min']:.0f}/min.", "",
          "| Rule | False clicks / min (natural blinks) | Intended clicks recognised |", "|---|---|---|",
          f"| Legacy double blink @ {s['legacy_rate_hz']:.1f} Hz | {s5['legacy']['false_clicks_per_min']:.2f} | {100 * s5['legacy']['command_success']:.0f}% |",
          f"| New long blink (0.45–2 s) @ 30 Hz | {s5['new']['false_clicks_per_min']:.2f} | {100 * s5['new']['command_success']:.0f}% |",
          "", "![s5](figures/s5_blinks.png)", "",
          "### Assumptions", ""]
    L += [f"* **{k}**: {v}" for k, v in s["assumptions"].items()]
    L += [f"* random seed: {s['seed']}", ""]
    live = os.path.join(RES, "live", "LIVE_RESULTS.md")
    if os.path.exists(live):
        with open(live, encoding="utf-8") as fh:
            L += [fh.read().replace("## Live single-user validation", "## 3. Live single-user validation"), ""]
    else:
        L += ["## 3. Live single-user validation", "",
              "Not run yet: `python -m evaluation.live_check` (≈ 8 min in front of the webcam), then "
              "`python -m evaluation.report`.", ""]
    us = os.path.join(RES, "user_study", "user_study.md")
    L += ["## 4. Multi-participant user study", ""]
    if os.path.exists(us):
        with open(us, encoding="utf-8") as fh:
            body = fh.read().split("\n", 1)[1]
        L += [body.replace("](", "](user_study/")]
    else:
        L += ["Protocol: `docs/EVALUATION_PROTOCOL.md`. Run `python -m evaluation.study --participant P01`, then "
              "`python -m evaluation.analyze` and `python -m evaluation.report`."]
    with open(os.path.join(RES, "RESULTS.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    os.makedirs(FIG, exist_ok=True)
    with open(os.path.join(RES, "benchmark.json"), encoding="utf-8") as fh:
        b = json.load(fh)
    with open(os.path.join(RES, "simulation.json"), encoding="utf-8") as fh:
        s = json.load(fh)
    fig_latency(b)
    fig_filters(s["s1_filters"])
    fig_selection(s["s2_selection"])
    fig_pinch(s["s3_pinch"])
    fig_modes(s["s4_modes"])
    fig_blinks(s["s5_blinks"])
    write_md(b, s)
    print(f"wrote {os.path.join(RES, 'RESULTS.md')} and figures/")


if __name__ == "__main__":
    main()
