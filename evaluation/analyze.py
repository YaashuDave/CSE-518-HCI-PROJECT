"""Analyse user-study data collected with ``evaluation.study``.

Reads ``evaluation/data/fitts_*.csv`` and ``evaluation/data/questionnaire.csv``
and writes ``evaluation/results/user_study/`` (report, figures, summary.json).

Statistics (within-subjects): per-participant means per technique; Friedman
test across techniques; pairwise Wilcoxon signed-rank tests with Holm
correction. 95% confidence intervals use the t distribution.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")          # file output only; never touch the Tk GUI backend
import numpy as np
import pandas as pd
from scipy import stats

from evaluation.metrics import LIKERT_ITEMS, fitts_regression, sus_grade, throughput

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "evaluation", "data")
OUT = os.path.join(ROOT, "evaluation", "results", "user_study")
ORDER = ["mouse", "hand", "gaze", "hybrid"]
COLORS = {"mouse": "#8a8984", "hand": "#2a78d6", "gaze": "#eb6834", "hybrid": "#1baf7a"}


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def load_fitts(data_dir):
    files = glob.glob(os.path.join(data_dir, "fitts_*.csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df["condition"].astype(str) != "practice"].copy()
    df["participant"] = df["participant"].astype(str)
    return df


def condition_table(df):
    rows = []
    for (p, tech, cond), g in df.groupby(["participant", "technique", "condition"]):
        valid = g[g["timeout"] == 0]
        rec = {"participant": p, "technique": tech, "condition": cond, "A": g["A"].iloc[0], "W": g["W"].iloc[0],
               "ID": g["ID"].iloc[0], "error_rate": 1 - g["hit"].mean(), "timeouts": int(g["timeout"].sum()),
               "reentries": g["reentries"].mean()}
        if len(valid) >= 3:
            tr = [{"start": (r.from_x, r.from_y), "target": (r.target_x, r.target_y),
                   "click": (r.click_x, r.click_y), "mt": r.mt_s} for r in valid.itertuples()]
            rec.update({k: v for k, v in throughput(tr).items() if k != "n"})
        rows.append(rec)
    return pd.DataFrame(rows)


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def compare(wide: pd.DataFrame, metric: str):
    """Friedman + pairwise Wilcoxon (Holm) on a participants x techniques table."""
    wide = wide.dropna()
    res = {"metric": metric, "n": int(len(wide))}
    techs = list(wide.columns)
    if len(wide) < 3 or len(techs) < 2:
        res["note"] = "not enough complete participants for inferential statistics"
        return res
    if len(techs) >= 3:
        chi, p = stats.friedmanchisquare(*[wide[t] for t in techs])
        res["friedman"] = {"chi2": float(chi), "p": float(p)}
    pairs, ps = [], []
    for i in range(len(techs)):
        for j in range(i + 1, len(techs)):
            a, b = wide[techs[i]], wide[techs[j]]
            try:
                p = stats.wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
            except ValueError:
                p = 1.0
            pairs.append((techs[i], techs[j], float(np.median(a - b))))
            ps.append(float(p))
    adj = holm(np.array(ps)) if ps else []
    res["pairwise"] = [{"a": a, "b": b, "median_diff": d, "p": p, "p_holm": float(q)}
                       for (a, b, d), p, q in zip(pairs, ps, adj)]
    return res


def plot_bars(summary, metric, ylabel, path, title):
    import matplotlib.pyplot as plt
    techs = [t for t in ORDER if t in summary.index] + [t for t in summary.index if t not in ORDER]
    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=150)
    means = [summary.loc[t, (metric, "mean")] for t in techs]
    errs = [summary.loc[t, (metric, "ci")] for t in techs]
    ax.bar(techs, means, yerr=errs, color=[COLORS.get(t, "#6250d6") for t in techs], width=0.6,
           capsize=4, error_kw={"elinewidth": 1, "ecolor": "#52514e"})
    for i, m in enumerate(means):
        ax.text(i, m, f"{m:.2f}" if m < 10 else f"{m:.0f}", ha="center", va="bottom", fontsize=9, color="#0b0b0b")
    ax.set_ylabel(ylabel, color="#52514e")
    ax.set_title(title, loc="left", fontsize=11)
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors="#52514e", labelsize=9)
    ax.yaxis.grid(True, color="#ecebe8", linewidth=0.8)
    ax.set_axisbelow(True)


def analyse(data_dir=DATA, out_dir=OUT):
    os.makedirs(out_dir, exist_ok=True)
    report = ["# User study results", ""]
    summary_json = {}
    df = load_fitts(data_dir)
    if df is None:
        report += ["No pointing-task data found in `evaluation/data/` yet.",
                   "Run `python -m evaluation.study --participant P01` to collect data."]
    else:
        cond = condition_table(df)
        cond.to_csv(os.path.join(out_dir, "conditions.csv"), index=False)
        per = cond.groupby(["participant", "technique"]).agg(TP=("TP", "mean"), MT=("MT", "mean"),
                                                             error_rate=("error_rate", "mean")).reset_index()
        agg = per.groupby("technique")[["TP", "MT", "error_rate"]].agg(["mean", "std", "count"])
        for m in ("TP", "MT", "error_rate"):
            agg[(m, "ci")] = per.groupby("technique")[m].apply(ci95)
        n_p = per["participant"].nunique()
        report += [f"Participants: **{n_p}**  |  trials: {len(df)}", "",
                   "| Technique | Throughput (bits/s) | Movement time (s) | Error rate |", "|---|---|---|---|"]
        for t in [x for x in ORDER if x in agg.index]:
            report.append(f"| {t} | {agg.loc[t, ('TP', 'mean')]:.2f} ± {agg.loc[t, ('TP', 'ci')]:.2f} | "
                          f"{agg.loc[t, ('MT', 'mean')]:.2f} ± {agg.loc[t, ('MT', 'ci')]:.2f} | "
                          f"{agg.loc[t, ('error_rate', 'mean')] * 100:.1f}% |")
        report += ["", "(mean ± 95% CI across participants)", ""]
        plot_bars(agg, "TP", "bits/s", os.path.join(out_dir, "throughput.png"), "Effective throughput (ISO 9241-411)")
        plot_bars(agg, "error_rate", "error rate", os.path.join(out_dir, "error_rate.png"), "Error rate")
        summary_json["pointing"] = {t: {m: float(agg.loc[t, (m, "mean")]) for m in ("TP", "MT", "error_rate")}
                                    for t in agg.index}
        # Fitts' law fit per technique
        report += ["## Fitts' law fit (MT = a + b·IDe)", "", "| Technique | a (s) | b (s/bit) | R² |", "|---|---|---|---|"]
        for t, g in cond.dropna(subset=["IDe"]).groupby("technique"):
            gm = g.groupby("condition")[["IDe", "MT"]].mean()
            if len(gm) >= 2:
                r = fitts_regression(gm["IDe"], gm["MT"])
                report.append(f"| {t} | {r['a']:.3f} | {r['b']:.3f} | {r['r2']:.3f} |")
        report.append("")
        report += ["## Statistics", ""]
        for m in ("TP", "error_rate"):
            res = compare(per.pivot(index="participant", columns="technique", values=m), m)
            summary_json[f"stats_{m}"] = res
            report.append(f"**{m}**: " + fmt_stats(res))
        report.append("")

    qpath = os.path.join(data_dir, "questionnaire.csv")
    if os.path.exists(qpath):
        q = pd.read_csv(qpath)
        q["participant"] = q["participant"].astype(str)
        q = q.groupby(["participant", "technique"]).last().reset_index()
        cols = ["sus_score", "tlx_raw"] + [f"lik_{k}" for k, _ in LIKERT_ITEMS]
        agg = q.groupby("technique")[cols].agg(["mean", "std", "count"])
        for c in ("sus_score", "tlx_raw"):
            agg[(c, "ci")] = q.groupby("technique")[c].apply(ci95)
        report += ["## Questionnaires", "", "| Technique | SUS | SUS grade | NASA-TLX (raw) | "
                   + " | ".join(k for k, _ in LIKERT_ITEMS) + " |", "|---" * (4 + len(LIKERT_ITEMS)) + "|"]
        for t in [x for x in ORDER if x in agg.index]:
            sus = agg.loc[t, ("sus_score", "mean")]
            lik = " | ".join(f"{q[q.technique == t][f'lik_{k}'].median():.1f}" for k, _ in LIKERT_ITEMS)
            report.append(f"| {t} | {sus:.1f} ± {agg.loc[t, ('sus_score', 'ci')]:.1f} | {sus_grade(sus)} | "
                          f"{agg.loc[t, ('tlx_raw', 'mean')]:.1f} ± {agg.loc[t, ('tlx_raw', 'ci')]:.1f} | {lik} |")
        report += ["", "(SUS / TLX: mean ± 95% CI; 7-point items: median)", ""]
        plot_bars(agg, "sus_score", "SUS (0-100)", os.path.join(out_dir, "sus.png"), "System Usability Scale")
        plot_bars(agg, "tlx_raw", "raw TLX (0-100)", os.path.join(out_dir, "tlx.png"), "NASA-TLX workload (lower is better)")
        for m in ("sus_score", "tlx_raw"):
            res = compare(q.pivot(index="participant", columns="technique", values=m), m)
            summary_json[f"stats_{m}"] = res
            report.append(f"**{m}**: " + fmt_stats(res))
        summary_json["questionnaire"] = {t: {c: float(agg.loc[t, (c, "mean")]) for c in cols} for t in agg.index}
        comments = q[q["comment"].notna() & (q["comment"].astype(str).str.strip() != "")]
        if len(comments):
            report += ["", "## Participant comments", ""]
            report += [f"- *{r.technique}*: {r.comment}" for r in comments.itertuples()]

    with open(os.path.join(out_dir, "user_study.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n")
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary_json, fh, indent=2, default=float)
    return summary_json


def fmt_stats(res):
    if "note" in res:
        return res["note"] + f" (n = {res['n']})."
    s = []
    if "friedman" in res:
        s.append(f"Friedman χ² = {res['friedman']['chi2']:.2f}, p = {res['friedman']['p']:.4f}")
    sig = [f"{p['a']} vs {p['b']} (p_holm = {p['p_holm']:.3f})" for p in res.get("pairwise", []) if p["p_holm"] < 0.05]
    s.append("significant pairs: " + (", ".join(sig) if sig else "none"))
    return "; ".join(s) + f" (n = {res['n']})."


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    analyse(a.data, a.out)
    print(f"report written to {os.path.join(a.out, 'user_study.md')}")


if __name__ == "__main__":
    main()
