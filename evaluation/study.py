"""Run one participant's complete study session.

Within-subjects design, 4 techniques, order counterbalanced with a balanced
Latin square (participant number selects the row). For each technique:

    1. the touchless app is started in the matching mode (not for "mouse")
    2. ~2 minutes free practice (experimenter presses Enter to continue)
    3. ISO 9241-411 pointing task   (evaluation.fitts_task)
    4. questionnaire: SUS, NASA-TLX, project items (evaluation.questionnaire)

Usage::

    python -m evaluation.study --participant P01
    python -m evaluation.study --participant P02 --techniques mouse hand hybrid
    python -m evaluation.study --plan 8          # print the counterbalancing plan
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time

TECHNIQUES = ["mouse", "hand", "gaze", "hybrid"]
APP_ARGS = {
    "hand": ["--mode", "hand", "--no-gaze"],
    "gaze": ["--mode", "gaze", "--calibrate"],
    "hybrid": ["--mode", "auto", "--calibrate"],
}
INSTRUCTIONS = {
    "mouse": "Use the normal mouse.",
    "hand": "Hand only. Open hand moves the cursor, pinch thumb+index to click. Fist freezes the cursor.",
    "gaze": "Eyes only. Calibrate first (follow the dot). Look at the target, close your eyes for ~1 s to click.",
    "hybrid": "Both. Gaze moves the cursor while your hand is down; raise your hand to take over and pinch to click.",
}


def balanced_latin_square(items, row):
    """Williams design row for an even number of conditions."""
    n = len(items)
    seq, j, h = [], 0, 0
    for i in range(n):
        if i < 2 or i % 2 != 0:
            val = j
            j += 1
        else:
            val = n - h - 1
            h += 1
        seq.append(val)
    seq = [(v + row) % n for v in seq]
    if n % 2 and row % 2:
        seq = seq[::-1]
    return [items[k] for k in seq]


def participant_index(pid: str) -> int:
    m = re.search(r"\d+", pid)
    return int(m.group()) - 1 if m else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant")
    ap.add_argument("--techniques", nargs="+", default=TECHNIQUES, choices=TECHNIQUES)
    ap.add_argument("--plan", type=int, help="print the order for N participants and exit")
    ap.add_argument("--practice-s", type=int, default=120)
    a = ap.parse_args(argv)

    if a.plan:
        for p in range(a.plan):
            print(f"P{p + 1:02d}: " + " -> ".join(balanced_latin_square(a.techniques, p)))
        return
    if not a.participant:
        ap.error("--participant is required")

    order = balanced_latin_square(a.techniques, participant_index(a.participant))
    print(f"\nParticipant {a.participant}: order = {' -> '.join(order)}\n")
    py = sys.executable
    for tech in order:
        print("=" * 70)
        print(f"Technique: {tech.upper()}\n  {INSTRUCTIONS[tech]}")
        app = None
        if tech in APP_ARGS:
            app = subprocess.Popen([py, "-m", "touchless", *APP_ARGS[tech], "--log-dir",
                                    f"evaluation/data/logs/{a.participant}_{tech}"])
        try:
            input(f"  Practice freely (~{a.practice_s // 60} min). Press Enter to start the pointing task ...")
            subprocess.run([py, "-m", "evaluation.fitts_task", "--participant", a.participant, "--technique", tech],
                           check=False)
        finally:
            if app is not None:
                app.terminate()
                try:
                    app.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    app.kill()
        time.sleep(0.5)
        subprocess.run([py, "-m", "evaluation.questionnaire", "--participant", a.participant, "--technique", tech],
                       check=False)
    print("\nSession complete. Run `python -m evaluation.analyze` to update the results.")


if __name__ == "__main__":
    main()
