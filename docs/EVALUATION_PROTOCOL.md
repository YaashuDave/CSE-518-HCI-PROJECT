# Evaluation protocol

The evaluation has four layers. Layers 1 and 2 are automated and have been run
(`evaluation/results/RESULTS.md`). Layer 3 needs one person at the webcam for about 8 minutes.
Layer 4 needs several participants; its tooling is complete but it is optional.

**Success criteria for layer 3:** at least 30 fps; pinch F1 ≥ 0.9 at normal distance and at
about 1 m; no extra clicks during pinch-holds; ≤ 0.5 false blink clicks per minute while
reading; no unintended hand→gaze switches while the hand stays up. Gaze accuracy after
calibration is reported as well.

**What live testing changed in the design** (see `evaluation/results/RESULTS.md`, section 3): the blink detector's
baseline is now robust to face-tracking glitches; a still pinch longer than 2.5 s counts as a resting hand; the fist
clutch is limited to relative mapping; the 1€ filter was re-tuned on real tremor (β = 3); and the gaze calibration
model was reduced to iris-only linear terms after head-pose features over-fitted; and gaze now uses a
fixation stabiliser (taller vertically, because webcam vertical gaze is weak) after users saw the 1€-filtered gaze
cursor flicker - flicker fell ~80% on the recorded sessions at equal accuracy. Sessions and the reason each task
was taken from a given session are listed in `evaluation/results/live/sessions.json`.

| Layer | Question | Method | Command |
|---|---|---|---|
| 1. System performance | Is it fast enough for closed-loop pointing? | per-frame timing of legacy vs. new pipeline on identical frames; cursor-API cost; camera rate | `python -m evaluation.benchmark --images DIR [--dlib-model FILE]` |
| 2. Design ablations | Does each design decision help, and why? | model-based simulation running the real interaction code (S1–S5) | `python -m evaluation.simulate` |
| 3. Live validation | Do the simulated improvements hold on real webcam data? | guided 8-minute single-user session; the legacy logic is replayed on the *same* recorded landmarks | `python -m evaluation.live_check` |
| 4. User study (optional) | How usable, accurate and comfortable is it for people? | within-subjects lab study (below) | `python -m evaluation.study --participant P01` |

`python -m evaluation.analyze` then `python -m evaluation.report` regenerate all tables and figures.

## User study (layer 4, optional)

**Design.** Within-subjects, one factor *technique* with 4 levels: **mouse** (baseline),
**hand**, **gaze**, **hybrid** (auto switching). The order is counterbalanced with a balanced
Latin square (`python -m evaluation.study --plan 8`).

**Participants.** 8–12 adults with normal or corrected vision, recruited from the course or
lab. No participant data containing images is stored; the logs hold numbers only.

**Apparatus.** A laptop with a built-in 720p webcam, about 60 cm viewing distance, a
full-screen task and indoor lighting.

**Procedure per participant (≈ 40 min).**
1. Consent, demographics, and prior experience with gesture or eye input.
2. For each technique, in Latin-square order:
   1. Introduction plus about 2 min of free practice. For gaze and hybrid, run the 9-point
      calibration (its reported error is logged).
   2. **Pointing task** (ISO 9241-411 multi-directional tapping): 13 targets on a ring,
      2 amplitudes (35 %, 70 % of screen height) × 2 widths (40, 80 px), giving 4 sequences of
      13 trials plus 1 practice sequence. Nominal IDs range from 2.5 to 4.3 bits. Trials time
      out after 8 s and count as errors.
   3. **Questionnaire**: SUS (10 items), raw NASA-TLX (6 subscales) and 6 seven-point items
      (ease, accuracy, responsiveness, control, mode clarity, comfort).
3. Final semi-structured interview: preferred technique, when switching felt natural, and
   fatigue.

**Optional task.** Representative point-and-click navigation: open a browser, search, follow
a link and scroll. Record completion time and errors observed by the experimenter.

**Measures → proposal criteria.**

| Criterion in the proposal | Measure |
|---|---|
| interaction accuracy | error rate, effective target width *Wₑ*, target re-entries |
| responsiveness | movement time, effective throughput *TPₑ* (bits/s), measured end-to-end latency, "responsiveness" item |
| perceived control | "control" and "mode clarity" items, NASA-TLX frustration |
| ease of use / overall usability | SUS score (with adjective grade), "ease" item |
| comfort | NASA-TLX physical demand, "comfort" item |

**Analysis.**
* Throughput uses the effective-width method (*Wₑ* = 4.133·SD of projected endpoint error)
  per condition, averaged per participant.
* Fitts' law regression MT = a + b·IDₑ per technique.
* Friedman test across techniques, then pairwise Wilcoxon signed-rank tests with Holm
  correction (α = .05). 95 % CIs use the t distribution.
* Logs from `--log-dir` provide mode-switch counts and click counts per session.

**Hypotheses.**
* H1: hand throughput > gaze throughput (gaze is less precise).
* H2: hybrid has an error rate no higher than hand alone (stable arbitration means no
  unintended switches), and its "mode clarity" median is ≥ 5/7 (cursor halo feedback).
* H3: SUS for hand and hybrid is ≥ 68 (above-average usability).
* H4: the mouse remains the fastest; the touchless techniques trade speed for contact-free
  use.
