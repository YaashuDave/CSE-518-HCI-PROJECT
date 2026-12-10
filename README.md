# A Hybrid Gaze-and-Gesture Touchless Interface

**CSE 518 Human–Computer Interaction · Stony Brook University · Fall 2026 · Yaashu Dave**

Control a computer with an ordinary laptop webcam and no physical contact. Raise an **open
hand** to move the cursor and **pinch** to click; lower your hand and your **eyes** take over:
look to point, and close your eyes for about a second to click. A ring around the cursor always
shows which input is active and fills up just before a click fires.

| Pinch to click | V-sign to scroll | Gaze mode |
|---|---|---|
| ![pinch](report/figures/demo_pinch.jpg) | ![scroll](report/figures/demo_scroll.jpg) | ![gaze](report/figures/demo_gaze.jpg) |

*Screenshots of the running system on Wikipedia. The red circle marks the cursor; the control
panel shows the camera view and the active mode.*

**Deliverables in this repository**

| | |
|---|---|
| Working prototype | [`touchless/`](touchless/) (run `python -m touchless`) |
| Research report (LaTeX, Overleaf) | [`report/main.tex`](report/main.tex), see [Report](#report) |
| Presentation (3 slides) | [`presentation/CSE518_Presentation.pptx`](presentation/CSE518_Presentation.pptx) |
| Evaluation code, data and results | [`evaluation/`](evaluation/), [`evaluation/results/RESULTS.md`](evaluation/results/RESULTS.md) |
| Design rationale / study protocol | [`docs/DESIGN.md`](docs/DESIGN.md), [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) |
| Project proposal | [`docs/project_proposal.pdf`](docs/project_proposal.pdf) |

---

## 1. The problem

Touchless input matters for accessibility (about 1.3 billion people live with a significant
disability, WHO 2023), sterile settings where staff cannot touch a keyboard, and shared public
screens, and almost every laptop already has a webcam. Tracking hands and eyes from a webcam is now
good enough; the barrier is **control**. Webcam input fails users in four ways:

1. **Jitter vs. lag:** smoothing either leaves the cursor shaking or makes it trail the hand.
2. **Midas touch:** natural blinks and hand motions trigger clicks nobody intended.
3. **Heisenberg effect:** closing a pinch moves the hand, so the click lands off target.
4. **Invisible state:** users cannot tell whether hand or eyes are in control, or when a click will fire.

## 2. How it works

```
Webcam (30 fps) → MediaPipe (hand: 21 points, face mesh + irises) → interaction layer → hand or eyes? → Windows cursor
```

| Technique | What it does | Solves |
|---|---|---|
| **Smooth cursor** | The palm centre moves the cursor through a central "interaction box"; a 1€ filter (tuned on recorded hand data) keeps it steady when still and fast when moving. | jitter vs. lag |
| **Accurate pinch** | Thumb–index distance is divided by palm size, so it works near or far; hysteresis and debouncing stop chatter; the click lands where the pinch **started** (click rollback). | Heisenberg effect |
| **Eyes take over** | Lower your hand: a 9-point calibration maps iris position to the screen, a fixation filter holds the gaze cursor steady, and only a deliberate ~1 s blink clicks. | Midas touch |
| **Clear switching** | The hand takes control after 0.25 s and gaze returns 0.6 s after it leaves; a ring at the cursor shows the mode and fills before a click. | invisible state |

### Gestures

| Input | Action |
|---|---|
| Open hand | move the cursor |
| Thumb + index pinch, release | left click |
| Pinch and move | drag |
| Thumb + middle pinch, hold 0.35 s | right click |
| V-sign (index + middle) | scroll: raise or lower the hand from where you started |
| Hand lowered | gaze mode: look to point, close your eyes ~1 s to click |

## 3. Results

Every number below is reproducible from this repository (see [Reproducing the evaluation](#5-reproducing-the-evaluation)).
The evaluation has three levels: **measured performance**, **simulation ablations** that run the real
interaction code, and **live webcam sessions** in which the first prototype's logic and the current
system are replayed on exactly the same recordings.

### 3.1 Measured performance (same frames, same laptop)

| Pipeline | Processing / frame | Cursor call | Frame rate |
|---|---|---|---|
| First prototype (dlib + MediaPipe Hands at 1280×720, PyAutoGUI) | 77.7 ms | 100.7 ms | 5.6 fps |
| Current system, hand mode (640×480) | **8.0 ms** | 4.5 µs | **30 fps** (camera-bound) |
| Current system, gaze mode (+ face mesh with iris) | **11.7 ms** | 4.5 µs | **30 fps** (camera-bound) |

Capture-to-cursor latency during live use: **about 25 ms**.

![latency](evaluation/results/figures/latency.png)

### 3.2 Live webcam sessions (first prototype → current system, same recordings)

| Measure | First prototype | Current |
|---|---|---|
| Pinch clicks, normal distance (F1, 15 cued pinches) | 0.59 (15 caught, 21 extra) | **0.87** (13 caught, 2 extra) |
| Pinch clicks at about 1 m (F1, 10 cued pinches) | 0.59 | **1.00** |
| Accidental clicks during 5 pinch-holds of 3 s | 14 | **0** |
| Median click error (distance from the aimed point) | 88 px | **44 px** |
| Cursor lag while sweeping the hand | 97 ms | **< 1 frame** |
| Tracking error while sweeping | 146 px | **51 px** |
| Jitter at rest (raw tracking: 7.8 px) | 5.0 px | 5.2 px |
| Intended hand ↔ gaze switches (8 cues) | – | **8 / 8**, median 1.3 s, 0 unintended |
| False blink clicks while reading | 0 / min | 0 / min |
| Deliberate blink clicks recognised | – (needed a double blink) | **10 / 10** |
| Gaze error on 9 held-out dots | – | 377 px (≈ 4°) |

**Click rollback on its own** (current system, same recording, rollback off vs. on): median click
error **266 px → 44 px** (201 → 49 px at 1 m).

![live pinch](evaluation/results/figures/live_pinch.png)

*Recorded thumb–index aperture during the cued pinch task. Replayed on this recording, the first
prototype's logic fires 36 clicks for 15 pinches; the current system fires 15.*

![live gaze](evaluation/results/figures/live_gaze.png)

*Iris position while looking at nine dots: horizontal position follows the targets (r = 0.98),
vertical barely moves (r = 0.74). This is why webcam gaze is coarse, and why the hand does precise work.*

### 3.3 Simulation ablations (real interaction code, controlled synthetic input)

| Study | First prototype | Current system |
|---|---|---|
| S1 smoothing: jitter at rest / tracking error during reaches | 1.64 px / 108.8 px | **0.94 px / 55.7 px** |
| S2 successful selections of 16 px targets | 13 % | **100 %** (69 % without rollback) |
| S3 pinch-detection F1 far from the camera | 0.38 | **1.00** |
| S4 unintended mode switches at 5 % tracking dropouts | 7 / min | **0 / min** |
| S5 false blink clicks / intended clicks recognised | 1.10 / min, 51 % | **0.40 / min, 95 %** |

| | |
|---|---|
| ![s1](evaluation/results/figures/s1_filters.png) | ![s2](evaluation/results/figures/s2_selection.png) |
| ![s3](evaluation/results/figures/s3_pinch.png) | ![s4](evaluation/results/figures/s4_modes.png) |

### 3.4 What testing on ourselves changed

The system was tested by using it, with every session recorded and replayed through the code
before and after each fix.

| Finding | Change | Effect |
|---|---|---|
| Face-tracking glitches pushed the blink baseline up until open eyes counted as closed | robust percentile baseline + watchdog | deliberate blinks 0/10 → **10/10** |
| A relaxed hand rests with the thumb on the index finger and looked like a held pinch | still pinch > 2.5 s = resting hand | cursor no longer freezes at rest |
| Deliberate pinches lasted 1.0–2.6 s | cancel time 1.2 → 2.5 s | pinch F1 0.48 → **0.87** |
| Real hand tremor was stronger than simulated | 1€ filter re-tuned (β 20 → 3) | rest jitter 6.6 → **5.2 px**, still no lag |
| Gaze calibration over-fitted 9 points | iris-only linear model | gaze error 871 → 677 → **377 px** |
| The gaze cursor flickered (mostly vertically) | fixation stabiliser, taller than wide | frame-to-frame jumps 73–82 → **15–19 px** |
| Relaxed thumb caused right-clicks; hand drift turned clicks into drags | 0.35 s right-click hold, 0.5 s grace, drag threshold 10 % | false right-clicks 3 → **0**, accidental drags 40 → **8** |

**Limitations.** The live evaluation has one participant (the author); it validates the design but is
not evidence of general usability. The simulations depend on stated assumptions
([`evaluation/simulate.py`](evaluation/simulate.py)). A multi-participant study is fully implemented and
ready to run ([`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md)).

## 4. Quick start

```bash
# Python 3.9–3.12 (MediaPipe). Tested with Python 3.11 on Windows 11.
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m touchless --calibrate    # start with the 9-point gaze calibration
python -m touchless --dry-run      # track and visualise without moving the real cursor
```

Options: `--mode auto|hand|gaze`, `--gaze-click blink|dwell`, `--mapping absolute|relative`,
`--log-dir logs/`. In the control panel: **Space** pause, **M** mode, **C** calibrate, **Q** quit.
To release the cursor at any time, cover the camera.

## 5. Reproducing the evaluation

```bash
pytest                                              # 51 automated tests
python -m evaluation.simulate                       # simulation studies S1–S5
python -m evaluation.live_check                     # guided 8-minute live session at the webcam
python -m evaluation.live_check --combine evaluation/results/live/sessions.json
python -m evaluation.report                         # figures + evaluation/results/RESULTS.md
python -m evaluation.paper_figures                  # live-data figures for the report
python -m evaluation.study --participant P01        # multi-participant study (pointing task + SUS + NASA-TLX)
python -m evaluation.analyze                        # statistics for the study
```

## 6. Repository layout

```
touchless/        the prototype
  engine.py         per-frame pipeline and threading     camera.py   low-latency capture
  hand.py           hand features, pinch/scroll logic     gaze.py     iris features, calibration, blinks
  fusion.py         hand <-> gaze arbitration             filters.py  1€ filter, fixation stabiliser
  cursor.py         Windows / PyAutoGUI cursor control    ui.py       control panel, cursor ring, calibration
evaluation/       benchmark, simulations, live validation, study kit, analysis
  results/          RESULTS.md, figures, raw JSON, live recordings (landmarks only, no images)
tests/            pytest suite
report/           research report: main.tex, references.bib, figures/
presentation/     CSE518_Presentation.pptx, build_slides.js, screenshots
docs/             design rationale, evaluation protocol, project proposal
```

## Report

The research report is written in LaTeX with the ACM `acmart` (sigconf) template. To compile it on
Overleaf, zip the contents of [`report/`](report/) (`main.tex`, `references.bib`, `figures/`), then choose
**New Project → Upload Project** and press **Recompile** (pdfLaTeX).

## Tech stack

Python 3.11 · MediaPipe (hand landmarks, face mesh with iris) · OpenCV · NumPy · Windows API cursor
control (PyAutoGUI fallback) · Tkinter · pandas, SciPy, matplotlib, pytest.

## License

MIT, see [`LICENSE`](LICENSE).
