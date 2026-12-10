# System design and rationale

## Architecture

```
 camera thread            engine thread (≈30 Hz)                                   UI thread (Tk, 60 Hz)
 ─────────────            ──────────────────────────────────────────────────────   ─────────────────────
 CameraStream ──latest──▶ MediaPipe Hands ──▶ HandFeatures ──▶ HandController ─┐   ControlPanel (preview,
  (drops stale  frame     MediaPipe FaceMesh ─▶ EyeFeatures ──▶ GazeController ─┤    mode, metrics, buttons)
   frames)               (only when needed)                                      ├─▶ Intent ─▶ CursorBackend
                          ModeManager (debounced hand / face presence) ──────────┘   (Win32 / PyAutoGUI)
                                     │
                                     └──▶ Snapshot ───────────────────────────────▶ CursorHalo, Calibration
```

| Module | Responsibility |
|---|---|
| `touchless/config.py` | every tunable constant, with its rationale |
| `touchless/camera.py` | threaded capture; always hands the newest frame to the engine |
| `touchless/filters.py` | 1€ filter (+ legacy baselines for evaluation) |
| `touchless/hand.py` | landmark features, interaction-box / relative mapping, gesture state machine |
| `touchless/gaze.py` | iris features, calibration regression, blink detector, blink/dwell selection |
| `touchless/fusion.py` | hand/gaze arbitration with temporal hysteresis |
| `touchless/cursor.py` | OS cursor injection; a recording backend for tests and simulation |
| `touchless/engine.py` | the per-frame pipeline, thread-safe snapshots, session logging |
| `touchless/ui.py` | control panel, click-through cursor halo, 9-point calibration screen |

The interaction logic (`hand.py`, `gaze.py`, `fusion.py`, `filters.py`) has no camera,
MediaPipe or OS dependency. That is why it can be unit-tested (`tests/`) and driven by the
simulation studies with exactly the code that runs live.

## Interaction design

### Hand mode
* **Pointing:** the palm centre (wrist + 4 knuckles) is used rather than the index fingertip.
  It is far more stable and does not move when the fingers pinch. A central *interaction box*
  (≈56 % × 50 % of the frame) maps to the whole screen, so every edge is reachable without the
  hand leaving the camera's view. A trackpad-like *relative* mapping with pointer acceleration
  is available too (`--mapping relative`).
* **Smoothing:** a 1€ filter (Casiez et al., CHI 2012) gives strong smoothing when the hand is
  nearly still (precise selection) and little smoothing during fast moves (no lag). Its
  parameters were *chosen* using the jitter–lag sweep in study S1.
* **Gestures:**

  | Gesture | Action | Design note |
  |---|---|---|
  | open hand | move | |
  | thumb–index pinch, release | left click | fires on **release**: one click per pinch, never repeats |
  | pinch and move | drag | press at the pinch point, release on un-pinch |
  | thumb–middle pinch | right click | arbitrated by which finger the thumb is closer to |
  | index + middle "V" | scroll | rate control: displacement from the start point sets the speed (dead zone 2.5 %) |
  | fist | clutch / freeze | rest the arm or re-position the hand without moving the cursor |

* **Robust pinch:** thumb–finger distance is divided by the palm size, which makes it
  independent of the user's distance to the camera. Separate on/off thresholds (0.28 / 0.42)
  give hysteresis, and a 2-frame debounce rejects single-frame glitches.
* **Click rollback (Heisenberg effect):** closing the fingers drags the palm, so a click
  issued at the current cursor lands off target. The click is instead issued where the cursor
  was when the fingers *started* closing (the widest aperture within the last 0.3 s). Study S2
  shows this is the main reason small targets become selectable.

### Gaze mode
* **Features:** MediaPipe FaceMesh with refined iris landmarks. Iris position is expressed
  in each eye's own coordinate frame (corner-to-corner axis), averaged over both eyes, and
  combined with head-pose proxies (nose offset, face position). All distances are corrected
  for the camera's aspect ratio.
* **Calibration:** 9 points with an animated shrinking target. A 2nd-order polynomial ridge
  regression maps features to the screen, and the mean/max error is reported to the user. The
  calibration is saved to `~/.touchless/gaze_calibration.json`.
* **Selection (Midas touch):** natural blinks (100–300 ms) are ignored. A deliberate **long
  blink** (0.45–2 s) clicks, and the cursor is frozen and rolled back to its pre-blink
  position while the eyes are closed. Dwell selection (0.9 s, with a progress ring) is the
  alternative (`--gaze-click dwell`).

### Hybrid arbitration
* *Auto* mode: hand when present, gaze otherwise, and nothing when neither is present. Each
  presence signal is debounced. The hand takes over after 0.25 s of presence (gaps < 0.15 s
  are tolerated) and gives control back after 0.6 s of absence. Brief tracking dropouts
  therefore no longer make the cursor jump to gaze (study S4).
* The cursor is blended over 180 ms on a mode switch, so it never teleports.
* Any active drag is released safely if the hand is lost.
* Modes can be locked (`--mode hand|gaze`) or cycled with **M**.

### Visual feedback
The legacy prototype's only feedback was text in a webcam window. Now a click-through
**cursor halo** sits at the point of attention:
* the ring colour shows the mode (teal = hand, amber = gaze, grey = paused);
* an arc fills as the pinch closes, the dwell elapses or the blink is held (feedforward), so
  users can predict and abort selections;
* a green flash confirms a click;
* a thick ring shows dragging, arrows show scrolling and a cross shows the clutch.

The control panel shows the camera view with the interaction box, the tracked hand and
irises, the hand/face status, the calibration state, FPS and end-to-end latency, plus
pause, mode, calibrate and quit controls.

## Performance engineering
* PyAutoGUI's implicit 100 ms pause is removed (Win32 `SetCursorPos`/`SendInput`, ~5 µs).
* Frames are processed at 640×480, and FaceMesh runs only when gaze can be active (otherwise
  every 6th frame keeps face presence fresh).
* The capture thread drops stale frames, so latency never accumulates.
* Measured result: 8 ms (hand) and 12 ms (gaze) per frame, down from 178 ms. See
  `evaluation/results/RESULTS.md`.
