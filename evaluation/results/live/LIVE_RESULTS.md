## Live single-user validation (real webcam data)

One participant (the developer), real webcam, guided tasks (`python -m evaluation.live_check`). The legacy logic is *replayed on the same recorded landmarks*, so old and new are compared on identical input. n = 1: these numbers validate the simulation trends; they are not a usability study.

Processing rate during the session: 31.1 fps.

| Measure | Legacy logic (replayed) | New system |
|---|---|---|
| Cursor jitter at rest (px RMS; raw = 7.8) | 5.0 | 5.2 |
| Cursor lag while sweeping (ms) | 97 | < 33 (under 1 frame) |
| Tracking error while sweeping (px) | 146 | 51 |
| Pinch clicks, normal distance (F1) | 0.59 | 0.87 |
| Pinch clicks, ~1 m (F1) | 0.59 | 1.00 |
| Extra clicks during 5 × 3 s pinch-holds | 14 | 0 |
| Click displacement from rest position (px, median) | 265.7 (no rollback) | 44.1 |
| Unintended hand→gaze switches / min (dropout 0.0%) | 0.0 | 0.0 |
| Intended hand/gaze switches completed (of 8); median switch time | – | 8; 1.34 s |
| Extra (unintended) switches during the switching task | 0 | 0 |
| False blink clicks / min while reading (6 blinks/min) | 0.00 | 0.00 |
| Deliberate blinks recognised | n/a (needs double blink) | 100% |
| Gaze error after calibration (px, mean) | – | 377 (13.1 % of screen width) |

**Sessions used** (`evaluation/results/live/sessions.json`):

* steady: session 20261123_213825 – only session with this task
* sweep: session 20261123_213825 – only session with this task
* presence: session 20261123_213825 – only session with this task
* reading: session 20261123_213825 – only session with this task
* blink: session 20261123_213825 – only session with this task
* pinch: session 20261123_220636 – sessions 1-2: hand rested closed and opened at the cue (reverse technique); session 3 followed the protocol
* hold: session 20261123_220016 – session 1: hand stayed closed throughout; session 2 alternated open/closed as instructed
* handoff: session 20261123_220016 – only session with this task
* pinch_far: session 20261123_221144 – earlier sessions: hand never fully opened between cues; this session followed the protocol
* gaze: session 20261123_221144, final model measured live on 9 held-out validation points (the previous model measured live: 677 px)
