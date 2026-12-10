"""Central configuration for the hybrid touchless interface.

Every tunable constant lives here (instead of being scattered through the
code as magic numbers) so that the design rationale is documented in one
place and so that evaluation scripts can run ablations by overriding fields.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass
class FilterConfig:
    """1-Euro filter parameters (Casiez, Roussel & Vogel, CHI 2012).

    Units are normalised coordinates (0..1), so values are resolution
    independent. ``min_cutoff`` controls jitter at rest, ``beta`` controls
    lag during fast movements. Defaults were first chosen with the simulated
    sweep (``evaluation/simulate.py``, S1) and then re-tuned on a real webcam
    recording (``evaluation/live_check.py``): real hand tremor is stronger than
    the simulated noise, so a lower beta is needed. Rule in both cases: rest
    jitter no worse than the legacy filter, min_cutoff >= 0.4 Hz, least lag.
    """
    min_cutoff: float = 0.4
    beta: float = 3.0
    d_cutoff: float = 1.0


@dataclass
class HandConfig:
    model_complexity: int = 0           # 0 = lite model (faster), 1 = full model
    min_detection_confidence: float = 0.6
    min_tracking_confidence: float = 0.5

    # "Interaction box": sub-region of the camera frame that maps onto the
    # whole screen. Users can reach every screen edge without their hand
    # leaving the camera's field of view (the legacy prototype mapped the
    # full frame, which made screen edges practically unreachable).
    box_x: tuple[float, float] = (0.22, 0.78)
    box_y: tuple[float, float] = (0.18, 0.68)

    mapping: str = "absolute"           # "absolute" or "relative" (trackpad-like)
    relative_gain_min: float = 1.2      # CD gain at slow speeds (precision)
    relative_gain_max: float = 4.0      # CD gain at fast speeds (reach)
    relative_speed_ref: float = 0.8     # palm speed (frame units/s) at which gain saturates

    # Pinch detection: distance thumb-tip <-> finger-tip, normalised by palm
    # size so the gesture works at any distance from the camera. Two
    # thresholds give hysteresis (no chattering around a single threshold).
    pinch_on: float = 0.28
    pinch_off: float = 0.42
    pinch_open_ref: float = 0.95        # typical open-hand ratio (for feedforward progress)
    pinch_min_frames: int = 2           # debounce: consecutive frames required

    # Click-point stabilisation. Closing a pinch drags the palm a little
    # (the "Heisenberg effect" of spatial input). The click is issued where the
    # cursor was when the fingers *started* closing (widest aperture within
    # this look-back window).
    rollback_s: float = 0.30

    # Pinch-and-move turns a click into a drag once the hand travels this far
    # (normalised screen units) from where the pinch was detected.
    # (0.04 turned 40 of 98 intended clicks into drags in live recordings; 0.10 -> 9)
    drag_start_dist: float = 0.10

    # A pinch held *still* longer than this is not a click: many people rest
    # with a loosely closed hand whose thumb touches the index finger (found in
    # live testing). The pinch is cancelled and the cursor follows the hand again.
    # Real deliberate pinches lasted 1.0-2.6 s in live testing, hence 2.5 s.
    pinch_cancel_s: float = 2.5

    # Right click (thumb + middle) must be held this long, and no gesture fires
    # during the first moments after the hand appears (live finding: spurious
    # right clicks from a relaxed thumb and from a hand entering the view).
    right_click_hold_s: float = 0.35
    acquire_grace_s: float = 0.5

    # Two-finger "V" pose = scroll (rate control, joystick-like).
    scroll_dwell_s: float = 0.15
    scroll_deadzone: float = 0.025
    scroll_gain: float = 60.0           # wheel notches per second per unit offset

    pose_dwell_s: float = 0.12          # pose must persist this long to be accepted


@dataclass
class GazeConfig:
    enabled: bool = True
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    filter: FilterConfig = field(default_factory=lambda: FilterConfig(min_cutoff=0.4, beta=1.5))

    # Gaze stabiliser: "fixation" (default) or "one_euro". Chosen on live
    # recordings: the fixation stabiliser cut frame-to-frame flicker ~80% and
    # fixation jitter ~45% at equal accuracy, jumping to new targets in ~0.2 s.
    stabilizer: str = "fixation"
    fixation_radius: tuple = (0.05, 0.30)      # (x, y) ellipse, normalised screen units
    fixation_window: int = 60                   # samples averaged within a fixation (~2 s)
    fixation_confirm: int = 3                   # frames outside the ellipse = saccade

    # Selection technique while in gaze mode: "blink" (deliberate long blink)
    # or "dwell" (fixate on a point).
    click: str = "blink"
    # Natural blinks last ~100-300 ms; a deliberate blink ("close your eyes for
    # about a second") must be longer. Longer than the max = resting the eyes.
    blink_click_min_s: float = 0.45
    blink_click_max_s: float = 3.00
    ear_closed_ratio: float = 0.62      # closed if EAR < ratio * personal open-eye baseline
    ear_open_ratio: float = 0.78        # re-opened if EAR > ratio * baseline (hysteresis)
    blink_rollback_s: float = 0.15      # cursor position restored to before lids started closing

    dwell_time_s: float = 0.9
    dwell_radius: float = 0.035         # normalised screen units
    dwell_refractory_s: float = 0.8

    calibration_points: int = 9
    calibration_settle_s: float = 0.7
    calibration_collect_s: float = 1.0
    ridge_lambda: float = 2.0


@dataclass
class FusionConfig:
    """Mode arbitration between hand and gaze input."""
    lock: str = "auto"                  # "auto", "hand" or "gaze"
    hand_acquire_s: float = 0.25        # hand must be visible this long to take control
    hand_release_s: float = 0.6         # hand must be gone this long to give control back
    face_acquire_s: float = 0.2
    face_release_s: float = 0.5
    handoff_s: float = 0.18             # cursor blends between sources on a mode switch


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    mirror: bool = True


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    hand: HandConfig = field(default_factory=HandConfig)
    hand_filter: FilterConfig = field(default_factory=FilterConfig)
    gaze: GazeConfig = field(default_factory=GazeConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    show_overlay: bool = True           # cursor halo (visual feedback)
    show_panel: bool = True             # control panel with camera preview
    log_dir: str | None = None          # write a JSONL session log here
    dry_run: bool = False               # track & visualise but never move the OS cursor

    def to_dict(self) -> dict:
        return asdict(self)
