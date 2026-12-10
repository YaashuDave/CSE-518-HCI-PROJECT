"""Low-latency threaded camera capture.

OpenCV's ``VideoCapture.read`` returns the *oldest* buffered frame. When
processing is slower than the camera, stale frames pile up and the cursor
lags further and further behind the hand. A background thread continuously
grabs frames and only the newest one is handed to the processing loop.
"""
from __future__ import annotations

import sys
import threading
import time

import cv2


class CameraStream:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, api)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cond = threading.Condition()
        self._frame = None
        self._t = 0.0
        self._seq = 0
        self._running = True
        self.capture_fps = 0.0
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        n, t_last = 0, time.perf_counter()
        while self._running:
            ok, frame = self.cap.read()
            now = time.perf_counter()
            if not ok:
                time.sleep(0.01)
                continue
            with self._cond:
                self._frame, self._t = frame, now
                self._seq += 1
                self._cond.notify_all()
            n += 1
            if now - t_last >= 1.0:
                self.capture_fps = n / (now - t_last)
                n, t_last = 0, now

    def read(self, last_seq: int = -1, timeout: float = 1.0):
        """Block until a frame newer than ``last_seq`` is available.

        Returns ``(frame, capture_time, seq)`` or ``(None, 0, last_seq)`` on timeout.
        """
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq != last_seq or not self._running, timeout):
                return None, 0.0, last_seq
            return self._frame, self._t, self._seq

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()
