"""Operating-system cursor control.

The legacy prototype called ``pyautogui.moveTo`` every frame. PyAutoGUI
sleeps ``pyautogui.PAUSE`` (0.1 s by default) after *every* call, which alone
limited the whole interaction loop to < 10 Hz (measured: 100.7 ms per call).
On Windows we call ``SetCursorPos``/``SendInput`` directly through ctypes
(microseconds per call); elsewhere we fall back to PyAutoGUI with the pause
disabled.
"""
from __future__ import annotations

import sys
import time


class CursorBackend:
    """Interface. Coordinates are in physical screen pixels."""

    def screen_size(self) -> tuple[int, int]: ...
    def position(self) -> tuple[int, int]: ...
    def move(self, x: int, y: int) -> None: ...
    def click(self, button: str = "left") -> None: ...
    def down(self, button: str = "left") -> None: ...
    def up(self, button: str = "left") -> None: ...
    def scroll(self, notches: int) -> None: ...


def make_dpi_aware() -> None:
    """Make Win32 coordinates match physical pixels on scaled displays."""
    if sys.platform != "win32":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class Win32Cursor(CursorBackend):
    MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0002, 0x0004
    MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP = 0x0008, 0x0010
    MOUSEEVENTF_WHEEL = 0x0800
    WHEEL_DELTA = 120

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self._ct = ctypes
        self._user32 = ctypes.windll.user32

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                        ("dwExtraInfo", ctypes.POINTER(wintypes.ULONG))]

        class _INPUTunion(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT), ("_pad", ctypes.c_byte * 32)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("u", _INPUTunion)]

        self._MOUSEINPUT, self._INPUT = MOUSEINPUT, INPUT
        self._POINT = wintypes.POINT

    def _send(self, flags: int, data: int = 0) -> None:
        inp = self._INPUT()
        inp.type = 0  # INPUT_MOUSE
        inp.u.mi = self._MOUSEINPUT(0, 0, data & 0xFFFFFFFF, flags, 0, None)
        self._user32.SendInput(1, self._ct.byref(inp), self._ct.sizeof(inp))

    def screen_size(self):
        return self._user32.GetSystemMetrics(0), self._user32.GetSystemMetrics(1)

    def position(self):
        pt = self._POINT()
        self._user32.GetCursorPos(self._ct.byref(pt))
        return pt.x, pt.y

    def move(self, x, y):
        self._user32.SetCursorPos(int(x), int(y))

    def down(self, button="left"):
        self._send(self.MOUSEEVENTF_LEFTDOWN if button == "left" else self.MOUSEEVENTF_RIGHTDOWN)

    def up(self, button="left"):
        self._send(self.MOUSEEVENTF_LEFTUP if button == "left" else self.MOUSEEVENTF_RIGHTUP)

    def click(self, button="left"):
        self.down(button)
        self.up(button)

    def scroll(self, notches):
        self._send(self.MOUSEEVENTF_WHEEL, int(notches) * self.WHEEL_DELTA)


class PyAutoGUICursor(CursorBackend):
    def __init__(self):
        import pyautogui
        pyautogui.PAUSE = 0          # the legacy 100 ms-per-call bottleneck
        pyautogui.FAILSAFE = False   # the app has its own pause control
        self._pg = pyautogui

    def screen_size(self):
        return tuple(self._pg.size())

    def position(self):
        return tuple(self._pg.position())

    def move(self, x, y):
        self._pg.moveTo(int(x), int(y), _pause=False)

    def click(self, button="left"):
        self._pg.click(button=button, _pause=False)

    def down(self, button="left"):
        self._pg.mouseDown(button=button, _pause=False)

    def up(self, button="left"):
        self._pg.mouseUp(button=button, _pause=False)

    def scroll(self, notches):
        self._pg.scroll(int(notches) * 120, _pause=False)


class RecordingCursor(CursorBackend):
    """No OS side effects; records every call (tests, simulation, dry runs)."""

    def __init__(self, size=(1920, 1080)):
        self.size = size
        self.pos = (size[0] // 2, size[1] // 2)
        self.events: list[tuple] = []

    def screen_size(self):
        return self.size

    def position(self):
        return self.pos

    def move(self, x, y):
        self.pos = (int(x), int(y))

    def click(self, button="left"):
        self.events.append((time.perf_counter(), "click", button, self.pos))

    def down(self, button="left"):
        self.events.append((time.perf_counter(), "down", button, self.pos))

    def up(self, button="left"):
        self.events.append((time.perf_counter(), "up", button, self.pos))

    def scroll(self, notches):
        self.events.append((time.perf_counter(), "scroll", notches, self.pos))


def default_backend() -> CursorBackend:
    if sys.platform == "win32":
        return Win32Cursor()
    return PyAutoGUICursor()
