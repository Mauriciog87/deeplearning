"""Reconnect only to a button explicitly approved in this process."""

import threading
import time
from typing import Optional

from .screen_capture import _capture_region, CaptureRegion


class AutoReconnect:
    def __init__(self):
        self.button_region: Optional[CaptureRegion] = None
        self.monitor_thread: Optional[threading.Thread] = None
        self.check_interval = 3.0
        self.reconnect_count = 0
        self.last_reconnect_time: Optional[float] = None
        self._approval = None
        self._stop = threading.Event()
        self._lock = threading.RLock()

    def set_button_region(self, x: int, y: int, width: int, height: int):
        with self._lock:
            self._approval = None
            self.button_region = CaptureRegion(x, y, width, height)

    def _target(self):
        region = self.button_region
        if region is None or min(region.width, region.height) <= 0:
            return None
        return region.x + region.width // 2, region.y + region.height // 2

    @staticmethod
    def _foreground(gui, point):
        window = gui.getActiveWindow()
        windows = gui.getWindowsAt(*point)
        if not window or not window.title or not windows or windows[0] != window:
            return None
        return window, window.title

    def _verified_snapshot(self, gui, point):
        # A color, brightness change or elapsed timer cannot identify a button.
        owner = self._foreground(gui, point)
        if owner is None:
            return None
        image = _capture_region(self.button_region.to_mss_monitor())
        if image is None or self._foreground(gui, point) != owner:
            return None
        low, high = image.convert('L').getextrema()
        if low == high:
            return None
        return owner, point, image.size, image.convert('RGB').tobytes()

    def enable_for_active_window(self, reference) -> bool:
        """Call only after the operator selected the visible button and opted in."""
        with self._lock:
            self._approval = None
            point = self._target()
            if point is None or reference is None:
                return False
            try:
                import pyautogui
                snapshot = self._verified_snapshot(pyautogui, point)
                if snapshot and snapshot[2:] == (reference.size, reference.convert('RGB').tobytes()):
                    self._approval = snapshot
            except Exception as error:
                print(f"[AutoReconnect] Manual reconnect required ({error})")
            return self._approval is not None

    def check_and_reconnect(self) -> bool:
        with self._lock:
            point = self._target()
            if self._approval is None or point is None:
                return False
            try:
                import pyautogui
                if self._verified_snapshot(pyautogui, point) != self._approval:
                    return False
                if self._foreground(pyautogui, point) != self._approval[0]:
                    return False
                pyautogui.click(*point)
                self.reconnect_count += 1
                self.last_reconnect_time = time.time()
                return True
            except Exception as error:
                self._approval = None
                print(f"[AutoReconnect] Manual reconnect required ({error})")
                return False

    def start_monitoring(self, check_interval: float = 2.0):
        if self._approval is None:
            raise RuntimeError('Approve the foreground window and button before monitoring')
        if self.monitor_thread and self.monitor_thread.is_alive():
            raise RuntimeError('Previous reconnect worker is still running')
        self.check_interval = check_interval
        self._stop.clear()
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()

    def stop_monitoring(self):
        self._stop.set()
        with self._lock:
            self._approval = None
        if self.monitor_thread and self.monitor_thread is not threading.current_thread():
            self.monitor_thread.join(timeout=2)

    def _monitor_loop(self):
        while not self._stop.wait(self.check_interval):
            self.check_and_reconnect()


def select_reconnect_button() -> Optional[CaptureRegion]:
    from .screen_capture import RegionSelector
    print("Draw a rectangle around the visible reconnect button.")
    return RegionSelector.select_region_interactive()
