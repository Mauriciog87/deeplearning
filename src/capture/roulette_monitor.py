import json
import time
import threading
from pathlib import Path
from typing import Optional, Callable, List
from dataclasses import dataclass, asdict
from datetime import datetime
from math import isfinite

from .auto_reconnect import AutoReconnect
from .screen_capture import ScreenCapture, CaptureRegion, RegionSelector
from .ocr_reader import RouletteOCR
from .reconciliation import CaptureObservation, reconcile_history


@dataclass
class CaptureConfig:
    region_x: int = 0
    region_y: int = 0
    region_width: int = 0
    region_height: int = 0
    check_interval: float = 0.5
    change_threshold: float = 0.05
    post_detection_pause: float = 20.0
    min_confidence: float = 0.4
    use_gpu: bool = True
    reconnect_x: int = 0
    reconnect_y: int = 0
    reconnect_width: int = 0
    reconnect_height: int = 0
    inactivity_timeout: float = 60.0
    history_x: int = 0
    history_y: int = 0
    history_width: int = 0
    history_height: int = 0
    reconcile_after_reconnect: bool = True
    reconcile_count: int = 5
    
    def __post_init__(self):
        if not 0 <= self.min_confidence <= 1:
            raise ValueError('Minimum OCR confidence must be in [0, 1]')
        if not isinstance(self.reconcile_count, int) or self.reconcile_count < 3:
            raise ValueError('History needs room for two anchor spins and a new observation')
        if not isfinite(self.inactivity_timeout) or self.inactivity_timeout <= 0:
            raise ValueError('Inactivity timeout must be positive and finite')

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(asdict(self), f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'CaptureConfig':
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(**data)


class RouletteMonitor:
    
    def __init__(
        self,
        on_number_detected: Optional[Callable] = None,
        config_path: Optional[str] = None,
        on_observation: Optional[Callable] = None,
        *,
        on_batch_detected: Optional[Callable] = None,
    ):
        self.screen_capture = ScreenCapture()
        self.ocr = RouletteOCR(use_gpu=True)
        self.on_number_detected = on_number_detected
        self.on_batch_detected = on_batch_detected
        self.on_observation = on_observation
        self.pending_observations = {}
        self.accepted_events = set()
        self.stop_event = threading.Event()
        self.state_lock = threading.RLock()
        self.inactivity_thread = None
        self.last_history_confidence = 0.0
        self._anchors = []
        self._unconfirmed = ()
        
        self.config_path = config_path or str(Path(__file__).resolve().parents[2] / "data" / "capture_config.local.json")
        try:
            self.config = CaptureConfig.load(self.config_path)
        except FileNotFoundError:
            self.config = CaptureConfig()
        self.ocr.use_gpu = self.config.use_gpu
        
        self.is_running = False
        self.numbers_detected: List[int] = []
        self.last_detection_time: Optional[datetime] = None
        self.last_activity_time: float = time.time()
        self.detection_count = 0
        self.reconnect_count = 0
        self.reconciled_count = 0
        self.auto_reconnect_enabled = False
        self.reconnector = AutoReconnect()
        self._selected_button = None
        self.session_numbers: List[int] = []
        
        self._apply_config()
    
    def _apply_config(self):
        if self.config.region_width > 0 and self.config.region_height > 0:
            self.screen_capture.set_region(
                self.config.region_x,
                self.config.region_y,
                self.config.region_width,
                self.config.region_height
            )
    
    def select_region(self) -> bool:
        region = RegionSelector.select_region_interactive()
        if region:
            self.config.region_x = region.x
            self.config.region_y = region.y
            self.config.region_width = region.width
            self.config.region_height = region.height
            self.config.save(self.config_path)
            self._apply_config()
            return True
        return False
    
    def set_region(self, x: int, y: int, width: int, height: int):
        self.config.region_x = x
        self.config.region_y = y
        self.config.region_width = width
        self.config.region_height = height
        self.config.save(self.config_path)
        self._apply_config()
    
    def _notify(self, observation):
        if self.on_observation is not None:
            try:
                self.on_observation(observation)
            except Exception as error:
                print(f"[RouletteMonitor] Observation log failed ({error})")
                return False
        return True

    def _record_observation(self, observation):
        with self.state_lock:
            if self.stop_event.is_set():
                return False
            self.pending_observations[observation.event_id] = observation
            return self._notify(observation)

    def _deliver(self, observation):
        """Compatibility for a single event. An ambiguous screen is never a batch."""
        if len(observation.numbers) != 1:
            raise ValueError('Each delivered event must identify exactly one spin')
        return self._deliver_batch((observation,))

    def _deliver_batch(self, observations):
        with self.state_lock:
            if self.stop_event.is_set() or not observations:
                return False
            if all(item.event_id in self.accepted_events for item in observations):
                return True
            self._unconfirmed = tuple(observations)
            try:
                for item in observations:
                    item.reason = ''
                    if not self._record_observation(item):
                        raise RuntimeError('Could not log pending observations')
                if self.stop_event.is_set():
                    return False
                if self.on_batch_detected is not None:
                    acknowledged = self.on_batch_detected(
                        [(item.numbers[0], item.event_id, item.observed_at) for item in observations],
                        expected_count=len(self.session_numbers))
                elif self.on_number_detected is not None and len(observations) == 1:
                    item = observations[0]
                    acknowledged = self.on_number_detected(
                        item.numbers[0], event_id=item.event_id, observed_at=item.observed_at)
                else:
                    raise RuntimeError('A transactional callback is required to save this batch')
                if not acknowledged:
                    raise RuntimeError('Persistence was not acknowledged')
            except Exception as error:
                for item in observations:
                    item.reason = str(error)
                    self._record_observation(item)
                return False

            # Publish the entire delta only after the transaction is acknowledged.
            self._unconfirmed = ()
            numbers = [item.numbers[0] for item in observations]
            self.session_numbers.extend(numbers)
            self.numbers_detected.extend(numbers)
            self.last_detection_time = observations[-1].observed_at
            self.last_activity_time = time.time()
            self.detection_count += len(numbers)
            for item in observations:
                self.accepted_events.add(item.event_id)
                item.status = 'accepted'
                self.pending_observations.pop(item.event_id, None)
                self._notify(item)
            return True

    def _accept_numbers(self, numbers, confidence):
        with self.state_lock:
            if self._unconfirmed:
                # A commit may have succeeded despite an interrupted acknowledgement.
                # Retry that exact batch, including its IDs and timestamps, first.
                previous = [item.numbers[0] for item in self._unconfirmed]
                if numbers[:len(previous)] != previous:
                    self._record_observation(CaptureObservation(
                        numbers, confidence, 'Unconfirmed earlier batch requires review'))
                    return False
                if not self._deliver_batch(self._unconfirmed):
                    return False
                numbers = numbers[len(previous):]
            if not numbers:
                return True
            observed_at = datetime.now()
            return self._deliver_batch(tuple(CaptureObservation([n], confidence, observed_at=observed_at)
                                             for n in numbers))

    def _on_screen_change(self, image):
        if self.stop_event.wait(.3):
            return
        fresh_image = self.screen_capture.capture()
        if fresh_image is None and self.has_history_region():
            # The trigger image is the history strip, not the primary reading.
            self._record_observation(CaptureObservation([], 0, 'Primary capture unavailable'))
            return
        result = self.ocr.read_first_number(fresh_image if fresh_image is not None else image)
        if self.stop_event.is_set():
            return
        if not result:
            self._record_observation(CaptureObservation([], 0, 'No readable primary OCR result'))
            return
        number, confidence = result
        if not self.config.min_confidence <= confidence <= 1:
            self._record_observation(CaptureObservation(
                [number], confidence if isfinite(confidence) else 0, 'Uncertain primary OCR result'))
            return
        if self.has_history_region():
            self._reconcile_numbers(primary=result)
        else:
            self._accept_numbers([number], confidence)
        self.stop_event.wait(self.config.post_detection_pause)

    def _prime_history(self):
        # A new session needs two trustworthy screen anchors. Earlier numbers
        # serve only as context and are never added to the recorded sequence.
        if not self.has_history_region() or self._anchors or len(self.session_numbers) >= 2:
            return
        observed = self._read_history_numbers()
        if len(observed) < 2 or (self.session_numbers and observed[0] != self.session_numbers[-1]):
            raise ValueError('Verify the history region or supply two recorded spins before starting')
        self._anchors = list(reversed(observed[len(self.session_numbers):]))

    def start(self):
        if self.screen_capture.region is None:
            raise ValueError("Region not configured. Call select_region() or set_region() first.")
        
        if self.is_running or any(thread and thread.is_alive() for thread in
                                  (self.screen_capture.monitor_thread, self.inactivity_thread)):
            raise RuntimeError('Previous monitoring work must finish before restarting')
        self.stop_event.clear()
        self._prime_history()
        self.is_running = True
        self.last_activity_time = time.time()
        print(f"[RouletteMonitor] Starting monitoring...")
        print(f"[RouletteMonitor] Region: ({self.config.region_x}, {self.config.region_y}) {self.config.region_width}x{self.config.region_height}")
        
        try:
            self.screen_capture.start_monitoring(
                on_change=self._on_screen_change,
                check_interval=self.config.check_interval,
                change_threshold=self.config.change_threshold,
                # An identical result can leave the primary image unchanged.
                watch_region=self._history_region() if self.has_history_region() else None,
            )
            if self.has_reconnect_region() and self.auto_reconnect_enabled:
                self._start_inactivity_checker()
        except Exception:
            self.is_running = False
            self.stop_event.set()
            raise

    def stop(self):
        with self.state_lock:
            self.is_running = False
            self.stop_event.set()
            self.auto_reconnect_enabled = False
            self._selected_button = None
            self.reconnector.stop_monitoring()
        self.screen_capture.stop_monitoring()
        if self.inactivity_thread and self.inactivity_thread is not threading.current_thread():
            self.inactivity_thread.join(timeout=2)
        print(f"[RouletteMonitor] Stopped. Total detections: {self.detection_count}")
    
    def test_capture(self) -> Optional[int]:
        if self.screen_capture.region is None:
            print("[RouletteMonitor] No region set")
            return None
        
        image = self.screen_capture.capture()
        if image is None:
            print("[RouletteMonitor] Failed to capture")
            return None
        
        result = self.ocr.read_first_number(image)
        if result:
            number, confidence = result
            print(f"[RouletteMonitor] Test read: {number} (confidence: {confidence:.2f})")
            return number
        else:
            print("[RouletteMonitor] No number detected in test")
            return None
    
    def get_stats(self) -> dict:
        return {
            "is_running": self.is_running,
            "detection_count": self.detection_count,
            "last_detection": self.last_detection_time.isoformat() if self.last_detection_time else None,
            "reconnect_count": self.reconnect_count,
            "reconciled_count": self.reconciled_count,
            "region": {
                "x": self.config.region_x,
                "y": self.config.region_y,
                "width": self.config.region_width,
                "height": self.config.region_height
            },
            "history_region": {
                "x": self.config.history_x,
                "y": self.config.history_y,
                "width": self.config.history_width,
                "height": self.config.history_height
            }
        }
    
    def select_reconnect_region(self) -> bool:
        self.auto_reconnect_enabled = False
        self._selected_button = None
        self.reconnector.stop_monitoring()
        print("\n[RouletteMonitor] Select the reconnect button region")
        print("Draw a rectangle around the 'Reconectar' button.")
        def remember_selection(image):
            self._selected_button = image

        region = RegionSelector.select_region_interactive(on_reference=remember_selection)
        if region:
            self.config.reconnect_x = region.x
            self.config.reconnect_y = region.y
            self.config.reconnect_width = region.width
            self.config.reconnect_height = region.height
            self.config.save(self.config_path)
            print(f"[RouletteMonitor] Reconnect region saved: ({region.x}, {region.y}) {region.width}x{region.height}")
            return True
        return False
    
    def select_history_region(self) -> bool:
        print("\n[RouletteMonitor] Select the history region")
        print("Draw a rectangle around the last numbers display.")
        print("(Newest number on the LEFT, oldest on the RIGHT)")
        region = RegionSelector.select_region_interactive()
        if region:
            self.config.history_x = region.x
            self.config.history_y = region.y
            self.config.history_width = region.width
            self.config.history_height = region.height
            self.config.save(self.config_path)
            print(f"[RouletteMonitor] History region saved: ({region.x}, {region.y}) {region.width}x{region.height}")
            return True
        return False
    
    def has_history_region(self) -> bool:
        return self.config.history_width > 0 and self.config.history_height > 0
    
    def set_session_numbers(self, numbers: List[int]):
        from src.settlement import validate_number
        with self.state_lock:
            if self.is_running or any(thread and thread.is_alive() for thread in
                                      (self.screen_capture.monitor_thread, self.inactivity_thread)):
                raise RuntimeError('Stop capture before switching sessions')
            self.auto_reconnect_enabled = False
            self._selected_button = None
            self.reconnector.stop_monitoring()
            self.session_numbers = [validate_number(number) for number in numbers]
            self.pending_observations.clear()
            self.accepted_events.clear()
            self._anchors = []
            self._unconfirmed = ()
    
    def _history_region(self) -> CaptureRegion:
        return CaptureRegion(
            x=self.config.history_x,
            y=self.config.history_y,
            width=self.config.history_width,
            height=self.config.history_height
        )
        
    def _read_history_numbers(self) -> List[int]:
        if not self.has_history_region():
            return []
        temp_capture = ScreenCapture()
        temp_capture.region = self._history_region()
        
        image = temp_capture.capture()
        if image is None:
            return []
        
        results = self.ocr.read_all_numbers(image)
        results = results[:self.config.reconcile_count]
        self.last_history_confidence = min((confidence if 0 <= confidence <= 1 else 0.0
                                            for _, confidence in results), default=0.0)
        if any(not self.config.min_confidence <= confidence <= 1 for _, confidence in results):
            self._record_observation(CaptureObservation([number for number, _ in results],
                                                       self.last_history_confidence, 'Uncertain history OCR result'))
            return []
        return [number for number, _ in results]
    
    def _reconcile_numbers(self, *, primary=None) -> int:
        if not self.has_history_region() or self.stop_event.is_set():
            return 0
        if primary is None and not self.config.reconcile_after_reconnect:
            return 0
        observed = self._read_history_numbers()
        with self.state_lock:
            if self.stop_event.is_set():
                return 0
            if not observed:
                if primary is not None:
                    self._record_observation(CaptureObservation(
                        [primary[0]], primary[1], 'No reliable history to verify this reading'))
                return 0
            if primary is not None and primary[0] != observed[0]:
                self._record_observation(CaptureObservation(
                    observed, self.last_history_confidence, f'Latest history differs from primary {primary[0]}'))
                return 0
            known = self._anchors + self.session_numbers[-len(observed):]
            missing, reason = reconcile_history(known, observed)
            if missing is None:
                self._record_observation(CaptureObservation(observed, self.last_history_confidence, reason))
                return 0
            if not missing:
                return 0
            confidence = self.last_history_confidence
            if primary is not None:
                confidence = min(confidence, primary[1])
            if not self._accept_numbers(missing, confidence):
                return 0
            self.reconciled_count += len(missing) - int(primary is not None)
            return len(missing)

    def has_reconnect_region(self) -> bool:
        return self.config.reconnect_width > 0 and self.config.reconnect_height > 0

    def enable_auto_reconnect(self) -> bool:
        """Approve a visible button only for this monitoring session."""
        self.auto_reconnect_enabled = False
        if self.is_running or not self.has_reconnect_region():
            return False
        self.reconnector.set_button_region(self.config.reconnect_x, self.config.reconnect_y,
                                            self.config.reconnect_width, self.config.reconnect_height)
        self.auto_reconnect_enabled = self.reconnector.enable_for_active_window(self._selected_button)
        return self.auto_reconnect_enabled

    def _start_inactivity_checker(self):
        def check_loop():
            while not self.stop_event.wait(10):
                if time.time() - self.last_activity_time >= self.config.inactivity_timeout:
                    if not self._click_reconnect() and not self.stop_event.is_set():
                        print("[RouletteMonitor] Could not verify the button. Reconnect manually.")
                    self.last_activity_time = time.time()

        self.inactivity_thread = threading.Thread(target=check_loop, daemon=True)
        self.inactivity_thread.start()

    def _click_reconnect(self):
        with self.state_lock:
            if (self.stop_event.is_set() or not self.is_running or not self.auto_reconnect_enabled
                    or not self.has_reconnect_region() or not self.reconnector.check_and_reconnect()):
                return False
            self.reconnect_count += 1
        if not self.stop_event.wait(3):
            self._reconcile_numbers()
        return True

    def set_inactivity_timeout(self, seconds: float):
        if not isfinite(seconds) or seconds <= 0:
            raise ValueError('Inactivity timeout must be positive and finite')
        self.config.inactivity_timeout = seconds
        self.config.save(self.config_path)
        print(f"[RouletteMonitor] Inactivity timeout set to {seconds}s")
