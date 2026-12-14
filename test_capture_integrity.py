from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from src.capture.reconciliation import CaptureObservation, reconcile_history
from src.capture.roulette_monitor import CaptureConfig, RouletteMonitor
from src.capture.ocr_reader import RouletteOCR
from src.capture.auto_reconnect import AutoReconnect
from src.database import Database


class CaptureIntegrityTests(unittest.TestCase):
    def test_restart_does_not_reenable_old_capture_worker(self):
        with tempfile.TemporaryDirectory() as folder:
            observation_sink = Mock()
            monitor = RouletteMonitor(config_path=str(Path(folder) / 'capture.json'),
                                      on_observation=observation_sink)
            monitor.set_region(0, 0, 20, 20)
            monitor.stop_event.set()
            worker = Mock()
            worker.is_alive.return_value = True
            monitor.screen_capture.monitor_thread = worker
            with self.assertRaises(RuntimeError):
                monitor.start()
            self.assertTrue(monitor.stop_event.is_set())
            self.assertFalse(monitor.is_running)
            monitor._record_observation(CaptureObservation([7], .9))
            observation_sink.assert_not_called()

    def test_sequence_alignment_preserves_repeated_outcomes(self):
        self.assertEqual(reconcile_history([3, 7], [7, 7, 3]), ([7], ''))
        self.assertEqual(reconcile_history([3, 7], [11, 8, 7, 3, 2]), ([8, 11], ''))
        self.assertIsNone(reconcile_history([1, 2, 1, 2], [3, 2, 1, 2, 1])[0])
        self.assertIsNone(reconcile_history([3], [4, 3])[0])

    def test_persistence_must_acknowledge_before_advancing_history(self):
        with tempfile.TemporaryDirectory() as folder:
            monitor = RouletteMonitor(config_path=str(Path(folder) / 'config.json'),
                                      on_number_detected=Mock(side_effect=RuntimeError('disk failure')))
            observation = CaptureObservation([7], .9)
            self.assertFalse(monitor._deliver(observation))
            self.assertEqual(monitor.session_numbers, [])
            self.assertIn(observation.event_id, monitor.pending_observations)
            monitor.on_number_detected = Mock(return_value=True)
            self.assertTrue(monitor._deliver(observation))
            self.assertTrue(monitor._deliver(observation))
            self.assertEqual(monitor.session_numbers, [7])
            self.assertTrue(monitor._deliver(CaptureObservation([7], .9)))
            self.assertEqual(monitor.session_numbers, [7, 7])
            monitor.stop_event.set()
            self.assertFalse(monitor._deliver(CaptureObservation([8], .9)))

    def test_green_background_is_not_zero_without_ocr_evidence(self):
        ocr = RouletteOCR(use_gpu=False)
        ocr._initialized = True
        ocr.reader = Mock()
        ocr.reader.readtext.return_value = []
        image = Image.new('RGB', (20, 20), 'green')
        self.assertIsNone(ocr.read_number(image))
        self.assertEqual(ocr.read_all_numbers(image), [])

    def test_malformed_ocr_token_cannot_close_an_unobserved_gap(self):
        ocr = RouletteOCR(use_gpu=False)
        ocr._initialized = True
        ocr.reader = Mock()
        for invalid in ('37', '00', '-7', '1.2', '123'):
            ocr.reader.readtext.return_value = [
                ([(i, 0)], text, .95) for i, text in enumerate(['11', invalid, '7', '3'])]
            self.assertEqual(ocr.read_all_numbers(Image.new('RGB', (20, 20))), [])

    def test_reconnect_requires_explicit_approval_same_window_and_button(self):
        reconnect = AutoReconnect()
        reconnect.set_button_region(1, 2, 20, 20)
        button = Image.new('RGB', (20, 20), 'blue')
        button.putpixel((10, 10), (255, 255, 255))
        owner = Mock(title='Test window')
        gui = Mock()
        gui.getActiveWindow.return_value = owner
        gui.getWindowsAt.return_value = [owner]
        with patch.dict(sys.modules, pyautogui=gui), patch(
                'src.capture.auto_reconnect._capture_region', return_value=button) as capture:
            self.assertFalse(reconnect.check_and_reconnect())
            self.assertFalse(reconnect.enable_for_active_window(Image.new('RGB', (20, 20))))
            self.assertTrue(reconnect.enable_for_active_window(button))
            gui.getWindowsAt.return_value = [Mock(title='Other'), owner]
            self.assertFalse(reconnect.check_and_reconnect())
            gui.getWindowsAt.return_value = [owner]
            owner.title = 'Another page'
            self.assertFalse(reconnect.check_and_reconnect())
            owner.title = 'Test window'
            capture.return_value = Image.new('RGB', (20, 20), 'white')
            self.assertFalse(reconnect.check_and_reconnect())
            gui.click.assert_not_called()
            capture.return_value = button
            self.assertTrue(reconnect.check_and_reconnect())
            gui.click.assert_called_once_with(11, 12)
            reconnect.stop_monitoring()
            self.assertFalse(reconnect.check_and_reconnect())
            gui.click.assert_called_once()

    def test_neutral_template_and_saved_coordinates_never_arm_reconnect(self):
        template = Path(__file__).parent / 'data' / 'capture_config.json'
        self.assertEqual(CaptureConfig.load(template), CaptureConfig())
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'local.json')
            CaptureConfig(reconnect_width=10, reconnect_height=10).save(path)
            monitor = RouletteMonitor(config_path=path)
            self.assertIsNone(monitor.screen_capture.region)
            self.assertFalse(monitor.auto_reconnect_enabled)
            monitor.is_running = True
            monitor.reconnector.check_and_reconnect = Mock()
            self.assertFalse(monitor._click_reconnect())
            monitor.reconnector.check_and_reconnect.assert_not_called()


class CaptureReplayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Database(str(Path(directory.name) / 'test.db'))
        self.session = self.db.create_session('capture test').id
        self.persist = Mock(side_effect=lambda batch, **kw:
                            self.db.add_capture_batch(self.session, batch, **kw))
        self.monitor = RouletteMonitor(
            config_path=str(Path(directory.name) / 'local.json'),
            on_observation=self._log, on_batch_detected=self.persist)
        self.monitor.config.history_width = 100
        self.monitor.config.history_height = 20
        self.monitor.set_region(0, 0, 20, 20)
        self.monitor.stop_event.wait = Mock(return_value=False)
        self.monitor.ocr.read_first_number = Mock()
        self.monitor.ocr.read_all_numbers = Mock()
        self.enterContext(patch('src.capture.screen_capture._capture_region',
                                return_value=Image.new('RGB', (20, 20))))

    def _log(self, item):
        self.db.record_capture_observation(
            self.session, item.numbers, item.confidence, event_id=item.event_id,
            observed_at=item.observed_at, status=item.status, reason=item.reason)

    def _seed(self, numbers):
        self.db.add_spins_bulk(self.session, numbers)
        self.monitor.set_session_numbers(numbers)

    def _read(self, latest, history):
        self.monitor.ocr.read_first_number.return_value = latest, .99
        self.monitor.ocr.read_all_numbers.return_value = [(n, .96) for n in history]
        self.monitor._on_screen_change(None)

    def test_order_duplicate_screen_and_two_distinct_equal_spins(self):
        self._seed([3, 7])
        self._read(11, [11, 8, 7, 3])
        self._read(11, [11, 8, 7, 3])
        self.persist.assert_called_once()
        self.assertEqual(self.persist.call_args.kwargs, {'expected_count': 2})
        self.assertEqual(self.db.get_all_numbers(self.session), [3, 7, 8, 11])
        self._read(11, [11, 11, 8, 7, 3])
        self.assertEqual(self.monitor.session_numbers, [3, 7, 8, 11, 11])
        self.assertEqual(self.db.get_all_numbers(self.session), self.monitor.session_numbers)
        self.assertEqual(len(self.monitor.accepted_events), 3)
        self.assertEqual(self.monitor.reconciled_count, 1)

    def test_lost_acknowledgement_retries_identical_batch_once(self):
        self._seed([3, 7])
        def lost_ack(batch, **kw):
            result = self.db.add_capture_batch(self.session, batch, **kw)
            if self.persist.call_count == 1:
                raise TimeoutError('Lost acknowledgement')
            return result
        self.persist.side_effect = lost_ack
        self._read(11, [11, 8, 7, 3])
        self.assertEqual(self.monitor.session_numbers, [3, 7])
        self.assertEqual(len(self.monitor.pending_observations), 2)
        with self.db.transaction() as connection:
            statuses = connection.execute('SELECT status FROM capture_observations')
            self.assertEqual([row[0] for row in statuses], ['accepted', 'accepted'])
        self._read(11, [11, 8, 7, 3])
        self.assertEqual(self.persist.call_args_list[0], self.persist.call_args_list[1])
        self.assertEqual(self.monitor.session_numbers, [3, 7, 8, 11])
        self.assertEqual(self.db.get_all_numbers(self.session), self.monitor.session_numbers)
        self.assertFalse(self.monitor.pending_observations)

    def test_unreliable_history_does_not_fall_back_to_primary(self):
        self._seed([1, 2, 1, 2])
        self.monitor.config.reconcile_after_reconnect = False
        self._read(3, [3, 2, 1, 2, 1])  # ambiguous
        self._read(4, [3, 2, 1])         # inconsistent
        self._read(4, [])                # missing
        self.monitor.ocr.read_all_numbers.return_value = [(4, .95), (2, .05), (1, .9)]
        self.monitor._on_screen_change(None)
        self.persist.assert_not_called()
        self.assertTrue(self.monitor.pending_observations)
        self.assertEqual(self.db.get_all_numbers(self.session), [1, 2, 1, 2])

    def test_changed_session_never_appends_a_partial_batch(self):
        self._seed([3, 7])
        self.db.add_spin(self.session, 5)
        self._read(11, [11, 8, 7, 3])
        self.assertEqual(self.db.get_all_numbers(self.session), [3, 7, 5])
        self.assertEqual(self.monitor.session_numbers, [3, 7])
        self.assertEqual(len(self.monitor.pending_observations), 2)

    def test_new_session_uses_anchors_only_as_context(self):
        self.monitor.ocr.read_all_numbers.return_value = [(7, .98), (3, .98)]
        with patch.object(self.monitor.screen_capture, 'start_monitoring') as start:
            self.monitor.start()
            self.assertEqual(start.call_args.kwargs['watch_region'].width, 100)
            self._read(7, [7, 7, 3])
            self.monitor.stop()
        self.assertEqual(self.db.get_all_numbers(self.session), [7])
        self.assertEqual(self.monitor.session_numbers, [7])


if __name__ == '__main__':
    unittest.main()
