import csv
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stdout
from datetime import datetime, timedelta
import io
from pathlib import Path
import sqlite3
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

from scripts import create_db, dump_db
from src.database import Database, Prediction, RouletteRepository


class StorageChangesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.repo = RouletteRepository(str(self.root / 'history.db'))
        self.db = self.repo.db
        self.csv_path = self.root / 'records.csv'

    def test_only_one_concurrent_append_can_consume_a_prediction(self):
        key = self.db.create_session('wheel').id
        self.db.add_prediction(Prediction(session_id=key, predicted_number=7))
        barrier = Barrier(2)

        def append(number):
            barrier.wait(timeout=10)
            try:
                return self.repo.add_number_to_session(key, number, expected_count=0)
            except ValueError as error:
                self.assertIn('history changed', str(error))
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            accepted = [spin for spin in pool.map(append, (0, 7)) if spin]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(self.repo.get_numbers_by_session(key), [accepted[0].number])
        accuracy = self.repo.get_prediction_accuracy(key)
        self.assertEqual(accuracy['total'], 1)
        self.assertEqual(accuracy['number']['correct'], int(accepted[0].number == 7))

    def test_expected_forecasts_must_still_be_pending_and_retries_are_idempotent(self):
        key = self.db.create_session('wheel').id
        self.assertEqual(self.repo.get_prediction_accuracy(key)['unique_spins'], 0)
        stale = self.db.add_prediction(Prediction(session_id=key, predicted_number=1))
        with self.db.transaction() as connection:
            connection.execute("UPDATE predictions SET status='superseded' WHERE id=?", (stale.id,))
        ids = [self.db.add_prediction(Prediction(session_id=key, predicted_number=n)).id for n in (7, 8)]
        with self.assertRaisesRegex(ValueError, 'predictions changed'):
            self.repo.add_number_to_session(key, 7, expected_count=0, expected_prediction_ids=[stale.id])
        first = self.db.add_spin(key, 7, event_id='a', expected_count=0, expected_prediction_ids=ids)
        self.assertEqual(first.settled_prediction_ids, tuple(ids))
        self.db.add_spin(key, 35)
        again = self.db.add_spin(key, 7, event_id='a', expected_count=0, expected_prediction_ids=ids)
        self.assertEqual(first.id, again.id)
        self.assertEqual(first.settled_prediction_ids, again.settled_prediction_ids)
        self.assertEqual(self.repo.get_numbers_by_session(key), [7, 35])
        with self.assertRaises(ValueError):
            self.db.add_spin(key, 9, event_id='a')
        self.assertEqual(self.repo.get_prediction_accuracy(key)['total'], 2)
        self.assertEqual(self.repo.get_prediction_accuracy(key)['unique_spins'], 1)

    def test_backdated_input_cannot_settle_pending_predictions(self):
        key = self.db.create_session('wheel').id
        stamp = datetime.now() - timedelta(days=2)
        self.db.add_spin(key, 25, timestamp=stamp)
        self.db.add_spin(key, 0, timestamp=stamp)  # id breaks the tie
        self.db.add_prediction(Prediction(session_id=key, predicted_number=7))
        with self.assertRaisesRegex(ValueError, 'out of order'):
            self.db.add_spin(key, 7, timestamp=stamp - timedelta(minutes=1))
        with self.assertRaisesRegex(ValueError, 'predates'):
            self.db.add_spin(key, 7, timestamp=stamp + timedelta(hours=1))
        self.assertEqual(self.db.get_all_numbers(key), [25, 0])
        self.assertEqual(self.db.get_prediction_accuracy(key)['total'], 0)
        self.db.add_spins_bulk(key, [4, 7], expected_count=2)
        self.assertEqual(self.db.get_prediction_accuracy(key)['number']['correct'], 0)
        self.assertEqual(self.db.get_prediction_accuracy(key)['total'], 1)

    def test_batch_commit_includes_pending_observations_and_forecast_settlement(self):
        key = self.db.create_session('wheel').id
        self.db.add_prediction(Prediction(session_id=key, predicted_number=8))
        stamp = datetime.now() + timedelta(seconds=1)
        for n, event in ((8, 'first'), (11, 'second')):
            self.db.record_capture_observation(key, [n], .95, event_id=event)
        batch = [(8, 'first', stamp), (11, 'second', stamp)]
        with self.assertRaises(ValueError):
            self.db.add_capture_batch(key, [batch[0], (11, 'second', stamp - timedelta(seconds=2))],
                                      expected_count=0)
        self.assertEqual(self.db.get_total_spins(key), 0)
        self.assertEqual(self.db.get_prediction_accuracy(key)['total'], 0)
        with self.db.transaction() as connection:
            self.assertEqual(connection.execute(
                "SELECT COUNT(*) FROM capture_observations WHERE status='pending'").fetchone()[0], 2)
        accepted = self.db.add_capture_batch(key, batch, expected_count=0)
        self.assertEqual(self.db.get_prediction_accuracy(key)['number']['correct'], 1)
        self.db.record_capture_observation(key, [8], .95, event_id='first', status='pending')
        with self.db.transaction() as connection:
            self.assertEqual(connection.execute(
                "SELECT COUNT(*) FROM capture_observations WHERE status='accepted'").fetchone()[0], 2)
        self.assertEqual(self.db.add_capture_batch(key, batch, expected_count=0), accepted)
        for invalid, count in ((batch, 1), (batch[::-1], 0), ([batch[0], batch[0]], 0),
                               ([batch[0], (11, 'third', stamp)], 2), ([(11, 'third', stamp)], 0)):
            with self.subTest(invalid=invalid, count=count), self.assertRaises(ValueError):
                self.db.add_capture_batch(key, invalid, expected_count=count)
        self.db.add_capture_batch(key, [(11, 'third', stamp)], expected_count=2)
        self.assertEqual(self.db.get_all_numbers(key), [8, 11, 11])

    def test_fast_path_is_limited_to_new_sessions(self):
        self.assertEqual(self.repo.get_summary()['sessions'], [])
        with patch.object(self.db, '_insert_spin', side_effect=AssertionError('unexpected slow path')):
            session = self.repo.create_session_with_numbers(list(range(37)) * 100)
        summary = self.repo.get_summary()
        self.assertEqual(summary['total_sessions'], 1)
        self.assertEqual(summary['sessions'][0]['id'], session.id)
        self.assertEqual(summary['total_spins'], 3700)
        self.assertEqual(self.db.get_all_numbers(session.id), list(range(37)) * 100)
        with self.assertRaises(ValueError):
            self.repo.create_session_with_numbers([1, 2, 3.5])
        self.assertEqual(self.repo.get_summary()['total_sessions'], 1)
        self.assertEqual(self.db.get_all_numbers(0), [])

    def test_csv_reads_only_named_outcomes_and_accepts_plain_number_lists(self):
        for raw, expected in (
            ('\ufeffspin_id,number\n1,12\n2,0\n', [12, 0]),
            ('session_id,número,other\n2,7,14\n2,8,3\n', [7, 8]),
            ('1, 2, 0\n7\n7, 36\n', [1, 2, 0, 7, 7, 36]),
        ):
            self.csv_path.write_text(raw, encoding='utf-8')
            session = self.repo.import_from_csv(self.csv_path, session_name='imported')
            self.assertEqual(self.db.get_all_numbers(session.id), expected)
            self.assertEqual(session.name, 'imported')

    def test_manual_lists_use_whole_numbers_without_extracting_digits_from_bad_input(self):
        session = self.repo.import_from_string('1, 2  0\n7')
        self.assertEqual(self.db.get_all_numbers(session.id), [1, 2, 0, 7])
        for invalid in ('', '3.5', '-1, 7', '1,,2', '7, 37', 'row1'):
            with self.subTest(text=invalid), self.assertRaises(ValueError):
                self.repo.import_from_string(invalid)
        self.assertEqual(len(self.repo.get_sessions()), 1)

    def test_repository_diagnostics_keep_session_boundaries_and_use_sparse_test(self):
        first = self.repo.create_session_with_numbers([7] * 50)
        second = self.repo.create_session_with_numbers([7] * 30)
        stats = self.repo.compute_statistics()
        self.assertEqual(stats['max_repeat_streak'], 50)
        self.assertEqual(stats['uniformity_method'], 'multinomial Monte Carlo')
        self.assertIsNone(stats['chi_square_critical_95'])
        self.assertTrue(stats['uniformity_rejected_95'])
        patterns = self.repo.detect_patterns()['sessions']
        self.assertIsNone(patterns[str(first.id)]['autocorrelation']['lag_1'])
        self.assertIn('warning', patterns[str(second.id)])

    def test_csv_rejects_the_entire_file_with_the_row_and_invalid_value(self):
        self.csv_path.write_text('session_id,spin_id,number\n1,1,12\n2,2,37\n2,3,0\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'row 3.*37'):
            self.repo.import_sessions_from_csv(self.csv_path)
        for invalid in (
            'number,number\n4,5', 'n,spin_id\n1,7', '1,-7,3', '3,4.5,0',
            'number\n1\n1_2', 'number,spin_id\n8', 'number,spin_id\n,5',
            'number,sequence\n7,1\n8,3', 'number,timestamp\n2,2026-02-01\n2,2026-01-02',
            'session_id,number,source\n1,7,x\n1,6,y',
        ):
            with self.subTest(csv=invalid), self.assertRaisesRegex(ValueError, 'CSV row'):
                self.csv_path.write_text(invalid, encoding='utf-8')
                self.repo.import_sessions_from_csv(self.csv_path)
        self.assertEqual(self.repo.get_summary()['total_sessions'], 0)

    def test_csv_roundtrip_preserves_session_boundaries_metadata_and_order(self):
        first = self.db.create_session('A, B', source='ocr', casino='Uno', notes='line 1\nline 2')
        stamp = datetime(2025, 1, 1, 14, 30)
        for i, n in enumerate((2, 7, 7)):
            self.db.add_spin(first.id, n, timestamp=stamp + timedelta(seconds=i))
        second = self.repo.create_session_with_numbers([0, 7], name=first.name)
        third = self.db.create_session('empty')
        with self.csv_path.open('w', newline='', encoding='utf-8') as stream:
            self.assertEqual(self.repo.write_csv(stream), 5)
        with self.assertRaises(ValueError):
            self.repo.import_from_csv(self.csv_path)
        with self.assertRaises(ValueError):
            self.repo.import_sessions_from_csv(self.csv_path, session_name='would merge')
        self.assertEqual(len(self.repo.get_sessions()), 3)
        imported = self.repo.import_sessions_from_csv(self.csv_path)
        self.assertEqual(len(imported), 3)
        for original, saved in zip((first, second, third), imported):
            self.assertNotEqual(original.id, saved.id)
            self.assertEqual((original.name, original.source, original.casino, original.notes),
                             (saved.name, saved.source, saved.casino, saved.notes))
            def timeline(key):
                return [(s.number, s.timestamp) for s in self.db.get_session(key).spins]
            self.assertEqual(timeline(original.id), timeline(saved.id))
        output = io.StringIO()
        self.assertEqual(self.repo.write_csv(output, session_id=second.id), 2)
        output.seek(0)
        self.assertEqual([item['number'] for item in csv.DictReader(output)], ['0', '7'])

    def test_schema_roundtrip_is_empty_committed_versioned_and_reopenable(self):
        self.repo.create_session_with_numbers([2, 7], name='private_data')
        sql = self.root / 'schema.sql'
        with patch.object(dump_db, 'DEFAULT_DB_PATH', self.db.db_path), redirect_stdout(io.StringIO()):
            dump_db.main(sql)
            before = self.db.db_path.read_bytes()
            with self.assertRaises(ValueError):
                dump_db.main(self.db.db_path)
            self.assertEqual(self.db.db_path.read_bytes(), before)
        schema = sql.read_text(encoding='utf-8')
        self.assertNotIn('private_data', schema)
        dest = self.root / 'restored.db'
        with closing(sqlite3.connect(dest)) as connection:
            connection.executescript(schema)
            self.assertFalse(connection.in_transaction)
            self.assertEqual(connection.execute('PRAGMA user_version').fetchone()[0], 2)
            self.assertEqual(connection.execute('PRAGMA integrity_check').fetchone()[0], 'ok')
            self.assertEqual(connection.execute('SELECT COUNT(*) FROM sessions').fetchone()[0], 0)
            template = Path(__file__).parent / 'data' / 'roulette_dump.sql'
            with closing(sqlite3.connect(':memory:')) as packaged:
                packaged.executescript(template.read_text(encoding='utf-8'))
                query = 'SELECT type, name FROM sqlite_schema ORDER BY type, name'
                self.assertEqual(connection.execute(query).fetchall(), packaged.execute(query).fetchall())
        with redirect_stdout(io.StringIO()):
            create_db.main(dest)
        restored = Database(dest)
        restored.add_spin(restored.create_session('new').id, 7)
        self.assertEqual(restored.get_all_numbers(), [7])


if __name__ == '__main__':
    unittest.main()
