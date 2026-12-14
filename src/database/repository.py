"""
Repository pattern for roulette data operations.

Provides high-level operations for training data management.
"""

import csv
from collections import Counter
from contextlib import closing
from datetime import datetime
from itertools import groupby
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any, TextIO

import numpy as np

from src.database.models import Database, Session, Spin, Prediction
from src.datasets import EvaluationSession
from src.settlement import validate_number


_CSV_FIELDS = ('session_id', 'session_name', 'source', 'casino', 'notes', 'sequence', 'timestamp', 'number')


def _csv_number(value):
    value = value.strip()
    if not (value.isascii() and value.isdecimal()):
        raise ValueError(f'Invalid roulette number {value!r}')
    return validate_number(int(value))


def _read_csv_sessions(filepath):
    """Validate the entire input before opening a write transaction."""
    groups = {}
    empty_sessions = set()
    header = None
    default_name = f'Import from {Path(filepath).name}'
    default_time = datetime.now()
    with open(filepath, 'r', encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        try:
            for row in reader:
                if not row:
                    continue
                if header is None:
                    fields = [v.strip().casefold() for v in row]
                    fields = ['number' if v in ('numero', 'número') else v for v in fields]
                    if 'number' in fields:
                        if '' in fields or len(fields) != len(set(fields)):
                            raise ValueError('Empty or ambiguous column name')
                        header = fields
                        continue
                    header = []
                if not header:
                    # Lists without a header contain outcomes only, including across lines.
                    if '' not in groups:
                        groups[''] = (Session(name=default_name, source='csv_import'), [])
                    groups[''][1].extend((_csv_number(v), default_time) for v in row)
                    continue
                if len(row) != len(header):
                    raise ValueError(f'Expected {len(header)} fields, received {len(row)}')
                record = dict(zip(header, row))
                key = record.get('session_id', '').strip()
                if 'session_id' in record and not key:
                    raise ValueError('Missing session_id')
                name = record.get('session_name', f'{default_name} #{key}' if key else default_name)
                metadata = (name, record.get('source', 'csv_import'), record.get('casino', ''), record.get('notes', ''))
                if key not in groups:
                    groups[key] = (Session(name=name, source=metadata[1], casino=metadata[2], notes=metadata[3]), [])
                session, entries = groups[key]
                if (session.name, session.source, session.casino, session.notes) != metadata:
                    raise ValueError(f'Conflicting metadata for session {key}')
                if key in empty_sessions:
                    raise ValueError(f'Unexpected data after an empty session marker for {key}')
                sequence = record.get('sequence', str(len(entries) + 1)).strip()
                if key and sequence == '0' and not entries and not record['number'] and not record.get('timestamp'):
                    empty_sessions.add(key)
                    continue
                if sequence != str(len(entries) + 1):
                    raise ValueError(f'Invalid sequence {sequence!r}, expected {len(entries) + 1}')
                stamp = datetime.fromisoformat(record['timestamp']) if 'timestamp' in record else default_time
                if entries:
                    last = entries[-1][1]
                    if stamp.utcoffset() != last.utcoffset() or stamp < last:
                        raise ValueError(f'Out-of-order timestamp or different UTC offset {stamp.isoformat()}')
                entries.append((_csv_number(record['number']), stamp))
        except (ValueError, csv.Error) as error:
            raise ValueError(f'CSV row {reader.line_num}: {error}') from error
    if not groups:
        raise ValueError('CSV contains no observations or sessions')
    return list(groups.values())


class RouletteRepository:
    """
    High-level repository for roulette data operations.
    
    Provides methods optimized for ML training workflows.
    """
    
    def __init__(self, db_path: str = None):
        """Initialize repository with database connection."""
        self.db = Database(db_path)
    
    # ==================== Session Management ====================
    
    def get_sessions(self) -> List[Dict[str, Any]]:
        """Get all sessions with spin counts."""
        return self.db.get_all_sessions()
    
    def get_numbers_by_session(self, session_id: int) -> List[int]:
        """Get all numbers for a specific session."""
        return self.db.get_all_numbers(session_id)
    
    def get_all_numbers(self) -> List[int]:
        """Get all numbers from all sessions."""
        return self.db.get_all_numbers()

    def get_evaluation_sessions(self, session_id=None):
        with self.db.transaction() as connection:
            query = '''SELECT s.id AS session_id, s.source, sp.id AS spin_id, sp.number
                       FROM sessions s LEFT JOIN spins sp ON sp.session_id=s.id'''
            parameters = ()
            if session_id is not None:
                query += ' WHERE s.id=?'
                parameters = (session_id,)
            query += ' ORDER BY s.id, sp.timestamp, sp.id'
            records = connection.execute(query, parameters).fetchall()
        grouped = {}
        for record in records:
            item = grouped.setdefault(record['session_id'], {'numbers': [], 'ids': [], 'source': record['source']})
            if record['spin_id'] is not None:
                item['numbers'].append(record['number'])
                item['ids'].append(str(record['spin_id']))
        return [EvaluationSession(str(key), tuple(item['numbers']), tuple(item['ids']), item['source'])
                for key, item in grouped.items()]
    
    # ==================== Data Ingestion ====================
    
    def create_session_with_numbers(
        self, 
        numbers: List[int],
        name: str = None,
        source: str = "manual",
        casino: str = "",
        notes: str = ""
    ) -> Session:
        """
        Create a new session and populate it with numbers.
        
        Args:
            numbers: List of roulette numbers (0-36)
            name: Session name (auto-generated if not provided)
            source: Source of data ('manual', 'online', 'simulated')
            casino: Casino name (optional)
            notes: Additional notes
            
        Returns:
            Created Session object
        """
        if name is None:
            name = f"Session {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        
        stamp = datetime.now()
        entries = [(validate_number(number), stamp) for number in numbers]
        session = Session(name=name, source=source, casino=casino, notes=notes)
        with self.db.transaction() as connection:
            self._insert_new_session(connection, session, entries)
        return session

    @staticmethod
    def _insert_new_session(connection, session, entries):
        # Only a brand-new session is guaranteed not to have pending forecasts.
        cursor = connection.execute('INSERT INTO sessions(name, source, casino, notes) VALUES (?, ?, ?, ?)',
                                    (session.name, session.source, session.casino, session.notes))
        session.id = cursor.lastrowid
        connection.executemany('INSERT INTO spins(session_id, number, timestamp) VALUES (?, ?, ?)',
                               ((session.id, number, stamp.isoformat()) for number, stamp in entries))

    def import_from_csv(self, filepath: str, session_name: str = None) -> Session:
        """Import a single session. Reject multi-session data before writing any rows."""
        return self.import_sessions_from_csv(filepath, session_name, single_session=True)[0]

    def import_sessions_from_csv(self, filepath, session_name=None, *, single_session=False) -> List[Session]:
        groups = _read_csv_sessions(filepath)
        if len(groups) > 1 and (single_session or session_name is not None):
            raise ValueError('CSV has multiple sessions. Import them without a session name override.')
        with self.db.transaction() as connection:
            for session, entries in groups:
                if session_name is not None:
                    session.name = session_name
                self._insert_new_session(connection, session, entries)
        return [session for session, _ in groups]

    def write_csv(self, stream: TextIO, session_id=None) -> int:
        """Stream a consistent snapshot. Sequence zero marks a session without observations."""
        query = '''SELECT s.id, s.name, s.source, s.casino, s.notes,
                          CASE WHEN sp.id IS NULL THEN 0 ELSE ROW_NUMBER() OVER (
                            PARTITION BY s.id ORDER BY sp.timestamp, sp.id) END,
                          sp.timestamp, sp.number
                   FROM sessions s LEFT JOIN spins sp ON sp.session_id=s.id'''
        params = ()
        if session_id is not None:
            query += ' WHERE s.id=?'
            params = (session_id,)
        query += ' ORDER BY s.id, sp.timestamp, sp.id'
        writer = csv.writer(stream)
        writer.writerow(_CSV_FIELDS)
        count = 0
        with closing(self.db._get_connection()) as connection:
            for row in connection.execute(query, params):
                writer.writerow(row)
                count += row['number'] is not None
        return count
    
    def import_from_string(self, text: str, session_name: str = None) -> Session:
        """
        Import numbers from a string.
        
        Accepts formats: "1,2,3,4" or "1 2 3 4" or "1\n2\n3\n4"
        """
        import re
        
        if not text.strip():
            raise ValueError("No valid roulette numbers found in input")
        numbers = [_csv_number(token) for token in re.split(r'\s*,\s*|\s+', text.strip())]
        
        name = session_name or f"Manual input {datetime.now().strftime('%H:%M')}"
        return self.create_session_with_numbers(numbers, name, source="manual")
    
    # ==================== Training Data ====================
    
    def get_training_sequences(
        self, 
        session_id: int = None,
        sequence_length: int = 20,
        include_target: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Get sequences suitable for training.
        
        Args:
            session_id: Session to use (None for all sessions)
            sequence_length: Length of each sequence
            include_target: Whether to include target (next number)
            
        Returns:
            (sequences, targets) arrays or just sequences if include_target=False
        """
        if sequence_length < 1:
            raise ValueError('Sequence length must be positive')
        sequences, targets = [], []
        for session in self.get_evaluation_sessions(session_id):
            for i in range(len(session.numbers) - sequence_length):
                sequences.append(session.numbers[i:i + sequence_length])
                if include_target:
                    targets.append(session.numbers[i + sequence_length])
        if not sequences:
            raise ValueError('No session has enough observations for a training sequence')

        X = np.array(sequences, dtype=np.int32)
        
        if include_target:
            y = np.array(targets, dtype=np.int32)
            return X, y
        
        return X, None
    
    def get_training_data_with_context(
        self,
        session_id: int = None,
        sequence_length: int = 20
    ) -> Dict[str, np.ndarray]:
        """
        Get comprehensive training data including context features.
        
        Returns dict with:
            - sequences: (N, seq_len) array of numbers
            - targets: (N,) array of next numbers
            - prev_colors: (N, seq_len) array of color encodings
            - prev_dozens: (N, seq_len) array of dozen encodings
        """
        sequences, targets = self.get_training_sequences(session_id, sequence_length)
        return {
            'sequences': sequences, 'targets': targets,
            'colors': np.asarray([[0 if n == 0 else 1 if n in Spin.RED_NUMBERS else 2 for n in seq] for seq in sequences], dtype=np.int32),
            'dozens': np.asarray([[0 if n == 0 else (n - 1) // 12 + 1 for n in seq] for seq in sequences], dtype=np.int32),
        }

    # ==================== Statistics & Analysis ====================
    
    def compute_transition_matrix(self, session_id: int = None) -> np.ndarray:
        """
        Compute transition probability matrix P[i,j] = P(next=j | current=i).
        
        Returns:
            37x37 matrix of transition probabilities
        """
        counts = np.zeros((37, 37), dtype=np.float32)
        for session in self.get_evaluation_sessions(session_id):
            for current, next_number in zip(session.numbers, session.numbers[1:]):
                counts[current, next_number] += 1
        if not counts.sum():
            raise ValueError('Need at least two observations within one session')

        # Normalize to probabilities
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # Avoid division by zero
        probabilities = counts / row_sums
        
        return probabilities
    
    def compute_statistics(self, session_id: int = None) -> Dict[str, Any]:
        """
        Compute comprehensive statistics for the data.
        
        Returns dict with various statistics.
        """
        from src.utils.analysis import compute_chi_square

        sessions = self.get_evaluation_sessions(session_id)
        numbers = [n for session in sessions for n in session.numbers]
        
        if not numbers:
            return {"error": "No data available"}
        
        # Basic counts
        total = len(numbers)
        counts = Counter(numbers)
        freqs = {i: counts[i] for i in range(37)}
        
        # Color distribution
        colors = {"red": 0, "black": 0, "green": 0}
        for n in numbers:
            if n == 0:
                colors["green"] += 1
            elif n in Spin.RED_NUMBERS:
                colors["red"] += 1
            else:
                colors["black"] += 1
        
        # Odd/Even
        odd_count = sum(1 for n in numbers if n != 0 and n % 2 == 1)
        even_count = sum(1 for n in numbers if n != 0 and n % 2 == 0)
        
        # High/Low
        high_count = sum(1 for n in numbers if n >= 19)
        low_count = sum(1 for n in numbers if 1 <= n <= 18)
        
        # Dozen distribution
        dozens = {1: 0, 2: 0, 3: 0}
        for n in numbers:
            if n > 0:
                d = (n - 1) // 12 + 1
                dozens[d] += 1
        
        # The marginal test can pool counts. Repetition streaks stop at every boundary.
        expected_per_number = total / 37
        uniformity = compute_chi_square(numbers)
        max_streak = max(sum(1 for _ in run)
                         for session in sessions for _, run in groupby(session.numbers))
        
        # Most/least common
        sorted_freqs = sorted(freqs.items(), key=lambda x: x[1], reverse=True)
        most_common = sorted_freqs[:5]
        least_common = sorted_freqs[-5:]
        
        return {
            "total_spins": total,
            "unique_numbers": len([f for f in freqs.values() if f > 0]),
            "colors": colors,
            "color_percentages": {k: v/total*100 for k, v in colors.items()},
            "odd_even": {"odd": odd_count, "even": even_count},
            "high_low": {"high": high_count, "low": low_count},
            "dozens": dozens,
            "chi_square": uniformity['chi_square'],
            "chi_square_critical_95": uniformity['critical_value_95'],
            "uniformity_method": uniformity['method'],
            "uniformity_p_value": uniformity['p_value'],
            "uniformity_rejected_95": uniformity['p_value'] < .05,
            "max_repeat_streak": max_streak,
            "most_common": most_common,
            "least_common": least_common,
            "expected_per_number": expected_per_number
        }
    
    def detect_patterns(self, session_id: int = None) -> Dict[str, Any]:
        """
        Detect potential patterns in the data.
        
        Note: These are for analysis only - roulette is random!
        """
        sessions = self.get_evaluation_sessions(session_id)
        if len(sessions) > 1:
            return {'sessions': {s.session_id: self._session_patterns(s.numbers) for s in sessions}}
        return self._session_patterns(sessions[0].numbers if sessions else ())

    @staticmethod
    def _session_patterns(numbers):
        
        if len(numbers) < 50:
            return {"warning": "Need at least 50 spins for pattern analysis"}
        
        # Autocorrelation at different lags
        numbers_arr = np.array(numbers)
        
        autocorr = {}
        for lag in [1, 2, 3, 5, 10]:
            if lag < len(numbers):
                x, y = numbers_arr[:-lag], numbers_arr[lag:]
                autocorr[f"lag_{lag}"] = float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) and np.ptp(y) else None
        
        # Hot/Cold numbers (recent vs overall)
        recent_freqs = Counter(numbers[-50:])
        overall_freqs = Counter(numbers)
        
        hot_numbers = []
        cold_numbers = []
        
        for n in range(37):
            actual = overall_freqs.get(n, 0)
            recent = recent_freqs.get(n, 0)
            
            # Descriptive ranking only.
            if recent > 50/37 * 1.5:
                hot_numbers.append((n, recent))
            # Cold if not appeared in recent 50
            elif recent == 0:
                cold_numbers.append((n, actual))
        
        return {
            "autocorrelation": autocorr,
            "hot_numbers": sorted(hot_numbers, key=lambda x: x[1], reverse=True),
            "cold_numbers": cold_numbers,
            "analysis_note": "These patterns are statistical artifacts and don't predict future outcomes"
        }
    
    # ==================== Utility ====================
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of all data in the database."""
        sessions = self.db.get_all_sessions()
        total_spins = sum(session['spin_count'] for session in sessions)
        
        return {
            "total_sessions": len(sessions),
            "total_spins": total_spins,
            "sessions": [{key: s[key] for key in ('id', 'name', 'source', 'created_at')} for s in sessions],
            "database_path": str(self.db.db_path)
        }
    
    def clear_all_data(self, confirm: bool = False) -> bool:
        """Clear all data from the database. Requires confirmation."""
        if not confirm:
            raise ValueError("Must set confirm=True to clear all data")
        
        conn = self.db._get_connection()
        cursor = conn.cursor()
        cursor.execute('DELETE FROM spins')
        cursor.execute('DELETE FROM sessions')
        cursor.execute('DELETE FROM statistics_cache')
        cursor.execute('DELETE FROM predictions')
        conn.commit()
        conn.close()
        return True
    
    def save_prediction(self, prediction: Prediction) -> Prediction:
        return self.db.add_prediction(prediction)
    
    def get_prediction_accuracy(self, session_id: int = None) -> Dict[str, Any]:
        return self.db.get_prediction_accuracy(session_id)
    
    def get_spin_components(self, session_id: int = None, limit: int = None) -> List[Dict[str, Any]]:
        return self.db.get_spin_components(session_id, limit)
    
    def get_last_n_numbers(self, session_id: int, n: int = 20) -> List[int]:
        numbers = self.db.get_all_numbers(session_id)
        return numbers[-n:] if len(numbers) >= n else numbers
    
    def create_empty_session(self, name: str, source: str = "manual", casino: str = "", notes: str = "") -> Session:
        return self.db.create_session(name, source, casino, notes)
    
    def add_number_to_session(self, session_id: int, number: int, *, expected_count=None,
                              expected_prediction_ids=None) -> Spin:
        return self.db.add_spin(session_id, number, expected_count=expected_count,
                                expected_prediction_ids=expected_prediction_ids)


if __name__ == "__main__":
    # Demo
    repo = RouletteRepository()
    
    # Create a session with some random numbers
    import random
    numbers = [random.randint(0, 36) for _ in range(100)]
    session = repo.create_session_with_numbers(
        numbers, 
        name="Demo Session",
        source="simulated"
    )
    
    print(f"Created session: {session.name} (ID: {session.id})")
    print(f"\nStatistics:")
    stats = repo.compute_statistics(session.id)
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    print(f"\nTransition matrix shape: {repo.compute_transition_matrix(session.id).shape}")
    print(f"\nPatterns:")
    patterns = repo.detect_patterns(session.id)
    for key, value in patterns.items():
        print(f"  {key}: {value}")
