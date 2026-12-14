from dataclasses import dataclass
import hashlib
import json

from .settlement import validate_number


@dataclass(frozen=True)
class EvaluationSession:
    session_id: str
    numbers: tuple[int, ...]
    spin_ids: tuple[str, ...] = ()
    source: str = 'provided'

    def __post_init__(self):
        object.__setattr__(self, 'session_id', str(self.session_id))
        object.__setattr__(self, 'numbers', tuple(validate_number(n) for n in self.numbers))
        ids = tuple(str(value) for value in self.spin_ids) if self.spin_ids else tuple(str(i) for i in range(len(self.numbers)))
        if len(ids) != len(self.numbers) or len(set(ids)) != len(ids):
            raise ValueError('Every observation must have a unique spin ID within its session')
        object.__setattr__(self, 'spin_ids', ids)


def as_sessions(data):
    values = list(data)
    if not values:
        return []
    sessions = values if isinstance(values[0], EvaluationSession) else [EvaluationSession('provided', tuple(values))]
    if any(not isinstance(session, EvaluationSession) for session in sessions):
        raise ValueError('Do not mix sessions and bare roulette numbers')
    if len({session.session_id for session in sessions}) != len(sessions):
        raise ValueError('Session identifiers must be unique')
    return sessions


def dataset_manifest(sessions):
    records = [{'session_id': session.session_id, 'source': session.source,
                'spin_ids': list(session.spin_ids), 'numbers': list(session.numbers)} for session in sessions]
    encoded = json.dumps(records, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return {'sha256': hashlib.sha256(encoded).hexdigest(), 'sessions': records}


def training_partition(data, history_size=20):
    sessions = as_sessions(data)
    segments = []
    partitions = []
    for session in sessions:
        boundary = int(len(session.numbers) * .8)
        if boundary <= history_size or boundary >= len(session.numbers):
            raise ValueError(f'Session {session.session_id} is too short for an 80/20 chronological split')
        segments.append(list(session.numbers[:boundary]))
        partitions.append({'session_id': session.session_id, 'boundary': boundary,
                           'train_spin_ids': list(session.spin_ids[:boundary]),
                           'test_spin_ids': list(session.spin_ids[boundary:])})
    if not segments:
        raise ValueError('No real sessions are available')
    return segments, {'dataset': dataset_manifest(sessions), 'partitions': partitions}


def _validated_partition(partition, history_size):
    """Recreate the canonical split, including all ordered session and spin IDs."""
    try:
        records = partition['dataset']['sessions']
        original = [EvaluationSession(item['session_id'], item['numbers'], item['spin_ids'], item['source'])
                    for item in records]
        _, expected = training_partition(original, history_size)
        if (partition['dataset'] != expected['dataset'] or partition['partitions'] != expected['partitions']
                or any(type(split['boundary']) is not int for split in partition['partitions'])):
            raise ValueError('Checkpoint dataset or chronological split is inconsistent')
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError('Checkpoint has no valid real-data partition') from error
    return original, expected['partitions']


def validate_policy_partition(session, partition, test_start, test_end, history_size=20):
    """Check one evaluation fold against its original training session and holdout."""
    original, splits = _validated_partition(partition, history_size)
    for recorded, split in zip(original, splits):
        if recorded.session_id != session.session_id:
            continue
        if recorded != session:
            raise ValueError('Checkpoint and evaluation observations or their order do not match')
        if not 0 <= test_start < test_end <= len(session.numbers):
            raise ValueError('Invalid policy evaluation interval')
        if test_start < split['boundary']:
            raise ValueError('Checkpoint training observations overlap this test fold')
        return
    raise ValueError('Checkpoint dataset provenance does not cover this session')


def held_out_segments(data, partition, history_size=20):
    sessions = as_sessions(data)
    original, splits = _validated_partition(partition, history_size)
    if sessions != original:
        raise ValueError('Dataset does not match the checkpoint partition')
    return [list(session.numbers[split['boundary'] - history_size:])
            for session, split in zip(sessions, splits)]
