"""Reproduce the reserved synthetic campaign. The default mode requires only NumPy."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))

from src.utils.temporal_controls import control_forecasts, score_forecast


# Declared before the first run. Keep stream IDs and all cases fixed across replays.
SEED = 20261213
TRIALS = 50
PREFIX = 600
TEST_SIZE = 300
CASES = ('uniform', 'fixed_bias', 'repeat_03', 'repeat_10', 'repeat_30')
REPEAT_STRENGTH = {'repeat_03': .03, 'repeat_10': .10, 'repeat_30': .30}
METRICS = ('log_loss', 'brier', 'top_1')


def generate_sequence(case, trial):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, CASES.index(case), trial]))
    count = PREFIX + TEST_SIZE
    if case == 'fixed_bias':
        probabilities = np.full(37, .85 / 36)
        probabilities[7] = .15
        return rng.choice(37, size=count, p=probabilities)
    outcomes = rng.integers(37, size=count)
    if case in REPEAT_STRENGTH:
        # The other component is uniform, so it can also produce a repetition.
        copy = rng.random(count - 1) < REPEAT_STRENGTH[case]
        for i in np.flatnonzero(copy):
            outcomes[i + 1] = outcomes[i]
    return outcomes


def run_trial(case, trial):
    sequence = generate_sequence(case, trial)
    test = sequence[PREFIX:]
    forecasts = control_forecasts(sequence[:PREFIX], test)
    return {
        'trial': trial,
        'sha256': sha256(sequence.astype('<i8').tobytes()).hexdigest(),
        'scores': {name: score_forecast(values, test) for name, values in forecasts.items()},
    }


def summarize(records):
    methods = {}
    for name in records[0]['scores']:
        summary = {'observations': len(records) * TEST_SIZE}
        for metric in METRICS:
            values = np.array([r['scores'][name][metric] for r in records])
            delta = values - np.array([r['scores']['fair'][metric] for r in records])
            summary[metric] = {
                'mean': round(float(values.mean()), 9),
                'sd': round(float(values.std(ddof=1)), 9),
                'paired_delta_vs_fair': round(float(delta.mean()), 9),
                'paired_se': round(float(delta.std(ddof=1) / np.sqrt(len(delta))), 9),
            }
        methods[name] = summary
    return methods


def run_campaign(include_trials=False):
    sources = ('scripts/run_temporal_controls.py', 'src/utils/temporal_controls.py', 'src/settlement.py')
    result = {
        'schema_version': 1,
        'seed': SEED, 'trials_per_case': TRIALS, 'prefix': PREFIX, 'test_size': TEST_SIZE,
        'case_order': list(CASES), 'copy_probability': REPEAT_STRENGTH, 'fixed_bias': {'number': 7, 'p': .15},
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'device': 'cpu'},
        'sources_sha256_lf': {p: sha256((ROOT / p).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                              for p in sources},
        'design': 'Independent SeedSequence([seed, case_index, trial]) streams. Methods share test labels. '
                  'Repetition and Markov parameters freeze after the prefix. Frequency updates after scoring.',
        'interpretation': 'Means, sample SD and paired standard errors across independent trials. '
                          'Delta = method minus fair. Lower log loss and Brier, higher Top-1 are better. '
                          'Synthetic sensitivity checks only. No claim about real wheels.',
        'summary': {},
    }
    hashes = sha256()
    for case in CASES:
        records = [run_trial(case, trial) for trial in range(TRIALS)]
        for record in records:
            hashes.update(bytes.fromhex(record['sha256']))
        result['summary'][case] = summarize(records)
        if include_trials:
            result.setdefault('trials', {})[case] = records
    result['dataset_sha256'] = hashes.hexdigest()
    return result


def lstm_overfit():
    """Isolated CPU training check on the same short deterministic cycle being scored."""
    import torch
    from src.checkpoints import seed_everything
    from src.utils.lstm_predictor import LSTMPredictor

    seed_everything(SEED, 'cpu')
    torch.set_num_threads(1)
    cycle = [0, 7, 19, 36] * 20
    model = LSTMPredictor(sequence_length=4, hidden_size=32, device='cpu', representation='one_hot')
    fit = model.fit(cycle, epochs=80, batch_size=16)
    if not model.is_trained:
        raise RuntimeError(fit['message'])
    scores = score_forecast(np.array([model.predict_proba(cycle[:i]) for i in range(4, len(cycle))]), cycle[4:])
    return {'scope': 'In-sample learning diagnostic on a four-number cycle. No generalization estimate.',
            'seed': SEED, 'fit': fit, 'scores': scores, 'passed': scores['top_1'] == 1.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--include-trials', action='store_true', help='Emit per-trial scores and dataset hashes')
    mode.add_argument('--lstm-overfit', action='store_true', help='Run the optional CPU diagnostic with PyTorch')
    args = parser.parse_args()
    try:
        report = lstm_overfit() if args.lstm_overfit else run_campaign(args.include_trials)
    except ImportError as error:
        parser.error(f'The LSTM diagnostic requires requirements-ml.txt ({error})')
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report.get('passed', True) else 1


if __name__ == '__main__':
    raise SystemExit(main())
