import json
import unittest

import numpy as np

from scripts.run_temporal_controls import CASES, PREFIX, TEST_SIZE, generate_sequence, run_trial
from src.utils.temporal_controls import TemporalControls, control_forecasts, score_forecast


class TemporalControlTests(unittest.TestCase):
    def test_estimates_and_unseen_transition_rows(self):
        model = TemporalControls.fit([0, 0, 36, 0])
        # One repeat in three pairs. Two transitions from zero, one to each extreme.
        repetition = model.repetition_probabilities(36)
        self.assertAlmostEqual(repetition[36], 2 / 5)
        self.assertAlmostEqual(repetition[0], 3 / (5 * 36))
        markov = model.markov_probabilities(0)
        self.assertAlmostEqual(markov[36], 2 / 39)
        self.assertAlmostEqual(markov[0], 2 / 39)
        self.assertAlmostEqual(markov[7], 1 / 39)
        np.testing.assert_allclose(model.markov_probabilities(7), 1 / 37)
        markov[:] = 0
        self.assertAlmostEqual(model.markov_probabilities(0).sum(), 1)
        np.testing.assert_allclose(TemporalControls.fit([7]).repetition_probabilities(7), 1 / 37)

    def test_test_labels_cannot_change_prior_forecasts_or_refit_parameters(self):
        history = [0, 0, 8, 0, 8]
        original = control_forecasts(history, [8, 0, 3, 4])
        changed = control_forecasts(history, [8, 0, 11, 12])
        for name, forecasts in original.items():
            np.testing.assert_array_equal(forecasts[:3], changed[name][:3])
            np.testing.assert_allclose(forecasts.sum(axis=1), 1)
            self.assertTrue(np.all(forecasts > 0))
        for name in ('markov', 'repetition'):
            np.testing.assert_array_equal(original[name][0], original[name][1])
        self.assertGreater(original['frequency'][1, 8], original['frequency'][0, 8])
        self.assertGreater(original['markov'][0, 0], original['markov'][0, 8])

    def test_positive_controls_detect_distinct_patterns(self):
        repeat = control_forecasts([7] * 80, [7] * 20)
        self.assertLess(score_forecast(repeat['repetition'], [7] * 20)['log_loss'], .02)
        cycle = [0, 7, 36, 19]
        holdout = cycle * 10
        predictions = control_forecasts(cycle * 60, holdout)
        scores = {name: score_forecast(matrix, holdout) for name, matrix in predictions.items()}
        self.assertEqual(scores['markov']['top_1'], 1)
        self.assertLess(scores['markov']['log_loss'], scores['repetition']['log_loss'])

    def test_uniform_null_over_all_possible_labels_rewards_uniform_forecast(self):
        # Exact expectation conditional on one observed prefix, no stochastic tolerance.
        labels = np.arange(37)
        predictions = control_forecasts([0] * 30, [7])
        scores = {name: score_forecast(np.repeat(matrix, 37, axis=0), labels)
                  for name, matrix in predictions.items()}
        self.assertAlmostEqual(scores['fair']['log_loss'], np.log(37))
        self.assertAlmostEqual(scores['fair']['brier'], 36 / 37)
        for name in ('markov', 'frequency', 'repetition'):
            self.assertGreater(scores[name]['log_loss'], scores['fair']['log_loss'])
            self.assertGreater(scores[name]['brier'], scores['fair']['brier'])

    def test_invalid_input_and_incomplete_coverage_rejected(self):
        for bad in ([], [True], [-1], [37], [0.5]):
            with self.assertRaises(ValueError):
                TemporalControls.fit(bad)
        with self.assertRaises(ValueError):
            control_forecasts([0], [-1])
        with self.assertRaises(ValueError):
            score_forecast(np.full((1, 37), 1 / 37), [1, 2])
        with self.assertRaises(ValueError):
            score_forecast(np.full((1, 37), 1 / 37), [-1])
        with self.assertRaises(ValueError):
            score_forecast(np.zeros((1, 37)), [0])

    def test_reserved_streams_are_deterministic_and_shared_by_controls(self):
        hashes = set()
        for case in CASES:
            record = run_trial(case, 0)
            self.assertEqual(record, run_trial(case, 0))
            self.assertNotEqual(record['sha256'], run_trial(case, 1)['sha256'])
            hashes.add(record['sha256'])
            self.assertEqual(len(generate_sequence(case, 0)), PREFIX + TEST_SIZE)
            self.assertEqual(set(record['scores']), {'fair', 'repetition', 'markov', 'frequency'})
            json.dumps(record, allow_nan=False)
        self.assertEqual(len(hashes), len(CASES))


if __name__ == '__main__':
    unittest.main()
