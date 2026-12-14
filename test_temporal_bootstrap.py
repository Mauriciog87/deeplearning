from types import SimpleNamespace
import unittest

import numpy as np

from src.utils.temporal_statistics import block_bootstrap_indices


class TemporalBootstrapTests(unittest.TestCase):
    def test_repeating_same_outcomes_across_runs_does_not_shrink_uncertainty(self):
        single = [SimpleNamespace(run_id=0, session_id='a', index=index, profit=index % 7)
                  for index in range(40)]
        repeated = [SimpleNamespace(run_id=run, session_id='a', index=row.index, profit=row.profit)
                    for run in range(5) for row in single]
        def means(rows):
            return [np.mean([rows[index].profit for index in sample])
                    for sample in block_bootstrap_indices(rows, 100, 42, block_length=4)]
        np.testing.assert_array_equal(means(single), means(repeated))

    def test_disjoint_stretches_preserve_their_weights(self):
        rows = [SimpleNamespace(run_id=0, session_id='a', index=i)
                for i in [0, *range(2, 11), 17, 18]]
        for indices in block_bootstrap_indices(rows, 100, seed=42, block_length=4):
            self.assertEqual(len(indices), len(rows))
            self.assertEqual(np.count_nonzero(indices == 0), 1)
            self.assertEqual(np.count_nonzero(indices >= 10), 2)

    def test_aligned_indices_remain_paired_across_seeds(self):
        rows = [SimpleNamespace(run_id=run, session_id='a', index=i)
                for run in range(2) for i in (0, 1, 2, 4, 5, 6, 7)]
        for indices in block_bootstrap_indices(rows, 50, seed=14, block_length=2):
            sampled = [rows[position].index for position in indices]
            self.assertEqual(sampled[:7], sampled[7:])

    def test_partial_run_coverage_preserves_each_run_size(self):
        rows = [SimpleNamespace(run_id=run, session_id='a', index=i)
                for run in range(2) for i in range(8) if run == 0 or i >= 4]
        for indices in block_bootstrap_indices(rows, 50, seed=1, block_length=2):
            self.assertIn(len(indices), (8, 12, 16))
            self.assertEqual(sum(rows[i].index >= 4 for i in indices), 8)


if __name__ == '__main__':
    unittest.main()
