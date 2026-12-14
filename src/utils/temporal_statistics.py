from collections import defaultdict
from math import ceil, comb, erfc, sqrt

import numpy as np


def binary_runs_test(labels):
    """Conditional two-sided test using absolute distance from the expected run count."""
    zeros = labels.count(0)
    ones = labels.count(1)
    n = zeros + ones
    if n != len(labels) or not zeros or not ones or n < 3:
        raise ValueError('Runs inference requires both binary labels and at least three observations')
    runs = 1 + sum(a != b for a, b in zip(labels, labels[1:]))
    product = 2 * zeros * ones
    expected = 1 + product / n
    variance = product * (product - n) / (n * n * (n - 1))
    z = (runs - expected) / sqrt(variance)
    if n <= 200 or min(zeros, ones) <= 20:
        # For each possible starting bit, count compositions into nonempty
        # runs. Scale distances by n to retain exact ties in the two tails.
        distance = abs(n * (runs - 1) - product)
        extremes = 0
        for k in range(1, min(zeros, ones) + 1):
            z_ways = comb(zeros - 1, k - 1)
            o_ways = comb(ones - 1, k - 1)
            if abs(n * (2 * k - 1) - product) >= distance:
                extremes += 2 * z_ways * o_ways
            if abs(n * (2 * k) - product) >= distance:
                extremes += comb(zeros - 1, k) * o_ways + z_ways * comb(ones - 1, k)
        p_value = extremes / comb(n, ones)
        method = 'exact conditional'
    else:
        p_value = erfc(abs(z) / sqrt(2.0))
        method = 'normal approximation'
    return dict(runs=runs, expected_runs=expected, z_score=z, p_value=p_value, method=method,
                zeros=zeros, ones=ones)


def adaptive_bins(confidences, outcomes, max_bins=10, min_bin_size=20):
    confidence = np.asarray(confidences, dtype=float)
    observed = np.asarray(outcomes, dtype=float)
    if len(confidence) == 0:
        return []
    order = np.argsort(confidence, kind='stable')
    confidence, observed = confidence[order], observed[order]
    target_bins = min(max_bins, max(1, len(confidence) // min_bin_size))
    boundaries = [0]
    for target in np.linspace(0, len(confidence), target_bins + 1)[1:-1]:
        split = int(np.searchsorted(confidence, confidence[max(0, int(target) - 1)], side='right'))
        if split - boundaries[-1] >= min_bin_size and len(confidence) - split >= min_bin_size:
            boundaries.append(split)
    boundaries.append(len(confidence))
    return [(float(confidence[left]), float(confidence[right - 1]), right - left,
             float(confidence[left:right].mean()), float(observed[left:right].mean()))
            for left, right in zip(boundaries, boundaries[1:])]


def calibration_error(confidences, outcomes, max_bins=10):
    bins = adaptive_bins(confidences, outcomes, max_bins)
    count = sum(item[2] for item in bins)
    return sum(size * abs(accuracy - confidence) for _, _, size, confidence, accuracy in bins) / count if count else None


def block_bootstrap_indices(rows, resamples, seed, block_length=None):
    """Keep each contiguous stretch of shared run coverage at its observed size."""
    if block_length is not None and block_length < 1:
        raise ValueError('Block length must be positive')
    groups = defaultdict(lambda: defaultdict(dict))
    session_indices = defaultdict(lambda: defaultdict(set))
    for position, row in enumerate(rows):
        groups[row.run_id][row.session_id][row.index] = position
        session_indices[row.session_id][row.index].add(row.run_id)
    structures = {}
    for session_id, indices in sorted(session_indices.items()):
        ordered = sorted(indices)
        chunks = []
        current = []
        for index in ordered:
            if current and (index != current[-1] + 1 or indices[index] != indices[current[-1]]):
                chunks.append(current)
                current = []
            current.append(index)
        if current:
            chunks.append(current)
        structures[session_id] = [
            (chunk, min(len(chunk), block_length or ceil(len(chunk) ** (1 / 3))))
            for chunk in chunks
        ]
    run_ids = sorted(groups)
    temporal_rng = np.random.default_rng(seed)
    run_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    for _ in range(resamples):
        sampled_sessions = {}
        for session_id, chunks in structures.items():
            sample = []
            for chunk, length in chunks:
                size = len(chunk)
                for position in range(0, size, length):
                    start = int(temporal_rng.integers(size))
                    sample.extend(chunk[(start + offset) % size]
                                  for offset in range(min(length, size - position)))
            sampled_sessions[session_id] = sample
        sampled = []
        for run_id in run_rng.choice(run_ids, size=len(run_ids), replace=True):
            for session_id, sample in sampled_sessions.items():
                positions = groups[run_id].get(session_id, {})
                sampled.extend(positions[index] for index in sample if index in positions)
        yield np.asarray(sampled, dtype=int)
