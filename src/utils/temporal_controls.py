"""Frozen, first-order forecast controls and causal replay using NumPy only."""

from dataclasses import dataclass

import numpy as np

from src.settlement import validate_number


@dataclass(frozen=True)
class TemporalControls:
    """Estimate repeat probability and a Laplace-smoothed transition matrix."""

    repeat_probability: float
    _transitions: np.ndarray

    @classmethod
    def fit(cls, history):
        numbers = np.fromiter((validate_number(n) for n in history), dtype=np.int64)
        if not numbers.size:
            raise ValueError('Temporal controls require a previous observation')
        counts = np.bincount(37 * numbers[:-1] + numbers[1:], minlength=37 * 37).reshape(37, 37)
        # With no observed pair, abstain from predicting a repeat advantage.
        repeat = (float(counts.trace()) + 1) / (numbers.size + 1) if numbers.size > 1 else 1 / 37
        transitions = (counts + 1.0) / (counts.sum(axis=1, keepdims=True) + 37)
        transitions.flags.writeable = False
        return cls(repeat, transitions)

    def repetition_probabilities(self, previous):
        result = np.full(37, (1 - self.repeat_probability) / 36)
        result[validate_number(previous)] = self.repeat_probability
        return result

    def markov_probabilities(self, previous):
        return self._transitions[validate_number(previous)].copy()


def control_forecasts(history, test_outcomes):
    """Replay the given prefix and holdout. Each row precedes the corresponding label."""
    prefix = [validate_number(n) for n in history]
    model = TemporalControls.fit(prefix)
    counts = np.bincount(prefix, minlength=37) + 1
    previous = prefix[-1]
    shape = (len(test_outcomes), 37)
    forecasts = {
        'fair': np.full(shape, 1 / 37),
        'frequency': np.empty(shape),
        'repetition': np.empty(shape),
        'markov': np.empty(shape),
    }
    for i, outcome in enumerate(test_outcomes):
        forecasts['frequency'][i] = counts / (len(prefix) + i + 37)
        forecasts['repetition'][i] = model.repetition_probabilities(previous)
        forecasts['markov'][i] = model.markov_probabilities(previous)
        previous = validate_number(outcome)
        counts[previous] += 1
    return forecasts


def score_forecast(probabilities, outcomes):
    """Score a complete holdout, using ascending number to break ties."""
    outcomes = np.asarray(outcomes)
    probabilities = np.asarray(probabilities, dtype=float)
    if (outcomes.ndim != 1 or not len(outcomes) or outcomes.dtype.kind not in 'iu'
            or np.any((outcomes < 0) | (outcomes > 36))):
        raise ValueError('Expected a nonempty sequence of test outcomes in 0..36')
    if probabilities.shape != (len(outcomes), 37):
        raise ValueError('Each outcome needs one forecast over 37 numbers')
    if (not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError('Invalid test forecast')
    actual_mass = probabilities[np.arange(len(outcomes)), outcomes]
    return {
        'log_loss': float(-np.log(np.maximum(actual_mass, 1e-12)).mean()),
        'brier': float(np.sum((probabilities - np.eye(37)[outcomes]) ** 2, axis=1).mean()),
        'top_1': float(np.mean(probabilities.argmax(axis=1) == outcomes)),
        'floor_hits': int(np.sum(actual_mass <= 1e-12)),
    }
