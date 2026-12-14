"""Deterministic, disjoint simulation streams for the agent entry points."""

from hashlib import sha256
from numbers import Integral

import numpy as np

from .settlement import validate_number


SEED_SCHEME = 'roulette-phase-purpose-episode-v1'
_PHASE = {'train': 0, 'validation': 1, 'test': 2}
_PURPOSE = {'environment': 0, 'policy': 1, 'agent': 2}


def episode_seed(seed, phase, episode, purpose='environment'):
    """Return a Gym-compatible seed. Episode indices are zero-based, also on resume."""
    if phase not in _PHASE or purpose not in _PURPOSE:
        raise ValueError('Unknown episode phase or random stream purpose')
    if any(isinstance(value, bool) or not isinstance(value, Integral) or value < 0
           for value in (seed, episode)):
        raise ValueError('Seed and episode index must be nonnegative integers')
    namespace = 4 * _PHASE[phase] + _PURPOSE[purpose]
    stream = np.random.SeedSequence(int(seed), spawn_key=(namespace, int(episode)))
    value = int(stream.generate_state(1, dtype=np.uint64)[0])
    # Reserve four bits so even a hash collision cannot cross phases or purposes.
    return (value & ~15) | namespace


def simulated_sequence(seed, phase, episode, max_spins, history_size=20):
    """Draw the default uniform RouletteEnv context and full, action-independent horizon."""
    if max_spins < 1 or history_size < 1:
        raise ValueError('History and simulation horizon must be positive')
    rng = np.random.default_rng(episode_seed(seed, phase, episode))
    rng.integers(0, 37)  # RouletteEnv.reset initializes last_pos before filling the history.
    return rng.integers(0, 37, size=history_size + max_spins).tolist()


def sequence_sha256(sequence):
    """Hash all outcomes, including context, as one byte per validated pocket."""
    return sha256(bytes(validate_number(number) for number in sequence)).hexdigest()
