from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from src.datasets import EvaluationSession, training_partition, held_out_segments, validate_policy_partition
from src.episode_seeds import SEED_SCHEME, episode_seed, sequence_sha256, simulated_sequence
from train import _validate_resume
import test as evaluation


class TrainingPartitionTests(unittest.TestCase):
    def test_test_partition_rejects_changed_data_and_overlap(self):
        numbers = list(range(37)) * 2
        segments, partition = training_partition(numbers)
        self.assertEqual(len(segments[0]), 59)
        self.assertEqual(held_out_segments(numbers, partition)[0][20:], numbers[59:])
        with self.assertRaises(ValueError):
            held_out_segments(numbers + [1], partition)
        partition['partitions'][0]['test_spin_ids'].append(partition['partitions'][0]['train_spin_ids'][0])
        with self.assertRaises(ValueError):
            held_out_segments(numbers, partition)

    def test_ordered_checkpoint_validation_rejects_future_training_and_missing_records(self):
        sessions = [EvaluationSession(name, tuple(i % 37 for i in range(100)), source='fixture')
                    for name in ('a', 'b')]
        _, partition = training_partition(sessions)
        validate_policy_partition(sessions[1], partition, 80, 100)
        indices = [*range(20), *range(80, 100), *range(20, 80)]
        reordered = EvaluationSession('a', tuple(i % 37 for i in indices), tuple(map(str, indices)), 'fixture')
        with self.assertRaisesRegex(ValueError, 'order'):
            validate_policy_partition(reordered, partition, 20, 30)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_policy_partition(sessions[0], partition, 79, 82)
        with self.assertRaises(ValueError):
            validate_policy_partition(sessions[0], partition, 80, 101)
        for corrupt in (lambda x: x['partitions'].pop(),
                        lambda x: x['dataset'].update(sha256='wrong'),
                        lambda x: x['partitions'][0].update(boundary=81),
                        lambda x: x['partitions'][1]['test_spin_ids'].reverse()):
            changed = deepcopy(partition)
            corrupt(changed)
            with self.assertRaises(ValueError):
                held_out_segments(sessions, changed)
            with self.assertRaises(ValueError):
                validate_policy_partition(sessions[0], changed, 80, 90)

    def test_seeds_are_reproducible_and_separate_by_phase_and_purpose(self):
        train = {episode_seed(42, 'train', i) for i in range(1000)}
        test = {episode_seed(42, 'test', i) for i in range(100)}
        validation = {episode_seed(42, 'validation', i) for i in range(100)}
        actions = {episode_seed(42, 'test', i, 'policy') for i in range(100)}
        self.assertEqual(len(train | test | validation | actions), 1300)
        self.assertEqual(test, {episode_seed(42, 'test', i) for i in range(100)})
        with self.assertRaises(ValueError):
            episode_seed(42, 'typo', 0)
        with self.assertRaises(ValueError):
            episode_seed(42, 'train', -1)

    def test_resume_checks_operational_settings_and_stream_history_without_loading_ml(self):
        params = {'use_fuzzy_adaptive': False, 'epsilon_decay': .99, 'gamma': .95}
        requested = {'seed': 27, 'seed_scheme': SEED_SCHEME, 'hyperparameters': params}
        trace = {'episode': 0, 'environment_seed': episode_seed(27, 'train', 0),
                 'policy_seed': episode_seed(27, 'train', 0, 'policy')}
        saved = {'episode': 1, 'training_config': deepcopy(requested),
                 'episode_traces': [trace], 'rewards': [3.0], 'epsilons': [.9]}
        self.assertEqual(_validate_resume(saved, requested, params), 1)
        with self.assertRaisesRegex(ValueError, 'fuzzy controller'):
            _validate_resume(dict(saved, fuzzy_state={}), requested, params)
        with self.assertRaisesRegex(ValueError, 'configuration'):
            _validate_resume(saved, requested, dict(params, gamma=.1))
        with self.assertRaisesRegex(ValueError, 'history'):
            _validate_resume(dict(saved, episode=2), requested, params)
        with self.assertRaisesRegex(ValueError, 'retrained'):
            _validate_resume(dict(saved, training_config={'seed': 27}), requested, params)
        saved['episode_traces'][0]['policy_seed'] = trace['environment_seed']
        with self.assertRaisesRegex(ValueError, 'seeds'):
            _validate_resume(saved, requested, params)

    def test_replay_covers_all_real_ids_even_when_bankrupt_and_session_is_long(self):
        sessions = [
            EvaluationSession('a', (7,) * 1000, tuple(f'event-{i}' for i in range(1000))),
            EvaluationSession('b', (5,) * 501),
        ]
        _, partition = training_partition(sessions)
        kwargs = dict(use_real_data=True, real_numbers=sessions, partition=partition, max_spins=100,
                      episodes=10, initial_bankroll=1, unit_stake=1, seed=42, verbose=False)
        agent = Mock()
        agent.act.return_value = 0
        fixed = evaluation._evaluate_policy(agent, agent_name='fixed', **kwargs)
        baseline = evaluation.test_random_agent(**kwargs)
        evaluation._verify_pair(fixed, baseline)
        self.assertEqual(fixed['episodes'], 2)
        self.assertEqual(fixed['planned_spins'], 200 + 101)
        self.assertEqual(fixed['coverage'], 1)
        self.assertEqual(fixed['forced_passes'], 299)
        self.assertEqual(fixed['total_reward'], -2)
        self.assertEqual(fixed['total_stake'], 2)
        self.assertEqual(agent.act.call_count, 2)
        for call, session, row in zip(agent.act.call_args_list, sessions, fixed['episode_traces']):
            boundary = int(len(session.numbers) * .8)
            np.testing.assert_array_equal(call.args[0], session.numbers[boundary-20:boundary])
            self.assertEqual(row['outcomes'], list(session.numbers[boundary:]))
            self.assertEqual(row['spin_ids'], list(session.spin_ids[boundary:]))
            self.assertEqual(row['stop_reason'], 'bankrupt')
            self.assertEqual(row['actions'], [0] + [46] * (len(row['spin_ids']) - 1))
        self.assertEqual(baseline, evaluation.test_random_agent(**kwargs))
        json.dumps(baseline, allow_nan=False)
        baseline['episode_traces'][0]['spin_ids'].reverse()
        with self.assertRaisesRegex(ValueError, 'spin_ids'):
            evaluation._verify_pair(fixed, baseline)

    def test_replay_advances_history_only_after_action_and_stops_at_target(self):
        history = tuple(range(20))
        session = EvaluationSession('x', (0,) * 60 + history + (8, 7) + (1,) * 18)
        _, partition = training_partition([session])
        agent = Mock()
        agent.act.side_effect = [46, 7]
        result = evaluation._evaluate_policy(
            agent, agent_name='fixed', use_real_data=True, real_numbers=[session], partition=partition,
            max_spins=1, episodes=1, initial_bankroll=1990, unit_stake=1, seed=0, verbose=False)
        self.assertEqual(result['forced_passes'], 18)
        self.assertEqual(result['total_reward'], 35)
        self.assertEqual(result['episode_traces'][0]['stop_reason'], 'win_target')
        np.testing.assert_array_equal(agent.act.call_args_list[0].args[0], history)
        np.testing.assert_array_equal(agent.act.call_args_list[1].args[0], (*history[1:], 8))

    def test_simulated_candidates_share_only_outcomes_and_are_deterministic(self):
        kwargs = dict(episodes=3, max_spins=150, initial_bankroll=50, unit_stake=1, seed=42,
                      use_real_data=False, real_numbers=None, verbose=False, partition=None)
        agent = Mock()
        agent.act.return_value = 46
        result = evaluation._evaluate_policy(agent, agent_name='PASS', **kwargs)
        baseline = evaluation.test_random_agent(**kwargs)
        evaluation._verify_pair(result, baseline)
        self.assertEqual(baseline, evaluation.test_random_agent(**kwargs))
        self.assertIsNone(result['roi'])
        for episode, row in enumerate(baseline['episode_traces']):
            self.assertNotEqual(row['environment_seed'], row['policy_seed'])
            sequence = simulated_sequence(42, 'test', episode, 150)
            self.assertEqual(sequence, row['context'] + row['outcomes'])
            self.assertEqual(sequence_sha256(sequence), row['sequence_sha256'])
            self.assertNotEqual(simulated_sequence(42, 'train', episode, 150), sequence)

    @unittest.skipUnless(find_spec('gymnasium'), 'Gymnasium is unavailable')
    def test_simulated_tape_and_settlement_match_gym(self):
        from src.environment.roulette_env import RouletteEnv
        env = RouletteEnv(max_steps=50)
        row = evaluation.test_random_agent(episodes=1, max_spins=50, verbose=False)['episode_traces'][0]
        env.reset(seed=row['environment_seed'])
        self.assertEqual(env.history, row['context'])
        for action, actual in zip(row['actions'], row['outcomes'], strict=True):
            _, _, _, _, info = env.step(action)
            self.assertEqual(actual, info['winning_number'])
        self.assertEqual(info['bankroll'], env.initial_bankroll + row['net_profit'])

    @unittest.skipUnless(find_spec('torch') and find_spec('gymnasium'), 'ML profile required')
    def test_training_and_testing_use_reserved_partition(self):
        from train import train_agent
        from test import test_agent, test_random_agent

        sessions = [EvaluationSession('a', tuple(list(range(37)) * 2))]
        with tempfile.TemporaryDirectory() as folder:
            result = train_agent(episodes=1, max_spins=4, batch_size=4, save_dir=folder,
                                 real_numbers=sessions, use_real_data=True, device='cpu', verbose=False)
            evaluated = test_agent(model_path=result['model_path'], use_real_data=True, real_numbers=sessions,
                                   max_spins=15, device='cpu', verbose=False)
            self.assertEqual(evaluated['episodes'], 1)
            self.assertEqual(evaluated['avg_steps'], 15)
            random = test_random_agent(use_real_data=True, real_numbers=sessions, max_spins=15,
                                       partition=evaluated['partition'], verbose=False)
            self.assertEqual(random['episodes'], 1)
            evaluation._verify_pair(evaluated, random)
            self.assertEqual(random['episode_traces'][0]['outcomes'], list(sessions[0].numbers[59:]))
            json.dumps(evaluated, allow_nan=False)
            with self.assertRaises(FileNotFoundError):
                test_agent(model_path=str(Path(folder) / 'missing.pt'), verbose=False)

    @unittest.skipUnless(find_spec('torch') and find_spec('gymnasium'), 'ML profile required')
    def test_resume_rejects_controller_and_hyperparameter_changes_and_continues_stream(self):
        from train import train_agent

        with tempfile.TemporaryDirectory() as folder:
            options = dict(save_dir=folder, verbose=False, device='cpu', max_spins=4, batch_size=4)
            initial = train_agent(episodes=1, use_fuzzy_adaptive=True, **options)
            path = initial['model_path']
            self.assertEqual(initial['training_config']['hyperparameters']['epsilon_decay'], 1)
            with self.assertRaisesRegex(ValueError, 'fuzzy controller'):
                train_agent(episodes=1, resume_path=path, **options)
            with self.assertRaisesRegex(ValueError, 'configuration'):
                train_agent(episodes=1, resume_path=path, use_fuzzy_adaptive=True, gamma=.45, **options)
            resumed = train_agent(episodes=1, resume_path=path, use_fuzzy_adaptive=True, **options)
            full = train_agent(episodes=2, model_name='full', use_fuzzy_adaptive=True, **options)
            self.assertEqual(resumed['episode_traces'], full['episode_traces'])
            self.assertEqual(resumed['episode_traces'][1]['environment_seed'], episode_seed(42, 'train', 1))
            self.assertEqual(resumed['final_epsilon'], full['final_epsilon'])


if __name__ == '__main__':
    unittest.main()
