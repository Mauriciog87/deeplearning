"""HH regression checks for decision state, reproducibility and evaluation."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from compare_agents import AgentWrapper, replay_episode
from src.agents.hyper_heuristic import DQNHyperHeuristic, FlatBettingLLH, HyperHeuristicAgent, LLHType
from src.episode_seeds import episode_seed, sequence_sha256, simulated_sequence
from src.settlement import settle_action
from test_hh import format_win_rate
from train_hh import evaluate_agent, parse_args, prepare_training, save_training, train_episode


class ReplayFixture:
    """Only the environment protocol used by the runners. Settlement is production code."""
    history_size = 20

    def __init__(self, bankroll=1000):
        self.initial = bankroll
        self.resets = []

    def set_real_data(self, numbers):
        self.data = list(numbers)

    def reset(self, seed):
        self.resets.append(seed)
        self.balance = self.initial
        self.index = self.history_size
        return {'history': self.data[:self.index]}, {}

    def get_action_mask(self):
        return np.array([self.balance >= 1] * 46 + [True])

    def step(self, action, *, stake):
        outcome = self.data[self.index]
        self.index += 1
        result = settle_action(outcome, action, stake, self.balance)
        self.balance = result.balance_after
        return {}, result.net_profit, self.balance == 0, self.index == len(self.data), {
            'winning_number': outcome, 'total_stake': result.total_stake
        }


class HyperHeuristicChanges(unittest.TestCase):
    def test_terminal_reward_goes_to_decision_state_even_when_heuristic_changes(self):
        agent = HyperHeuristicAgent(seed=1, learning_rate=1, discount_factor=0)
        previous = LLHType.MARTINGALE
        selected = LLHType.FLAT_BETTING
        agent.current_llh = previous
        agent.llh_states[previous].total_uses = 1
        agent.llh_states[previous].total_reward = 35
        key = agent._compute_hh_state().to_tuple()
        agent.q_table[key][selected] = 3
        self.assertEqual(agent.select_llh(explore=False), selected)
        action, stake = agent.select_action(explore=False)
        wrong_key = agent._compute_hh_state().to_tuple()
        self.assertNotEqual(key, wrong_key)
        self.assertEqual(agent.current_hh_state.to_tuple(), key)
        agent.update((action + 1) % 37, action, -stake, terminated=True)
        self.assertEqual(agent.q_table[key][selected], -1)
        self.assertNotIn(wrong_key, agent.q_table)

    def test_one_selection_per_outcome_including_auto_and_explicit_calls(self):
        agent = HyperHeuristicAgent(seed=2)
        for index in range(15):
            if index % 2 == 0:
                agent.select_llh()
            action, stake = agent.select_action()
            self.assertEqual((action, stake), agent.select_action())
            self.assertEqual(agent.current_llh, agent.select_llh())
            agent.update(5, action, -stake)
            self.assertEqual(len(agent.llh_selection_history), index + 1)

    def test_pending_decision_survives_checkpoint(self):
        agent = HyperHeuristicAgent(seed=3)
        action, stake = agent.select_action()
        with TemporaryDirectory() as folder:
            model = Path(folder) / 'pending.json'
            agent.save(model)
            restored = HyperHeuristicAgent.load(model)
        self.assertEqual((action, stake), restored.select_action())
        restored.update(0, action, -stake)
        agent.update(0, action, -stake)
        self.assertEqual(agent.q_table, restored.q_table)
        self.assertEqual(agent.select_action(), restored.select_action())

    @unittest.skipUnless(find_spec('torch'), 'ML profile required')
    def test_neural_replay_uses_original_state_and_heuristic(self):
        agent = DQNHyperHeuristic(seed=1, device='cpu')
        agent.current_llh = LLHType.MARTINGALE
        previous = agent.llh_states[agent.current_llh]
        previous.total_uses, previous.total_reward = 1, 35
        with patch.object(agent, '_choose_llh', return_value=LLHType.FLAT_BETTING):
            key = agent._compute_hh_state().to_tuple()
            action, stake = agent.select_action()
        agent.update(4, action, -stake, terminated=True)
        old_state, strategy, _, _, done = agent.replay_buffer[-1]
        self.assertTrue(done)
        self.assertEqual(old_state.to_tuple(), key)
        self.assertEqual(list(LLHType)[strategy], LLHType.FLAT_BETTING)

    def test_shared_replay_includes_pass_after_early_bankruptcy(self):
        env = ReplayFixture(bankroll=1)
        agent = HyperHeuristicAgent(initial_bankroll=1, seed=1)
        agent.q_table[agent._compute_hh_state().to_tuple()][LLHType.FLAT_BETTING] = 1
        before = {key: row.copy() for key, row in agent.q_table.items()}
        candidates = [AgentWrapper('HH', 'hh', agent, initial_bankroll=1),
                      AgentWrapper('Random', 'random', initial_bankroll=1),
                      AgentWrapper('PASS', 'pass', initial_bankroll=1)]
        with patch.object(FlatBettingLLH, 'select_action', return_value=0):
            results = replay_episode(candidates, env, 100, 42, 'test', 0)
        seq = simulated_sequence(42, 'test', 0, 100)
        self.assertNotEqual(seq[20], 0)
        self.assertEqual({row['sequence_sha256'] for row in results}, {sequence_sha256(seq)})
        self.assertEqual({row['evaluated_steps'] for row in results}, {100})
        self.assertEqual(env.resets, [episode_seed(42, 'test', 0)] * 3)
        self.assertNotEqual(results[1]['policy_seed'], env.resets[0])
        self.assertEqual(results[0]['post_terminal_passes'], 99)
        self.assertEqual(results[0]['total_stake'], 1)
        self.assertEqual(results[0]['final_bankroll'], 0)
        self.assertEqual(results[2]['steps'], 100)
        self.assertEqual(results[2]['total_stake'], 0)
        self.assertEqual(format_win_rate(0, 0), 'N/A')
        self.assertEqual(agent.q_table, before)

    def test_validation_is_frozen_and_disjoint_from_training_and_test(self):
        env = ReplayFixture()
        agent = HyperHeuristicAgent(seed=1)
        # The recent-performance feature is initially 0, then 1 after a zero reward.
        for performance in (0, 1):
            agent.q_table[(1, 0, 0, performance, 0)][LLHType.PASS_ACTION] = 1
        result = evaluate_agent(agent, env, num_episodes=2, max_steps=25, seed=17)
        self.assertEqual(result, evaluate_agent(agent, env, num_episodes=2, max_steps=25, seed=17))
        self.assertIsNone(result['win_rate'])
        self.assertEqual(agent.total_steps, 0)
        self.assertEqual(env.resets, [])
        for phase in ('train', 'test'):
            for i in range(2):
                self.assertNotIn(sequence_sha256(simulated_sequence(17, phase, i, 25)),
                                 result['sequence_sha256'])

    def test_bias_signal_checks_minimum_without_descriptive_reports(self):
        agent = HyperHeuristicAgent(seed=7)
        analyzer = MagicMock(total_spins=0, min_spins=100)
        analyzer.add_spin.side_effect = lambda _: setattr(analyzer, 'total_spins', analyzer.total_spins + 1)
        analyzer.sequential_evidence.return_value = {'rejected': True}
        env = ReplayFixture()
        env.set_real_data([7] * 120)
        train_episode(agent, env, 100, analyzer, seed=1)
        self.assertEqual(len(agent.llh_selection_history), 100)
        self.assertTrue(agent.bias_detected)
        analyzer.get_report.assert_not_called()
        analyzer.sequential_evidence.assert_called_once()
        analyzer.to_state.assert_not_called()

    def test_tabular_resume_validates_parameters_and_preserves_next_episode(self):
        with patch('sys.argv', ['train_hh.py', '--episodes', '1', '--max-steps', '20']):
            args = parse_args()
        agent, _ = prepare_training(args)
        env = ReplayFixture()
        env.set_real_data(simulated_sequence(args.seed, 'train', 0, 20))
        train_episode(agent, env, 20, seed=episode_seed(args.seed, 'train', 0))
        with TemporaryDirectory() as folder:
            args.resume = str(Path(folder) / 'agent.json')
            save_training(agent, args.resume, None)
            resumed, _ = prepare_training(args)
            args.lr = 0.5
            with self.assertRaisesRegex(ValueError, 'matching training protocol'):
                prepare_training(args)
        self.assertEqual(resumed.total_episodes, 1)
        env.set_real_data(simulated_sequence(args.seed, 'train', 1, 20))
        seed = episode_seed(args.seed, 'train', 1)
        self.assertEqual(train_episode(agent, env, 20, seed=seed), train_episode(resumed, env, 20, seed=seed))
        self.assertEqual(agent.q_table, resumed.q_table)

    def test_bias_resume_round_trip_rejects_monitor_with_missing_spins(self):
        with patch('sys.argv', ['train_hh.py', '--enable-bias-detection', '--bias-window', '50']):
            args = parse_args()
        agent, analyzer = prepare_training(args)
        self.assertFalse(analyzer.descriptive_reports)
        env = ReplayFixture()
        env.set_real_data([7] * 120)
        with patch('src.utils.bias_detection.generate_bias_report', side_effect=AssertionError):
            train_episode(agent, env, 100, analyzer, seed=episode_seed(args.seed, 'train', 0))
            with TemporaryDirectory() as folder:
                args.resume = str(Path(folder) / 'agent.json')
                save_training(agent, args.resume, analyzer)
                self.assertNotIn('bias_monitor', agent.extra)
                restored, monitor = prepare_training(args)
                self.assertEqual(monitor.to_state(), analyzer.to_state())
                self.assertEqual(restored.total_steps, monitor.total_spins)
                restored.total_steps += 1
                save_training(restored, args.resume, monitor)
                with self.assertRaisesRegex(ValueError, 'saved bias monitor'):
                    prepare_training(args)

    @unittest.skipUnless(find_spec('gymnasium'), 'Gymnasium required')
    def test_real_environment_replays_full_context_and_outcomes(self):
        from src.environment import RouletteEnv, RouletteEnvNearMissFlat
        for env_type in (RouletteEnv, RouletteEnvNearMissFlat):
            env = env_type(bet_size=1, max_steps=25)
            rows = replay_episode([AgentWrapper('PASS', 'pass'), AgentWrapper('Random', 'random')],
                                  env, 25, 42, 'test', 0)
            self.assertEqual(rows[0]['sequence_sha256'], rows[1]['sequence_sha256'])
            self.assertEqual(env.history, simulated_sequence(42, 'test', 0, 25))


if __name__ == '__main__':
    unittest.main()
