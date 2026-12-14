"""Evaluate a DQN policy and an optional matched random baseline.

Real sessions use their entire chronological holdout. In simulation, --max-spins
sets the outcome horizon. A policy reaching its terminal balance is assigned
PASS for the remainder of the same session without replenishing its bankroll.
"""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import file_digest
import json
import os

import numpy as np

from src.datasets import held_out_segments
from src.episode_seeds import SEED_SCHEME, episode_seed, sequence_sha256, simulated_sequence
from src.settlement import settle_action, validate_stake


_HISTORY_SIZE = 20
_WIN_TARGET = 2000.0  # Matches RouletteEnv's default termination threshold.


def _evaluation_sequences(episodes, use_real_data, real_numbers, partition, max_spins, seed):
    """Yield one immutable order of context, spin IDs and results per evaluation episode."""
    if use_real_data:
        if not real_numbers or partition is None:
            raise ValueError('Real evaluation requires observations and the checkpoint holdout')
        segments = held_out_segments(real_numbers, partition, _HISTORY_SIZE)
        for split, sequence in zip(partition['partitions'], segments):
            yield split['session_id'], list(split['test_spin_ids']), sequence
    else:
        if episodes < 1:
            raise ValueError('Simulation requires at least one episode')
        for episode in range(episodes):
            sequence = simulated_sequence(seed, 'test', episode, max_spins, _HISTORY_SIZE)
            ids = [str(i) for i in range(_HISTORY_SIZE, len(sequence))]
            yield f'simulated-{episode}', ids, sequence


def _evaluate_policy(agent, *, agent_name, episodes, use_real_data, real_numbers, partition,
                     max_spins, initial_bankroll, unit_stake, seed, verbose,
                     show_episode=False, use_flat_env=False):
    """Score actions against a fixed outcome tape. A None policy samples legal actions."""
    validate_stake(unit_stake, initial_bankroll)
    if unit_stake == 0:
        raise ValueError('Unit stake must be positive')
    traces = []
    action_counts = Counter()
    sample_rewards, sample_bankrolls, sample_actions = [], [], []
    sequences = _evaluation_sequences(episodes, use_real_data, real_numbers, partition, max_spins, seed)
    for episode, (session_id, ids, sequence) in enumerate(sequences):
        policy_seed = episode_seed(seed, 'test', episode, 'policy')
        rng = np.random.default_rng(policy_seed)
        balance = initial_bankroll
        total_stake = 0.0
        actions = []
        observed = []
        stop_reason = None
        forced_passes = 0
        for index in range(_HISTORY_SIZE, len(sequence)):
            if stop_reason:
                action = 46
                forced_passes += 1
            else:
                mask = np.ones(47, dtype=np.int32)
                if balance < unit_stake:
                    mask[:46] = 0
                if agent is None:
                    action = int(rng.choice(np.flatnonzero(mask)))
                else:
                    # Reproduce the training observation, with the current outcome withheld.
                    history = np.asarray(sequence[index - _HISTORY_SIZE:index],
                                         dtype=np.int64 if use_flat_env else np.int32)
                    gain = np.float32(balance / initial_bankroll)
                    action = agent.act(history, gain, training=False, action_mask=mask)

            outcome = sequence[index]
            result = settle_action(outcome, action, unit_stake, balance)
            balance = result.balance_after
            total_stake += result.total_stake
            actions.append(int(action))
            observed.append(outcome)
            action_counts[int(action)] += 1
            if balance <= 0:
                stop_reason = 'bankrupt'
            elif balance >= _WIN_TARGET:
                stop_reason = 'win_target'
            if episode == 0 and show_episode:
                sample_rewards.append(result.net_profit)
                sample_bankrolls.append(balance)
                sample_actions.append('PASS' if action == 46 else str(action))
        if len(observed) != len(ids):
            raise RuntimeError('Recorded outcomes do not cover the planned sequence')
        traces.append({
            'episode': episode, 'session_id': session_id,
            'environment_seed': None if use_real_data else episode_seed(seed, 'test', episode),
            'policy_seed': policy_seed if agent is None else None,
            'sequence_sha256': sequence_sha256(sequence),
            'context': sequence[:_HISTORY_SIZE], 'spin_ids': ids, 'outcomes': observed, 'actions': actions,
            'planned_spins': len(ids), 'evaluated_spins': len(observed), 'forced_passes': forced_passes,
            'stop_reason': stop_reason, 'total_stake': total_stake, 'net_profit': balance - initial_bankroll,
        })

    episodes = len(traces)
    rewards = [row['net_profit'] for row in traces]
    wins = sum(value > 0 for value in rewards)
    losses = sum(value < 0 for value in rewards)
    planned = sum(row['planned_spins'] for row in traces)
    evaluated = sum(row['evaluated_spins'] for row in traces)
    forced = sum(row['forced_passes'] for row in traces)
    stake = sum(row['total_stake'] for row in traces)
    profit = sum(rewards)
    results = {
        'partition': partition if use_real_data else None,
        'seed_scheme': SEED_SCHEME, 'seed': seed, 'phase': 'test',
        'data_source': 'real' if use_real_data else 'simulated',
        'agent_name': agent_name, 'episodes': episodes, 'episode_traces': traces,
        'unit_stake': unit_stake, 'initial_bankroll': initial_bankroll, 'win_target': _WIN_TARGET,
        'planned_spins': planned, 'evaluated_spins': evaluated, 'coverage': evaluated / planned,
        'forced_passes': forced, 'policy_decisions': evaluated - forced,
        'total_stake': stake, 'roi': profit / stake if stake else None, 'profit_per_spin': profit / evaluated,
        'total_reward': profit, 'avg_reward': float(np.mean(rewards)), 'std_reward': float(np.std(rewards)),
        'max_reward': max(rewards), 'min_reward': min(rewards), 'median_reward': float(np.median(rewards)),
        'win_rate': wins / episodes, 'loss_rate': losses / episodes, 'draw_rate': (episodes-wins-losses) / episodes,
        'avg_steps': evaluated / episodes, 'wins': wins, 'losses': losses, 'draws': episodes - wins - losses,
        'action_distribution': dict(action_counts.most_common()),
    }
    if verbose:
        print(f"{agent_name} | {results['data_source']} | {episodes} episodes")
        print(f"   Coverage {evaluated}/{planned} | {forced} terminal PASS actions | stake {stake:g}")
        print(f"   Net reward {profit:.2f} | mean per episode {results['avg_reward']:.2f} | "
              f"profitable episodes {wins}/{episodes}")
        print(f"   Top actions {action_counts.most_common(10)}")
    if show_episode and sample_rewards:
        from src.utils.visualization import plot_episode_details
        plot_episode_details(sample_rewards, sample_bankrolls, sample_actions,
                             title=f"Sample Episode: {agent_name}", show=True)
    return results


def test_agent(
    episodes: int = 100,
    model_path: str = None,
    verbose: bool = True,
    use_real_data: bool = False,
    real_numbers: list = None,
    max_spins: int = 100,
    initial_bankroll: float = 1000.0,
    use_flat_env: bool = False,
    show_episode: bool = False,
    agent_name: str = "Trained Agent",
    seed: int = 42,
    device: str = "auto"
) -> dict:
    """Score a trained model on simulated results or its original chronological holdout."""
    if not model_path or not os.path.isfile(model_path):
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    from src.agents.dqn_agent import DQNAgent
    from src.checkpoints import seed_everything

    device = seed_everything(episode_seed(seed, 'test', 0, 'agent') % 2**32, device)
    agent = DQNAgent(device=device)
    with open(model_path, 'rb') as stream:
        checkpoint_hash = file_digest(stream, 'sha256').hexdigest()
    checkpoint = agent.load(model_path)
    if agent.history_size != _HISTORY_SIZE or agent.action_size != 47:
        raise ValueError('Model must use a 20-spin history and 47 actions')
    config = checkpoint.get('training_config', {})
    if use_real_data and config.get('data_source') != 'real':
        raise ValueError('Checkpoint has no reserved real-data test partition')
    results = _evaluate_policy(
        agent, agent_name=agent_name, episodes=episodes, use_real_data=use_real_data,
        real_numbers=real_numbers, partition=config.get('partition'), max_spins=max_spins,
        initial_bankroll=initial_bankroll, unit_stake=config.get('unit_stake', 1.0), seed=seed,
        verbose=verbose, show_episode=show_episode, use_flat_env=use_flat_env)
    results.update(checkpoint_sha256=checkpoint_hash, device=device)
    return results


def test_random_agent(
    episodes: int = 100,
    use_real_data: bool = False,
    real_numbers: list = None,
    max_spins: int = 100,
    initial_bankroll: float = 1000.0,
    verbose: bool = True,
    seed: int = 42,
    partition=None,
    unit_stake: float = 1.0
) -> dict:
    """Sample legal random actions independently of the outcome stream."""
    return _evaluate_policy(
        None, agent_name='Random Agent', episodes=episodes, use_real_data=use_real_data,
        real_numbers=real_numbers, partition=partition, max_spins=max_spins,
        initial_bankroll=initial_bankroll, unit_stake=unit_stake, seed=seed, verbose=verbose)


def _verify_pair(trained, baseline):
    """Fail closed if candidates did not see identical sessions, outcomes and stakes."""
    for key in ('data_source', 'initial_bankroll', 'unit_stake', 'episodes', 'evaluated_spins'):
        if trained[key] != baseline[key]:
            raise ValueError(f'Cannot compare agents with different {key}')
    for left, right in zip(trained['episode_traces'], baseline['episode_traces'], strict=True):
        for key in ('session_id', 'spin_ids', 'sequence_sha256', 'outcomes'):
            if left[key] != right[key]:
                raise ValueError(f'Unmatched {key} in policy comparison')


def analyze_real_data(session_id=None):
    """Analyze each recorded session independently, including short-session diagnostics."""
    from src.database import RouletteRepository
    from src.utils.analysis import full_analysis

    sessions = RouletteRepository().get_evaluation_sessions(session_id)
    if not sessions:
        print("No real data in database")
        return
    for session in sessions:
        print(f"Session {session.session_id} | {len(session.numbers)} spins")
        analysis = full_analysis(list(session.numbers))
        if 'error' in analysis:
            print(analysis['error'])
            continue
        print(f"Unique numbers seen: {analysis['unique_numbers_seen']}")
        for color in ('red', 'black', 'green'):
            print(f"  {color}: {analysis['colors'][color + '_pct']:.1f}%")
        chi = analysis['chi_square']
        print(f"  Chi-square: {chi['chi_square']:.2f} | p={chi['p_value']:.5g} | {chi['method']}")
        print('  Uniformity not rejected at 5%' if chi['is_uniform_95'] else '  Uniformity rejected at 5%')
        print(f"Most common: {analysis['most_common']}")
        print(f"Least common: {analysis['least_common']}")
        print(f"Streaks: {analysis['streaks']}")


def main():
    from src.console import configure_console
    configure_console()
    parser = argparse.ArgumentParser(
        description="Test RL Roulette agent",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--episodes", "-e",
        type=int,
        default=100,
        help="Simulation episodes. Real data uses all checkpoint sessions"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="models/roulette_agent.pt",
        help="Path to saved model"
    )
    parser.add_argument(
        "--use-real-data",
        action="store_true",
        help="Use real data from database"
    )
    parser.add_argument(
        "--session-id",
        type=int,
        default=None,
        help="Specific session ID to load"
    )
    parser.add_argument(
        "--compare-random",
        action="store_true",
        help="Compare against random agent"
    )
    parser.add_argument(
        "--analyze-data",
        action="store_true",
        help="Analyze real data statistics"
    )
    parser.add_argument(
        "--show-episode",
        action="store_true",
        help="Show sample episode plot"
    )
    parser.add_argument(
        "--max-spins",
        type=int,
        default=100,
        help="Simulated horizon. Real data always replays the full holdout"
    )
    parser.add_argument(
        "--initial-bankroll",
        type=float,
        default=1000.0,
        help="Starting bankroll"
    )
    parser.add_argument(
        "--flat-env",
        action="store_true",
        help="Use flattened observation space"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress output"
    )
    
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--output', help='Write matched episode traces and metrics to a JSON file')
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("🎰 RL Roulette - Testing")
    print("="*60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Analyze real data if requested
    if args.analyze_data:
        analyze_real_data(args.session_id)
        return
    
    # Load real data if requested
    real_numbers = None
    if args.use_real_data:
        from train import get_real_data
        real_numbers = get_real_data(args.session_id)
        print(f"Loaded {len(real_numbers)} real sessions")
    
    all_results = {}
    
    # Test trained agent
    results = test_agent(
        episodes=args.episodes,
        model_path=args.model,
        verbose=not args.quiet,
        use_real_data=args.use_real_data,
        real_numbers=real_numbers,
        max_spins=args.max_spins,
        initial_bankroll=args.initial_bankroll,
        use_flat_env=args.flat_env,
        show_episode=args.show_episode,
        agent_name="Trained Agent", seed=args.seed, device=args.device
    )
    all_results['trained'] = results
    
    # Compare with random agent if requested
    if args.compare_random:
        random_results = test_random_agent(
            episodes=args.episodes,
            use_real_data=args.use_real_data,
            real_numbers=real_numbers,
            max_spins=args.max_spins,
            initial_bankroll=args.initial_bankroll,
            verbose=not args.quiet, seed=args.seed,
            partition=results.get('partition'), unit_stake=results['unit_stake']
        )
        _verify_pair(results, random_results)
        all_results['random'] = random_results
        
        # Print comparison
        print("\n" + "="*60)
        print("📊 Comparison: Trained vs Random")
        print("="*60)
        print(f"\n{'Agent':<20} {'Total $':>12} {'Avg $':>12} {'Win Rate':>12}")
        print("-" * 58)
        
        for key, r in all_results.items():
            print(f"{r['agent_name']:<20} ${r['total_reward']:>10,.0f} ${r['avg_reward']:>10,.0f} {r['win_rate']*100:>10.1f}%")
        

        delta = results['avg_reward'] - random_results['avg_reward']
        print(f"Observed paired mean difference: {delta:+.2f} per episode")
        print("No evidence of future advantage is inferred from this difference.")

    if args.output:
        from src.database.models import DEFAULT_DB_PATH
        from src.output_files import atomic_text_output
        with atomic_text_output(args.output, protected=[DEFAULT_DB_PATH, args.model], suffix='.json') as stream:
            json.dump(all_results, stream, indent=2, allow_nan=False)
        print(f"Evaluation written to {args.output}")

    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
