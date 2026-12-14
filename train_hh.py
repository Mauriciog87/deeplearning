#!/usr/bin/env python3
"""
Training script for Hyper-Heuristic Agent.

Based on: "A review of reinforcement learning based hyper-heuristics" (Li et al., 2024)

This script trains the HyperHeuristicAgent which uses Q-Learning at the meta-level
to select from multiple Low-Level Heuristics (betting strategies).
"""
from __future__ import annotations

import argparse
import os
import time
import copy
from typing import Optional, TYPE_CHECKING
import numpy as np

from compare_agents import AgentWrapper, replay_episode
from src.agents import HyperHeuristicAgent, DQNHyperHeuristic, LLHType
from src.agents.hyper_heuristic import observe_bias
from src.checkpoints import seed_everything
from src.episode_seeds import SEED_SCHEME, episode_seed

if TYPE_CHECKING:
    from src.utils import WheelBiasAnalyzer


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train Hyper-Heuristic Agent for Roulette',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Training parameters
    parser.add_argument('--episodes', type=int, default=1000,
                        help='Number of training episodes')
    parser.add_argument('--max-steps', type=int, default=500,
                        help='Maximum steps per episode')
    parser.add_argument('--eval-interval', type=int, default=100,
                        help='Episodes between evaluations')
    parser.add_argument('--save-interval', type=int, default=200,
                        help='Episodes between model saves')
    
    # Agent parameters
    parser.add_argument('--agent-type', type=str, default='qlearning',
                        choices=['qlearning', 'dqn'],
                        help='Type of hyper-heuristic agent')
    parser.add_argument('--lr', type=float, default=0.1,
                        help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.95,
                        help='Discount factor')
    parser.add_argument('--epsilon-start', type=float, default=1.0,
                        help='Initial exploration rate')
    parser.add_argument('--epsilon-end', type=float, default=0.05,
                        help='Final exploration rate')
    parser.add_argument('--epsilon-decay', type=float, default=0.995,
                        help='Epsilon decay rate per step')
    
    # Environment parameters
    parser.add_argument('--initial-bankroll', type=float, default=1000.0,
                        help='Starting bankroll')
    parser.add_argument('--base-bet', type=float, default=1.0,
                        help='Base bet amount')
    parser.add_argument('--use-near-miss', action='store_true',
                        help='Enable environment near-miss diagnostics. The HH input remains five features.')
    
    # Bias detection
    parser.add_argument('--enable-bias-detection', action='store_true',
                        help='Enable wheel bias detection')
    parser.add_argument('--bias-window', type=int, default=200,
                        help='Minimum observations before checking sequential evidence every 50 spins')
    
    # Output
    parser.add_argument('--output-dir', type=str, default='models',
                        help='Directory to save models')
    parser.add_argument('--model-name', type=str, default='hh_agent',
                        help='Base name for saved models')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--verbose', type=int, default=1,
                        help='Verbosity level (0=silent, 1=normal, 2=detailed)')
    
    parser.add_argument('--resume', type=str)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    return parser.parse_args()


def create_agent(args) -> HyperHeuristicAgent:
    """Create the hyper-heuristic agent based on arguments."""
    agent_kwargs = {
        'learning_rate': args.lr,
        'discount_factor': args.gamma,
        'epsilon_start': args.epsilon_start,
        'epsilon_end': args.epsilon_end,
        'epsilon_decay': args.epsilon_decay,
        'initial_bankroll': args.initial_bankroll,
        'base_bet': args.base_bet,
        'seed': episode_seed(args.seed, 'train', 0, 'agent'),
    }
    
    if args.agent_type == 'dqn':
        return DQNHyperHeuristic(**agent_kwargs, device=args.device)
    else:
        return HyperHeuristicAgent(**agent_kwargs)


def train_episode(
    agent: HyperHeuristicAgent,
    env,
    max_steps: int,
    bias_analyzer: Optional[WheelBiasAnalyzer] = None,
    seed: Optional[int] = None
) -> dict:
    """Train for one episode."""
    if max_steps < 1:
        raise ValueError('An episode requires at least one spin')
    env.reset(seed=seed)
    agent.reset_episode()
    
    episode_reward = 0.0
    episode_wins = 0
    episode_losses = 0
    llh_usage = {llh: 0 for llh in LLHType}
    
    for step in range(max_steps):
        action, bet_amount = agent.select_action(explore=True)
        
        # Track LLH usage
        if agent.current_llh:
            llh_usage[agent.current_llh] += 1
        
        # Execute action
        obs, reward, terminated, truncated, info = env.step(action, stake=bet_amount)
        
        # Get outcome (winning number)
        outcome = info['winning_number']
        
        # Update bias detector
        if bias_analyzer is not None:
            observe_bias(agent, bias_analyzer, outcome)
        
        # Update agent
        agent.update(outcome, action, reward, terminated=terminated, truncated=truncated)
        
        episode_reward += reward
        if reward > 0:
            episode_wins += 1
        elif reward < 0:
            episode_losses += 1
        
        # Check termination
        if terminated or truncated:
            break
        
        # Check bankruptcy
        if agent.bankroll <= 0:
            break
    
    return {
        'reward': episode_reward,
        'wins': episode_wins,
        'losses': episode_losses,
        'final_bankroll': agent.bankroll,
        'steps': step + 1,
        'llh_usage': llh_usage,
    }


def evaluate_agent(
    agent: HyperHeuristicAgent,
    env,
    num_episodes: int = 10,
    max_steps: int = 500,
    seed: int = 42,
) -> dict:
    """Validate on a fixed panel, isolated from training and final testing."""
    if num_episodes < 1:
        raise ValueError('Validation requires at least one episode')
    agent = copy.deepcopy(agent)
    env = copy.deepcopy(env)
    wrapper = AgentWrapper('HH', 'hh', agent, initial_bankroll=agent.initial_bankroll, base_bet=agent.base_bet)
    rows = [replay_episode([wrapper], env, max_steps, seed, 'validation', i)[0]
            for i in range(num_episodes)]
    final_bankrolls = [row['final_bankroll'] for row in rows]
    total_wins = sum(row['wins'] for row in rows)
    bets = total_wins + sum(row['losses'] for row in rows)
    return {
        'avg_reward': sum(row['reward'] for row in rows) / num_episodes,
        'avg_final_bankroll': np.mean(final_bankrolls),
        'std_final_bankroll': np.std(final_bankrolls),
        'win_rate': total_wins / bets if bets else None,
        'sequence_sha256': [row['sequence_sha256'] for row in rows],
    }


def print_llh_statistics(agent: HyperHeuristicAgent):
    """Print detailed LLH usage statistics."""
    print("\n📊 Low-Level Heuristic Statistics:")
    print("-" * 60)
    
    stats = agent.get_statistics()['llh_statistics']
    
    # Sort by usage
    sorted_llhs = sorted(stats.items(), key=lambda x: x[1]['uses'], reverse=True)
    
    for llh_name, llh_stats in sorted_llhs:
        print(f"  {llh_name:20s} | Uses: {llh_stats['uses']:5d} | "
              f"Avg Reward: {llh_stats['avg_reward']:+7.2f} | "
              f"Win Rate: {llh_stats['win_rate']*100:5.1f}%")


def prepare_training(args):
    """Validate the learning protocol before continuing at an episode boundary."""
    training_config = {'seed': args.seed, 'seed_scheme': SEED_SCHEME,
                       'selection': 'once_per_spin_v1', 'agent_type': args.agent_type,
                       'learning_rate': args.lr, 'discount_factor': args.gamma,
                       'epsilon_start': args.epsilon_start, 'epsilon_end': args.epsilon_end,
                       'epsilon_decay': args.epsilon_decay, 'max_steps': args.max_steps,
                       'initial_bankroll': args.initial_bankroll, 'base_bet': args.base_bet,
                       'near_miss': args.use_near_miss, 'data_source': 'simulated',
                       'bias_detection': args.enable_bias_detection, 'bias_window': args.bias_window}
    if args.enable_bias_detection:
        training_config['bias_monitor_method'] = 'dirichlet_mixture_multinomial_v1'
    if args.agent_type == 'dqn':
        seed_everything(episode_seed(args.seed, 'train', 0, 'agent') % (2 ** 32), args.device)
    elif args.device == 'cuda':
        raise ValueError('The tabular HH uses CPU only')
    agent = create_agent(args)
    if args.resume:
        agent = type(agent).load(args.resume, **({'device': args.device} if args.agent_type == 'dqn' else {}))
        if (agent.extra.get('training_config') != training_config
                or (agent.initial_bankroll, agent.base_bet, agent.lr, agent.gamma,
                    agent.epsilon_end, agent.epsilon_decay) != (
                    args.initial_bankroll, args.base_bet, args.lr, args.gamma,
                    args.epsilon_end, args.epsilon_decay)
                or agent._decision is not None):
            raise ValueError('Resume requires a matching training protocol and an episode boundary. '
                             'Retrain checkpoints from the previous selection or seed scheme.')
    agent.extra = dict(getattr(agent, 'extra', {}), training_config=training_config)
    
    # Create bias analyzer if enabled
    bias_analyzer = None
    if args.enable_bias_detection:
        from src.utils import WheelBiasAnalyzer
        bias_analyzer = WheelBiasAnalyzer(min_spins_for_analysis=args.bias_window,
                                          stream_id=f'hh-training:{args.seed}', descriptive_reports=False)
        if args.resume:
            if 'bias_monitor' not in agent.extra:
                raise ValueError('The checkpoint has no sequential bias monitor state')
            bias_analyzer = WheelBiasAnalyzer.from_state(agent.extra.pop('bias_monitor'))
            if (bias_analyzer.stream_id != f'hh-training:{args.seed}' or bias_analyzer.budget.alpha != .05
                    or bias_analyzer.budget.streams != (bias_analyzer.stream_id,)
                    or bias_analyzer.min_spins != args.bias_window or bias_analyzer.analysis_window is not None
                    or bias_analyzer.descriptive_reports or bias_analyzer.restart_index != 0
                    or bias_analyzer.total_spins != agent.total_steps):
                raise ValueError('The saved bias monitor does not match the training configuration')
    return agent, bias_analyzer


def save_training(agent, path, bias_analyzer):
    """Only materialize a monitor history when actually writing a checkpoint."""
    if bias_analyzer is not None:
        agent.extra['bias_monitor'] = bias_analyzer.to_state()
    try:
        agent.save(path)
    finally:
        if bias_analyzer is not None:
            agent.extra.pop('bias_monitor', None)


def main():
    from src.console import configure_console
    configure_console()
    args = parse_args()
    if min(args.episodes, args.max_steps, args.eval_interval, args.save_interval) < 1:
        raise ValueError('Episode, step and interval counts must be positive')
    from src.environment import RouletteEnv, RouletteEnvNearMissFlat
    env_class = RouletteEnvNearMissFlat if args.use_near_miss else RouletteEnv
    env = env_class(initial_bankroll=args.initial_bankroll, bet_size=args.base_bet, max_steps=args.max_steps)
    agent, bias_analyzer = prepare_training(args)
    os.makedirs(args.output_dir, exist_ok=True)
    suffix = 'pt' if args.agent_type == 'dqn' else 'json'
    
    print("=" * 70)
    print("🎰 Hyper-Heuristic Agent Training")
    print("=" * 70)
    print(f"  Agent Type:      {args.agent_type.upper()}")
    print(f"  Episodes:        {args.episodes}")
    print(f"  Max Steps:       {args.max_steps}")
    print(f"  Learning Rate:   {args.lr}")
    print(f"  Discount Factor: {args.gamma}")
    print(f"  Initial ε:       {args.epsilon_start}")
    print(f"  Final ε:         {args.epsilon_end}")
    print(f"  Bankroll:        ${args.initial_bankroll:.2f}")
    print(f"  Base Bet:        ${args.base_bet:.2f}")
    print(f"  Bias Detection:  {'Enabled' if args.enable_bias_detection else 'Disabled'}")
    print(f"  Near-Miss Env:   {'Yes' if args.use_near_miss else 'No'}")
    print("=" * 70)
    
    # Training metrics
    all_rewards = []
    all_bankrolls = []
    best_eval_reward = agent.extra.get('best_eval_reward', float('-inf'))
    
    start_time = time.time()
    
    start_episode = agent.total_episodes
    for episode in range(start_episode + 1, start_episode + args.episodes + 1):
        # Train one episode
        result = train_episode(agent, env, args.max_steps, bias_analyzer,
                               seed=episode_seed(args.seed, 'train', episode - 1))
        
        all_rewards.append(result['reward'])
        all_bankrolls.append(result['final_bankroll'])
        
        # Logging
        if args.verbose >= 1 and episode % 10 == 0:
            recent_rewards = all_rewards[-100:]
            recent_bankrolls = all_bankrolls[-100:]
            
            print(f"Episode {episode:5d} | "
                  f"Reward: {result['reward']:+8.2f} | "
                  f"Bankroll: ${result['final_bankroll']:8.2f} | "
                  f"ε: {agent.epsilon:.3f} | "
                  f"Avg(100): {np.mean(recent_rewards):+7.2f} | "
                  f"Best LLH: {max(result['llh_usage'], key=result['llh_usage'].get).name}")
        
        # Evaluation
        if episode % args.eval_interval == 0:
            eval_result = evaluate_agent(agent, env, num_episodes=20, max_steps=args.max_steps, seed=args.seed)
            
            print(f"\n📈 Evaluation at Episode {episode}:")
            print(f"   Avg Reward:      {eval_result['avg_reward']:+.2f}")
            print(f"   Avg Bankroll:    ${eval_result['avg_final_bankroll']:.2f} (±{eval_result['std_final_bankroll']:.2f})")
            win_rate = eval_result['win_rate']
            print("   Win Rate:        " + (f"{win_rate:.1%}" if win_rate is not None else "N/A"))
            print(f"   Q-Table Size:    {len(agent.q_table)} states")
            
            if args.verbose >= 2:
                print_llh_statistics(agent)
            
            print()
            
            # Save best model
            if eval_result['avg_reward'] > best_eval_reward:
                best_eval_reward = eval_result['avg_reward']
                agent.extra['best_eval_reward'] = best_eval_reward
                best_path = os.path.join(args.output_dir, f'{args.model_name}_best.{suffix}')
                save_training(agent, best_path, bias_analyzer)
                print(f"   💾 New best model saved: {best_path}")
        
        # Periodic save
        if episode % args.save_interval == 0:
            checkpoint_path = os.path.join(args.output_dir, f'{args.model_name}_ep{episode}.{suffix}')
            save_training(agent, checkpoint_path, bias_analyzer)
            if args.verbose >= 1:
                print(f"   💾 Checkpoint saved: {checkpoint_path}")
    
    # Training complete
    elapsed_time = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("🏁 Training Complete!")
    print("=" * 70)
    print(f"  Total Time:       {elapsed_time/60:.1f} minutes")
    print(f"  Total Episodes:   {args.episodes}")
    print(f"  Total Steps:      {agent.total_steps}")
    print(f"  Final ε:          {agent.epsilon:.4f}")
    print(f"  Q-Table States:   {len(agent.q_table)}")
    
    # Final statistics
    stats = agent.get_statistics()
    print(f"\n  Overall Win Rate: {stats['win_rate']*100:.1f}%")
    print(f"  Total Wins:       {stats['wins']}")
    print(f"  Total Losses:     {stats['losses']}")
    
    print_llh_statistics(agent)
    
    # Save final model
    final_path = os.path.join(args.output_dir, f'{args.model_name}_final.{suffix}')
    save_training(agent, final_path, bias_analyzer)
    print(f"\n💾 Final model saved: {final_path}")
    
    # The neural selector has no tabular Q values to display.
    if args.agent_type == 'dqn':
        return

    # Show best LLH for different states
    print("\n🎯 Best LLH by State:")
    print("-" * 60)
    
    from src.agents.hyper_heuristic import HHState
    
    test_states = [
        HHState(bankroll_level=0, trend=-1, volatility=1, recent_llh_performance=0, bias_detected=0),
        HHState(bankroll_level=1, trend=0, volatility=0, recent_llh_performance=1, bias_detected=0),
        HHState(bankroll_level=2, trend=1, volatility=0, recent_llh_performance=2, bias_detected=0),
        HHState(bankroll_level=1, trend=-1, volatility=1, recent_llh_performance=0, bias_detected=1),
    ]
    
    state_names = [
        "Low bankroll, losing, high volatility",
        "Medium bankroll, neutral, stable",
        "High bankroll, winning, stable",
        "Medium bankroll, losing, bias detected",
    ]
    
    for state, name in zip(test_states, state_names):
        best_llh = agent.get_best_llh_for_state(state)
        q_values = agent.q_table[state.to_tuple()]
        best_q = q_values[best_llh]
        print(f"  {name:45s} → {best_llh.name} (Q={best_q:.2f})")
    
    print("\n" + "=" * 70)


if __name__ == '__main__':
    main()
