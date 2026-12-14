#!/usr/bin/env python3
"""
Evaluation script for Hyper-Heuristic Agent.

Tests a trained HH agent and provides detailed performance analysis.
"""
import argparse
import os
import numpy as np
from collections import defaultdict

from compare_agents import AgentWrapper, replay_episode, run_episode as run_candidate
from src.agents import HyperHeuristicAgent, DQNHyperHeuristic
from src.episode_seeds import episode_seed


def parse_args():
    parser = argparse.ArgumentParser(
        description='Test Hyper-Heuristic Agent',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--model', type=str, default='models/hh_agent_final.json',
                        help='Path to trained model')
    parser.add_argument('--episodes', type=int, default=100,
                        help='Number of test episodes')
    parser.add_argument('--max-steps', type=int, default=500,
                        help='Maximum steps per episode')
    parser.add_argument('--initial-bankroll', type=float, default=1000.0,
                        help='Starting bankroll')
    parser.add_argument('--base-bet', type=float, default=1.0,
                        help='Base bet amount')
    parser.add_argument('--use-near-miss', action='store_true',
                        help='Enable near-miss diagnostics. The HH input remains five features.')
    parser.add_argument('--compare-random', action='store_true',
                        help='Compare with random agent')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--verbose', type=int, default=1,
                        help='Verbosity level')
    
    return parser.parse_args()


def run_episode(agent, env, max_steps, explore=False, seed=42):
    """Run a standalone episode with a supplied environment seed."""
    wrapper = AgentWrapper('HH', 'hh', agent, initial_bankroll=agent.initial_bankroll,
                           base_bet=agent.base_bet, explore=explore)
    return run_candidate(wrapper, env, max_steps, seed, policy_seed=episode_seed(seed, 'test', 0, 'policy'))


def run_random_episode(env, max_steps, initial_bankroll, base_bet, seed=42):
    """Use a separate stream for random actions even in standalone comparisons."""
    wrapper = AgentWrapper('Random', 'random', initial_bankroll=initial_bankroll, base_bet=base_bet)
    return run_candidate(wrapper, env, max_steps, seed, policy_seed=episode_seed(seed, 'test', 0, 'policy'))


def format_win_rate(wins, losses):
    return f'{wins / (wins + losses):.1%}' if wins + losses else 'N/A'


def print_coverage(rows):
    total = sum(row['evaluated_steps'] for row in rows)
    passive = sum(row['post_terminal_passes'] for row in rows)
    stake = sum(row['total_stake'] for row in rows)
    print(f"  Active spins:     {total - passive}/{total} ({passive} post-terminal PASS)")
    print(f"  Total staked:     {stake:.2f}")


def print_llh_analysis(all_results):
    """Print detailed LLH usage analysis."""
    print("\n📊 LLH Usage Analysis Across All Episodes:")
    print("-" * 70)
    
    total_usage = defaultdict(int)
    total_rewards = defaultdict(float)
    
    for result in all_results:
        for llh, count in result['llh_usage'].items():
            total_usage[llh] += count
        for llh, reward in result['llh_rewards'].items():
            total_rewards[llh] += reward
    
    sorted_llhs = sorted(total_usage.items(), key=lambda x: x[1], reverse=True)
    
    for llh, count in sorted_llhs:
        avg_reward = total_rewards[llh] / max(1, count)
        total_reward = total_rewards[llh]
        pct = count / sum(total_usage.values()) * 100
        print(f"  {llh.name:20s} | Uses: {count:6d} ({pct:5.1f}%) | "
              f"Total Reward: {total_reward:+10.2f} | Avg: {avg_reward:+7.2f}")


def main():
    from src.console import configure_console
    configure_console()
    args = parse_args()
    
    if args.episodes < 1 or args.max_steps < 1:
        raise ValueError('Episode and step counts must be positive')
    
    # Load agent
    if not os.path.exists(args.model):
        print(f"Error: Model not found at {args.model}")
        print("Please train an agent first with: python train_hh.py")
        return
    
    agent_class = DQNHyperHeuristic if args.model.endswith('.pt') else HyperHeuristicAgent
    agent = agent_class.load(
        args.model,
        initial_bankroll=args.initial_bankroll,
        base_bet=args.base_bet
    )
    agent.initial_bankroll = args.initial_bankroll
    agent.base_bet = args.base_bet
    
    from src.environment import RouletteEnv, RouletteEnvNearMissFlat
    if args.use_near_miss:
        env = RouletteEnvNearMissFlat(initial_bankroll=args.initial_bankroll, bet_size=args.base_bet, max_steps=args.max_steps)
    else:
        env = RouletteEnv(initial_bankroll=args.initial_bankroll, bet_size=args.base_bet, max_steps=args.max_steps)
    
    print("=" * 70)
    print("🎰 Hyper-Heuristic Agent Evaluation")
    print("=" * 70)
    print(f"  Model:            {args.model}")
    print(f"  Episodes:         {args.episodes}")
    print(f"  Max Steps:        {args.max_steps}")
    print(f"  Initial Bankroll: ${args.initial_bankroll:.2f}")
    print(f"  Base Bet:         ${args.base_bet:.2f}")
    print(f"  Q-Table States:   {len(agent.q_table)}")
    print("=" * 70)
    
    # Run evaluation
    all_results = []
    random_results = []
    candidates = [AgentWrapper('HH', 'hh', agent, initial_bankroll=args.initial_bankroll, base_bet=args.base_bet)]
    if args.compare_random:
        candidates.append(AgentWrapper('Random', 'random', initial_bankroll=args.initial_bankroll,
                                       base_bet=args.base_bet))

    for ep in range(1, args.episodes + 1):
        rows = replay_episode(candidates, env, args.max_steps, args.seed, 'test', ep - 1)
        result = rows[0]
        all_results.append(result)
        if args.compare_random:
            random_results.append(rows[1])
        
        if args.verbose >= 2:
            print(f"Episode {ep:4d} | Reward: {result['reward']:+8.2f} | "
                  f"Bankroll: ${result['final_bankroll']:8.2f} | "
                  f"{'💸 BANKRUPT' if result['bankrupt'] else ''}")
        elif args.verbose >= 1 and ep % 10 == 0:
            recent = all_results[-10:]
            avg_reward = np.mean([r['reward'] for r in recent])
            avg_bankroll = np.mean([r['final_bankroll'] for r in recent])
            bankrupts = sum(1 for r in recent if r['bankrupt'])
            print(f"Episodes {ep-9:4d}-{ep:4d} | Avg Reward: {avg_reward:+8.2f} | "
                  f"Avg Bankroll: ${avg_bankroll:8.2f} | Bankrupts: {bankrupts}")
    
    # Summary statistics
    rewards = [r['reward'] for r in all_results]
    bankrolls = [r['final_bankroll'] for r in all_results]
    bankrupts = sum(1 for r in all_results if r['bankrupt'])
    total_wins = sum(r['wins'] for r in all_results)
    total_losses = sum(r['losses'] for r in all_results)
    
    print("\n" + "=" * 70)
    print("📈 HH Agent Results:")
    print("-" * 70)
    print(f"  Episodes Run:     {args.episodes}")
    print(f"  Avg Reward:       {np.mean(rewards):+.2f} (±{np.std(rewards):.2f})")
    print(f"  Avg Bankroll:     ${np.mean(bankrolls):.2f} (±{np.std(bankrolls):.2f})")
    print(f"  Min Bankroll:     ${np.min(bankrolls):.2f}")
    print(f"  Max Bankroll:     ${np.max(bankrolls):.2f}")
    print(f"  Bankruptcy Rate:  {bankrupts}/{args.episodes} ({bankrupts/args.episodes*100:.1f}%)")
    print(f"  Win Rate:         {format_win_rate(total_wins, total_losses)}")
    print_coverage(all_results)
    print(f"  Profitable Eps:   {sum(1 for r in rewards if r > 0)}/{args.episodes}")
    
    print_llh_analysis(all_results)
    
    # Compare with random if requested
    if args.compare_random:
        print("\n" + "=" * 70)
        print("🎲 Random Agent Comparison:")
        print("-" * 70)
        
        random_rewards = [r['reward'] for r in random_results]
        random_bankrolls = [r['final_bankroll'] for r in random_results]
        random_bankrupts = sum(1 for r in random_results if r['bankrupt'])
        random_wins = sum(r['wins'] for r in random_results)
        random_losses = sum(r['losses'] for r in random_results)
        
        print(f"  Avg Reward:       {np.mean(random_rewards):+.2f} (±{np.std(random_rewards):.2f})")
        print(f"  Avg Bankroll:     ${np.mean(random_bankrolls):.2f} (±{np.std(random_bankrolls):.2f})")
        print(f"  Bankruptcy Rate:  {random_bankrupts}/{args.episodes} ({random_bankrupts/args.episodes*100:.1f}%)")
        print(f"  Win Rate:         {format_win_rate(random_wins, random_losses)}")
        print_coverage(random_results)
        
        print("\n📊 Comparison Summary:")
        print("-" * 70)
        reward_diff = np.mean(rewards) - np.mean(random_rewards)
        bankroll_diff = np.mean(bankrolls) - np.mean(random_bankrolls)
        
        print(f"  Mean reward difference (HH minus Random):    {reward_diff:+.2f}")
        print(f"  Mean bankroll difference (HH minus Random):  ${bankroll_diff:+.2f}")
        print(f"  Bankruptcies (HH minus Random):              {bankrupts - random_bankrupts:+d}")

    print("\n" + "=" * 70)


if __name__ == '__main__':
    main()
