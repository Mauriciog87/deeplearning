#!/usr/bin/env python3
"""
Compare all agent types in the RL Roulette project.

Agents compared:
1. Random Agent (baseline)
2. Behavioral Agents (Gambler's Fallacy, Hot Hand, Mixed)
3. DQN Agent (if trained model exists)
4. Fuzzy Adaptive DQN (if trained model exists)
5. Hyper-Heuristic Agent (if trained model exists)
"""
import argparse
import os
import numpy as np
from collections import defaultdict
from typing import Dict, List, Any

from src.agents.hyper_heuristic import observe_bias
from src.episode_seeds import episode_seed, sequence_sha256, simulated_sequence


def parse_args():
    parser = argparse.ArgumentParser(
        description='Compare all agent types',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--episodes', type=int, default=100,
                        help='Number of episodes per agent')
    parser.add_argument('--max-steps', type=int, default=500,
                        help='Maximum steps per episode')
    parser.add_argument('--initial-bankroll', type=float, default=1000.0,
                        help='Starting bankroll')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    # Model paths
    parser.add_argument('--dqn-model', type=str, default='models/roulette_agent.pt',
                        help='Path to DQN model')
    parser.add_argument('--fuzzy-model', type=str, default='models/fuzzy_agent.pt',
                        help='Path to Fuzzy DQN model')
    parser.add_argument('--hh-model', type=str, default='models/hh_agent_final.json',
                        help='Path to HH agent model')
    
    parser.add_argument('--base-bet', type=float, default=1.0)
    return parser.parse_args()


class AgentWrapper:
    """Wrapper to provide unified interface for all agent types."""
    
    def __init__(self, name: str, agent_type: str, agent=None, **kwargs):
        self.name = name
        self.agent_type = agent_type
        self.agent = agent
        self.kwargs = kwargs
        self.bankroll = kwargs.get('initial_bankroll', 1000.0)
        self.initial_bankroll = self.bankroll
        self.rng = np.random.default_rng(kwargs.get('seed', 42))
        self.stake = kwargs.get('base_bet', 1.0)
    
        self.explore = kwargs.get('explore', False)
        self.bias_analyzer = None
        if self.agent_type == 'hh':
            config = getattr(agent, 'extra', {}).get('training_config', {})
            if config.get('bias_detection'):
                from src.utils import WheelBiasAnalyzer
                # The training monitor must not contribute evidence to a new evaluation.
                self.bias_analyzer = WheelBiasAnalyzer(min_spins_for_analysis=config['bias_window'],
                                                       stream_id='hh-evaluation', descriptive_reports=False)
                self.agent.set_bias_detected(False)

    def reset(self, policy_seed=None):
        self.bankroll = self.initial_bankroll
        if policy_seed is not None:
            self.rng = np.random.default_rng(policy_seed)
        if self.agent_type == 'hh' and self.agent:
            if policy_seed is not None:
                self.agent.rng = self.rng
            self.agent.reset_episode()
    
    def select_action(self, obs, history: List[int], action_mask):
        if self.agent_type == 'pass':
            return 46, 0.0
        if self.agent_type == 'random':
            action = int(self.rng.choice(np.flatnonzero(action_mask)))
        elif self.agent_type == 'behavioral':
            action = int(self.agent.select_action(history, self.bankroll, history[-1] if history else None))
        elif self.agent_type in ('dqn', 'fuzzy'):
            decision = self.agent.act(np.asarray(history[-20:]), self.bankroll / self.initial_bankroll,
                                      training=False, action_mask=action_mask)
            action = decision[0] if isinstance(decision, tuple) else decision
        elif self.agent_type == 'hh':
            action, stake = self.agent.select_action(explore=self.explore)
            return action, stake
        else:
            raise ValueError(f'Unknown agent type: {self.agent_type}')
        if not action_mask[action]:
            return 46, 0.0
        return action, 0.0 if action == 46 else self.stake

    def update(self, outcome: int, action: int, reward: float, terminated=False, truncated=False):
        self.bankroll += reward
        if self.agent_type == 'hh' and self.agent:
            if self.bias_analyzer is not None:
                observe_bias(self.agent, self.bias_analyzer, outcome)
            self.agent.update(outcome, action, reward, learn=False, terminated=terminated, truncated=truncated)


def create_agents(args) -> List[AgentWrapper]:
    """Create all available agents."""
    from src.agents import GamblersFallacyAgent, HotHandAgent, MixedBehaviorAgent, BetType
    # Behavioral agents use NumPy's legacy RandomState and require a 32-bit seed.
    behavioral_seed = episode_seed(args.seed, 'test', 0, 'agent') % (2 ** 32)
    agents = []
    
    # 1. Random Agent (baseline)
    agents.append(AgentWrapper(
        "Random", "random", seed=args.seed,
        initial_bankroll=args.initial_bankroll
    ))
    
    # 2. Behavioral Agents
    agents.append(AgentWrapper(
        "Gambler's Fallacy", "behavioral",
        agent=GamblersFallacyAgent(bet_type=BetType.STRAIGHT, seed=behavioral_seed),
        initial_bankroll=args.initial_bankroll
    ))
    
    agents.append(AgentWrapper(
        "Hot Hand", "behavioral",
        agent=HotHandAgent(bet_type=BetType.STRAIGHT, seed=behavioral_seed),
        initial_bankroll=args.initial_bankroll
    ))
    
    agents.append(AgentWrapper(
        "Mixed Behavioral", "behavioral",
        agent=MixedBehaviorAgent(bet_type=BetType.STRAIGHT, seed=behavioral_seed),
        initial_bankroll=args.initial_bankroll
    ))
    
    # 3. DQN Agent (if exists)
    if os.path.exists(args.dqn_model):
        try:
            import torch
            from src.agents import DQNAgent
            
            dqn = DQNAgent(
                history_size=20,
                action_size=47,
                hidden_size=128
            )
            dqn.load(args.dqn_model)

            agents.append(AgentWrapper(
                "DQN Agent", "dqn",
                agent=dqn,
                initial_bankroll=args.initial_bankroll
            ))
            print(f"✅ Loaded DQN model: {args.dqn_model}")
        except Exception as e:
            print(f"⚠️ Could not load DQN model: {e}")
    
    # 4. Fuzzy DQN Agent (if exists)
    if os.path.exists(args.fuzzy_model):
        try:
            import torch
            from src.agents import FuzzyAdaptiveDQN, DQNAgent
            fuzzy = FuzzyAdaptiveDQN(DQNAgent())
            fuzzy.load(args.fuzzy_model)

            agents.append(AgentWrapper(
                "Fuzzy DQN", "fuzzy",
                agent=fuzzy,
                initial_bankroll=args.initial_bankroll
            ))
            print(f"✅ Loaded Fuzzy DQN model: {args.fuzzy_model}")
        except Exception as e:
            print(f"⚠️ Could not load Fuzzy DQN model: {e}")
    
    # 5. Hyper-Heuristic Agent (if exists)
    if os.path.exists(args.hh_model):
        try:
            from src.agents import DQNHyperHeuristic, HyperHeuristicAgent

            hh_class = DQNHyperHeuristic if args.hh_model.endswith('.pt') else HyperHeuristicAgent
            hh_agent = hh_class.load(
                args.hh_model,
                initial_bankroll=args.initial_bankroll
            )
            hh_agent.initial_bankroll = args.initial_bankroll
            hh_agent.base_bet = args.base_bet
            
            agents.append(AgentWrapper(
                "Hyper-Heuristic", "hh",
                agent=hh_agent,
                initial_bankroll=args.initial_bankroll
            ))
            print(f"✅ Loaded HH model: {args.hh_model}")
        except Exception as e:
            print(f"⚠️ Could not load HH model: {e}")
    
    for name, path in (('DQN', args.dqn_model), ('Fuzzy DQN', args.fuzzy_model), ('HH', args.hh_model)):
        if not os.path.exists(path):
            print(f'{name}: unavailable; checkpoint not found: {path}')
    agents.append(AgentWrapper('PASS', 'pass', initial_bankroll=args.initial_bankroll))
    for wrapper in agents:
        wrapper.stake = args.base_bet
    return agents


def run_episode(agent: AgentWrapper, env, max_steps: int, seed: int = 42, *,
                policy_seed=None, sequence=None) -> Dict[str, Any]:
    """Replay a shared horizon. After termination the balance stays frozen at zero exposure."""
    if max_steps < 1:
        raise ValueError('An episode requires at least one spin')
    if sequence is not None:
        if len(sequence) != env.history_size + max_steps:
            raise ValueError('Sequence must contain context followed by the entire horizon')
        env.set_real_data(sequence)
    obs, info = env.reset(seed=seed)
    agent.reset(policy_seed)

    history = list(obs['history']) if isinstance(obs, dict) else list(obs[:env.history_size])
    observed = [int(number) for number in history]
    total_reward = 0.0
    total_stake = 0.0
    llh_usage = defaultdict(int)
    llh_rewards = defaultdict(float)
    wins = 0
    losses = 0
    
    for step in range(max_steps):
        action, stake = agent.select_action(obs, history, env.get_action_mask())
        
        obs, reward, term, trunc, info = env.step(action, stake=stake)
        outcome = info['winning_number']
        observed.append(outcome)
        total_stake += info['total_stake']
        if agent.agent_type == 'hh':
            llh = agent.agent.current_llh
            llh_usage[llh] += 1
            llh_rewards[llh] += reward

        agent.update(outcome, action, reward, term, trunc)
        
        history.append(outcome)
        if len(history) > 20:
            history = history[-20:]
        
        total_reward += reward
        if reward > 0:
            wins += 1
        elif reward < 0:
            losses += 1
        
        if term or trunc or agent.bankroll <= 0:
            break
    
    if sequence is not None and observed != list(sequence[:len(observed)]):
        raise ValueError('The environment did not replay the declared outcomes')
    active_steps = step + 1
    horizon = max_steps if sequence is not None else active_steps
    return {
        'reward': total_reward,
        'wins': wins,
        'losses': losses,
        'final_bankroll': agent.bankroll,
        'steps': active_steps,
        'evaluated_steps': horizon,
        'post_terminal_passes': horizon - active_steps,
        'total_stake': total_stake,
        'seed': seed,
        'policy_seed': policy_seed,
        'sequence_sha256': sequence_sha256(sequence if sequence is not None else observed),
        'llh_usage': dict(llh_usage),
        'llh_rewards': dict(llh_rewards),
        'bankrupt': agent.bankroll <= 0,
    }


def replay_episode(agents, env, max_steps, seed, phase, episode):
    """All candidates receive the same context and outcomes, including after early exit."""
    sequence = simulated_sequence(seed, phase, episode, max_steps, env.history_size)
    env_seed = episode_seed(seed, phase, episode)
    policy_seed = episode_seed(seed, phase, episode, 'policy')
    return [run_episode(agent, env, max_steps, seed=env_seed, policy_seed=policy_seed, sequence=sequence)
            for agent in agents]


def run_comparison(agents: List[AgentWrapper], args) -> Dict[str, List[Dict]]:
    """Run comparison across all agents."""
    from src.environment import RouletteEnv
    env = RouletteEnv(initial_bankroll=args.initial_bankroll, bet_size=args.base_bet, max_steps=args.max_steps)
    
    results = {agent.name: [] for agent in agents}
    
    for ep in range(1, args.episodes + 1):
        if ep % 20 == 0:
            print(f"  Running episode {ep}/{args.episodes}...")
        
        episode_results = replay_episode(agents, env, args.max_steps, args.seed, 'test', ep - 1)
        for agent, result in zip(agents, episode_results):
            results[agent.name].append(result)
    
    return results


def print_results(results: Dict[str, List[Dict]], args):
    """Print comparison results in a nice table."""
    print("\n" + "=" * 90)
    print("📊 AGENT COMPARISON RESULTS")
    print("=" * 90)
    print(f"Episodes: {args.episodes} | Max Steps: {args.max_steps} | Initial Bankroll: ${args.initial_bankroll}")
    print("-" * 90)
    
    # Header
    print(f"{'Agent':<20} | {'Avg Reward':>12} | {'Avg Bankroll':>14} | "
          f"{'Win Rate':>10} | {'Bankrupt':>10} | {'Profitable':>10}")
    print("-" * 90)
    
    # Calculate stats for each agent
    agent_stats = []
    
    for agent_name, agent_results in results.items():
        rewards = [r['reward'] for r in agent_results]
        bankrolls = [r['final_bankroll'] for r in agent_results]
        total_wins = sum(r['wins'] for r in agent_results)
        total_losses = sum(r['losses'] for r in agent_results)
        bankrupts = sum(1 for r in agent_results if r['bankrupt'])
        profitable = sum(1 for r in agent_results if r['reward'] > 0)
        
        bets = total_wins + total_losses
        stats = {
            'name': agent_name,
            'avg_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'avg_bankroll': np.mean(bankrolls),
            'win_rate': f'{total_wins / bets:.1%}' if bets else 'N/A',
            'bankrupt_rate': bankrupts / len(agent_results) * 100,
            'profitable_rate': profitable / len(agent_results) * 100,
        }
        agent_stats.append(stats)
        
        print(f"{agent_name:<20} | {stats['avg_reward']:>+12.2f} | "
              f"${stats['avg_bankroll']:>13.2f} | {stats['win_rate']:>10} | "
              f"{stats['bankrupt_rate']:>9.1f}% | {stats['profitable_rate']:>9.1f}%")
    
    print("-" * 90)
    print("Each episode shares its full horizon. Remaining spins after termination count as PASS.")
    for name, rows in results.items():
        passive = sum(row['post_terminal_passes'] for row in rows)
        total = sum(row['evaluated_steps'] for row in rows)
        stake = sum(row['total_stake'] for row in rows)
        print(f"  {name:<20} | active spins {total-passive}/{total} | staked {stake:.2f}")
    
    # Find best agent
    best_by_reward = max(agent_stats, key=lambda x: x['avg_reward'])
    best_by_bankroll = max(agent_stats, key=lambda x: x['avg_bankroll'])
    best_by_survival = min(agent_stats, key=lambda x: x['bankrupt_rate'])
    
    print("\n🏆 BEST PERFORMERS:")
    print(f"  📈 Highest Avg Reward:    {best_by_reward['name']} ({best_by_reward['avg_reward']:+.2f})")
    print(f"  💰 Highest Avg Bankroll:  {best_by_bankroll['name']} (${best_by_bankroll['avg_bankroll']:.2f})")
    print(f"  🛡️ Lowest Bankruptcy:     {best_by_survival['name']} ({best_by_survival['bankrupt_rate']:.1f}%)")
    
    # Compare vs Random baseline
    random_stats = next((s for s in agent_stats if s['name'] == 'Random'), None)
    if random_stats:
        print("\n📊 COMPARISON VS RANDOM BASELINE:")
        print("-" * 60)
        for stats in agent_stats:
            if stats['name'] != 'Random':
                diff = stats['avg_reward'] - random_stats['avg_reward']
                emoji = "✅" if diff > 0 else "❌" if diff < 0 else "➖"
                print(f"  {stats['name']:<20}: {diff:+.2f} {emoji}")
    
    print("\n" + "=" * 90)


def main():
    from src.console import configure_console
    configure_console()
    args = parse_args()
    if args.episodes < 1 or args.max_steps < 1:
        raise ValueError('Episode and step counts must be positive')
    
    print("=" * 70)
    print("🎰 RL Roulette - Agent Comparison")
    print("=" * 70)
    
    # Create agents
    print("\n📦 Loading agents...")
    agents = create_agents(args)
    print(f"   Loaded {len(agents)} agents")
    
    # Run comparison
    print(f"\n🏃 Running comparison ({args.episodes} episodes per agent)...")
    results = run_comparison(agents, args)
    
    # Print results
    print_results(results, args)


if __name__ == '__main__':
    main()
