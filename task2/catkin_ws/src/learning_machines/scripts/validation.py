#!/usr/bin/env python3
"""Validate/evaluate trained RL model by testing it on the environment.

This tests the trained policy WITHOUT exploration to measure actual performance.

Usage:
  python validation.py --simulation
  python validation.py --hardware --model /path/to/model.h5
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Tuple, Dict, List

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from robobo_interface import HardwareRobobo, SimulationRobobo
from learning_machines import RoboboIREnv, SACAgent

# Agent selection: change default here or pass `--agent sac` on CLI. Options: 'dqn', 'sac'
AGENT = "sac"
timestamp = "15-01-2026_17-41-54"
MODEL_PATH = f"/root/results/{AGENT}_simulation_{timestamp}/{AGENT}_model_final.h5"
NUM_EPISODES = 50
MAX_STEPS = 150


def load_agent(agent_type: str, state_dim: int, action_dim: int, MODEL_PATH: str):
    """Load trained agent and disable exploration."""
    agent = SACAgent(state_dim=state_dim, action_dim=action_dim)
    agent.load_model(MODEL_PATH)
    return agent


def validate_model(env: RoboboIREnv, agent, NUM_EPISODES: int = 50, MAX_STEPS: int = 150):
    """Run validation episodes and collect comprehensive metrics."""
    # Episode-level metrics
    episode_rewards = []
    episode_collisions = []
    episode_lengths = []
    episode_food_collected = []
    
    # Detailed per-episode data
    episode_data = []
    
    print(f"\nRunning {NUM_EPISODES} validation episodes...")
    
    for ep in range(NUM_EPISODES):
        obs, _ = env.reset()
        episode_reward = 0.0
        collisions = 0
        food_collected = 0
        
        # Per-step tracking
        episode_states = []
        episode_actions = []
        episode_rewards_per_step = []
        episode_ir_values = []
        episode_green_values = []
        collision_timesteps = []
        food_timesteps = []
        
        for t in range(MAX_STEPS):
            action = agent.select_action(obs, training=False)  # Greedy policy, no exploration
            next_obs, reward, terminated, truncated, info = env.step(action)
            
            # Track collisions
            if env.detect_collision(next_obs):
                collisions += 1
                collision_timesteps.append(t)
            
            # Track food collection
            if 'food_collected' in info and info['food_collected'] > 0:
                food_collected += info['food_collected']
                food_timesteps.append(t)
            
            # Store step data
            episode_states.append(obs.copy())
            episode_actions.append(action.copy())
            episode_rewards_per_step.append(reward)
            episode_ir_values.append(obs[:8].copy())
            episode_green_values.append(obs[8:].copy())
            
            episode_reward += reward
            obs = next_obs
            
            if terminated or truncated:
                break
        
        # Compute episode statistics
        episode_states_array = np.array(episode_states)
        episode_actions_array = np.array(episode_actions)
        
        episode_rewards.append(episode_reward)
        episode_collisions.append(collisions)
        episode_lengths.append(t + 1)
        episode_food_collected.append(food_collected)
        
        # Store detailed episode data
        episode_data.append({
            "episode": ep,
            "reward": float(episode_reward),
            "collisions": int(collisions),
            "length": int(t + 1),
            "food_collected": int(food_collected),
            "success": bool(food_collected > 0),
            "collision_free": bool(collisions == 0),
            
            # Navigation metrics
            "mean_ir_activation": float(np.mean(episode_states_array[:, :8])),
            "max_ir_activation": float(np.max(episode_states_array[:, :8])),
            "mean_ir_per_sensor": [float(x) for x in np.mean(episode_states_array[:, :8], axis=0)],
            
            # Green detection metrics
            "mean_green_detection": float(np.mean(episode_states_array[:, 8:])),
            "max_green_detection": float(np.max(episode_states_array[:, 8:])),
            "mean_green_per_band": [float(x) for x in np.mean(episode_states_array[:, 8:], axis=0)],
            "green_detected": bool(np.max(episode_states_array[:, 8:]) > 0.1),
            
            # Action metrics
            "mean_action_magnitude": float(np.mean([np.linalg.norm(a) for a in episode_actions])),
            "mean_left_wheel": float(np.mean(episode_actions_array[:, 0])),
            "mean_right_wheel": float(np.mean(episode_actions_array[:, 1])),
            "forward_movement_ratio": float(np.mean([(a[0] + a[1]) > 0 for a in episode_actions])),
            
            # Timing metrics
            "time_to_first_collision": int(collision_timesteps[0]) if collision_timesteps else None,
            "time_to_first_food": int(food_timesteps[0]) if food_timesteps else None,
            
            # Reward metrics
            "mean_reward_per_step": float(np.mean(episode_rewards_per_step)),
            "reward_std": float(np.std(episode_rewards_per_step)),
        })
        
        if (ep + 1) % 10 == 0:
            print(f"  Completed {ep + 1}/{NUM_EPISODES} episodes...")
    
    # Calculate aggregate metrics
    success_rate = float(np.mean([1 if f > 0 else 0 for f in episode_food_collected]))
    collision_free_rate = float(np.mean([1 if c == 0 else 0 for c in episode_collisions]))
    
    # Food collection statistics
    successful_episodes = [e for e in episode_data if e["food_collected"] > 0]
    food_collection_rate = float(np.mean([f / l for f, l in zip(episode_food_collected, episode_lengths) if l > 0]))
    
    metrics = {
        "NUM_EPISODES": NUM_EPISODES,
        "MAX_STEPS": MAX_STEPS,
        
        # Reward statistics
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "min_reward": float(np.min(episode_rewards)),
        "max_reward": float(np.max(episode_rewards)),
        "median_reward": float(np.median(episode_rewards)),
        
        # Collision statistics
        "mean_collisions": float(np.mean(episode_collisions)),
        "std_collisions": float(np.std(episode_collisions)),
        "max_collisions": int(np.max(episode_collisions)),
        "collision_free_rate": collision_free_rate,
        "mean_collision_rate": float(np.mean([c / l for c, l in zip(episode_collisions, episode_lengths) if l > 0])),
        
        # Episode length statistics
        "mean_length": float(np.mean(episode_lengths)),
        "std_length": float(np.std(episode_lengths)),
        "min_length": int(np.min(episode_lengths)),
        "max_length": int(np.max(episode_lengths)),
        
        # Food collection statistics
        "mean_food_collected": float(np.mean(episode_food_collected)),
        "std_food_collected": float(np.std(episode_food_collected)),
        "max_food_collected": int(np.max(episode_food_collected)),
        "total_food_collected": int(np.sum(episode_food_collected)),
        "success_rate": success_rate,
        "food_collection_rate": food_collection_rate,
        "mean_food_per_successful_episode": float(np.mean([e["food_collected"] for e in successful_episodes])) if successful_episodes else 0.0,
        
        # Navigation metrics (aggregated)
        "mean_ir_activation": float(np.mean([e["mean_ir_activation"] for e in episode_data])),
        "mean_max_ir_activation": float(np.mean([e["max_ir_activation"] for e in episode_data])),
        
        # Green detection metrics (aggregated)
        "mean_green_detection": float(np.mean([e["mean_green_detection"] for e in episode_data])),
        "mean_max_green_detection": float(np.mean([e["max_green_detection"] for e in episode_data])),
        "green_detection_rate": float(np.mean([1 if e["green_detected"] else 0 for e in episode_data])),
        
        # Action metrics (aggregated)
        "mean_action_magnitude": float(np.mean([e["mean_action_magnitude"] for e in episode_data])),
        "mean_forward_movement_ratio": float(np.mean([e["forward_movement_ratio"] for e in episode_data])),
        
        # Timing metrics
        "mean_time_to_first_collision": float(np.mean([e["time_to_first_collision"] for e in episode_data if e["time_to_first_collision"] is not None])) if any(e["time_to_first_collision"] is not None for e in episode_data) else None,
        "mean_time_to_first_food": float(np.mean([e["time_to_first_food"] for e in episode_data if e["time_to_first_food"] is not None])) if any(e["time_to_first_food"] is not None for e in episode_data) else None,
        
        # Per-episode data
        "episode_data": episode_data,
        
        # Raw arrays for plotting
        "episode_rewards": [float(r) for r in episode_rewards],
        "episode_collisions": [int(c) for c in episode_collisions],
        "episode_lengths": [int(l) for l in episode_lengths],
        "episode_food_collected": [int(f) for f in episode_food_collected],
    }
    
    return metrics


def plot_validation_results(metrics: dict, model_name: str, agent_type: str, 
                            hw_type: str, output_path: Path):
    """Generate comprehensive plots for validation results."""
    episode_data = metrics['episode_data']
    episodes = list(range(1, len(episode_data) + 1))
    
    # Create larger figure with more subplots
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
    fig.suptitle(f'Validation Results - {agent_type.upper()} ({hw_type})', fontsize=18, fontweight='bold')
    
    # 1. Episode Rewards Over Time
    ax1 = fig.add_subplot(gs[0, 0])
    rewards = [e['reward'] for e in episode_data]
    ax1.plot(episodes, rewards, alpha=0.6, color='blue', marker='o', markersize=3, linewidth=1.5)
    ax1.axhline(y=metrics['mean_reward'], color='red', linestyle='--', linewidth=2, 
                label=f"Mean: {metrics['mean_reward']:.3f}")
    ax1.fill_between(episodes, 
                     metrics['mean_reward'] - metrics['std_reward'],
                     metrics['mean_reward'] + metrics['std_reward'],
                     alpha=0.2, color='red', label=f"±1 std")
    ax1.set_xlabel('Episode', fontsize=11)
    ax1.set_ylabel('Reward', fontsize=11)
    ax1.set_title('Episode Rewards', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 2. Food Collected Per Episode
    ax2 = fig.add_subplot(gs[0, 1])
    food_collected = [e['food_collected'] for e in episode_data]
    ax2.bar(episodes, food_collected, alpha=0.7, color='green', edgecolor='black')
    ax2.axhline(y=metrics['mean_food_collected'], color='red', linestyle='--', linewidth=2,
                label=f"Mean: {metrics['mean_food_collected']:.2f}")
    ax2.set_xlabel('Episode', fontsize=11)
    ax2.set_ylabel('Food Collected', fontsize=11)
    ax2.set_title(f'Food Collection (Success Rate: {metrics["success_rate"]:.1%})', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Collisions Per Episode
    ax3 = fig.add_subplot(gs[0, 2])
    collisions = [e['collisions'] for e in episode_data]
    ax3.plot(episodes, collisions, alpha=0.6, color='red', marker='o', markersize=3, linewidth=1.5)
    ax3.axhline(y=metrics['mean_collisions'], color='orange', linestyle='--', linewidth=2,
                label=f"Mean: {metrics['mean_collisions']:.2f}")
    ax3.set_xlabel('Episode', fontsize=11)
    ax3.set_ylabel('Collisions', fontsize=11)
    ax3.set_title(f'Collisions (Collision-Free: {metrics["collision_free_rate"]:.1%})', fontsize=12, fontweight='bold')
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # 4. Episode Lengths
    ax4 = fig.add_subplot(gs[0, 3])
    lengths = [e['length'] for e in episode_data]
    ax4.plot(episodes, lengths, alpha=0.6, color='green', marker='o', markersize=3, linewidth=1.5)
    ax4.axhline(y=metrics['mean_length'], color='darkgreen', linestyle='--', linewidth=2,
                label=f"Mean: {metrics['mean_length']:.1f}")
    ax4.set_xlabel('Episode', fontsize=11)
    ax4.set_ylabel('Steps', fontsize=11)
    ax4.set_title('Episode Lengths', fontsize=12, fontweight='bold')
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)
    
    # 5. IR Sensor Activation
    ax5 = fig.add_subplot(gs[1, 0])
    mean_ir = [e['mean_ir_activation'] for e in episode_data]
    max_ir = [e['max_ir_activation'] for e in episode_data]
    ax5.plot(episodes, mean_ir, alpha=0.6, color='purple', label='Mean IR', linewidth=1.5)
    ax5.plot(episodes, max_ir, alpha=0.6, color='magenta', label='Max IR', linewidth=1.5)
    ax5.set_xlabel('Episode', fontsize=11)
    ax5.set_ylabel('IR Activation', fontsize=11)
    ax5.set_title('IR Sensor Activation', fontsize=12, fontweight='bold')
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3)
    
    # 6. Green Detection
    ax6 = fig.add_subplot(gs[1, 1])
    mean_green = [e['mean_green_detection'] for e in episode_data]
    max_green = [e['max_green_detection'] for e in episode_data]
    ax6.plot(episodes, mean_green, alpha=0.6, color='green', label='Mean Green', linewidth=1.5)
    ax6.plot(episodes, max_green, alpha=0.6, color='lime', label='Max Green', linewidth=1.5)
    ax6.set_xlabel('Episode', fontsize=11)
    ax6.set_ylabel('Green Detection', fontsize=11)
    ax6.set_title(f'Green Detection (Rate: {metrics["green_detection_rate"]:.1%})', fontsize=12, fontweight='bold')
    ax6.legend(fontsize=9)
    ax6.grid(True, alpha=0.3)
    
    # 7. Action Magnitude
    ax7 = fig.add_subplot(gs[1, 2])
    action_mag = [e['mean_action_magnitude'] for e in episode_data]
    ax7.plot(episodes, action_mag, alpha=0.6, color='orange', linewidth=1.5)
    ax7.axhline(y=metrics['mean_action_magnitude'], color='red', linestyle='--', linewidth=2,
                label=f"Mean: {metrics['mean_action_magnitude']:.3f}")
    ax7.set_xlabel('Episode', fontsize=11)
    ax7.set_ylabel('Action Magnitude', fontsize=11)
    ax7.set_title('Action Magnitude', fontsize=12, fontweight='bold')
    ax7.legend(fontsize=9)
    ax7.grid(True, alpha=0.3)
    
    # 8. Forward Movement Ratio
    ax8 = fig.add_subplot(gs[1, 3])
    forward_ratio = [e['forward_movement_ratio'] for e in episode_data]
    ax8.plot(episodes, forward_ratio, alpha=0.6, color='cyan', linewidth=1.5)
    ax8.axhline(y=metrics['mean_forward_movement_ratio'], color='blue', linestyle='--', linewidth=2,
                label=f"Mean: {metrics['mean_forward_movement_ratio']:.1%}")
    ax8.set_xlabel('Episode', fontsize=11)
    ax8.set_ylabel('Forward Movement Ratio', fontsize=11)
    ax8.set_title('Forward Movement', fontsize=12, fontweight='bold')
    ax8.legend(fontsize=9)
    ax8.grid(True, alpha=0.3)
    
    # 9. Reward Distribution
    ax9 = fig.add_subplot(gs[2, 0])
    ax9.hist(rewards, bins=min(20, len(rewards)//2), color='skyblue', 
             edgecolor='black', alpha=0.7)
    ax9.axvline(x=metrics['mean_reward'], color='red', linestyle='--', linewidth=2, 
                label=f"Mean: {metrics['mean_reward']:.3f}")
    ax9.set_xlabel('Reward', fontsize=11)
    ax9.set_ylabel('Frequency', fontsize=11)
    ax9.set_title('Reward Distribution', fontsize=12, fontweight='bold')
    ax9.legend(fontsize=9)
    ax9.grid(True, alpha=0.3, axis='y')
    
    # 10. Success Rate Visualization
    ax10 = fig.add_subplot(gs[2, 1])
    success_count = sum(1 for e in episode_data if e['success'])
    failure_count = len(episode_data) - success_count
    colors = ['#2ecc71', '#e74c3c']
    ax10.pie([success_count, failure_count], 
            labels=[f'Success ({success_count})', f'Failure ({failure_count})'],
            autopct='%1.1f%%', startangle=90, colors=colors, textprops={'fontsize': 11})
    ax10.set_title(f'Success Rate: {metrics["success_rate"]:.1%}', fontsize=12, fontweight='bold')
    
    # 11. Green Detection Per Band (Heatmap)
    ax11 = fig.add_subplot(gs[2, 2])
    green_per_band = np.array([e['mean_green_per_band'] for e in episode_data])
    if green_per_band.size > 0:
        im = ax11.imshow(green_per_band.T, aspect='auto', cmap='Greens', interpolation='nearest')
        ax11.set_xlabel('Episode', fontsize=11)
        ax11.set_ylabel('Green Detection Band', fontsize=11)
        ax11.set_title('Green Detection Heatmap', fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax11)
    
    # 12. Summary Statistics Text
    ax12 = fig.add_subplot(gs[2, 3])
    ax12.axis('off')
    summary_text = f"""
Model: {Path(model_name).name}

REWARD STATISTICS:
  Mean: {metrics['mean_reward']:.3f} ± {metrics['std_reward']:.3f}
  Range: [{metrics['min_reward']:.3f}, {metrics['max_reward']:.3f}]
  Median: {metrics['median_reward']:.3f}

FOOD COLLECTION:
  Success Rate: {metrics['success_rate']:.1%}
  Mean Food: {metrics['mean_food_collected']:.2f} ± {metrics['std_food_collected']:.2f}
  Total Food: {metrics['total_food_collected']}
  Collection Rate: {metrics['food_collection_rate']:.4f}

COLLISION STATISTICS:
  Mean: {metrics['mean_collisions']:.2f} ± {metrics['std_collisions']:.2f}
  Collision-Free Rate: {metrics['collision_free_rate']:.1%}
  Mean Collision Rate: {metrics['mean_collision_rate']:.4f}

EPISODE LENGTH:
  Mean: {metrics['mean_length']:.1f} ± {metrics['std_length']:.1f}
  Range: [{metrics['min_length']}, {metrics['max_length']}]

NAVIGATION:
  Mean IR Activation: {metrics['mean_ir_activation']:.4f}
  Green Detection Rate: {metrics['green_detection_rate']:.1%}
  Mean Green: {metrics['mean_green_detection']:.4f}

TOTAL EPISODES: {metrics['NUM_EPISODES']}
    """
    ax12.text(0.05, 0.5, summary_text, fontsize=9, family='monospace',
             verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nValidation plot saved to: {output_path}")
    plt.close()


def main():
    if len(sys.argv) < 2:
        raise ValueError("Pass --hardware or --simulation")
    mode = sys.argv[1]
    if mode == "--hardware":
        rob = HardwareRobobo(camera=False)
        hw_type = "hardware"
    elif mode == "--simulation":
        rob = SimulationRobobo()
        hw_type = "simulation"
    else:
        raise ValueError("Invalid mode")

    env = RoboboIREnv(rob=rob, max_steps=MAX_STEPS)

    agent_type = AGENT

    # Parse optional arguments
    save_results = True
    no_plot = '--no-plot' in sys.argv

    # create a small sample to infer dims
    sample_obs, _ = env.reset()
    state_dim = int(np.array(sample_obs).reshape(-1).shape[0])
    action_dim = env.action_space.shape[0]  # Continuous action space
    
    if not Path(MODEL_PATH).exists():
        print(f"ERROR: Model file not found: {MODEL_PATH}")
        sys.exit(1)

    # Load agent
    print(f"\nLoading model: {Path(MODEL_PATH).name}")
    agent = load_agent(agent_type, state_dim, action_dim, MODEL_PATH)

    # Run validation
    metrics = validate_model(env, agent, NUM_EPISODES, MAX_STEPS)
    env.close()

    # Print results
    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)
    print(f"Model: {Path(MODEL_PATH).name}")
    print(f"Agent: {agent_type.upper()}")
    print(f"Mode: {hw_type}")
    print(f"Episodes: {metrics['NUM_EPISODES']}")
    print()
    print(f"Reward Statistics:")
    print(f"  Mean: {metrics['mean_reward']:.3f} ± {metrics['std_reward']:.3f}")
    print(f"  Range: [{metrics['min_reward']:.3f}, {metrics['max_reward']:.3f}]")
    print(f"  Median: {metrics['median_reward']:.3f}")
    print()
    print(f"Food Collection:")
    print(f"  Success Rate: {metrics['success_rate']:.1%}")
    print(f"  Mean Food: {metrics['mean_food_collected']:.2f} ± {metrics['std_food_collected']:.2f}")
    print(f"  Total Food: {metrics['total_food_collected']}")
    print(f"  Collection Rate: {metrics['food_collection_rate']:.4f}")
    print()
    print(f"Collision Statistics:")
    print(f"  Mean: {metrics['mean_collisions']:.2f} ± {metrics['std_collisions']:.2f}")
    print(f"  Collision-Free Rate: {metrics['collision_free_rate']:.1%}")
    print()
    print(f"Episode Length:")
    print(f"  Mean: {metrics['mean_length']:.1f} ± {metrics['std_length']:.1f}")
    print()
    print(f"Navigation:")
    print(f"  Mean IR Activation: {metrics['mean_ir_activation']:.4f}")
    print(f"  Green Detection Rate: {metrics['green_detection_rate']:.1%}")
    print(f"  Mean Green Detection: {metrics['mean_green_detection']:.4f}")
    print("=" * 60)

    # Generate plots (unless disabled)
    if not no_plot:
        # Determine output directory
        MODEL_PATH_obj = Path(MODEL_PATH)
        if MODEL_PATH_obj.parent.name == "model":
            results_dir = Path("/root/results/validation")
        else:
            results_dir = MODEL_PATH_obj.parent
        
        results_dir.mkdir(parents=True, exist_ok=True)
        
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_path = results_dir / f"validation_{agent_type}_{hw_type}_{ts}.png"
        
        plot_validation_results(metrics, MODEL_PATH, agent_type, hw_type, plot_path)

    # Save results if requested
    if save_results:
        results_dir = Path("/root/results/validation")
        results_dir.mkdir(parents=True, exist_ok=True)
        
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = results_dir / f"validation_{agent_type}_{hw_type}_{ts}.json"
        
        results = {
            "MODEL_PATH": MODEL_PATH,
            "agent_type": agent_type,
            "mode": hw_type,
            "timestamp": ts,
            "metrics": metrics
        }
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to: {results_file}")

    sys.exit(0)


if __name__ == "__main__":
    main()