#!/usr/bin/env python3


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
import tensorflow as tf

from robobo_interface import HardwareRobobo, SimulationRobobo
from learning_machines import RoboboIREnv, SACAgent

AGENT = "sac"

MODEL_PATH = "/root/results/sac_simulation_21-01-2026_09-42-07/sac_model_final.h5"
NUM_EPISODES = 20
MAX_STEPS = 100

def get_action_distribution_params(agent, state):
    """Get the distribution parameters (mean, log_std, std) for both wheels."""
    state_reshaped = state.reshape(1, -1).astype(np.float32)
    mean, log_std = agent.actor(state_reshaped, training=False)
    
    log_std_clipped = tf.clip_by_value(log_std, agent.log_std_min, agent.log_std_max)
    std = tf.exp(log_std_clipped)
    
    mean_np = mean.numpy()[0]
    log_std_np = log_std_clipped.numpy()[0]
    std_np = std.numpy()[0]
    
    return {
        "mean_left": float(mean_np[0]),
        "mean_right": float(mean_np[1]),
        "log_std_left": float(log_std_np[0]),
        "log_std_right": float(log_std_np[1]),
        "std_left": float(std_np[0]),
        "std_right": float(std_np[1]),
    }

def compute_q_value_stats(agent, state):
    """Compute Q-value statistics from critic networks."""
    try:
        state_reshaped = state.reshape(1, -1).astype(np.float32)
        mean, _ = agent.actor(state_reshaped, training=False)
        q1 = agent.critic1(state_reshaped, mean)
        q2 = agent.critic2(state_reshaped, mean)
        q_min = float(tf.reduce_min([q1, q2]).numpy())
        q_max = float(tf.reduce_max([q1, q2]).numpy())
        q_mean = float((q1 + q2).numpy()[0][0] / 2.0)
        q1_val = float(q1.numpy()[0][0])
        q2_val = float(q2.numpy()[0][0])
        return {
            "mean": q_mean,
            "min": q_min,
            "max": q_max,
            "q1": q1_val,
            "q2": q2_val,
            "q1_q2_diff": abs(q1_val - q2_val)
        }
    except:
        return None

def compute_policy_entropy(agent, state):
    """Compute policy entropy for exploration measure."""
    try:
        state_reshaped = state.reshape(1, -1).astype(np.float32)
        mean, log_std = agent.actor(state_reshaped, training=False)
        log_std_clipped = tf.clip_by_value(log_std, agent.log_std_min, agent.log_std_max)
        std = tf.exp(log_std_clipped)
        entropy = 0.5 * tf.reduce_sum(tf.math.log(2 * np.pi * np.e * std**2))
        return float(entropy.numpy())
    except:
        return None

def compute_action_statistics(actions_array):
    """Compute comprehensive statistics on action arrays."""
    if len(actions_array) == 0:
        return {}
    
    actions = np.array(actions_array)
    left_actions = actions[:, 0]
    right_actions = actions[:, 1]
    
    stats = {
        "left_mean": float(np.mean(left_actions)),
        "left_std": float(np.std(left_actions)),
        "left_min": float(np.min(left_actions)),
        "left_max": float(np.max(left_actions)),
        "right_mean": float(np.mean(right_actions)),
        "right_std": float(np.std(right_actions)),
        "right_min": float(np.min(right_actions)),
        "right_max": float(np.max(right_actions)),
        "action_correlation": float(np.corrcoef(left_actions, right_actions)[0, 1]) if len(left_actions) > 1 else 0.0,
        "mean_magnitude": float(np.mean([np.linalg.norm(a) for a in actions])),
        "max_magnitude": float(np.max([np.linalg.norm(a) for a in actions])),
        "forward_ratio": float(np.mean([(l + r) > 0 for l, r in zip(left_actions, right_actions)])),
        "turn_left_ratio": float(np.mean([(l - r) > 0 for l, r in zip(left_actions, right_actions)])),
        "turn_right_ratio": float(np.mean([(r - l) > 0 for l, r in zip(left_actions, right_actions)])),
    }
    return stats

def compute_distribution_statistics(distribution_params_list):
    """Compute statistics on the policy distribution parameters."""
    if len(distribution_params_list) == 0:
        return {}
    
    mean_left = np.array([d["mean_left"] for d in distribution_params_list])
    mean_right = np.array([d["mean_right"] for d in distribution_params_list])
    std_left = np.array([d["std_left"] for d in distribution_params_list])
    std_right = np.array([d["std_right"] for d in distribution_params_list])
    
    stats = {
        "mean_left_mean": float(np.mean(mean_left)),
        "mean_right_mean": float(np.mean(mean_right)),
        "std_left_mean": float(np.mean(std_left)),
        "std_right_mean": float(np.mean(std_right)),
        "std_left_std": float(np.std(std_left)),
        "std_right_std": float(np.std(std_right)),
        "total_exploration": float(np.mean(std_left) + np.mean(std_right)),
    }
    return stats

def load_agent(agent_type: str, state_dim: int, action_dim: int, MODEL_PATH: str):
    """Load trained agent and disable exploration."""
    agent = SACAgent(state_dim=state_dim, action_dim=action_dim)
    agent.load_model(MODEL_PATH)
    return agent


def validate_model(env: RoboboIREnv, agent, NUM_EPISODES: int = 50, MAX_STEPS: int = 150):
    """Run validation episodes and collect comprehensive metrics."""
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
        episode_distribution_params = []
        episode_q_values = []
        episode_entropies = []
        
        for t in range(MAX_STEPS):
            # Get distribution parameters BEFORE sampling action
            dist_params = get_action_distribution_params(agent, obs)
            episode_distribution_params.append(dist_params)
            
            # Compute Q-value and entropy
            q_val = compute_q_value_stats(agent, obs)
            if q_val:
                episode_q_values.append(q_val)
            entropy = compute_policy_entropy(agent, obs)
            if entropy is not None:
                episode_entropies.append(entropy)
            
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
            num_bands = env.num_image_detection_bands
            episode_green_values.append(obs[8:8+num_bands].copy())
            
            episode_reward += reward
            obs = next_obs
            
            if terminated or truncated:
                break
        
        # Compute episode statistics
        episode_states_array = np.array(episode_states)
        episode_actions_array = np.array(episode_actions)
        episode_ir_array = np.array(episode_ir_values) if episode_ir_values else np.array([])
        episode_green_array = np.array(episode_green_values) if episode_green_values else np.array([])
        episode_rewards_array = np.array(episode_rewards_per_step) if episode_rewards_per_step else np.array([])
        
        # Compute action and distribution statistics
        action_stats = compute_action_statistics(episode_actions)
        distribution_stats = compute_distribution_statistics(episode_distribution_params)
        
        # Store detailed episode data with ALL metrics (same structure as training)
        episode_stat = {
            "episode": int(ep),
            "steps": int(t + 1),
            "reward": float(episode_reward),
            "collisions": int(collisions),
            "food_collected": int(food_collected),
            
            # Q-value statistics
            "mean_q_value": float(np.mean([q["mean"] for q in episode_q_values])) if episode_q_values else None,
            "std_q_value": float(np.std([q["mean"] for q in episode_q_values])) if episode_q_values else None,
            "min_q_value": float(np.min([q["min"] for q in episode_q_values])) if episode_q_values else None,
            "max_q_value": float(np.max([q["max"] for q in episode_q_values])) if episode_q_values else None,
            "q1_mean": float(np.mean([q["q1"] for q in episode_q_values])) if episode_q_values else None,
            "q2_mean": float(np.mean([q["q2"] for q in episode_q_values])) if episode_q_values else None,
            "q1_q2_diff": float(np.mean([q["q1_q2_diff"] for q in episode_q_values])) if episode_q_values else None,
            
            # Policy entropy
            "mean_policy_entropy": float(np.mean(episode_entropies)) if episode_entropies else None,
            "std_policy_entropy": float(np.std(episode_entropies)) if episode_entropies else None,
            "min_policy_entropy": float(np.min(episode_entropies)) if episode_entropies else None,
            "max_policy_entropy": float(np.max(episode_entropies)) if episode_entropies else None,
            
            # IR sensor statistics
            "mean_ir_activation": float(np.mean(episode_ir_array)) if len(episode_ir_array) > 0 else 0.0,
            "max_ir_activation": float(np.max(episode_ir_array)) if len(episode_ir_array) > 0 else 0.0,
            "min_ir_activation": float(np.min(episode_ir_array)) if len(episode_ir_array) > 0 else 0.0,
            "std_ir_activation": float(np.std(episode_ir_array)) if len(episode_ir_array) > 0 else 0.0,
            "mean_ir_per_sensor": [float(x) for x in np.mean(episode_ir_array, axis=0)] if len(episode_ir_array) > 0 else [],
            "max_ir_per_sensor": [float(x) for x in np.max(episode_ir_array, axis=0)] if len(episode_ir_array) > 0 else [],
            "min_ir_per_sensor": [float(x) for x in np.min(episode_ir_array, axis=0)] if len(episode_ir_array) > 0 else [],
            
            # Green detection statistics
            "mean_green_detection": float(np.mean(episode_green_array)) if len(episode_green_array) > 0 else 0.0,
            "max_green_detection": float(np.max(episode_green_array)) if len(episode_green_array) > 0 else 0.0,
            "min_green_detection": float(np.min(episode_green_array)) if len(episode_green_array) > 0 else 0.0,
            "green_detection_std": float(np.std(episode_green_array)) if len(episode_green_array) > 0 else 0.0,
            "mean_green_per_band": [float(x) for x in np.mean(episode_green_array, axis=0)] if len(episode_green_array) > 0 else [],
            "max_green_per_band": [float(x) for x in np.max(episode_green_array, axis=0)] if len(episode_green_array) > 0 else [],
            "min_green_per_band": [float(x) for x in np.min(episode_green_array, axis=0)] if len(episode_green_array) > 0 else [],
            
            # Reward per step statistics
            "mean_reward_per_step": float(np.mean(episode_rewards_array)) if len(episode_rewards_array) > 0 else 0.0,
            "max_reward_per_step": float(np.max(episode_rewards_array)) if len(episode_rewards_array) > 0 else 0.0,
            "min_reward_per_step": float(np.min(episode_rewards_array)) if len(episode_rewards_array) > 0 else 0.0,
            "std_reward_per_step": float(np.std(episode_rewards_array)) if len(episode_rewards_array) > 0 else 0.0,
            
            # Task performance
            "success": bool(food_collected > 0),
            "collision_free": bool(collisions == 0),
            "food_collection_rate": float(food_collected / (t + 1)) if (t + 1) > 0 else 0.0,
            "collision_rate": float(collisions / (t + 1)) if (t + 1) > 0 else 0.0,
            
            # Action space statistics - sampled actions
            "left_mean": action_stats.get("left_mean", 0.0),
            "right_mean": action_stats.get("right_mean", 0.0),
            "left_std": action_stats.get("left_std", 0.0),
            "right_std": action_stats.get("right_std", 0.0),
            "left_min": action_stats.get("left_min", 0.0),
            "left_max": action_stats.get("left_max", 0.0),
            "right_min": action_stats.get("right_min", 0.0),
            "right_max": action_stats.get("right_max", 0.0),
            "action_correlation": action_stats.get("action_correlation", 0.0),
            "mean_magnitude": action_stats.get("mean_magnitude", 0.0),
            "max_magnitude": action_stats.get("max_magnitude", 0.0),
            "forward_ratio": action_stats.get("forward_ratio", 0.0),
            "turn_left_ratio": action_stats.get("turn_left_ratio", 0.0),
            "turn_right_ratio": action_stats.get("turn_right_ratio", 0.0),
            
            # Policy distribution statistics
            "mean_left_mean": distribution_stats.get("mean_left_mean", 0.0),
            "mean_right_mean": distribution_stats.get("mean_right_mean", 0.0),
            "std_left_mean": distribution_stats.get("std_left_mean", 0.0),
            "std_right_mean": distribution_stats.get("std_right_mean", 0.0),
            "std_left_std": distribution_stats.get("std_left_std", 0.0),
            "std_right_std": distribution_stats.get("std_right_std", 0.0),
            "total_exploration": distribution_stats.get("total_exploration", 0.0),
            
            # SAC-specific (fixed values for validation)
            "alpha": float(agent.alpha),
            "replay_buffer_utilization": 0.0,  # Not applicable during validation
        }
        
        episode_data.append(episode_stat)
        
        # Print per-episode stats (same format as training)
        print(f"\nEpisode {ep+1}/{NUM_EPISODES}  reward={episode_reward:.2f} collisions={collisions} food={food_collected}")
        if episode_stat["mean_q_value"] is not None:
            print(f"  Q-Value: mean={episode_stat['mean_q_value']:.3f} min={episode_stat['min_q_value']:.3f} max={episode_stat['max_q_value']:.3f}")
        if episode_stat["mean_policy_entropy"] is not None:
            print(f"  Policy Entropy: mean={episode_stat['mean_policy_entropy']:.3f} min={episode_stat['min_policy_entropy']:.3f} max={episode_stat['max_policy_entropy']:.3f}")
        print(f"  Action Stats: L={episode_stat['left_mean']:.3f} R={episode_stat['right_mean']:.3f} | L_min={episode_stat['left_min']:.3f} L_max={episode_stat['left_max']:.3f} R_min={episode_stat['right_min']:.3f} R_max={episode_stat['right_max']:.3f}")
        print(f"  Policy Dist: μL={episode_stat['mean_left_mean']:.3f} σL={episode_stat['std_left_mean']:.3f} | μR={episode_stat['mean_right_mean']:.3f} σR={episode_stat['std_right_mean']:.3f}")
        print(f"  Exploration: {episode_stat['total_exploration']:.3f} | Correlation: {episode_stat['action_correlation']:.3f}")
        print(f"  IR: mean={episode_stat['mean_ir_activation']:.3f} max={episode_stat['max_ir_activation']:.3f} min={episode_stat['min_ir_activation']:.3f}")
        print(f"  Green: mean={episode_stat['mean_green_detection']:.3f} max={episode_stat['max_green_detection']:.3f} min={episode_stat['min_green_detection']:.3f}")
    
    return episode_data


def plot_validation_results(stats, results_dir, timestamp, agent_type):
    """Create individual plots for validation (same as training_stats.py)."""
    from learning_machines.training_stats import plot_training_statistics
    
    # Use the same plotting function as training
    plot_training_statistics(stats, results_dir, timestamp, agent_type)


def main():
    if len(sys.argv) < 2:
        raise ValueError("Pass --hardware or --simulation")
    mode = sys.argv[1]
    if mode == "--hardware":
        rob = HardwareRobobo(camera=True)
        hw_type = "hardware"
        
        rob.set_phone_tilt_blocking(109, 100) # to see food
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
    episode_data = validate_model(env, agent, NUM_EPISODES, MAX_STEPS)
    env.close()

    # Calculate aggregate metrics
    rewards = [e['reward'] for e in episode_data]
    food_collected = [e['food_collected'] for e in episode_data]
    collisions = [e['collisions'] for e in episode_data]
    steps = [e['steps'] for e in episode_data]
    
    success_rate = float(np.mean([1 if f > 0 else 0 for f in food_collected]))
    collision_free_rate = float(np.mean([1 if c == 0 else 0 for c in collisions]))
    
    # Print summary
    print("\n" + "=" * 60)
    print("VALIDATION RESULTS SUMMARY")
    print("=" * 60)
    print(f"Model: {Path(MODEL_PATH).name}")
    print(f"Agent: {agent_type.upper()}")
    print(f"Mode: {hw_type}")
    print(f"Episodes: {NUM_EPISODES}")
    print()
    print(f"Reward Statistics:")
    print(f"  Mean: {np.mean(rewards):.3f} ± {np.std(rewards):.3f}")
    print(f"  Range: [{np.min(rewards):.3f}, {np.max(rewards):.3f}]")
    print(f"  Median: {np.median(rewards):.3f}")
    print()
    print(f"Food Collection:")
    print(f"  Success Rate: {success_rate:.1%}")
    print(f"  Mean Food: {np.mean(food_collected):.2f} ± {np.std(food_collected):.2f}")
    print(f"  Total Food: {sum(food_collected)}")
    print(f"  Max Food: {np.max(food_collected)}")
    print()
    print(f"Collision Statistics:")
    print(f"  Mean: {np.mean(collisions):.2f} ± {np.std(collisions):.2f}")
    print(f"  Collision-Free Rate: {collision_free_rate:.1%}")
    print(f"  Max Collisions: {np.max(collisions)}")
    print()
    print(f"Episode Length:")
    print(f"  Mean: {np.mean(steps):.1f} ± {np.std(steps):.1f}")
    print(f"  Range: [{np.min(steps)}, {np.max(steps)}]")
    print("=" * 60)

    # Save results and plots to validation folder
    if save_results or not no_plot:
        # Save to validation folder (different from training)
        results_dir = Path("/root/results/validation")
        results_dir.mkdir(parents=True, exist_ok=True)
        
        ts = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
        
        # Save JSON results
        results_file = results_dir / f"validation_{agent_type}_{hw_type}_{ts}.json"
        results = {
            "MODEL_PATH": MODEL_PATH,
            "agent_type": agent_type,
            "mode": hw_type,
            "timestamp": ts,
            "episode_data": episode_data,
            "summary": {
                "mean_reward": float(np.mean(rewards)),
                "std_reward": float(np.std(rewards)),
                "min_reward": float(np.min(rewards)),
                "max_reward": float(np.max(rewards)),
                "success_rate": success_rate,
                "mean_food_collected": float(np.mean(food_collected)),
                "total_food_collected": int(sum(food_collected)),
                "collision_free_rate": collision_free_rate,
            }
        }
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to: {results_file}")
        
        # Generate plots (same as training)
        if not no_plot:
            plot_validation_results(episode_data, str(results_dir), ts, agent_type)
            print(f"\nPlots saved to: {results_dir}")

    sys.exit(0)


if __name__ == "__main__":
    main()