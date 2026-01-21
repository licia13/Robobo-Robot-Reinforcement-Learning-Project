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
import tensorflow as tf

from robobo_interface import HardwareRobobo, SimulationRobobo
from learning_machines import RoboboIREnv, SACAgent

# Agent selection: change default here or pass `--agent sac` on CLI. Options: 'dqn', 'sac'
AGENT = "sac"
timestamp = "15-01-2026_17-41-54"
MODEL_PATH = f"/root/results/{AGENT}_simulation_{timestamp}/{AGENT}_model_final.h5"
NUM_EPISODES = 50
MAX_STEPS = 150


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
        return {"mean": q_mean, "min": q_min, "max": q_max}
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
        "action_correlation": float(np.corrcoef(left_actions, right_actions)[0, 1]),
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
        
        # NEW: Add these tracking lists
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
            episode_green_values.append(obs[8:].copy())
            
            episode_reward += reward
            obs = next_obs
            
            if terminated or truncated:
                break
        
        # Compute episode statistics
        episode_states_array = np.array(episode_states)
        episode_actions_array = np.array(episode_actions)
        episode_ir_array = np.array(episode_ir_values) if episode_ir_values else np.array([])
        episode_green_array = np.array(episode_green_values) if episode_green_values else np.array([])
        
        # Compute action and distribution statistics
        action_stats = compute_action_statistics(episode_actions)
        distribution_stats = compute_distribution_statistics(episode_distribution_params)
        
        episode_rewards.append(episode_reward)
        episode_collisions.append(collisions)
        episode_lengths.append(t + 1)
        episode_food_collected.append(food_collected)
        
        # Store detailed episode data with ALL metrics
        episode_data.append({
            "episode": ep,
            "reward": float(episode_reward),
            "collisions": int(collisions),
            "length": int(t + 1),
            "food_collected": int(food_collected),
            "success": bool(food_collected > 0),
            "collision_free": bool(collisions == 0),
            
            # Navigation metrics
            "mean_ir_activation": float(np.mean(episode_ir_array)) if len(episode_ir_array) > 0 else 0.0,
            "max_ir_activation": float(np.max(episode_ir_array)) if len(episode_ir_array) > 0 else 0.0,
            "min_ir_activation": float(np.min(episode_ir_array)) if len(episode_ir_array) > 0 else 0.0,
            "std_ir_activation": float(np.std(episode_ir_array)) if len(episode_ir_array) > 0 else 0.0,
            "mean_ir_per_sensor": [float(x) for x in np.mean(episode_ir_array, axis=0)] if len(episode_ir_array) > 0 else [],
            
            # Green detection metrics
            "mean_green_detection": float(np.mean(episode_green_array)) if len(episode_green_array) > 0 else 0.0,
            "max_green_detection": float(np.max(episode_green_array)) if len(episode_green_array) > 0 else 0.0,
            "min_green_detection": float(np.min(episode_green_array)) if len(episode_green_array) > 0 else 0.0,
            "green_detection_std": float(np.std(episode_green_array)) if len(episode_green_array) > 0 else 0.0,
            "mean_green_per_band": [float(x) for x in np.mean(episode_green_array, axis=0)] if len(episode_green_array) > 0 else [],
            "green_detected": bool(np.max(episode_green_array) > 0.1) if len(episode_green_array) > 0 else False,
            
            # Q-value statistics
            "mean_q_value": float(np.mean([q["mean"] for q in episode_q_values])) if episode_q_values else None,
            "std_q_value": float(np.std([q["mean"] for q in episode_q_values])) if episode_q_values else None,
            "min_q_value": float(np.min([q["min"] for q in episode_q_values])) if episode_q_values else None,
            "max_q_value": float(np.max([q["max"] for q in episode_q_values])) if episode_q_values else None,
            
            # Policy entropy
            "mean_policy_entropy": float(np.mean(episode_entropies)) if episode_entropies else None,
            "std_policy_entropy": float(np.std(episode_entropies)) if episode_entropies else None,
            "min_policy_entropy": float(np.min(episode_entropies)) if episode_entropies else None,
            "max_policy_entropy": float(np.max(episode_entropies)) if episode_entropies else None,
            
            # Action metrics (from action_stats)
            "mean_action_magnitude": action_stats.get("mean_magnitude", 0.0),
            "max_action_magnitude": action_stats.get("max_magnitude", 0.0),
            "mean_left_wheel": action_stats.get("left_mean", 0.0),
            "mean_right_wheel": action_stats.get("right_mean", 0.0),
            "left_wheel_min": action_stats.get("left_min", 0.0),
            "left_wheel_max": action_stats.get("left_max", 0.0),
            "right_wheel_min": action_stats.get("right_min", 0.0),
            "right_wheel_max": action_stats.get("right_max", 0.0),
            "action_correlation": action_stats.get("action_correlation", 0.0),
            "forward_movement_ratio": action_stats.get("forward_ratio", 0.0),
            "turn_left_ratio": action_stats.get("turn_left_ratio", 0.0),
            "turn_right_ratio": action_stats.get("turn_right_ratio", 0.0),
            
            # Policy distribution statistics
            "policy_mean_left": distribution_stats.get("mean_left_mean", 0.0),
            "policy_mean_right": distribution_stats.get("mean_right_mean", 0.0),
            "policy_std_left": distribution_stats.get("std_left_mean", 0.0),
            "policy_std_right": distribution_stats.get("std_right_mean", 0.0),
            "total_exploration": distribution_stats.get("total_exploration", 0.0),
            
            # Timing metrics
            "time_to_first_collision": int(collision_timesteps[0]) if collision_timesteps else None,
            "time_to_first_food": int(food_timesteps[0]) if food_timesteps else None,
            
            # Reward metrics
            "mean_reward_per_step": float(np.mean(episode_rewards_per_step)) if episode_rewards_per_step else 0.0,
            "max_reward_per_step": float(np.max(episode_rewards_per_step)) if episode_rewards_per_step else 0.0,
            "min_reward_per_step": float(np.min(episode_rewards_per_step)) if episode_rewards_per_step else 0.0,
            "reward_std": float(np.std(episode_rewards_per_step)) if episode_rewards_per_step else 0.0,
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
        
        # Q-value statistics (aggregated)
        "mean_q_value": float(np.mean([e["mean_q_value"] for e in episode_data if e["mean_q_value"] is not None])) if any(e["mean_q_value"] is not None for e in episode_data) else None,
        "std_q_value": float(np.std([e["mean_q_value"] for e in episode_data if e["mean_q_value"] is not None])) if any(e["mean_q_value"] is not None for e in episode_data) else None,
        "min_q_value": float(np.min([e["min_q_value"] for e in episode_data if e["min_q_value"] is not None])) if any(e["min_q_value"] is not None for e in episode_data) else None,
        "max_q_value": float(np.max([e["max_q_value"] for e in episode_data if e["max_q_value"] is not None])) if any(e["max_q_value"] is not None for e in episode_data) else None,
        
        # Policy entropy statistics (aggregated)
        "mean_policy_entropy": float(np.mean([e["mean_policy_entropy"] for e in episode_data if e["mean_policy_entropy"] is not None])) if any(e["mean_policy_entropy"] is not None for e in episode_data) else None,
        "std_policy_entropy": float(np.std([e["mean_policy_entropy"] for e in episode_data if e["mean_policy_entropy"] is not None])) if any(e["mean_policy_entropy"] is not None for e in episode_data) else None,
        "min_policy_entropy": float(np.min([e["min_policy_entropy"] for e in episode_data if e["min_policy_entropy"] is not None])) if any(e["min_policy_entropy"] is not None for e in episode_data) else None,
        "max_policy_entropy": float(np.max([e["max_policy_entropy"] for e in episode_data if e["max_policy_entropy"] is not None])) if any(e["max_policy_entropy"] is not None for e in episode_data) else None,
        
        # Navigation metrics (aggregated)
        "mean_ir_activation": float(np.mean([e["mean_ir_activation"] for e in episode_data])),
        "mean_max_ir_activation": float(np.mean([e["max_ir_activation"] for e in episode_data])),
        "mean_min_ir_activation": float(np.mean([e["min_ir_activation"] for e in episode_data])),
        
        # Green detection metrics (aggregated)
        "mean_green_detection": float(np.mean([e["mean_green_detection"] for e in episode_data])),
        "mean_max_green_detection": float(np.mean([e["max_green_detection"] for e in episode_data])),
        "mean_min_green_detection": float(np.mean([e["min_green_detection"] for e in episode_data])),
        "green_detection_rate": float(np.mean([1 if e["green_detected"] else 0 for e in episode_data])),
        
        # Action metrics (aggregated)
        "mean_action_magnitude": float(np.mean([e["mean_action_magnitude"] for e in episode_data])),
        "mean_max_action_magnitude": float(np.mean([e["max_action_magnitude"] for e in episode_data])),
        "mean_forward_movement_ratio": float(np.mean([e["forward_movement_ratio"] for e in episode_data])),
        "mean_action_correlation": float(np.mean([e["action_correlation"] for e in episode_data])),
        
        # Policy distribution metrics (aggregated)
        "mean_policy_exploration": float(np.mean([e["total_exploration"] for e in episode_data])),
        "mean_policy_std_left": float(np.mean([e["policy_std_left"] for e in episode_data])),
        "mean_policy_std_right": float(np.mean([e["policy_std_right"] for e in episode_data])),
        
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
    """Generate individual plots for validation results with min/max."""
    episode_data = metrics['episode_data']
    episodes = list(range(1, len(episode_data) + 1))
    
    # Extract metrics
    rewards = [e['reward'] for e in episode_data]
    food_collected = [e['food_collected'] for e in episode_data]
    collisions = [e['collisions'] for e in episode_data]
    lengths = [e['length'] for e in episode_data]
    
    # Q-values
    q_values = [e.get('mean_q_value', 0) for e in episode_data if e.get('mean_q_value') is not None]
    q_stds = [e.get('std_q_value', 0) for e in episode_data if e.get('mean_q_value') is not None]
    q_mins = [e.get('min_q_value', 0) for e in episode_data if e.get('min_q_value') is not None]
    q_maxs = [e.get('max_q_value', 0) for e in episode_data if e.get('max_q_value') is not None]
    q_episodes = [i+1 for i, e in enumerate(episode_data) if e.get('mean_q_value') is not None]
    
    # Entropy
    entropies = [e.get('mean_policy_entropy', 0) for e in episode_data if e.get('mean_policy_entropy') is not None]
    entropy_stds = [e.get('std_policy_entropy', 0) for e in episode_data if e.get('std_policy_entropy') is not None]
    entropy_mins = [e.get('min_policy_entropy', 0) for e in episode_data if e.get('min_policy_entropy') is not None]
    entropy_maxs = [e.get('max_policy_entropy', 0) for e in episode_data if e.get('max_policy_entropy') is not None]
    ent_episodes = [i+1 for i, e in enumerate(episode_data) if e.get('mean_policy_entropy') is not None]
    
    # IR and Green
    mean_ir = [e['mean_ir_activation'] for e in episode_data]
    max_ir = [e['max_ir_activation'] for e in episode_data]
    min_ir = [e.get('min_ir_activation', 0) for e in episode_data]
    mean_green = [e['mean_green_detection'] for e in episode_data]
    max_green = [e['max_green_detection'] for e in episode_data]
    min_green = [e.get('min_green_detection', 0) for e in episode_data]
    
    # Actions
    action_mag = [e['mean_action_magnitude'] for e in episode_data]
    action_mag_max = [e.get('max_action_magnitude', 0) for e in episode_data]
    left_mean = [e['mean_left_wheel'] for e in episode_data]
    right_mean = [e['mean_right_wheel'] for e in episode_data]
    left_min = [e.get('left_wheel_min', 0) for e in episode_data]
    left_max = [e.get('left_wheel_max', 0) for e in episode_data]
    right_min = [e.get('right_wheel_min', 0) for e in episode_data]
    right_max = [e.get('right_wheel_max', 0) for e in episode_data]
    action_corr = [e['action_correlation'] for e in episode_data]
    
    # Policy
    policy_mean_left = [e.get('policy_mean_left', 0) for e in episode_data]
    policy_mean_right = [e.get('policy_mean_right', 0) for e in episode_data]
    policy_std_left = [e.get('policy_std_left', 0) for e in episode_data]
    policy_std_right = [e.get('policy_std_right', 0) for e in episode_data]
    total_exploration = [e.get('total_exploration', 0) for e in episode_data]
    
    # Reward per step
    mean_reward_step = [e['mean_reward_per_step'] for e in episode_data]
    max_reward_step = [e.get('max_reward_per_step', 0) for e in episode_data]
    min_reward_step = [e.get('min_reward_per_step', 0) for e in episode_data]
    
    results_dir = output_path.parent
    timestamp = output_path.stem.split('_')[-1] if '_' in output_path.stem else "validation"
    plots_created = []
    
    # 1. Episode Rewards
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, rewards, alpha=0.6, color='blue', marker='o', markersize=3, linewidth=1.5)
    ax.axhline(y=metrics['mean_reward'], color='red', linestyle='--', linewidth=2, label=f"Mean: {metrics['mean_reward']:.3f}")
    ax.axhline(y=metrics['min_reward'], color='green', linestyle='--', alpha=0.5, label=f"Min: {metrics['min_reward']:.3f}")
    ax.axhline(y=metrics['max_reward'], color='orange', linestyle='--', alpha=0.5, label=f"Max: {metrics['max_reward']:.3f}")
    ax.fill_between(episodes, 
                     metrics['mean_reward'] - metrics['std_reward'],
                     metrics['mean_reward'] + metrics['std_reward'],
                     alpha=0.2, color='red', label=f"±1 std")
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title('Episode Rewards - Validation', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    reward_path = results_dir / f"validation_plot_rewards_{timestamp}.png"
    plt.savefig(reward_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(reward_path)
    
    # 2. Food Collected
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(episodes, food_collected, alpha=0.7, color='green', edgecolor='black')
    ax.axhline(y=metrics['mean_food_collected'], color='red', linestyle='--', linewidth=2, label=f"Mean: {metrics['mean_food_collected']:.2f}")
    ax.axhline(y=metrics['max_food_collected'], color='orange', linestyle='--', linewidth=2, label=f"Max: {metrics['max_food_collected']}")
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Food Collected', fontsize=12)
    ax.set_title(f'Food Collection (Success Rate: {metrics["success_rate"]:.1%})', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    food_path = results_dir / f"validation_plot_food_{timestamp}.png"
    plt.savefig(food_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(food_path)
    
    # 3. Q-Values
    if q_values:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(q_episodes, q_values, color='cyan', label='Mean Q-Value', linewidth=2)
        ax.fill_between(q_episodes, q_mins, q_maxs, alpha=0.2, color='cyan', label='Min-Max Range')
        if q_stds:
            ax.fill_between(q_episodes,
                           [q - std for q, std in zip(q_values, q_stds)],
                           [q + std for q, std in zip(q_values, q_stds)],
                           alpha=0.3, color='blue', label='±1 std')
        ax.plot(q_episodes, q_mins, color='blue', linestyle='--', alpha=0.7, linewidth=1.5, label=f'Min: {np.min(q_mins):.3f}')
        ax.plot(q_episodes, q_maxs, color='red', linestyle='--', alpha=0.7, linewidth=1.5, label=f'Max: {np.max(q_maxs):.3f}')
        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Q-Value', fontsize=12)
        ax.set_title('Q-Value Evolution - Validation', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        q_path = results_dir / f"validation_plot_qvalues_{timestamp}.png"
        plt.savefig(q_path, dpi=150, bbox_inches='tight')
        plt.close()
        plots_created.append(q_path)
    
    # 4. Policy Entropy
    if entropies:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(ent_episodes, entropies, color='purple', label='Mean Entropy', linewidth=2)
        if entropy_mins and entropy_maxs:
            ax.fill_between(ent_episodes, entropy_mins, entropy_maxs, alpha=0.2, color='purple', label='Min-Max Range')
        if entropy_stds:
            ax.fill_between(ent_episodes,
                           [e - std for e, std in zip(entropies, entropy_stds)],
                           [e + std for e, std in zip(entropies, entropy_stds)],
                           alpha=0.3, color='magenta', label='±1 std')
        if entropy_mins:
            ax.plot(ent_episodes, entropy_mins, color='blue', linestyle='--', alpha=0.7, linewidth=1.5, label=f'Min: {np.min(entropy_mins):.3f}')
        if entropy_maxs:
            ax.plot(ent_episodes, entropy_maxs, color='red', linestyle='--', alpha=0.7, linewidth=1.5, label=f'Max: {np.max(entropy_maxs):.3f}')
        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Entropy', fontsize=12)
        ax.set_title('Policy Entropy - Validation', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        entropy_path = results_dir / f"validation_plot_entropy_{timestamp}.png"
        plt.savefig(entropy_path, dpi=150, bbox_inches='tight')
        plt.close()
        plots_created.append(entropy_path)
    
    # 5. IR Sensor Activation
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, mean_ir, color='red', label='Mean IR', linewidth=2)
    ax.plot(episodes, max_ir, color='darkred', label='Max IR', linewidth=2, linestyle='--')
    ax.plot(episodes, min_ir, color='lightcoral', label='Min IR', linewidth=2, linestyle='--')
    ax.fill_between(episodes, min_ir, max_ir, alpha=0.2, color='red', label='Min-Max Range')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('IR Activation', fontsize=12)
    ax.set_title('IR Sensor Activation - Validation', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    ir_path = results_dir / f"validation_plot_ir_{timestamp}.png"
    plt.savefig(ir_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(ir_path)
    
    # 6. Green Detection
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, mean_green, color='lime', label='Mean Green', linewidth=2)
    ax.plot(episodes, max_green, color='green', label='Max Green', linewidth=2, linestyle='--')
    ax.plot(episodes, min_green, color='lightgreen', label='Min Green', linewidth=2, linestyle='--')
    ax.fill_between(episodes, min_green, max_green, alpha=0.2, color='green', label='Min-Max Range')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Green Detection', fontsize=12)
    ax.set_title(f'Green Detection (Rate: {metrics["green_detection_rate"]:.1%})', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    green_path = results_dir / f"validation_plot_green_{timestamp}.png"
    plt.savefig(green_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(green_path)
    
    # 7. Action Magnitude
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, action_mag, color='orange', label='Mean Magnitude', linewidth=2)
    if action_mag_max:
        ax.plot(episodes, action_mag_max, color='red', label='Max Magnitude', linewidth=2, linestyle='--')
    ax.axhline(y=np.min(action_mag), color='blue', linestyle='--', alpha=0.5, label=f'Min: {np.min(action_mag):.3f}')
    ax.axhline(y=np.max(action_mag), color='green', linestyle='--', alpha=0.5, label=f'Max: {np.max(action_mag):.3f}')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Action Magnitude', fontsize=12)
    ax.set_title('Action Magnitude - Validation', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    mag_path = results_dir / f"validation_plot_action_magnitude_{timestamp}.png"
    plt.savefig(mag_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(mag_path)
    
    # 8. Action Mean (Left vs Right)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, left_mean, color='blue', label='Left Wheel Mean', linewidth=2)
    ax.plot(episodes, right_mean, color='red', label='Right Wheel Mean', linewidth=2)
    ax.fill_between(episodes, left_min, left_max, alpha=0.2, color='blue', label='Left Min-Max')
    ax.fill_between(episodes, right_min, right_max, alpha=0.2, color='red', label='Right Min-Max')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Action Mean', fontsize=12)
    ax.set_title('Action Mean (Left vs Right) - Validation', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    action_mean_path = results_dir / f"validation_plot_action_mean_{timestamp}.png"
    plt.savefig(action_mean_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(action_mean_path)
    
    # 9. Policy Distribution Std (Exploration)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, policy_std_left, color='blue', label='Policy Std Left', linewidth=2)
    ax.plot(episodes, policy_std_right, color='red', label='Policy Std Right', linewidth=2)
    ax.plot(episodes, total_exploration, color='purple', label='Total Exploration', linewidth=2, linestyle='--')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Policy Standard Deviation', fontsize=12)
    ax.set_title('Policy Distribution Std (Exploration) - Validation', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    policy_std_path = results_dir / f"validation_plot_policy_std_{timestamp}.png"
    plt.savefig(policy_std_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(policy_std_path)
    
    # 10. Action Correlation
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, action_corr, color='orange', linewidth=2)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    ax.axhline(y=np.min(action_corr), color='red', linestyle='--', alpha=0.5, label=f'Min: {np.min(action_corr):.3f}')
    ax.axhline(y=np.max(action_corr), color='green', linestyle='--', alpha=0.5, label=f'Max: {np.max(action_corr):.3f}')
    ax.axhline(y=np.mean(action_corr), color='blue', linestyle=':', alpha=0.5, label=f'Mean: {np.mean(action_corr):.3f}')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Correlation', fontsize=12)
    ax.set_title('Action Correlation - Validation', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    corr_path = results_dir / f"validation_plot_action_correlation_{timestamp}.png"
    plt.savefig(corr_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(corr_path)
    
    # 11. Reward Per Step
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, mean_reward_step, color='blue', label='Mean Reward/Step', linewidth=2)
    ax.plot(episodes, max_reward_step, color='green', label='Max Reward/Step', linewidth=2, linestyle='--')
    ax.plot(episodes, min_reward_step, color='red', label='Min Reward/Step', linewidth=2, linestyle='--')
    ax.fill_between(episodes, min_reward_step, max_reward_step, alpha=0.2, color='blue', label='Min-Max Range')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Reward Per Step', fontsize=12)
    ax.set_title('Reward Per Step - Validation', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    reward_step_path = results_dir / f"validation_plot_reward_per_step_{timestamp}.png"
    plt.savefig(reward_step_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(reward_step_path)
    
    # 12. Collisions
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(episodes, collisions, alpha=0.7, color='red', edgecolor='black')
    ax.axhline(y=metrics['max_collisions'], color='darkred', linestyle='--', linewidth=2, label=f'Max: {metrics["max_collisions"]}')
    ax.axhline(y=metrics['mean_collisions'], color='orange', linestyle='--', linewidth=2, label=f'Mean: {metrics["mean_collisions"]:.2f}')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Collisions', fontsize=12)
    ax.set_title(f'Collisions (Collision-Free: {metrics["collision_free_rate"]:.1%})', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    collision_path = results_dir / f"validation_plot_collisions_{timestamp}.png"
    plt.savefig(collision_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(collision_path)
    
    # 13. Episode Lengths
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, lengths, alpha=0.6, color='green', marker='o', markersize=3, linewidth=1.5)
    ax.axhline(y=metrics['mean_length'], color='darkgreen', linestyle='--', linewidth=2, label=f"Mean: {metrics['mean_length']:.1f}")
    ax.axhline(y=metrics['min_length'], color='blue', linestyle='--', alpha=0.5, label=f"Min: {metrics['min_length']}")
    ax.axhline(y=metrics['max_length'], color='orange', linestyle='--', alpha=0.5, label=f"Max: {metrics['max_length']}")
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Steps', fontsize=12)
    ax.set_title('Episode Lengths - Validation', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    length_path = results_dir / f"validation_plot_lengths_{timestamp}.png"
    plt.savefig(length_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(length_path)
    
    print(f"\nCreated {len(plots_created)} individual validation plots:")
    for p in plots_created:
        print(f"  - {p.name}")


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
    print(f"  Range: [{metrics['min_length']}, {metrics['max_length']}]")
    print()
    print(f"Navigation:")
    print(f"  Mean IR Activation: {metrics['mean_ir_activation']:.4f}")
    print(f"  Green Detection Rate: {metrics['green_detection_rate']:.1%}")
    print(f"  Mean Green Detection: {metrics['mean_green_detection']:.4f}")
    if metrics.get('mean_q_value') is not None:
        print()
        print(f"Q-Value Statistics:")
        print(f"  Mean: {metrics['mean_q_value']:.4f} ± {metrics['std_q_value']:.4f}")
        print(f"  Range: [{metrics['min_q_value']:.4f}, {metrics['max_q_value']:.4f}]")
    if metrics.get('mean_policy_entropy') is not None:
        print()
        print(f"Policy Entropy:")
        print(f"  Mean: {metrics['mean_policy_entropy']:.4f} ± {metrics['std_policy_entropy']:.4f}")
        print(f"  Range: [{metrics['min_policy_entropy']:.4f}, {metrics['max_policy_entropy']:.4f}]")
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