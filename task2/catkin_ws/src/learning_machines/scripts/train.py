#!/usr/bin/env python3

import sys
import os
import json
import numpy as np
from datetime import datetime
import tensorflow as tf

from robobo_interface import SimulationRobobo, HardwareRobobo

from learning_machines import RoboboIREnv, SACAgent, plot_training_statistics

AGENT = "sac"

INIT_MODEL_PATH = None
INSTANCE = None

def get_action_distribution_params(agent, state):
    """Get the distribution parameters (mean, log_std, std) for both wheels."""
    state_reshaped = state.reshape(1, -1).astype(np.float32)
    mean, log_std = agent.actor(state_reshaped, training=False)
    
    # Clip log_std to valid range
    log_std_clipped = tf.clip_by_value(log_std, agent.log_std_min, agent.log_std_max)
    std = tf.exp(log_std_clipped)
    
    # Convert to numpy
    mean_np = mean.numpy()[0]  # Shape: (2,)
    log_std_np = log_std_clipped.numpy()[0]  # Shape: (2,)
    std_np = std.numpy()[0]  # Shape: (2,)
    
    return {
        "mean_left": float(mean_np[0]),
        "mean_right": float(mean_np[1]),
        "log_std_left": float(log_std_np[0]),
        "log_std_right": float(log_std_np[1]),
        "std_left": float(std_np[0]),
        "std_right": float(std_np[1]),
    }

def compute_action_statistics(actions_array):
    """Compute comprehensive statistics on action arrays."""
    if len(actions_array) == 0:
        return {}
    
    actions = np.array(actions_array)
    left_actions = actions[:, 0]
    right_actions = actions[:, 1]
    
    # Basic statistics per wheel
    stats = {
        # Left wheel statistics
        "left_mean": float(np.mean(left_actions)),
        "left_std": float(np.std(left_actions)),
        "left_min": float(np.min(left_actions)),
        "left_max": float(np.max(left_actions)),
        "left_median": float(np.median(left_actions)),
        "left_q25": float(np.percentile(left_actions, 25)),
        "left_q75": float(np.percentile(left_actions, 75)),
        
        # Right wheel statistics
        "right_mean": float(np.mean(right_actions)),
        "right_std": float(np.std(right_actions)),
        "right_min": float(np.min(right_actions)),
        "right_max": float(np.max(right_actions)),
        "right_median": float(np.median(right_actions)),
        "right_q25": float(np.percentile(right_actions, 25)),
        "right_q75": float(np.percentile(right_actions, 75)),
        
        # Joint statistics
        "action_correlation": float(np.corrcoef(left_actions, right_actions)[0, 1]),
        "action_covariance": float(np.cov(left_actions, right_actions)[0, 1]),
        
        # Magnitude statistics
        "mean_magnitude": float(np.mean([np.linalg.norm(a) for a in actions])),
        "std_magnitude": float(np.std([np.linalg.norm(a) for a in actions])),
        "max_magnitude": float(np.max([np.linalg.norm(a) for a in actions])),
        
        # Direction statistics
        "forward_ratio": float(np.mean([(l + r) > 0 for l, r in zip(left_actions, right_actions)])),
        "backward_ratio": float(np.mean([(l + r) < 0 for l, r in zip(left_actions, right_actions)])),
        "turn_left_ratio": float(np.mean([(l - r) > 0 for l, r in zip(left_actions, right_actions)])),
        "turn_right_ratio": float(np.mean([(r - l) > 0 for l, r in zip(left_actions, right_actions)])),
        "straight_ratio": float(np.mean([abs(l - r) < 0.1 for l, r in zip(left_actions, right_actions)])),
        
        # Action range utilization
        "left_range_utilization": float((np.max(left_actions) - np.min(left_actions)) / 2.0),  # Normalized to [-1,1]
        "right_range_utilization": float((np.max(right_actions) - np.min(right_actions)) / 2.0),
    }
    
    return stats

def compute_distribution_statistics(distribution_params_list):
    """Compute statistics on the policy distribution parameters."""
    if len(distribution_params_list) == 0:
        return {}
    
    # Extract arrays
    mean_left = np.array([d["mean_left"] for d in distribution_params_list])
    mean_right = np.array([d["mean_right"] for d in distribution_params_list])
    log_std_left = np.array([d["log_std_left"] for d in distribution_params_list])
    log_std_right = np.array([d["log_std_right"] for d in distribution_params_list])
    std_left = np.array([d["std_left"] for d in distribution_params_list])
    std_right = np.array([d["std_right"] for d in distribution_params_list])
    
    stats = {
        # Mean statistics
        "mean_left_mean": float(np.mean(mean_left)),
        "mean_left_std": float(np.std(mean_left)),
        "mean_right_mean": float(np.mean(mean_right)),
        "mean_right_std": float(np.std(mean_right)),
        
        # Log std statistics (exploration measure)
        "log_std_left_mean": float(np.mean(log_std_left)),
        "log_std_left_std": float(np.std(log_std_left)),
        "log_std_right_mean": float(np.mean(log_std_right)),
        "log_std_right_std": float(np.std(log_std_right)),
        
        # Std statistics
        "std_left_mean": float(np.mean(std_left)),
        "std_left_std": float(np.std(std_left)),
        "std_right_mean": float(np.mean(std_right)),
        "std_right_std": float(np.std(std_right)),
        
        # Distribution correlation
        "mean_correlation": float(np.corrcoef(mean_left, mean_right)[0, 1]),
        "std_correlation": float(np.corrcoef(std_left, std_right)[0, 1]),
        
        # Exploration metrics (higher std = more exploration)
        "mean_exploration_left": float(np.mean(std_left)),
        "mean_exploration_right": float(np.mean(std_right)),
        "total_exploration": float(np.mean(std_left) + np.mean(std_right)),
    }
    
    return stats

def main():
    if len(sys.argv) < 2:
        raise ValueError("Pass --hardware or --simulation")
    mode = sys.argv[1]
    if mode == "--hardware":
        rob = HardwareRobobo(camera=True)
        INSTANCE = "hardware"
    elif mode == "--simulation":
        rob = SimulationRobobo()
        INSTANCE = "simulation"
    else:
        raise ValueError("Invalid mode")

    num_episodes = 100
    max_steps = 100

    env = RoboboIREnv(rob=rob, max_steps=max_steps)

    # create a small sample to infer dims
    sample_obs, _ = env.reset()
    state_dim = int(np.array(sample_obs).reshape(-1).shape[0])

    agent = SACAgent(state_dim=state_dim, action_dim=2)

    # Load initial model if provided
    if INIT_MODEL_PATH:
        agent.load_model(INIT_MODEL_PATH)
        print(f"Initialized training from model: {INIT_MODEL_PATH}")

    stats = []

    # Make logging directory
    ts = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    results_dir = f"/root/results/{AGENT}_{INSTANCE}_{ts}"
    os.makedirs(results_dir, exist_ok=True)

    # Save properties file
    properties = {
        **agent.get_properties(),
        "num_episodes": int(num_episodes),
        "num_steps": int(max_steps),
        "init_model_path": INIT_MODEL_PATH,
        "instance": INSTANCE,
        "num_image_detection_bands": int(env.num_image_detection_bands),
    }
    with open(os.path.join(results_dir, "properties.json"), "w") as f:
        json.dump(properties, f, indent=2)

    log_file_path = os.path.join(results_dir, f"training_log_{ts}.txt")
    log_file = open(log_file_path, 'w')
    log_file.write(f"Training Log - Episode | Step | State | Green Detection Bands | Action | Distribution Params\n")
    log_file.write("=" * 200 + "\n")

    # Set phone tilt to see food
    rob.set_phone_tilt_blocking(109, 100)

    for ep in range(num_episodes):
        obs, _ = env.reset()
        total_reward = 0.0
        episode_losses = []
        episode_collisions = 0
        episode_food_collected = 0
        
        # Action space tracking
        episode_actions = []
        episode_distribution_params = []
        
        for t in range(max_steps):
            # Get distribution parameters BEFORE sampling action
            dist_params = get_action_distribution_params(agent, obs)
            episode_distribution_params.append(dist_params)
            
            # Select continuous action (samples from the distribution)
            a = agent.select_action(obs, training=True)
            episode_actions.append(a.copy())
            
            # Format state as readable string
            state_str = "[" + ", ".join([f"{s:.3f}" for s in obs[:8]]) + "]"
            # Extract all K green detection bands
            num_bands = env.num_image_detection_bands
            green_bands = obs[8:8+num_bands]
            green_str = "[" + ", ".join([f"{g:.3f}" for g in green_bands]) + "]"

            # Format action as readable string
            action_str = f"[L:{a[0]:.3f}, R:{a[1]:.3f}]"
            
            # Format distribution parameters
            dist_str = f"μL:{dist_params['mean_left']:.3f} σL:{dist_params['std_left']:.3f} | μR:{dist_params['mean_right']:.3f} σR:{dist_params['std_right']:.3f}"
            
            # Print to screen
            print(f"\n--- Episode {ep+1} | Step {t+1} ---")
            print(f"State (IRs): {state_str}")
            print(f"Green Detection Bands: {green_str}")
            print(f"Action (wheel speeds): {action_str}")
            print(f"Policy Distribution: {dist_str}")
            
            # Write to log file
            log_file.write(f"Episode {ep+1} | Step {t+1} | ")
            log_file.write(f"State: {state_str} | ")
            log_file.write(f"Green Bands: {green_str} | ")
            log_file.write(f"Action: {action_str} | ")
            log_file.write(f"Dist: {dist_str}\n")
            log_file.flush()
            
            # Execute action
            next_obs, reward, done, truncated, info = env.step(a)
            
            # Track food collection
            if 'food_collected' in info and info['food_collected'] > 0:
                episode_food_collected += info['food_collected']
                print(f">>> FOOD COLLECTED! Total: {episode_food_collected}")
            
            # Track collisions
            if env.detect_collision(next_obs):
                episode_collisions += 1
            
            agent.replay_buffer.add(obs, a, reward, next_obs, done or truncated)
            loss = agent.train_step()
            
            # Track loss
            if loss is not None:
                episode_losses.append(loss)
            
            obs = next_obs
            total_reward += reward
            rob.sleep(0.2)
            if done or truncated:
                print(f"Episode finished after {t+1} timesteps")
                break
        
        # Compute action space statistics
        action_stats = compute_action_statistics(episode_actions)
        distribution_stats = compute_distribution_statistics(episode_distribution_params)
        
        # Store comprehensive statistics
        episode_stat = {
            "episode": int(ep),
            "steps": int(t + 1),
            "reward": float(total_reward),
            "collisions": int(episode_collisions),
            "food_collected": int(episode_food_collected),
            "mean_loss": float(np.mean(episode_losses)) if episode_losses else None,
            
            # Action space statistics - sampled actions
            **action_stats,
            
            # Policy distribution statistics
            **distribution_stats,
        }
        stats.append(episode_stat)

        # Save intermediate model
        if ep % 20 == 0:
            intermediate_model_path = os.path.join(results_dir, f"{AGENT}_model_ep{ep+1}.h5")
            agent.save_model(intermediate_model_path)
            with open(os.path.join(results_dir, f"stats_{ts}.json"), "w") as f:
                json.dump(stats, f, indent=2)

        print(f"\nEpisode {ep+1}/{num_episodes}  reward={total_reward:.2f} collisions={episode_collisions} food={episode_food_collected}")
        print(f"  Action Stats: L={action_stats.get('left_mean', 0):.3f}±{action_stats.get('left_std', 0):.3f} | R={action_stats.get('right_mean', 0):.3f}±{action_stats.get('right_std', 0):.3f}")
        print(f"  Policy Dist: μL={distribution_stats.get('mean_left_mean', 0):.3f} σL={distribution_stats.get('std_left_mean', 0):.3f} | μR={distribution_stats.get('mean_right_mean', 0):.3f} σR={distribution_stats.get('std_right_mean', 0):.3f}")
        print(f"  Exploration: {distribution_stats.get('total_exploration', 0):.4f} | Correlation: {action_stats.get('action_correlation', 0):.3f}")

    # Close log file
    log_file.close()

    # Save model and stats
    model_path = os.path.join(results_dir, f"{AGENT}_model_final.h5")
    agent.save_model(model_path)
    with open(os.path.join(results_dir, f"stats_{ts}.json"), "w") as f:
        json.dump(stats, f, indent=2)
    
    # Create visualizations using the separate function
    plot_training_statistics(stats, results_dir, ts, AGENT)
    
    print(f"\nSaved model to {model_path}")
    print(f"Saved log to {log_file_path}")
    print(f"Saved stats to {os.path.join(results_dir, f'stats_{ts}.json')}")

    env.close()


if __name__ == "__main__":
    main()