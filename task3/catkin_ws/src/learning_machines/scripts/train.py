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
            "q2": q2_val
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
        # Entropy of Gaussian: 0.5 * log(2*pi*e*sigma^2) per dimension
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
        "std_left_std": float(np.std(std_left)),
        "std_right_std": float(np.std(std_right)),
        "total_exploration": float(np.mean(std_left) + np.mean(std_right)),
    }
    return stats

def main():
    global INSTANCE
    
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
    max_steps = 200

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
        "num_green_bands": int(env.num_green_bands),
        "num_red_blocks": int(env.num_red_blocks),
    }
    with open(os.path.join(results_dir, "properties.json"), "w") as f:
        json.dump(properties, f, indent=2)

    log_file_path = os.path.join(results_dir, f"training_log_{ts}.txt")
    log_file = open(log_file_path, 'w')
    log_file.write(f"Training Log - Episode | Step | State | Green Bands | Red Grid (5x5) | Action | Distribution Params\n")
    log_file.write("=" * 200 + "\n")

    # Set phone tilt to see food
    rob.set_phone_tilt_blocking(109, 100)

    for ep in range(num_episodes):
        obs, _ = env.reset()
        total_reward = 0.0
        episode_losses = []
        episode_actor_losses = []
        episode_critic_losses = []
        episode_collisions = 0
        episode_food_collected = 0
        
        # Action space tracking
        episode_actions = []
        episode_distribution_params = []
        
        # Additional tracking for comprehensive statistics
        episode_states = []
        episode_ir_values = []
        episode_green_values = []
        episode_red_values = []
        episode_rewards_per_step = []
        episode_q_values = []
        episode_q1_values = []
        episode_q2_values = []
        episode_entropies = []
        episode_alphas = []
        episode_replay_buffer_sizes = []

        for t in range(max_steps):
            # Get distribution parameters BEFORE sampling action
            dist_params = get_action_distribution_params(agent, obs)
            episode_distribution_params.append(dist_params)
            
            # Compute Q-value and entropy
            q_val = compute_q_value_stats(agent, obs)
            if q_val:
                episode_q_values.append(q_val)
                episode_q1_values.append(q_val.get("q1", 0))
                episode_q2_values.append(q_val.get("q2", 0))
            entropy = compute_policy_entropy(agent, obs)
            if entropy is not None:
                episode_entropies.append(entropy)
            
            # Select continuous action (samples from the distribution)
            a = agent.select_action(obs, training=True)
            episode_actions.append(a.copy())
            
            # Track states and observations
            episode_states.append(obs.copy())
            episode_ir_values.append(obs[:8].copy())
            episode_green_values.append(obs[8:13].copy())  # 5 green bands
            episode_red_values.append(obs[13:38].copy())  # 25 red blocks
            
            # Format state as readable string
            state_str = "[" + ", ".join([f"{s:.3f}" for s in obs[:8]]) + "]"
            green_bands = obs[8:13]
            green_str = "[" + ", ".join([f"{g:.2f}" for g in green_bands]) + "]"
            red_grid = obs[13:38]
            red_str = "[" + ", ".join([f"{r:.2f}" for r in red_grid]) + "]"

            # Format action as readable string
            action_str = f"[L:{a[0]:.3f}, R:{a[1]:.3f}]"
            
            # Format distribution parameters
            dist_str = f"μL:{dist_params['mean_left']:.3f} σL:{dist_params['std_left']:.3f} | μR:{dist_params['mean_right']:.3f} σR:{dist_params['std_right']:.3f}"
            
            # Print to screen
            print(f"\n--- Episode {ep+1} | Step {t+1} ---")
            print(f"State (IRs): {state_str}")
            print(f"Green Bands: {green_str}")
            print(f"Red Grid: {red_str}")
            print(f"Action (wheel speeds): {action_str}")
            print(f"Policy Distribution: {dist_str}")
            
            # Write to log file
            log_file.write(f"Episode {ep+1} | Step {t+1} | ")
            log_file.write(f"State: {state_str} | ")
            log_file.write(f"Green: {green_str} | ")
            log_file.write(f"Red: {red_str} | ")
            log_file.write(f"Action: {action_str} | ")
            log_file.write(f"Dist: {dist_str}\n")
            log_file.flush()
            
            # Execute action
            next_obs, reward, done, truncated, info = env.step(a)
            
            # Track rewards
            episode_rewards_per_step.append(reward)
            
            # Track food collection
            if 'food_collected' in info and info['food_collected'] > 0:
                episode_food_collected += info['food_collected']
                print(f">>> FOOD COLLECTED! Total: {episode_food_collected}")
            
            # Track collisions
            if env.detect_collision(next_obs):
                episode_collisions += 1
            
            agent.replay_buffer.add(obs, a, reward, next_obs, done or truncated)
            loss_dict = agent.train_step()
            
            # Track losses
            if loss_dict:
                if isinstance(loss_dict, dict):
                    episode_critic_losses.append(loss_dict.get("critic_loss", 0))
                    episode_actor_losses.append(loss_dict.get("actor_loss", 0))

                    print(f"Actor Loss: {loss_dict.get('actor_loss', 0):.4f}")
                    print(f"Critic Loss: {loss_dict.get('critic_loss', 0):.4f}")

                    episode_alphas.append(loss_dict.get("alpha", agent.alpha))
                    episode_replay_buffer_sizes.append(loss_dict.get("replay_buffer_size", 0))
                    loss = loss_dict.get("critic_loss", 0)  # For backward compatibility
                    
                    # Extract Q-values from train_step() return
                    q1_val = loss_dict.get("q1_value")
                    q2_val = loss_dict.get("q2_value")
                    if q1_val is not None:
                        episode_q1_values.append(q1_val)
                    if q2_val is not None:
                        episode_q2_values.append(q2_val) # For backward compatibility
                else:
                    # Handle old format (just float)
                    episode_critic_losses.append(loss_dict)
                    loss = loss_dict
            else:
                loss = None
            
            # Track loss for backward compatibility
            if loss is not None:
                episode_losses.append(loss)
            
            obs = next_obs
            total_reward += reward
            if done or truncated:
                print(f"Episode finished after {t+1} timesteps")
                break
        
        # Compute action space statistics
        action_stats = compute_action_statistics(episode_actions)
        distribution_stats = compute_distribution_statistics(episode_distribution_params)
        
        # Compute statistics from tracked data
        episode_ir_array = np.array(episode_ir_values) if episode_ir_values else np.array([])
        episode_green_array = np.array(episode_green_values) if episode_green_values else np.array([])
        episode_red_array = np.array(episode_red_values) if episode_red_values else np.array([])
        episode_rewards_array = np.array(episode_rewards_per_step) if episode_rewards_per_step else np.array([])
        
        # Store comprehensive statistics
        episode_stat = {
            "episode": int(ep),
            "steps": int(t + 1),
            "reward": float(total_reward),
            "collisions": int(episode_collisions),
            "food_collected": int(episode_food_collected),
            "mean_loss": float(np.mean(episode_losses)) if episode_losses else None,
            "min_loss": float(np.min(episode_losses)) if episode_losses else None,
            "max_loss": float(np.max(episode_losses)) if episode_losses else None,
            
            # SAC-specific losses
            "actor_loss_mean": float(np.mean(episode_actor_losses)) if episode_actor_losses else None,
            "actor_loss_min": float(np.min(episode_actor_losses)) if episode_actor_losses else None,
            "actor_loss_max": float(np.max(episode_actor_losses)) if episode_actor_losses else None,
            "critic_loss_mean": float(np.mean(episode_critic_losses)) if episode_critic_losses else None,
            "critic_loss_min": float(np.min(episode_critic_losses)) if episode_critic_losses else None,
            "critic_loss_max": float(np.max(episode_critic_losses)) if episode_critic_losses else None,
            
            # Q-value statistics
            "mean_q_value": float(np.mean([q["mean"] for q in episode_q_values])) if episode_q_values else None,
            "std_q_value": float(np.std([q["mean"] for q in episode_q_values])) if episode_q_values else None,
            "min_q_value": float(np.min([q["min"] for q in episode_q_values])) if episode_q_values else None,
            "max_q_value": float(np.max([q["max"] for q in episode_q_values])) if episode_q_values else None,
            "q1_mean": float(np.mean(episode_q1_values)) if episode_q1_values else None,
            "q2_mean": float(np.mean(episode_q2_values)) if episode_q2_values else None,
            "q1_q2_diff": float(np.mean([abs(q1 - q2) for q1, q2 in zip(episode_q1_values, episode_q2_values)])) if episode_q1_values and episode_q2_values else None,
            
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
            
            # Green detection statistics (5 vertical bands)
            "mean_green_detection": float(np.mean(episode_green_array)) if len(episode_green_array) > 0 else 0.0,
            "max_green_detection": float(np.max(episode_green_array)) if len(episode_green_array) > 0 else 0.0,
            "min_green_detection": float(np.min(episode_green_array)) if len(episode_green_array) > 0 else 0.0,
            "green_detection_std": float(np.std(episode_green_array)) if len(episode_green_array) > 0 else 0.0,
            "mean_green_per_band": [float(x) for x in np.mean(episode_green_array, axis=0)] if len(episode_green_array) > 0 else [],
            "max_green_per_band": [float(x) for x in np.max(episode_green_array, axis=0)] if len(episode_green_array) > 0 else [],
            "min_green_per_band": [float(x) for x in np.min(episode_green_array, axis=0)] if len(episode_green_array) > 0 else [],
            
            # Red detection statistics (5x5 grid)
            "mean_red_detection": float(np.mean(episode_red_array)) if len(episode_red_array) > 0 else 0.0,
            "max_red_detection": float(np.max(episode_red_array)) if len(episode_red_array) > 0 else 0.0,
            "min_red_detection": float(np.min(episode_red_array)) if len(episode_red_array) > 0 else 0.0,
            "red_detection_std": float(np.std(episode_red_array)) if len(episode_red_array) > 0 else 0.0,
            "mean_red_per_block": [float(x) for x in np.mean(episode_red_array, axis=0)] if len(episode_red_array) > 0 else [],
            "max_red_per_block": [float(x) for x in np.max(episode_red_array, axis=0)] if len(episode_red_array) > 0 else [],
            "min_red_per_block": [float(x) for x in np.min(episode_red_array, axis=0)] if len(episode_red_array) > 0 else [],
            
            # Reward per step statistics
            "mean_reward_per_step": float(np.mean(episode_rewards_array)) if len(episode_rewards_array) > 0 else 0.0,
            "max_reward_per_step": float(np.max(episode_rewards_array)) if len(episode_rewards_array) > 0 else 0.0,
            "min_reward_per_step": float(np.min(episode_rewards_array)) if len(episode_rewards_array) > 0 else 0.0,
            "std_reward_per_step": float(np.std(episode_rewards_array)) if len(episode_rewards_array) > 0 else 0.0,
            
            # Task performance
            "success": bool(episode_food_collected > 0),
            "collision_free": bool(episode_collisions == 0),
            "food_collection_rate": float(episode_food_collected / (t + 1)) if (t + 1) > 0 else 0.0,
            "collision_rate": float(episode_collisions / (t + 1)) if (t + 1) > 0 else 0.0,
            
            # SAC-specific metrics
            "alpha": float(np.mean(episode_alphas)) if episode_alphas else agent.alpha,
            "replay_buffer_utilization": float((np.mean(episode_replay_buffer_sizes) / agent.replay_buffer.buffer.maxlen) * 100) if episode_replay_buffer_sizes else 0.0,
            
            # Action space statistics - sampled actions
            **action_stats,
            
            # Policy distribution statistics
            **distribution_stats,
        }
        stats.append(episode_stat)

        # Save intermediate model
        if ep % 20 == 0:
            intermediate_model_path = os.path.join(results_dir, f"{AGENT}_model_ep{ep+1}.h5")
            os.makedirs(results_dir, exist_ok=True)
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
    os.makedirs(results_dir, exist_ok=True)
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