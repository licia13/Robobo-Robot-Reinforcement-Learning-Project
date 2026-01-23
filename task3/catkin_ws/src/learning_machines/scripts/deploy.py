#!/usr/bin/env python3
"""Run a trained policy for evaluation and log rollouts.

Usage:
  python deploy.py --simulation
  python deploy.py --hardware
"""
import sys
import json
import os
from datetime import datetime
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np

from robobo_interface import HardwareRobobo, SimulationRobobo
from learning_machines import RoboboIREnv, SACAgent

# Global configuration
AGENT = "sac"
timestamp = "20-01-2026_16-34-15"
MODEL_PATH = f"/root/results/{AGENT}_simulation_{timestamp}/{AGENT}_model_ep41.h5"
NUM_STEPS = 400
RESULTS_DIR = f"/root/results/{AGENT}_hardware"


def get_action_distribution(agent, state):
    """Get action distribution from agent's policy (mean and std from Gaussian policy)."""
    state_reshaped = state.reshape(1, -1).astype(np.float32)
    
    # Get mean and log_std from actor network
    mean, log_std = agent.actor(state_reshaped, training=False)
    
    # Convert to numpy if needed
    if hasattr(mean, 'numpy'):
        mean = mean.numpy()
    if hasattr(log_std, 'numpy'):
        log_std = log_std.numpy()
    
    std = np.exp(log_std)
    return mean[0], std[0]


def build_env(mode: str) -> Tuple[RoboboIREnv, str]:
    if mode == "--hardware":
        rob = HardwareRobobo(camera=False)
        hw_type = "hardware"
    else:
        rob = SimulationRobobo()
        hw_type = "simulation"
    env = RoboboIREnv(rob=rob, max_steps=150)
    return env, hw_type


def load_agent(state_dim: int, action_dim: int):
    agent = SACAgent(state_dim=state_dim, action_dim=action_dim)
    agent.load_model(MODEL_PATH)
    return agent


def run_rollout(env: RoboboIREnv, agent, steps: int, log_file):
    obs, _ = env.reset()
    states, rewards, actions = [], [], []
    
    for step in range(steps):
        states.append(obs.tolist())
        
        # Get action distribution BEFORE selecting action
        mean, std = get_action_distribution(agent, obs)
        
        # Select action (deterministic during deployment)
        action = agent.select_action(obs, training=False)
        actions.append(action.tolist())
        
        # Format state as readable string
        state_str = "[" + ", ".join([f"{s:.3f}" for s in obs]) + "]"
        
        # Format action as readable string
        action_str = f"[L:{action[0]:.3f}, R:{action[1]:.3f}]"
        
        # Format policy distribution as readable string
        policy_str = f"μ=[{mean[0]:.3f}, {mean[1]:.3f}] σ=[{std[0]:.3f}, {std[1]:.3f}]"
        
        # Print to screen
        print(f"\n--- Step {step+1}/{steps} ---")
        print(f"State: {state_str}")
        print(f"Policy Distribution: {policy_str}")
        print(f"Selected Action (tanh-scaled): {action_str}")
        
        # Write to log file
        log_file.write(f"Step {step+1} | ")
        log_file.write(f"State: {state_str} | ")
        log_file.write(f"Policy: {policy_str} | ")
        log_file.write(f"Action: {action_str}\n")
        log_file.flush()
        
        # Execute action
        next_obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
        
        print(f"Reward: {reward:.4f}")
        log_file.write(f"  -> Reward: {reward:.4f}\n")
        
        obs = next_obs
        if terminated or truncated:
            print("Episode terminated, resetting...")
            log_file.write("  -> Episode terminated, resetting...\n")
            obs, _ = env.reset()
            
    return np.array(states, dtype=np.float32), np.array(rewards, dtype=np.float32), np.array(actions, dtype=np.float32)


def save_raw(states: np.ndarray, rewards: np.ndarray, actions: np.ndarray, basepath: str) -> None:
    np.savez(f"{basepath}.npz", states=states, rewards=rewards, actions=actions)
    with open(f"{basepath}.json", "w") as f:
        json.dump({"states": states.tolist(), "rewards": rewards.tolist(), "actions": actions.tolist()}, f)


def plot_rewards(rewards: np.ndarray, basepath: str) -> None:
    plt.figure()
    plt.plot(rewards)
    plt.title("Reward per step")
    plt.xlabel("Step")
    plt.ylabel("Reward")
    plt.tight_layout()
    plt.savefig(f"{basepath}_rewards.png")
    plt.savefig(f"{basepath}_rewards.pdf")
    plt.close()


def plot_states(states: np.ndarray, basepath: str) -> None:
    plt.figure()
    for i in range(states.shape[1]):
        plt.plot(states[:, i], label=f"sensor_{i}")
    plt.title("Normalized sensor readings")
    plt.xlabel("Step")
    plt.ylabel("Sensor value")
    plt.legend(loc="upper right", ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{basepath}_states.png")
    plt.savefig(f"{basepath}_states.pdf")
    plt.close()


def plot_actions(actions: np.ndarray, basepath: str) -> None:
    """Plot continuous action values over time."""
    plt.figure()
    plt.plot(actions[:, 0], label="Left wheel speed")
    plt.plot(actions[:, 1], label="Right wheel speed")
    plt.title("Action values over time")
    plt.xlabel("Step")
    plt.ylabel("Normalized speed [-1, 1]")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{basepath}_actions.png")
    plt.savefig(f"{basepath}_actions.pdf")
    plt.close()


def main():
    if len(sys.argv) < 2:
        raise ValueError("Pass --hardware or --simulation")
    mode = sys.argv[1]
    if mode == "--hardware":
        hw_type = "hardware"
    elif mode == "--simulation":
        hw_type = "simulation"
    else:
        raise ValueError("Invalid mode")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    env, hw_type = build_env(mode)
    sample_obs, _ = env.reset()
    state_dim = int(np.array(sample_obs).reshape(-1).shape[0])
    action_dim = env.action_space.shape[0]  # Continuous action space

    agent = load_agent(state_dim, action_dim)

    # Create log file
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    basepath = os.path.join(RESULTS_DIR, f"deploy_{AGENT}_{hw_type}_{ts}")
    log_file_path = f"{basepath}_log.txt"
    
    with open(log_file_path, 'w') as log_file:
        log_file.write(f"Deployment Log - Step | State | Policy Distribution | Action | Reward\n")
        log_file.write("=" * 150 + "\n")
        
        states, rewards, actions = run_rollout(env, agent, NUM_STEPS, log_file)
    
    env.close()

    save_raw(states, rewards, actions, basepath)
    plot_rewards(rewards, basepath)
    plot_states(states, basepath)
    plot_actions(actions, basepath)
    
    print(f"\nSaved rollout data and plots to {RESULTS_DIR}")
    print(f"Saved log to {log_file_path}")


if __name__ == "__main__":
    main()
