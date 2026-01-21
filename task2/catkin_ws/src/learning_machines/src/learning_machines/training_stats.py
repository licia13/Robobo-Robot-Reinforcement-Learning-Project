import matplotlib.pyplot as plt
import numpy as np
import os

def plot_training_statistics(stats, results_dir, timestamp, agent_type):
    """Create comprehensive training visualization plots with enhanced metrics."""
    
    episodes = [s['episode'] for s in stats]
    rewards = [s['reward'] for s in stats]
    steps = [s['steps'] for s in stats]
    collisions = [s.get('collisions', 0) for s in stats]
    food_collected = [s.get('food_collected', 0) for s in stats]
    losses = [s.get('mean_loss', 0) for s in stats if s.get('mean_loss') is not None]
    
    # New metrics
    q_values = [s.get('mean_q_value', 0) for s in stats if s.get('mean_q_value') is not None]
    entropies = [s.get('mean_policy_entropy', 0) for s in stats if s.get('mean_policy_entropy') is not None]
    green_detection = [s.get('mean_green_detection', 0) for s in stats]
    ir_activation = [s.get('mean_ir_activation', 0) for s in stats]
    success_rate = [s.get('success', False) for s in stats]
    
    # Create larger figure
    fig, axes = plt.subplots(3, 3, figsize=(20, 14))
    fig.suptitle(f'Training Statistics - {agent_type.upper()}', fontsize=16, fontweight='bold')
    
    # 1. Episode Rewards
    ax1 = axes[0, 0]
    ax1.plot(episodes, rewards, alpha=0.3, color='blue', label='Episode Reward')
    window = min(20, len(rewards) // 4)
    if window > 1:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax1.plot(episodes[window-1:], moving_avg, color='red', linewidth=2, label=f'Moving Avg ({window})')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Episode Rewards Over Time')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Food Collection
    ax2 = axes[0, 1]
    ax2.plot(episodes, food_collected, alpha=0.6, color='green', marker='o', markersize=4)
    success_rate_ma = np.convolve([1 if s else 0 for s in success_rate], np.ones(window)/window, mode='valid') if window > 1 else []
    if len(success_rate_ma) > 0:
        ax2_twin = ax2.twinx()
        ax2_twin.plot(episodes[window-1:], success_rate_ma * 100, color='orange', linewidth=2, label='Success Rate %')
        ax2_twin.set_ylabel('Success Rate (%)', color='orange')
        ax2_twin.legend(loc='upper right')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Food Collected', color='green')
    ax2.set_title('Food Collection')
    ax2.grid(True, alpha=0.3)
    
    # 3. Q-Values
    ax3 = axes[0, 2]
    if q_values:
        q_episodes = [s['episode'] for s in stats if s.get('mean_q_value') is not None]
        ax3.plot(q_episodes, q_values, alpha=0.6, color='cyan', label='Mean Q')
        if any(s.get('std_q_value') for s in stats):
            q_stds = [s.get('std_q_value', 0) for s in stats if s.get('mean_q_value') is not None]
            ax3.fill_between(q_episodes, 
                            [q - std for q, std in zip(q_values, q_stds)],
                            [q + std for q, std in zip(q_values, q_stds)],
                            alpha=0.2, color='cyan')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Q-Value')
        ax3.set_title('Q-Value Evolution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'No Q-value data', ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Q-Value Evolution (No Data)')
    
    # 4. Policy Entropy
    ax4 = axes[1, 0]
    if entropies:
        ent_episodes = [s['episode'] for s in stats if s.get('mean_policy_entropy') is not None]
        ax4.plot(ent_episodes, entropies, alpha=0.6, color='purple', label='Policy Entropy')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Entropy')
        ax4.set_title('Policy Entropy (Exploration)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(0.5, 0.5, 'No entropy data', ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Policy Entropy (No Data)')
    
    # 5. Green Detection
    ax5 = axes[1, 1]
    ax5.plot(episodes, green_detection, alpha=0.6, color='lime', label='Mean Green Detection')
    max_green = [s.get('max_green_detection', 0) for s in stats]
    ax5.plot(episodes, max_green, alpha=0.4, color='green', label='Max Green Detection', linestyle='--')
    ax5.set_xlabel('Episode')
    ax5.set_ylabel('Green Detection')
    ax5.set_title('Green Detection Strength')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. IR Activation
    ax6 = axes[1, 2]
    ax6.plot(episodes, ir_activation, alpha=0.6, color='red', label='Mean IR')
    max_ir = [s.get('max_ir_activation', 0) for s in stats]
    ax6.plot(episodes, max_ir, alpha=0.4, color='darkred', label='Max IR', linestyle='--')
    ax6.set_xlabel('Episode')
    ax6.set_ylabel('IR Activation')
    ax6.set_title('IR Sensor Activation')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # 7. Loss
    ax7 = axes[2, 0]
    if losses:
        loss_episodes = [s['episode'] for s in stats if s.get('mean_loss') is not None]
        ax7.plot(loss_episodes, losses, alpha=0.5, color='purple')
        ax7.set_xlabel('Episode')
        ax7.set_ylabel('Loss')
        ax7.set_title('Training Loss')
        ax7.set_yscale('log')
    else:
        ax7.text(0.5, 0.5, 'No loss data', ha='center', va='center', transform=ax7.transAxes)
        ax7.set_title('Training Loss (No Data)')
    ax7.grid(True, alpha=0.3)
    
    # 8. Collision Rate
    ax8 = axes[2, 1]
    collision_rate = [c / s if s > 0 else 0 for c, s in zip(collisions, steps)]
    ax8.plot(episodes, collision_rate, alpha=0.5, color='red')
    ax8.set_xlabel('Episode')
    ax8.set_ylabel('Collision Rate')
    ax8.set_title('Collision Rate (collisions/steps)')
    ax8.grid(True, alpha=0.3)
    
    # 9. Reward Decomposition
    ax9 = axes[2, 2]
    food_rewards = [s.get('total_food_reward', 0) for s in stats]
    green_rewards = [s.get('total_green_reward', 0) for s in stats]
    obstacle_penalties = [abs(s.get('total_obstacle_penalty', 0)) for s in stats]
    collision_penalties = [abs(s.get('total_collision_penalty', 0)) for s in stats]
    
    ax9.stackplot(episodes, food_rewards, green_rewards, 
                  [-p for p in obstacle_penalties], [-p for p in collision_penalties],
                  labels=['Food Reward', 'Green Reward', 'Obstacle Penalty', 'Collision Penalty'],
                  colors=['green', 'lime', 'orange', 'red'], alpha=0.7)
    ax9.set_xlabel('Episode')
    ax9.set_ylabel('Reward Components')
    ax9.set_title('Reward Decomposition')
    ax9.legend(loc='upper left', fontsize=8)
    ax9.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plots
    plot_path = os.path.join(results_dir, f"training_stats_{timestamp}.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved training plots to {plot_path}")
    
    # Print summary statistics
    print("\n" + "="*60)
    print("TRAINING SUMMARY STATISTICS")
    print("="*60)
    print(f"Total Episodes: {len(stats)}")
    print(f"Mean Reward: {np.mean(rewards):.4f} ± {np.std(rewards):.4f}")
    print(f"Best Reward: {np.max(rewards):.4f} (Episode {np.argmax(rewards) + 1})")
    print(f"Success Rate: {np.mean(success_rate):.1%}")
    print(f"Total Food Collected: {sum(food_collected)}")
    print(f"Mean Food per Episode: {np.mean(food_collected):.2f}")
    print(f"Mean Episode Length: {np.mean(steps):.2f} steps")
    print(f"Total Collisions: {sum(collisions)}")
    print(f"Mean Collision Rate: {np.mean(collision_rate):.4f}")
    if q_values:
        print(f"Final Mean Q-Value: {q_values[-1]:.4f}")
    if entropies:
        print(f"Final Policy Entropy: {entropies[-1]:.4f}")
    print(f"Mean Green Detection: {np.mean(green_detection):.4f}")
    print(f"Mean IR Activation: {np.mean(ir_activation):.4f}")
    print("="*60)
    """Create comprehensive training visualization plots.
    
    Args:
        stats: List of dictionaries with episode statistics
        results_dir: Directory to save plots
        timestamp: Timestamp string for filename
        agent_type: Type of agent ('dqn' or 'sac')
    """
    
    episodes = [s['episode'] for s in stats]
    rewards = [s['reward'] for s in stats]
    steps = [s['steps'] for s in stats]
    epsilons = [s.get('epsilon', 0) for s in stats]
    losses = [s.get('mean_loss', 0) for s in stats if s.get('mean_loss') is not None]
    mean_q_values = [s.get('mean_q_value', 0) for s in stats if s.get('mean_q_value') is not None]
    collisions = [s.get('collisions', 0) for s in stats]
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f'Training Statistics - {agent_type.upper()}', fontsize=16)
    
    # 1. Episode Rewards
    ax1 = axes[0, 0]
    ax1.plot(episodes, rewards, alpha=0.3, color='blue', label='Episode Reward')
    # Moving average
    window = min(20, len(rewards) // 4)
    if window > 1:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax1.plot(episodes[window-1:], moving_avg, color='red', linewidth=2, label=f'Moving Avg ({window})')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Episode Rewards Over Time')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Episode Length (Steps)
    ax2 = axes[0, 1]
    ax2.plot(episodes, steps, alpha=0.5, color='green')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Steps')
    ax2.set_title('Episode Length')
    ax2.grid(True, alpha=0.3)
    
    # 3. Epsilon Decay
    ax3 = axes[0, 2]
    ax3.plot(episodes, epsilons, color='orange', linewidth=2)
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Epsilon')
    ax3.set_title('Exploration Rate (Epsilon)')
    ax3.grid(True, alpha=0.3)
    
    # 4. Loss (if available)
    ax4 = axes[1, 0]
    if losses:
        loss_episodes = [s['episode'] for s in stats if s.get('mean_loss') is not None]
        ax4.plot(loss_episodes, losses, alpha=0.5, color='purple')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Loss')
        ax4.set_title('Training Loss')
        ax4.set_yscale('log')  # Log scale for loss
    else:
        ax4.text(0.5, 0.5, 'No loss data', ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Training Loss (No Data)')
    ax4.grid(True, alpha=0.3)
    
    # 5. Mean Q-Values
    ax5 = axes[1, 1]
    if mean_q_values:
        q_episodes = [s['episode'] for s in stats if s.get('mean_q_value') is not None]
        ax5.plot(q_episodes, mean_q_values, alpha=0.5, color='cyan')
        ax5.set_xlabel('Episode')
        ax5.set_ylabel('Mean Q-Value')
        ax5.set_title('Mean Q-Value Over Episodes')
    else:
        ax5.text(0.5, 0.5, 'No Q-value data', ha='center', va='center', transform=ax5.transAxes)
        ax5.set_title('Mean Q-Value (No Data)')
    ax5.grid(True, alpha=0.3)
    
    # 6. Collision Rate
    ax6 = axes[1, 2]
    collision_rate = [c / s if s > 0 else 0 for c, s in zip(collisions, steps)]
    ax6.plot(episodes, collision_rate, alpha=0.5, color='red')
    ax6.set_xlabel('Episode')
    ax6.set_ylabel('Collision Rate')
    ax6.set_title('Collision Rate (collisions/steps)')
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plots
    plot_path = os.path.join(results_dir, f"training_stats_{timestamp}.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved training plots to {plot_path}")
    
    # Print summary statistics
    print("\n" + "="*60)
    print("TRAINING SUMMARY STATISTICS")
    print("="*60)
    print(f"Total Episodes: {len(stats)}")
    print(f"Mean Reward: {np.mean(rewards):.4f} ± {np.std(rewards):.4f}")
    print(f"Best Reward: {np.max(rewards):.4f} (Episode {np.argmax(rewards) + 1})")
    print(f"Worst Reward: {np.min(rewards):.4f} (Episode {np.argmin(rewards) + 1})")
    print(f"Mean Episode Length: {np.mean(steps):.2f} steps")
    print(f"Total Collisions: {sum(collisions)}")
    print(f"Mean Collision Rate: {np.mean(collision_rate):.4f}")
    print(f"Final Epsilon: {epsilons[-1]:.4f}")
    if mean_q_values:
        print(f"Final Mean Q-Value: {mean_q_values[-1]:.4f}")
    print("="*60)