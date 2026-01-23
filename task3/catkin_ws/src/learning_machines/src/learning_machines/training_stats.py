import matplotlib.pyplot as plt
import numpy as np
import os

def plot_training_statistics(stats, results_dir, timestamp, agent_type):
    """Create individual plots for each metric with min/max bands."""
    
    episodes = [s['episode'] for s in stats]
    
    # Extract all metrics
    rewards = [s['reward'] for s in stats]
    steps = [s['steps'] for s in stats]
    collisions = [s.get('collisions', 0) for s in stats]
    food_collected = [s.get('food_collected', 0) for s in stats]
    
    # Losses with min/max
   
    losses = [s.get('mean_loss', 0) for s in stats if s.get('mean_loss') is not None]
    loss_mins = [s.get('min_loss', 0) for s in stats if s.get('min_loss') is not None]
    loss_maxs = [s.get('max_loss', 0) for s in stats if s.get('max_loss') is not None]
    loss_episodes = [s['episode'] for s in stats if s.get('mean_loss') is not None]

    # Normalize losses by episode 0 loss for better visualization
    if losses:
        baseline = losses[0]
        if baseline > 1e-6:  # Avoid division by zero or very small numbers
            normalized_losses = [l / baseline for l in losses]
            normalized_loss_mins = [l / baseline for l in loss_mins] if loss_mins else []
            normalized_loss_maxs = [l / baseline for l in loss_maxs] if loss_maxs else []
            # Use normalized values for plotting
            losses = normalized_losses
            loss_mins = normalized_loss_mins
            loss_maxs = normalized_loss_maxs
    # SAC-specific losses
    actor_losses = [s.get('actor_loss_mean', 0) for s in stats if s.get('actor_loss_mean') is not None]
    critic_losses = [s.get('critic_loss_mean', 0) for s in stats if s.get('critic_loss_mean') is not None]
    actor_loss_episodes = [s['episode'] for s in stats if s.get('actor_loss_mean') is not None]
    
    # Q-values with min/max
    q_values = [s.get('mean_q_value', 0) for s in stats if s.get('mean_q_value') is not None]
    q_stds = [s.get('std_q_value', 0) for s in stats if s.get('mean_q_value') is not None]
    q_mins = [s.get('min_q_value', 0) for s in stats if s.get('min_q_value') is not None]
    q_maxs = [s.get('max_q_value', 0) for s in stats if s.get('max_q_value') is not None]
    q_episodes = [s['episode'] for s in stats if s.get('mean_q_value') is not None]
    
    # Q1 vs Q2 (SAC-specific)
    q1_values = [s.get('q1_mean', 0) for s in stats if s.get('q1_mean') is not None]
    q2_values = [s.get('q2_mean', 0) for s in stats if s.get('q2_mean') is not None]
    q1_q2_diff = [s.get('q1_q2_diff', 0) for s in stats if s.get('q1_q2_diff') is not None]
    q1_q2_episodes = [s['episode'] for s in stats if s.get('q1_mean') is not None]
    
    # Entropy with min/max
    entropies = [s.get('mean_policy_entropy', 0) for s in stats if s.get('mean_policy_entropy') is not None]
    entropy_stds = [s.get('std_policy_entropy', 0) for s in stats if s.get('std_policy_entropy') is not None]
    entropy_mins = [s.get('min_policy_entropy', 0) for s in stats if s.get('min_policy_entropy') is not None]
    entropy_maxs = [s.get('max_policy_entropy', 0) for s in stats if s.get('max_policy_entropy') is not None]
    ent_episodes = [s['episode'] for s in stats if s.get('mean_policy_entropy') is not None]
    
    # IR sensors with min/max
    mean_ir = [s.get('mean_ir_activation', 0) for s in stats]
    max_ir = [s.get('max_ir_activation', 0) for s in stats]
    min_ir = [s.get('min_ir_activation', 0) for s in stats]
    std_ir = [s.get('std_ir_activation', 0) for s in stats]
    
    # Green detection with min/max
    mean_green = [s.get('mean_green_detection', 0) for s in stats]
    max_green = [s.get('max_green_detection', 0) for s in stats]
    min_green = [s.get('min_green_detection', 0) for s in stats]
    std_green = [s.get('green_detection_std', 0) for s in stats]
    
    # Reward per step with min/max
    mean_reward_step = [s.get('mean_reward_per_step', 0) for s in stats]
    max_reward_step = [s.get('max_reward_per_step', 0) for s in stats]
    min_reward_step = [s.get('min_reward_per_step', 0) for s in stats]
    std_reward_step = [s.get('std_reward_per_step', 0) for s in stats]
    
    # Action statistics
    left_mean = [s.get('left_mean', 0) for s in stats]
    right_mean = [s.get('right_mean', 0) for s in stats]
    left_std = [s.get('left_std', 0) for s in stats]
    right_std = [s.get('right_std', 0) for s in stats]
    left_min = [s.get('left_min', 0) for s in stats]
    left_max = [s.get('left_max', 0) for s in stats]
    right_min = [s.get('right_min', 0) for s in stats]
    right_max = [s.get('right_max', 0) for s in stats]
    action_correlation = [s.get('action_correlation', 0) for s in stats]
    action_magnitude = [s.get('mean_magnitude', 0) for s in stats]
    action_magnitude_max = [s.get('max_magnitude', 0) for s in stats]
    
    # Policy distribution
    policy_mean_left = [s.get('mean_left_mean', 0) for s in stats]
    policy_mean_right = [s.get('mean_right_mean', 0) for s in stats]
    policy_std_left = [s.get('std_left_mean', 0) for s in stats]
    policy_std_right = [s.get('std_right_mean', 0) for s in stats]
    policy_std_left_min = [s.get('std_left_mean', 0) - s.get('std_left_std', 0) for s in stats]
    policy_std_left_max = [s.get('std_left_mean', 0) + s.get('std_left_std', 0) for s in stats]
    policy_std_right_min = [s.get('std_right_mean', 0) - s.get('std_right_std', 0) for s in stats]
    policy_std_right_max = [s.get('std_right_mean', 0) + s.get('std_right_std', 0) for s in stats]
    total_exploration = [s.get('total_exploration', 0) for s in stats]
    
    # Movement patterns
    forward_ratio = [s.get('forward_ratio', 0) for s in stats]
    turn_left_ratio = [s.get('turn_left_ratio', 0) for s in stats]
    turn_right_ratio = [s.get('turn_right_ratio', 0) for s in stats]
    
    # Success metrics
    success_rate = [1 if s.get('success', False) else 0 for s in stats]
    collision_rate = [s.get('collision_rate', 0) for s in stats]
    
    # SAC-specific metrics
    alphas = [s.get('alpha', 0.1) for s in stats]
    replay_buffer_util = [s.get('replay_buffer_utilization', 0) for s in stats]
    
    plots_created = []
    
    # 1. Episode Rewards with min/max band
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, rewards, alpha=0.3, color='blue', label='Episode Reward')
    window = min(20, len(rewards) // 4)
    if window > 1:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax.plot(episodes[window-1:], moving_avg, color='red', linewidth=2, label=f'Moving Avg ({window})')
    ax.axhline(y=np.min(rewards), color='green', linestyle='--', alpha=0.5, label=f'Min: {np.min(rewards):.2f}')
    ax.axhline(y=np.max(rewards), color='orange', linestyle='--', alpha=0.5, label=f'Max: {np.max(rewards):.2f}')
    ax.axhline(y=np.mean(rewards), color='purple', linestyle=':', alpha=0.5, label=f'Mean: {np.mean(rewards):.2f}')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title('Episode Rewards Over Time', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    reward_path = os.path.join(results_dir, f"plot_rewards_{timestamp}.png")
    plt.savefig(reward_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(reward_path)
    
    # 2. Food Collected
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(episodes, food_collected, alpha=0.7, color='green', edgecolor='black')
    ax.axhline(y=np.max(food_collected), color='red', linestyle='--', linewidth=2, label=f'Max: {np.max(food_collected)}')
    ax.axhline(y=np.mean(food_collected), color='orange', linestyle='--', linewidth=2, label=f'Mean: {np.mean(food_collected):.2f}')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Food Collected', fontsize=12)
    ax.set_title('Food Collection Per Episode', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    food_path = os.path.join(results_dir, f"plot_food_{timestamp}.png")
    plt.savefig(food_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(food_path)
    
    # 3. Q-Values with min/max bands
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
        ax.set_title('Q-Value Evolution (Min/Max/Mean)', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        q_path = os.path.join(results_dir, f"plot_qvalues_{timestamp}.png")
        plt.savefig(q_path, dpi=150, bbox_inches='tight')
        plt.close()
        plots_created.append(q_path)
    
    # 4. Policy Entropy with min/max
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
        ax.set_title('Policy Entropy (Exploration) - Min/Max/Mean', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        entropy_path = os.path.join(results_dir, f"plot_entropy_{timestamp}.png")
        plt.savefig(entropy_path, dpi=150, bbox_inches='tight')
        plt.close()
        plots_created.append(entropy_path)
    
    # 5. IR Sensor Activation with min/max
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, mean_ir, color='red', label='Mean IR', linewidth=2)
    ax.plot(episodes, max_ir, color='darkred', label='Max IR', linewidth=2, linestyle='--')
    ax.plot(episodes, min_ir, color='lightcoral', label='Min IR', linewidth=2, linestyle='--')
    ax.fill_between(episodes, min_ir, max_ir, alpha=0.2, color='red', label='Min-Max Range')
    if std_ir:
        ax.fill_between(episodes,
                       [m - s for m, s in zip(mean_ir, std_ir)],
                       [m + s for m, s in zip(mean_ir, std_ir)],
                       alpha=0.2, color='pink', label='±1 std')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('IR Activation', fontsize=12)
    ax.set_title('IR Sensor Activation (Min/Max/Mean)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    ir_path = os.path.join(results_dir, f"plot_ir_{timestamp}.png")
    plt.savefig(ir_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(ir_path)
    
    # 6. Green Detection with min/max
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, mean_green, color='lime', label='Mean Green', linewidth=2)
    ax.plot(episodes, max_green, color='green', label='Max Green', linewidth=2, linestyle='--')
    ax.plot(episodes, min_green, color='lightgreen', label='Min Green', linewidth=2, linestyle='--')
    ax.fill_between(episodes, min_green, max_green, alpha=0.2, color='green', label='Min-Max Range')
    if std_green:
        ax.fill_between(episodes,
                       [m - s for m, s in zip(mean_green, std_green)],
                       [m + s for m, s in zip(mean_green, std_green)],
                       alpha=0.2, color='lightgreen', label='±1 std')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Green Detection', fontsize=12)
    ax.set_title('Green Detection Strength (Min/Max/Mean)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    green_path = os.path.join(results_dir, f"plot_green_{timestamp}.png")
    plt.savefig(green_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(green_path)
    
    # 7. Reward Per Step with min/max
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, mean_reward_step, color='blue', label='Mean Reward/Step', linewidth=2)
    ax.plot(episodes, max_reward_step, color='green', label='Max Reward/Step', linewidth=2, linestyle='--')
    ax.plot(episodes, min_reward_step, color='red', label='Min Reward/Step', linewidth=2, linestyle='--')
    ax.fill_between(episodes, min_reward_step, max_reward_step, alpha=0.2, color='blue', label='Min-Max Range')
    if std_reward_step:
        ax.fill_between(episodes,
                       [m - s for m, s in zip(mean_reward_step, std_reward_step)],
                       [m + s for m, s in zip(mean_reward_step, std_reward_step)],
                       alpha=0.2, color='lightblue', label='±1 std')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Reward Per Step', fontsize=12)
    ax.set_title('Reward Per Step (Min/Max/Mean)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    reward_step_path = os.path.join(results_dir, f"plot_reward_per_step_{timestamp}.png")
    plt.savefig(reward_step_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(reward_step_path)
    
    # 8. Action Mean (Left vs Right) with min/max bands
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, left_mean, color='blue', label='Left Wheel Mean', linewidth=2)
    ax.plot(episodes, right_mean, color='red', label='Right Wheel Mean', linewidth=2)
    ax.fill_between(episodes, left_min, left_max, alpha=0.2, color='blue', label='Left Min-Max')
    ax.fill_between(episodes, right_min, right_max, alpha=0.2, color='red', label='Right Min-Max')
    ax.fill_between(episodes, 
                    [l - s for l, s in zip(left_mean, left_std)],
                    [l + s for l, s in zip(left_mean, left_std)],
                    alpha=0.3, color='lightblue', label='Left ±1 std')
    ax.fill_between(episodes,
                    [r - s for r, s in zip(right_mean, right_std)],
                    [r + s for r, s in zip(right_mean, right_std)],
                    alpha=0.3, color='lightcoral', label='Right ±1 std')
    ax.plot(episodes, left_min, color='blue', linestyle=':', alpha=0.5, linewidth=1)
    ax.plot(episodes, left_max, color='blue', linestyle=':', alpha=0.5, linewidth=1)
    ax.plot(episodes, right_min, color='red', linestyle=':', alpha=0.5, linewidth=1)
    ax.plot(episodes, right_max, color='red', linestyle=':', alpha=0.5, linewidth=1)
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Action Mean', fontsize=12)
    ax.set_title('Action Mean (Left vs Right) - Min/Max/Mean', fontsize=14, fontweight='bold')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    action_mean_path = os.path.join(results_dir, f"plot_action_mean_{timestamp}.png")
    plt.savefig(action_mean_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(action_mean_path)
    
    # 9. Policy Distribution Mean
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, policy_mean_left, color='blue', label='Policy Mean Left', linewidth=2)
    ax.plot(episodes, policy_mean_right, color='red', label='Policy Mean Right', linewidth=2)
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Policy Mean', fontsize=12)
    ax.set_title('Policy Distribution Mean', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    policy_mean_path = os.path.join(results_dir, f"plot_policy_mean_{timestamp}.png")
    plt.savefig(policy_mean_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(policy_mean_path)
    
    # 10. Policy Distribution Std (Exploration) with min/max bands
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, policy_std_left, color='blue', label='Policy Std Left', linewidth=2)
    ax.plot(episodes, policy_std_right, color='red', label='Policy Std Right', linewidth=2)
    ax.plot(episodes, total_exploration, color='purple', label='Total Exploration', linewidth=2, linestyle='--')
    ax.fill_between(episodes, policy_std_left_min, policy_std_left_max, alpha=0.2, color='blue', label='Left Std Range')
    ax.fill_between(episodes, policy_std_right_min, policy_std_right_max, alpha=0.2, color='red', label='Right Std Range')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Policy Standard Deviation', fontsize=12)
    ax.set_title('Policy Distribution Std (Exploration) - Min/Max', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    policy_std_path = os.path.join(results_dir, f"plot_policy_std_{timestamp}.png")
    plt.savefig(policy_std_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(policy_std_path)
    
    # 11. Action Correlation
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, action_correlation, color='orange', linewidth=2)
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
    ax.axhline(y=np.min(action_correlation), color='red', linestyle='--', alpha=0.5, label=f'Min: {np.min(action_correlation):.3f}')
    ax.axhline(y=np.max(action_correlation), color='green', linestyle='--', alpha=0.5, label=f'Max: {np.max(action_correlation):.3f}')
    ax.axhline(y=np.mean(action_correlation), color='blue', linestyle=':', alpha=0.5, label=f'Mean: {np.mean(action_correlation):.3f}')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Correlation', fontsize=12)
    ax.set_title('Action Correlation (Left vs Right) - Min/Max/Mean', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    corr_path = os.path.join(results_dir, f"plot_action_correlation_{timestamp}.png")
    plt.savefig(corr_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(corr_path)
    
    # 12. Action Magnitude with max
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, action_magnitude, color='orange', label='Mean Magnitude', linewidth=2)
    if action_magnitude_max:
        ax.plot(episodes, action_magnitude_max, color='red', label='Max Magnitude', linewidth=2, linestyle='--')
    ax.axhline(y=np.min(action_magnitude), color='blue', linestyle='--', alpha=0.5, label=f'Min: {np.min(action_magnitude):.3f}')
    ax.axhline(y=np.max(action_magnitude), color='green', linestyle='--', alpha=0.5, label=f'Max: {np.max(action_magnitude):.3f}')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Action Magnitude', fontsize=12)
    ax.set_title('Action Magnitude - Min/Max/Mean', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    mag_path = os.path.join(results_dir, f"plot_action_magnitude_{timestamp}.png")
    plt.savefig(mag_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(mag_path)
    
    # 13. Movement Patterns
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, forward_ratio, color='green', label='Forward', linewidth=2)
    ax.plot(episodes, turn_left_ratio, color='blue', label='Turn Left', linewidth=2)
    ax.plot(episodes, turn_right_ratio, color='red', label='Turn Right', linewidth=2)
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Ratio', fontsize=12)
    ax.set_title('Movement Pattern Ratios', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    movement_path = os.path.join(results_dir, f"plot_movement_patterns_{timestamp}.png")
    plt.savefig(movement_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(movement_path)
    
    # 14. Collisions
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(episodes, collisions, alpha=0.7, color='red', edgecolor='black')
    ax.axhline(y=np.max(collisions), color='darkred', linestyle='--', linewidth=2, label=f'Max: {np.max(collisions)}')
    ax.axhline(y=np.mean(collisions), color='orange', linestyle='--', linewidth=2, label=f'Mean: {np.mean(collisions):.2f}')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Collisions', fontsize=12)
    ax.set_title('Collisions Per Episode - Min/Max/Mean', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    collision_path = os.path.join(results_dir, f"plot_collisions_{timestamp}.png")
    plt.savefig(collision_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(collision_path)
    
    # 15. Success Rate
    fig, ax = plt.subplots(figsize=(10, 6))
    window = min(20, len(success_rate) // 4)
    if window > 1:
        success_ma = np.convolve(success_rate, np.ones(window)/window, mode='valid')
        ax.plot(episodes[window-1:], [s*100 for s in success_ma], color='green', linewidth=2, label='Success Rate')
    else:
        ax.plot(episodes, [s*100 for s in success_rate], color='green', linewidth=2, label='Success Rate')
    ax.axhline(y=np.mean(success_rate)*100, color='blue', linestyle='--', linewidth=2, label=f'Mean: {np.mean(success_rate)*100:.1f}%')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Success Rate (%)', fontsize=12)
    ax.set_title('Success Rate Over Time', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 100])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    success_path = os.path.join(results_dir, f"plot_success_rate_{timestamp}.png")
    plt.savefig(success_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(success_path)
    
    # 16. Training Loss with min/max
    if losses:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(loss_episodes, losses, color='purple', label='Mean Loss', linewidth=2)
        if loss_mins and loss_maxs:
            ax.fill_between(loss_episodes, loss_mins, loss_maxs, alpha=0.2, color='purple', label='Min-Max Range')
            ax.plot(loss_episodes, loss_mins, color='blue', linestyle='--', alpha=0.7, linewidth=1.5, label=f'Min: {np.min(loss_mins):.4f}')
            ax.plot(loss_episodes, loss_maxs, color='red', linestyle='--', alpha=0.7, linewidth=1.5, label=f'Max: {np.max(loss_maxs):.4f}')
        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Training Loss - Min/Max/Mean', fontsize=14, fontweight='bold')
        ax.set_yscale('log')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        loss_path = os.path.join(results_dir, f"plot_loss_{timestamp}.png")
        plt.savefig(loss_path, dpi=150, bbox_inches='tight')
        plt.close()
        plots_created.append(loss_path)
    
    # 17. Actor vs Critic Loss (SAC-specific)
    if actor_losses and critic_losses:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(actor_loss_episodes, actor_losses, color='blue', label='Actor Loss', linewidth=2)
        ax.plot(actor_loss_episodes, critic_losses, color='red', label='Critic Loss', linewidth=2)
        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Actor vs Critic Loss - SAC', fontsize=14, fontweight='bold')
        ax.set_yscale('linear')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        actor_critic_path = os.path.join(results_dir, f"plot_actor_critic_loss_{timestamp}.png")
        plt.savefig(actor_critic_path, dpi=150, bbox_inches='tight')
        plt.close()
        plots_created.append(actor_critic_path)
    
    # 18. Q1 vs Q2 Comparison (SAC-specific)
    if q1_values and q2_values:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(q1_q2_episodes, q1_values, color='cyan', label='Q1 Mean', linewidth=2)
        ax.plot(q1_q2_episodes, q2_values, color='magenta', label='Q2 Mean', linewidth=2)
        if q1_q2_diff:
            ax.plot(q1_q2_episodes, q1_q2_diff, color='orange', label='|Q1 - Q2| Difference', linewidth=2, linestyle='--')
        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Q-Value', fontsize=12)
        ax.set_title('Q1 vs Q2 Comparison (Dual Q-Networks) - SAC', fontsize=14, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        q1_q2_path = os.path.join(results_dir, f"plot_q1_q2_{timestamp}.png")
        plt.savefig(q1_q2_path, dpi=150, bbox_inches='tight')
        plt.close()
        plots_created.append(q1_q2_path)
    
    # 19. Temperature (Alpha) - SAC-specific
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, alphas, color='purple', linewidth=2, marker='o', markersize=4)
    ax.axhline(y=np.mean(alphas), color='blue', linestyle='--', alpha=0.5, label=f'Mean: {np.mean(alphas):.4f}')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Alpha (Temperature)', fontsize=12)
    ax.set_title('Temperature (Alpha) Over Time - SAC', fontsize=14, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    alpha_path = os.path.join(results_dir, f"plot_alpha_{timestamp}.png")
    plt.savefig(alpha_path, dpi=150, bbox_inches='tight')
    plt.close()
    plots_created.append(alpha_path)
    
    # 20. Replay Buffer Utilization - SAC-specific
    if replay_buffer_util:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(episodes, replay_buffer_util, color='green', linewidth=2)
        ax.axhline(y=100, color='red', linestyle='--', alpha=0.5, label='100% Full')
        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Buffer Utilization (%)', fontsize=12)
        ax.set_title('Replay Buffer Utilization - SAC', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 105])
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        buffer_path = os.path.join(results_dir, f"plot_replay_buffer_{timestamp}.png")
        plt.savefig(buffer_path, dpi=150, bbox_inches='tight')
        plt.close()
        plots_created.append(buffer_path)
    
    print(f"\nCreated {len(plots_created)} individual plots with min/max visualization:")
    for p in plots_created:
        print(f"  - {os.path.basename(p)}")
    
    # Print summary with min/max
    print("\nTRAINING SUMMARY STATISTICS")
    print("="*60)
    print(f"Total Episodes: {len(stats)}")
    print(f"Reward: Mean={np.mean(rewards):.4f}, Min={np.min(rewards):.4f}, Max={np.max(rewards):.4f}")
    print(f"Success Rate: {np.mean(success_rate):.1%}")
    print(f"Food: Total={sum(food_collected)}, Mean={np.mean(food_collected):.2f}, Max={np.max(food_collected)}")
    print(f"Collisions: Total={sum(collisions)}, Mean={np.mean(collisions):.2f}, Max={np.max(collisions)}")
    if q_values:
        print(f"Q-Value: Mean={np.mean(q_values):.4f}, Min={np.min(q_mins):.4f}, Max={np.max(q_maxs):.4f}")
    if entropies:
        print(f"Entropy: Mean={np.mean(entropies):.4f}, Min={np.min(entropy_mins):.4f}, Max={np.max(entropy_maxs):.4f}")
    print(f"IR Activation: Mean={np.mean(mean_ir):.4f}, Min={np.min(min_ir):.4f}, Max={np.max(max_ir):.4f}")
    print(f"Green Detection: Mean={np.mean(mean_green):.4f}, Min={np.min(min_green):.4f}, Max={np.max(max_green):.4f}")
    if actor_losses:
        print(f"Actor Loss: Mean={np.mean(actor_losses):.4f}")
    if critic_losses:
        print(f"Critic Loss: Mean={np.mean(critic_losses):.4f}")
    if q1_values and q2_values:
        print(f"Q1-Q2 Difference: Mean={np.mean(q1_q2_diff):.4f}")
    print(f"Alpha (Temperature): Mean={np.mean(alphas):.4f}")