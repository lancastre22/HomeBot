"""
Script to train Unitree A1 using PPO.

Usage:
    python3 training/run_unitree_a1.py

To load a pre-trained policy and continue training:
    python3 training/run_unitree_a1.py --load-policy path/to/policy.pth
"""
import numpy as np
import torch
import os
import argparse
from loco_mujoco.task_factories import RLFactory

from training.models.policy import PolicyNet
from training.models.value import ValueNet
from training.algorithms.ppo import ppo_train
from loco_mujoco.core.reward.default import LocomotionReward

def test_best_policy(policy, env, num_episodes=10, max_steps=2000, device="cpu"):
    """
    Test the best policy by running it in the environment multiple times with rendering.
    """
    policy.eval()  # Set the policy to evaluation mode
    episode_rewards = []

    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0

        for step in range(max_steps):
            env.render()  # Render the environment

            # Get the best action from the policy
            with torch.no_grad():
                state_tensor = torch.as_tensor(state, dtype=torch.float32).to(device)
                action = policy.get_best_action(state_tensor)

            # Take a step in the environment
            action_np = action.cpu().numpy()
            action_np = np.clip(action_np, -1.0, 1.0)
            next_state, reward, done, info, _ = env.step(action_np)
            
            # Custom Reward for display (optional, but good to match training)
            # Custom Reward for display (optional, but good to match training)
            # Custom Reward for display (optional, but good to match training)
            # Use environment reward directly
            pass

            # Update state and reward
            state = next_state
            episode_reward += reward

            if done:
                break

        episode_rewards.append(episode_reward)
        print(f"Episode {episode + 1}/{num_episodes} - Total Reward: {episode_reward:.2f}")

    # env.close() # Keep open if user wants to see
    return episode_rewards

def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Train Unitree A1 with PPO')
    parser.add_argument('--load-policy', type=str, default=None,
                        help='Path to a pre-trained policy file (.pth) to continue training')
    args = parser.parse_args()
    
    device = 'cpu'
    if torch.backends.mps.is_available():
         device = "mps"
    elif torch.cuda.is_available():
         device = "cuda"
    
    print(f"Using device: {device}")

    # Create the environment
    # Use LocomotionReward as the reward type directly in the environment factory
    env = RLFactory.make("UnitreeA1", goal_type="GoalRandomRootVelocity", reward_type="LocomotionReward")
    
    # Initialize the model
    # Based on previous check: Obs Dim: 38, Action Dim: 12
    state_dim = 38
    action_dim = 12
    
    policy = PolicyNet(state_dim, action_dim).to(device)
    value_function = ValueNet(state_dim).to(device)
    
    # Load pre-trained policy if provided
    if args.load_policy:
        if os.path.exists(args.load_policy):
            print(f"Loading pre-trained policy from: {args.load_policy}")
            policy.load_state_dict(torch.load(args.load_policy, map_location=device))
            print("Successfully loaded pre-trained policy!")
        else:
            print(f"Warning: Policy file '{args.load_policy}' not found. Training from scratch.")

    # Create temp policies directory
    temp_policy_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'temp_policies')
    os.makedirs(temp_policy_dir, exist_ok=True)
    temp_policy_path = os.path.join(temp_policy_dir, 'best_policy_so_far.pth')

    # Train using PPO
    print("Starting training...")
    best_policy_state, best_reward = ppo_train(
        policy=policy,
        value_function=value_function,
        env=env,
        state_dim=state_dim,
        action_dim=action_dim,
        num_epochs=500,           # Reduced for quick test, user can increase
        steps_per_epoch=3000,     # Reduced for quick test
        gamma=0.99,
        lam=0.95,
        clip_ratio=0.2,
        pi_lr=1e-4,
        vf_lr=1e-3,
        train_pi_iters=80,
        train_v_iters=80,
        target_kl=0.02,
        max_ep_len=1000,
        batch_size=64,
        device=device,
        save_best_path=temp_policy_path
    )

    # Save the best policy state with reward in filename
    policy_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'policies')
    os.makedirs(policy_dir, exist_ok=True)
    policy_filename = os.path.join(policy_dir, f'unitree_a1_policy_reward_{best_reward:.2f}.pth')
    
    # Save/Move the best policy
    if os.path.exists(temp_policy_path):
        print(f"Moving best policy from {temp_policy_path} to {policy_filename}")
        os.rename(temp_policy_path, policy_filename)
    else:
        # Fallback if for some reason no file was saved (e.g. no improvement, though unlikely with -inf start)
        torch.save(best_policy_state, policy_filename)
        
    print(f"\nBest policy saved to: {policy_filename}")
    print(f"Best average reward: {best_reward:.2f}")
    
    # After training, load the best policy
    policy.load_state_dict(best_policy_state)

    # Run the test
    print("\nTesting the best policy:")
    test_rewards = test_best_policy(policy, env, num_episodes=5, device=device)

    # Print summary statistics
    print(f"\nTest Results:")
    print(f"Average Reward: {np.mean(test_rewards):.2f}")
    print(f"Standard Deviation: {np.std(test_rewards):.2f}")
    print(f"Max Reward: {np.max(test_rewards):.2f}")
    print(f"Min Reward: {np.min(test_rewards):.2f}")

if __name__ == "__main__":
    main()
