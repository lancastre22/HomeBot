import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from loco_mujoco.task_factories import RLFactory
import os

# Policy Network for continuous actions (Must match the one in run_unitree_a1.py)
class PolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(PolicyNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        
        # Mean output for continuous actions
        self.mean = nn.Linear(32, action_dim)
        # Log standard deviation network
        self.logstd = nn.Linear(32, action_dim)
        
        self.action_dim = action_dim

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        mean = F.tanh(self.mean(x))  # Tanh ensures output in [-1, 1] range
        std = torch.exp(torch.clamp(self.logstd(x), -9, 0.5))
        return mean, std
    
    def get_best_action(self, state):
        """Deterministic action selection for testing"""
        mean, _ = self.forward(state)
        return mean

def main():
    # Device configuration
    device = 'cpu'
    if torch.backends.mps.is_available():
         device = "mps"
    elif torch.cuda.is_available():
         device = "cuda"
    
    print(f"Using device: {device}")

    # Create the environment
    # Note: Ensure the environment ID matches what was used in training
    try:
        env = RLFactory.make("UnitreeA1")
    except Exception as e:
        print(f"Error creating environment: {e}")
        return

    # Dimensions (Must match training)
    state_dim = 38
    action_dim = 12
    
    # Initialize the policy
    policy = PolicyNet(state_dim, action_dim).to(device)
    
    # Load the trained policy
    policy_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'policies', 'unitree_a1_policy_reward_129.10.pth')
    if not os.path.exists(policy_path):
        print(f"Error: Policy file '{policy_path}' not found.")
        return
        
    try:
        print(f"Loading policy from {policy_path}...")
        policy.load_state_dict(torch.load(policy_path, map_location=device))
        policy.eval() # Set to evaluation mode
    except Exception as e:
        print(f"Error loading policy: {e}")
        return

    # Run for 10 falls
    target_falls = 100
    current_falls = 0
    max_steps = 1000 # Assuming this is the max_ep_len from training or reasonable default
    
    print(f"Running simulation until {target_falls} falls are detected...")

    while current_falls < target_falls:
        state = env.reset()
        episode_reward = 0
        steps_in_episode = 0
        
        while True:
            env.render()
            
            # Get action from policy
            with torch.no_grad():
                state_tensor = torch.as_tensor(state, dtype=torch.float32).to(device)
                action = policy.get_best_action(state_tensor)
            
            action_np = action.cpu().numpy()
            action_np = np.clip(action_np, -1.0, 1.0)
            
            # Step environment
            next_state, reward, done, _, info = env.step(action_np)
            
            state = next_state
            episode_reward += reward
            steps_in_episode += 1
            
            if done:
                # Determine if it was a fall or timeout
                # Usually done=True before max_steps implies a fall/failure
                if steps_in_episode < max_steps:
                    current_falls += 1
                    print(f"Fall detected! ({current_falls}/{target_falls}) - Episode Reward: {episode_reward:.2f}, Steps: {steps_in_episode}")
                else:
                    print(f"Episode timeout (no fall). - Episode Reward: {episode_reward:.2f}")
                break
                
            if steps_in_episode >= max_steps:
                 print(f"Episode timeout (forced). - Episode Reward: {episode_reward:.2f}")
                 break

    print("Simulation complete.")
    # env.close() # Optional, depending on if we want to keep window open

if __name__ == "__main__":
    main()
