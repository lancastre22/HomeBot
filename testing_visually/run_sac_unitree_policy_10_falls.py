import gymnasium as gym
import loco_mujoco
import numpy as np
import torch
from stable_baselines3 import SAC
import os
import sys

def main():
    # Detect device
    device = 'cpu'
    if torch.backends.mps.is_available():
         device = "mps"
    elif torch.cuda.is_available():
         device = "cuda"
    print(f"Using device: {device}")

    # Wrapper to cast observations to float32 (Must match training)
    class Float32ObservationWrapper(gym.Wrapper):
        def __init__(self, env):
            super().__init__(env)
            obs_space = env.observation_space
            self.observation_space = gym.spaces.Box(
                low=obs_space.low,
                high=obs_space.high,
                shape=obs_space.shape,
                dtype=np.float32
            )
        
        def reset(self, **kwargs):
            obs, info = self.env.reset(**kwargs)
            return obs.astype(np.float32), info
            
        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            return obs.astype(np.float32), reward, terminated, truncated, info

    # Create environment with rendering
    env = gym.make("LocoMujoco", env_name="UnitreeA1", 
                   goal_type="GoalRandomRootVelocity", 
                   reward_type="LocomotionReward",
                   render_mode="human")
    
    env = Float32ObservationWrapper(env)

    # Load the policy
    # Policy expected at project root: sac_unitree_a1.zip
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    policy_path = os.path.join(base_dir, 'sac_unitree_a1_survival.zip')

    if not os.path.exists(policy_path):
        print(f"Error: Policy file '{policy_path}' not found.")
        return

    print(f"Loading policy from {policy_path}...")
    try:
        # We need to map location for MPS compatibility if needed, 
        # but SB3 handles device mostly automatically.
        model = SAC.load(policy_path, device=device)
    except Exception as e:
        print(f"Error loading policy with SB3: {e}")
        return

    # Run for 10 falls logic
    target_falls = 10
    current_falls = 0
    max_steps = 1000 
    
    print(f"Running simulation until {target_falls} falls are detected...")

    while current_falls < target_falls:
        obs, info = env.reset()
        episode_reward = 0
        steps_in_episode = 0
        
        while True:
            # Predict action
            action, _states = model.predict(obs, deterministic=True)
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Explicit rendering as requested
            env.render()
            
            # Render is handled by gym.make render_mode="human" roughly, 
            # but usually for mujoco/gymnasium we might need explicit call if loop-based?
            # Creating with render_mode="human" usually handles it in step(), 
            # but sometimes explicit env.render() is needed depending on backend.
            # LocoMujoco usually handles it if render_mode is passed.
            
            episode_reward += reward
            steps_in_episode += 1
            
            if terminated or truncated:
                # Heuristic for fall: if terminated early (before max_steps) it's likely a fall/failure
                # assuming the environment has termination conditions for falling.
                # LocoMujoco envs terminate on fall.
                
                # Check if it was a timeout (truncated) or termination (failure)
                if terminated:
                     # Verify if it was just a quick failure or almost full length?
                     # Usually 'terminated' means fall.
                     current_falls += 1
                     print(f"Fall detected! ({current_falls}/{target_falls}) - Episode Reward: {episode_reward:.2f}, Steps: {steps_in_episode}")
                else:
                    # Truncated usually means time limit reached
                    print(f"Episode timeout (no fall). - Episode Reward: {episode_reward:.2f}")
                
                break
                
            if steps_in_episode >= max_steps:
                 # Just in case environment doesn't truncate automatically at 1000
                 print(f"Episode timeout (forced). - Episode Reward: {episode_reward:.2f}")
                 break

    print("Simulation complete.")
    env.close()

if __name__ == "__main__":
    main()
