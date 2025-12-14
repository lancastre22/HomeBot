
import gymnasium as gym
import loco_mujoco
from stable_baselines3 import SAC
import os
import numpy as np
import torch
from loco_mujoco.core.reward.custom import SurvivalReward

def main():
    # Detect device
    device = 'cpu'
    if torch.backends.mps.is_available():
         device = "mps"
    elif torch.cuda.is_available():
         device = "cuda"
    print(f"Using device: {device}")

    # Register the custom reward
    SurvivalReward.register()

    # 1. Create environment for training (no rendering for speed)
    env = gym.make("LocoMujoco", env_name="UnitreeA1", 
                   goal_type="GoalRandomRootVelocity", 
                   reward_type="SurvivalReward",
                   render_mode=None,
                   )

    # Wrapper to cast observations to float32 for MPS compatibility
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

    env = Float32ObservationWrapper(env)

    # 2. specific setup for SAC
    model = SAC("MlpPolicy", env, verbose=1, device=device)
    
    # 3. Train
    print("Starting training...")
    model.learn(total_timesteps=100000, log_interval=4, progress_bar=True)
    
    # 4. Save
    save_path = "sac_unitree_a1_survival"
    model.save(save_path)
    print(f"Model saved to {save_path}")

    # 5. Clean up
    del model
    env.close()

    # 6. Load and visualize
    print("Loading model for visualization...")
    model = SAC.load(save_path)

    # Create environment with rendering
    env_eval = gym.make("LocoMujoco", env_name="UnitreeA1", 
                        goal_type="GoalRandomRootVelocity", 
                        reward_type="SurvivalReward",
                        render_mode="human")

    obs, info = env_eval.reset()
    # print("Visualizing...")
    # try:
    #     while True:
    #         action, _states = model.predict(obs, deterministic=True)
    #         obs, reward, terminated, truncated, info = env_eval.step(action)
    #         env_eval.render()
    #         if terminated or truncated:
    #             obs, info = env_eval.reset()
    # except KeyboardInterrupt:
    #     print("\nVisualization stopped by user.")
    # finally:
    env_eval.close()

if __name__ == "__main__":
    main()
