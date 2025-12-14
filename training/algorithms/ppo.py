import numpy as np
import torch
import scipy.signal
from training.models.policy import PolicyNet
from training.utils.math_utils import compute_kl

# PPO Buffer for storing trajectories
class PPOBuffer:
    def __init__(self, state_dim, action_dim, size, gamma=0.99, lam=0.95):
        self.states = np.zeros((size, state_dim), dtype=np.float32)
        self.actions = np.zeros((size, action_dim), dtype=np.float32)
        self.advantages = np.zeros(size, dtype=np.float32)
        self.rewards = np.zeros(size, dtype=np.float32)
        self.returns = np.zeros(size, dtype=np.float32)
        self.values = np.zeros(size, dtype=np.float32)
        self.log_probs = np.zeros(size, dtype=np.float32)
        self.dones = np.zeros(size, dtype=np.float32)
        
        self.gamma = gamma
        self.lam = lam
        self.ptr, self.path_start_idx, self.max_size = 0, 0, size
        
    def store(self, state, action, reward, value, log_prob, done):
        """Store one transition in the buffer"""
        assert self.ptr < self.max_size
        
        # Convert tensors to CPU before storing in NumPy arrays
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()
        if isinstance(action, torch.Tensor):
            action = action.cpu().numpy()
            
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr] = done
        self.ptr += 1

        
    def finish_path(self, last_value=0):
        """Calculate advantages and returns using GAE-Lambda"""
        path_slice = slice(self.path_start_idx, self.ptr)
        rewards = np.append(self.rewards[path_slice], last_value)
        values = np.append(self.values[path_slice], last_value)
        dones = np.append(self.dones[path_slice], 0)
        
        # GAE-Lambda advantage calculation
        deltas = rewards[:-1] + self.gamma * values[1:] * (1 - dones[:-1]) - values[:-1]
        self.advantages[path_slice] = self._discount_cumsum(deltas, self.gamma * self.lam)
        
        # Compute returns for value function targets
        self.returns[path_slice] = self._discount_cumsum(rewards[:-1], self.gamma)
        
        self.path_start_idx = self.ptr
        
    def _discount_cumsum(self, x, discount):
        """Calculate discounted cumulative sum (used for returns and GAE)"""
        return scipy.signal.lfilter([1], [1, float(-discount)], x[::-1], axis=0)[::-1]
    
    def get(self):
        """Get all data from the buffer and normalize advantages"""
        assert self.ptr == self.max_size  # Buffer must be full before we can use it
        self.ptr, self.path_start_idx = 0, 0
        
        # Normalize advantages
        adv_mean = np.mean(self.advantages)
        adv_std = np.std(self.advantages) + 1e-8
        self.advantages = (self.advantages - adv_mean) / adv_std
        
        data = dict(
            states=self.states,
            actions=self.actions,
            returns=self.returns,
            advantages=self.advantages,
            log_probs=self.log_probs
        )
        return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in data.items()}
    def sample_batch(self, batch_size):
        """Sample a random batch of data from the buffer"""
        indices = np.random.choice(self.max_size, batch_size, replace=False)
        batch = dict(
            states=self.states[indices],
            actions=self.actions[indices],
            returns=self.returns[indices],
            advantages=self.advantages[indices],
            log_probs=self.log_probs[indices]
        )
        return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in batch.items()}

# PPO main training function
def ppo_train(policy, value_function, env, state_dim, action_dim, num_epochs=200, steps_per_epoch=4000,
              gamma=0.99, lam=0.95, clip_ratio=0.2, pi_lr=3e-4, vf_lr=1e-3,
              train_pi_iters=80, train_v_iters=80, target_kl=0.01, max_ep_len=2000, batch_size=64,
              device="cpu", reward_fn=None, save_best_path=None):
    
    # Set up optimizers
    policy_optimizer = torch.optim.Adam(policy.parameters(), lr=pi_lr, eps=1e-5)
    value_optimizer = torch.optim.Adam(value_function.parameters(), lr=vf_lr)
    
    # Set device
    policy.to(device)
    value_function.to(device)

    # Create a copy of the policy to represent the policy from the previous epoch
    prev_epoch_policy = PolicyNet(state_dim, action_dim).to(device)
    prev_epoch_policy.load_state_dict(policy.state_dict())
    
    # Best policy tracking
    best_reward = float('-inf')
    best_policy_state = None
    
    # Main training loop
    episode_rewards = []
    episode_lengths = []
    
    # Create buffer
    buffer = PPOBuffer(state_dim, action_dim, steps_per_epoch, gamma, lam)
    
    # Initialize environment state
    state = env.reset()
    
    episode_reward = 0
    episode_length = 0
    
    step = 1
    for t in range(num_epochs * steps_per_epoch):
        # Get action, value, and log probability from current policy
        with torch.no_grad():
            state_tensor = torch.as_tensor(state, dtype=torch.float32).to(device)
            action, log_prob = policy.sample_action(state_tensor)
            value = value_function(state_tensor)
            
        # Take action in environment
        # Action from policy is tensor, convert to numpy
        action_np = action.cpu().numpy()
        
        # Clip action to valid range if necessary (Unitree A1 usually expects [-1, 1] or similar)
        # Here we assume the policy outputs are already in a reasonable range or env handles it.
        # But usually good to clip for safety if env expects [-1, 1]
        action_np = np.clip(action_np, -1.0, 1.0)

        next_state, reward, done, _ , info = env.step(action_np)

        
        # Custom Reward Function
        # Custom Reward Function
        if reward_fn:
             reward, _ = reward_fn(state, action_np, next_state, done, info, env, None, None, None, np)
        
        # If no custom reward function, 'reward' is already set by env.step() above.
        # We do NOT overwrite it with 1 or -100.
        
        # Store trajectory in buffer
        buffer.store(state, action_np, reward, value.item(), log_prob.item(), done)
        
        # Update state and counters
        state = next_state
        episode_reward += reward
        episode_length += 1
        
        # End of trajectory handling
        timeout = episode_length == max_ep_len
        epoch_ended = (t + 1) % steps_per_epoch == 0
        step+=1
        
        if done or timeout or epoch_ended:
            step = 1
            if timeout or epoch_ended:
                # If trajectory didn't reach terminal state, bootstrap value
                with torch.no_grad():
                    state_tensor = torch.as_tensor(state, dtype=torch.float32).to(device)
                    last_value = value_function(state_tensor).item()
            else:
                last_value = 0
            
            # Finish the current trajectory
            buffer.finish_path(last_value)
            
            if done or timeout:
                # Log episode stats
                episode_rewards.append(episode_reward)
                episode_lengths.append(episode_length)
                # Reset for new episode
                state = env.reset()
                episode_reward = 0
                episode_length = 0
        
        # End of epoch handling - update policy using collected data
        if epoch_ended:
            epoch = (t + 1) // steps_per_epoch
            
            # Get the data from the buffer
            data = buffer.get()
            
            # Store old policy parameters for KL calculation
            with torch.no_grad():
                all_states = torch.as_tensor(buffer.states, dtype=torch.float32).to(device)
                old_mean, old_std = policy.forward(all_states)
        
            # Update policy using the PPO-Clip objective
            for i in range(train_pi_iters):
                batch = buffer.sample_batch(batch_size)
                states = batch['states'].to(device)
                actions = batch['actions'].to(device)
                advantages = batch['advantages'].to(device)

                # Compute old log probabilities using prev_epoch_policy
                with torch.no_grad():
                    old_dist = prev_epoch_policy.get_distribution(states)
                    old_log_probs = old_dist.log_prob(actions).sum(dim=-1)

                policy_optimizer.zero_grad()
                
                # Get current distribution and log probabilities
                dist = policy.get_distribution(states)
                curr_log_probs = dist.log_prob(actions).sum(dim=-1)
                
                # Calculate policy ratio (π_θ / π_θ_old)
                ratio = torch.exp(curr_log_probs - old_log_probs)
                
                # Calculate PPO-Clip objective
                clip_adv = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio) * advantages
                policy_loss = -torch.min(ratio * advantages, clip_adv).mean()
                
                # Update policy
                policy_loss.backward()
                policy_optimizer.step()
                
                # Calculate KL divergence and check for early stopping
                kl = compute_kl(policy, all_states, old_mean, old_std)
                if kl > 1.5 * target_kl:
                    print(f"Early stopping at step {i+1} due to reaching max KL {kl:.3f}")
                    break
            
            # Update value function
            for _ in range(train_v_iters):

                # Sample a fresh batch
                batch = buffer.sample_batch(batch_size)
                states = batch['states'].to(device)
                returns = batch['returns'].to(device)

                value_optimizer.zero_grad()
                
                # Calculate value loss
                values = value_function(states)
                value_loss = ((values - returns) ** 2).mean()
                
                # Update value function
                value_loss.backward()
                value_optimizer.step()
            
            # Print progress
            if len(episode_rewards) > 0:
                mean_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards)
                print(f"Epoch {epoch}/{num_epochs} | Mean Reward: {mean_reward:.2f}")
                
                # Save best policy
                if mean_reward > best_reward:
                    best_reward = mean_reward
                    best_policy_state = policy.state_dict().copy()
                    
                    if save_best_path:
                        print(f"New best reward: {best_reward:.2f}. Saving to {save_best_path}...")
                        torch.save(best_policy_state, save_best_path)
            prev_epoch_policy.load_state_dict(policy.state_dict())
    return best_policy_state, best_reward
