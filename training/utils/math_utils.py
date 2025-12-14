import torch
from torch.distributions import Normal

# Compute KL divergence between old and new policy distributions
def compute_kl(policy, states, old_mean, old_std):
    new_mean, new_std = policy.forward(states)
    old_dist = Normal(old_mean, old_std)
    new_dist = Normal(new_mean, new_std)
    kl = torch.distributions.kl_divergence(old_dist, new_dist).sum(dim=-1).mean().item()
    return kl
