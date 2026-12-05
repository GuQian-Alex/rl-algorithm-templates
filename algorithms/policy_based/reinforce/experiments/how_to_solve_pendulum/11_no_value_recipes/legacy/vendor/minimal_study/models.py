"""Capacity-matched unsquashed Gaussian policy and separate state value function."""
import torch
from torch import nn
from torch.distributions import Normal


def mlp(input_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, output_dim))


class GaussianPolicy(nn.Module):
    def __init__(self, observation_dim=3, action_dim=1, initial_log_std=-.5):
        super().__init__()
        self.mean = mlp(observation_dim, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(initial_log_std)))

    def distribution(self, observations):
        return Normal(self.mean(observations), self.log_std.exp())

    def log_prob(self, observations, raw_actions):
        return self.distribution(observations).log_prob(raw_actions).sum(-1)


class Value(nn.Module):
    def __init__(self, observation_dim=3):
        super().__init__()
        self.v_net = mlp(observation_dim, 1)

    def forward(self, observations):
        return self.v_net(observations).squeeze(-1)
