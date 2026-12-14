"""Actor, critic and one learning step: SAC plus imitation of the executed motion."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

GAMMA = 0.97
BINS = 101
RETURN_RANGE = 5.0
TARGET_ENTROPY = 0.5 * 7 * math.log(2 * math.pi * math.e * 0.15**2)
# Fractions of the largest step: three axes together never exceed 5 mm or 2 degrees.
ACTION_SCALE = torch.tensor([1 / math.sqrt(3)] * 6 + [1.0])
SATURATION = 1.5


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, outputs))


class Actor(nn.Module):
    """Observation -> residual (6) and gripper (1), all starting at exactly zero."""

    def __init__(self, observation_size, hidden=256):
        super().__init__()
        self.network = mlp(observation_size, hidden, 14)
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, observation):
        return ACTION_SCALE * torch.tanh(self.network(observation)[..., :7])

    def sample(self, observation):
        mean, log_std = self.network(observation).chunk(2, dim=-1)
        normal = torch.distributions.Normal(mean, (-5 + 5 * torch.sigmoid(log_std)).exp())
        raw = normal.rsample()
        log_prob = normal.log_prob(raw) - 2 * (math.log(2) - raw - F.softplus(-2 * raw))
        return ACTION_SCALE * torch.tanh(raw), log_prob.sum(-1), mean


class Critic(nn.Module):
    """Two value distributions for (observation, human action, executed residual and gripper)."""

    def __init__(self, observation_size, hidden=256):
        super().__init__()
        self.networks = nn.ModuleList(mlp(observation_size + 14, hidden, BINS) for _ in range(2))
        self.register_buffer("values", torch.linspace(-RETURN_RANGE - 1, 1, BINS))

    def forward(self, observation, human, action):
        x = torch.cat([observation, human, action], -1)
        return torch.stack([F.log_softmax(network(x), -1) for network in self.networks])

    def mean(self, log_probs):
        return (log_probs.exp() * self.values).sum(-1)


def project(probs, targets, values):
    position = (targets.clamp(values[0], values[-1]) - values[0]) / (values[1] - values[0])
    low = position.floor().long().clamp(0, len(values) - 2)
    share = position - low
    result = torch.zeros_like(probs)
    result.scatter_add_(-1, low, probs * (1 - share))
    return result.scatter_add_(-1, low + 1, probs * share)


@torch.no_grad()
def normalise_weights(network):
    layers = list(network.modules())
    for layer, following in zip(layers, layers[1:]):
        if isinstance(layer, nn.Linear) and isinstance(following, nn.LayerNorm):
            layer.weight.copy_(F.normalize(layer.weight, dim=-1))


class Agent:
    def __init__(self, observation_size, imitation, rl, human_slice, mask_human):
        self.actor, self.critic = Actor(observation_size), Critic(observation_size)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_temperature = torch.tensor(math.log(0.01), requires_grad=True)
        self.imitation, self.rl = imitation, rl
        self.human_slice, self.mask_human = human_slice, mask_human
        self.optimizers = [torch.optim.Adam(parameters, lr=3e-4) for parameters in
                           (self.actor.parameters(), self.critic.parameters(), [self.log_temperature])]
        self.updates = 0

    def update(self, batch, train_actor):
        if self.mask_human:
            hidden = torch.rand(len(batch["reward"]), 1) < 0.5
            for name in ("observation", "next_observation"):
                batch[name] = batch[name].clone()
                batch[name][:, self.human_slice] *= ~hidden
        if self.rl:
            self.update_critic(batch)
        if train_actor and self.updates % 2 == 0:
            self.update_actor(batch)
        self.updates += 1

    def update_critic(self, batch):
        with torch.no_grad():
            action, log_prob, _ = self.actor.sample(batch["next_observation"])
            log_probs = self.target(batch["next_observation"], batch["next_human"], action)
            worse = self.target.mean(log_probs).argmin(0)
            probs = log_probs[worse, torch.arange(len(worse))].exp()
            future = self.critic.values - (self.log_temperature.exp() * log_prob)[:, None]
            target = project(probs, batch["reward"][:, None] + GAMMA * future, self.critic.values)
        log_probs = self.critic(batch["observation"], batch["human"], batch["action"])
        self.step(1, -(target * log_probs).sum(-1).mean())
        normalise_weights(self.critic)
        with torch.no_grad():
            for slow, fast in zip(self.target.parameters(), self.critic.parameters()):
                slow.lerp_(fast, 0.01)

    def update_actor(self, batch):
        action, log_prob, mean = self.actor.sample(batch["observation"])
        loss = 0.01 * F.relu(mean.abs() - SATURATION).square().sum(-1).mean()
        if self.rl:
            self.critic.requires_grad_(False)
            value = self.critic.mean(self.critic(batch["observation"], batch["human"], action)).min(0).values
            loss = loss + (self.log_temperature.exp().detach() * log_prob - value).mean()
        if self.imitation:
            wanted = torch.maximum(torch.minimum(batch["executed"], ACTION_SCALE), -ACTION_SCALE)
            loss = loss + self.imitation * F.mse_loss(ACTION_SCALE * torch.tanh(mean), wanted)
        self.step(0, loss)
        self.critic.requires_grad_(True)
        normalise_weights(self.actor)
        self.step(2, self.log_temperature.exp() * (-log_prob.detach().mean() - TARGET_ENTROPY))

    def step(self, index, loss):
        self.optimizers[index].zero_grad(set_to_none=True)
        loss.backward()
        self.optimizers[index].step()
