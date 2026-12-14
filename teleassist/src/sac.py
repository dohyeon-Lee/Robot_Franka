"""Soft actor-critic for a small, slowly growing dataset from the real robot.

From FlashSAC (arXiv 2604.04539): a categorical critic with a fixed value range, unit-norm
weights, few large updates and a low target entropy. Different here: LayerNorm instead of
BatchNorm, because the actor runs on single samples while the data keeps changing, and
exploration comes from ExplorationNoise instead of the actor's own standard deviation.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from experience import FEATURE_SIZE
from observation import STATE_SIZE
from policy import ACTION_LIMIT, Actor

GAMMA = 0.97                   # Looks about 2 s ahead at 15 Hz
LEARNING_RATE = 3e-4
TARGET_RATE = 0.01
ACTOR_PERIOD = 2               # Critic updates per actor update
BINS = 101
RETURN_RANGE = 5.0             # The worst possible return is scaled to -RETURN_RANGE
INITIAL_TEMPERATURE = 0.01
TARGET_STD = 0.15              # Of the action before scaling by ACTION_LIMIT
TARGET_ENTROPY = 0.5 * 3 * math.log(2 * math.pi * math.e * TARGET_STD**2)


class Critic(nn.Module):
    """Two value distributions for (observation, human motion, residual)."""

    def __init__(self, hidden=512):
        super().__init__()
        size = FEATURE_SIZE + STATE_SIZE + 3 + 3
        self.networks = nn.ModuleList(nn.Sequential(
            nn.Linear(size, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, BINS),
        ) for _ in range(2))
        self.register_buffer("values", torch.linspace(-RETURN_RANGE - 1, 1, BINS))    # 1 for the entropy

    def forward(self, feature, state, human, action):
        """(2, batch, bins) log probabilities"""
        x = torch.cat([feature, state, human, action], dim=-1)
        return torch.stack([F.log_softmax(network(x), dim=-1) for network in self.networks])

    def mean(self, log_probs):
        return (log_probs.exp() * self.values).sum(-1)


def project(probs, targets, values):
    """Spread probabilities that moved to `targets` over the two nearest fixed bins."""
    position = (targets.clamp(values[0], values[-1]) - values[0]) / (values[1] - values[0])
    low = position.floor().long().clamp(0, len(values) - 2)
    upper_share = position - low
    result = torch.zeros_like(probs)
    result.scatter_add_(-1, low, probs * (1 - upper_share))
    result.scatter_add_(-1, low + 1, probs * upper_share)
    return result


@torch.no_grad()
def normalise_weights(network):
    """Unit-norm rows before every LayerNorm keep the effective learning rate constant."""
    layers = list(network.modules())
    for layer, following in zip(layers, layers[1:]):
        if isinstance(layer, nn.Linear) and isinstance(following, nn.LayerNorm):
            layer.weight.copy_(F.normalize(layer.weight, dim=-1))


class SAC:
    def __init__(self, device, opposition_weight):
        self.actor = Actor().to(device)
        self.critic = Critic().to(device)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_temperature = torch.tensor(math.log(INITIAL_TEMPERATURE), device=device, requires_grad=True)
        self.optimizers = {
            "actor": torch.optim.Adam(self.actor.parameters(), lr=LEARNING_RATE),
            "critic": torch.optim.Adam(self.critic.parameters(), lr=LEARNING_RATE),
            "temperature": torch.optim.Adam([self.log_temperature], lr=LEARNING_RATE),
        }
        self.reward_scale = (1 - GAMMA) * RETURN_RANGE / (1 + opposition_weight)
        self.updates = 0

    def update(self, batch, train_actor):
        metrics = self.update_critic(batch)
        if train_actor and self.updates % ACTOR_PERIOD == 0:
            metrics.update(self.update_actor(batch))
        with torch.no_grad():
            for slow, fast in zip(self.target.parameters(), self.critic.parameters()):
                slow.lerp_(fast, TARGET_RATE)
        self.updates += 1
        return metrics

    def update_critic(self, batch):
        with torch.no_grad():
            action, log_prob = self.actor.sample(batch["next_feature"], batch["next_state"])
            log_probs = self.target(batch["next_feature"], batch["next_state"], batch["next_human"], action)
            worse = self.target.mean(log_probs).argmin(0)
            probs = log_probs[worse, torch.arange(len(worse), device=worse.device)].exp()
            entropy_bonus = -self.log_temperature.exp() * log_prob
            # Following is only ever cut short, never finished, so every next state has a value.
            targets = (self.reward_scale * batch["reward"][:, None]
                       + GAMMA * (self.critic.values + entropy_bonus[:, None]))
            target_probs = project(probs, targets, self.critic.values)

        log_probs = self.critic(batch["feature"], batch["state"], batch["human"], batch["action"])
        loss = -(target_probs * log_probs).sum(-1).mean()
        self.step("critic", loss)
        normalise_weights(self.critic)
        return {"critic_loss": loss.detach(), "value": self.critic.mean(log_probs.detach()).mean()}

    def update_actor(self, batch):
        action, log_prob = self.actor.sample(batch["feature"], batch["state"])
        self.critic.requires_grad_(False)
        value = self.critic.mean(self.critic(batch["feature"], batch["state"], batch["human"], action)).min(0).values
        loss = (self.log_temperature.exp().detach() * log_prob - value).mean()
        self.step("actor", loss)
        self.critic.requires_grad_(True)
        normalise_weights(self.actor)

        entropy = -log_prob.detach().mean()
        self.step("temperature", self.log_temperature.exp() * (entropy - TARGET_ENTROPY))
        size = action.detach().norm(dim=-1).mean() / (ACTION_LIMIT * math.sqrt(3))
        return {"entropy": entropy, "temperature": self.log_temperature.exp().detach(), "action_size": size}

    def step(self, name, loss):
        self.optimizers[name].zero_grad(set_to_none=True)
        loss.backward()
        self.optimizers[name].step()

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "target": self.target.state_dict(), "log_temperature": self.log_temperature.detach(),
                "optimizers": {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()},
                "updates": self.updates}

    def load_state_dict(self, state):
        for name in ("actor", "critic", "target"):
            getattr(self, name).load_state_dict(state[name])
        with torch.no_grad():
            self.log_temperature.copy_(state["log_temperature"])
        for name, optimizer in self.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
        self.updates = state["updates"]
