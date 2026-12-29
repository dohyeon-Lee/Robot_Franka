"""Actor, critic and one learning step: SAC plus imitation of the executed motion."""
import copy
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.append(str(Path(__file__).resolve().parents[3] / "franka_realworld/src"))
import diffusion    # The same file as on the robot
from action_chunk import HORIZON, ActionChunk
from world import MAX_STEP

GAMMA = 0.97
BINS = 101
RETURN_RANGE = 5.0
TARGET_ENTROPY = 0.5 * 7 * math.log(2 * math.pi * math.e * 0.15**2)
SATURATION = 1.5


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, outputs))


class Actor(nn.Module):
    """Observation -> residual (6) and gripper (1) in [-1, 1], all starting at exactly zero.

    With a chunk: the same for each of the next HORIZON steps, shape (..., HORIZON, 7).

    The world shortens a motion longer than 5 mm or 2 degrees but keeps its direction.
    """

    def __init__(self, observation_size, chunk=False, hidden=256):
        super().__init__()
        self.shape = (HORIZON, 14) if chunk else (14,)
        self.network = mlp(observation_size, hidden, math.prod(self.shape))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def outputs(self, observation):
        """Mean (7) and log standard deviation (7) before tanh"""
        return self.network(observation).unflatten(-1, self.shape)

    def forward(self, observation):
        return torch.tanh(self.outputs(observation)[..., :7])

    def sample(self, observation):
        mean, log_std = self.outputs(observation).chunk(2, dim=-1)
        normal = torch.distributions.Normal(mean, (-5 + 5 * torch.sigmoid(log_std)).exp())
        raw = normal.rsample()
        log_prob = normal.log_prob(raw) - 2 * (math.log(2) - raw - F.softplus(-2 * raw))
        return torch.tanh(raw), log_prob.sum(-1), mean


def make_actor(observation_size, chunk=False, diffuse=False):
    return diffusion.Denoiser(observation_size, 7) if diffuse else Actor(observation_size, chunk)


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
    def __init__(self, observation_size, imitation, rl, chunk=False, diffuse=False):
        if rl and (chunk or diffuse):
            raise ValueError("RL works only without an action chunk")
        self.actor, self.critic = make_actor(observation_size, chunk, diffuse), Critic(observation_size)
        self.diffuse = diffuse
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_temperature = torch.tensor(math.log(0.01), requires_grad=True)
        self.imitation, self.rl = imitation, rl
        self.optimizers = [torch.optim.Adam(parameters, lr=3e-4) for parameters in
                           (self.actor.parameters(), self.critic.parameters(), [self.log_temperature])]
        self.updates = 0

    def update(self, batch, train_actor):
        if self.rl:
            self.update_critic(batch)
            train_actor = train_actor and self.updates % 2 == 0     # The critic learns twice as often
        if train_actor:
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
        if self.diffuse:
            return self.step(0, self.actor.loss(batch["observation"], batch["wanted"].clamp(-1, 1))[0])
        action, log_prob, mean = self.actor.sample(batch["observation"])
        loss = 0.01 * F.relu(mean.abs() - SATURATION).square().sum(-1).mean()
        if self.rl:
            self.critic.requires_grad_(False)
            value = self.critic.mean(self.critic(batch["observation"], batch["human"], action)).min(0).values
            loss = loss + (self.log_temperature.exp().detach() * log_prob - value).mean()
        if self.imitation:
            loss = loss + self.imitation * F.mse_loss(torch.tanh(mean), batch["wanted"].clamp(-1, 1))
        self.step(0, loss)
        self.critic.requires_grad_(True)
        normalise_weights(self.actor)
        self.step(2, self.log_temperature.exp() * (-log_prob.detach().mean() - TARGET_ENTROPY))

    def step(self, index, loss):
        self.optimizers[index].zero_grad(set_to_none=True)
        loss.backward()
        self.optimizers[index].step()


class Driver:
    """Residual (6, hand frame, SI units) and gripper wish (-1 to 1) of every step, without noise.

    With a chunk the actor predicts only every STRIDE steps, as on the robot. In between the
    policy follows its plan, while the human still acts at every step.
    """

    def __init__(self, actor, chunk, execute=diffusion.EXECUTE):
        self.execute = execute    # Steps of a diffusion plan that run before the next one
        self.actor, self.chunk = actor, ActionChunk() if chunk else None
        self.diffuse = isinstance(actor, diffusion.Denoiser)
        self.updates = 0          # That the actor has had
        self.reset()

    def reset(self):
        """At the start of an episode: forget the plan."""
        self.count, self.plan, self.last = 0, [], np.zeros(6)
        if self.chunk:
            self.chunk.reset()

    @torch.no_grad()
    def predict(self, observation):
        return self.actor(torch.from_numpy(observation)[None])[0].numpy().astype(float) * np.append(MAX_STEP, 1.0)

    @torch.no_grad()
    def diffused(self, observation):
        """As in franka_realworld/src/policy.py and policy_node.py"""
        if not self.plan:
            if self.updates < diffusion.MIN_UPDATES:
                return np.zeros(6), 0.0
            candidates = self.actor.sample(torch.from_numpy(observation)[None]).numpy()
            self.plan = list(diffusion.choose(candidates, self.last, self.execute))
        action = self.plan.pop(0)
        self.last = action[:6]
        return action[:6] * MAX_STEP, action[6]

    def decide(self, observation):
        if self.diffuse:
            return self.diffused(observation)

        def predict():
            return self.predict(observation)
        action = self.chunk.next_action(self.count, predict) if self.chunk else predict()
        self.count += 1
        return action[:6], action[6]
