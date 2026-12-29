"""Imitation from a small, slowly growing dataset of the real robot.

The policy should do by itself what its residual did and what the human then corrected (replay.py). Few large updates with
unit-norm weights, after FlashSAC (arXiv 2604.04539); LayerNorm instead of BatchNorm, because
the actor runs on single samples while the data keeps changing.
"""
import torch
from torch import nn
from torch.nn import functional as F

from policy import build_model

LEARNING_RATE = 3e-4
ENCODER_LR = 3e-5
SATURATION = 1.5    # Outputs beyond this (before tanh) are pushed back, so they can still change


@torch.no_grad()
def normalise_weights(network):
    """Unit-norm rows before every LayerNorm keep the effective learning rate constant."""
    layers = list(network.modules())
    for layer, following in zip(layers, layers[1:]):
        if isinstance(layer, nn.Linear) and isinstance(following, nn.LayerNorm):
            layer.weight.copy_(F.normalize(layer.weight, dim=-1))


class Trainer:
    def __init__(self, device, config=None):
        self.encoder, self.actor, self.flat = build_model(device, config)
        self.optimizer = torch.optim.Adam([
            {"params": self.encoder.parameters(), "lr": ENCODER_LR},
            {"params": self.actor.parameters(), "lr": LEARNING_RATE},
        ])
        self.updates = 0

    def update(self, batch):
        raw = self.actor.raw(self.encoder(batch["rgb"]), batch["state"])
        action = torch.tanh(raw)
        imitation = F.mse_loss(action, batch["wanted"].clamp(-1, 1))
        loss = imitation + 0.01 * F.relu(raw.abs() - SATURATION).square().sum(-1).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        normalise_weights(self.actor)
        self.updates += 1
        motion = action[..., :-1] if action.shape[-1] == 8 else action[..., :3]
        return {"imitation_loss": imitation.detach(), "action_size": motion.detach().norm(dim=-1).mean()}

    def state_dict(self):
        return {"encoder": self.encoder.state_dict(), "actor": self.actor.state_dict(),
                "optimizer": self.optimizer.state_dict(), "updates": self.updates}

    def load_state_dict(self, state):
        self.encoder.load_state_dict(state["encoder"])
        self.actor.load_state_dict(state["actor"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = state["updates"]
