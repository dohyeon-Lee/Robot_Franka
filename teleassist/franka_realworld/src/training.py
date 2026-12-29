"""Imitation as in Live Imitation (arXiv 2612.16126): large batches, no warm-up, no learning rate decay.

What is imitated is ours: what the residual did and what the human then corrected (replay.py).
"""
import torch

from observation import action_space
from policy import build_model

LEARNING_RATE = 3e-4
MICRO_BATCH = 240    # The gradient of a batch is added up over parts of this size, to fit one GPU


def limit_training_targets(wanted, space):
    """Joint labels are z-scores; only Cartesian modes use bounded fractions."""
    return wanted if space == "joint" else wanted.clamp(-1, 1)


class Trainer:
    def __init__(self, device, config=None):
        torch.backends.cudnn.benchmark = True    # Every batch has the same image size
        self.space = action_space(config)
        self.encoder, self.actor, self.flat = build_model(device, config)
        self.optimizer = torch.optim.AdamW([
            {"params": self.encoder.parameters(), "weight_decay": 0.0},
            {"params": self.actor.parameters(), "weight_decay": 1e-4},
        ], lr=LEARNING_RATE, fused=self.flat.is_cuda)
        self.updates = 0

    def update(self, batch):
        size, total, moved = len(batch["wanted"]), 0.0, 0.0
        mask = batch.get("human_mask")
        if mask is not None:
            active = mask.sum().clamp_min(1)
        self.optimizer.zero_grad(set_to_none=True)
        for start in range(0, size, MICRO_BATCH):
            part = {name: value[start:start + MICRO_BATCH] for name, value in batch.items()}
            share = len(part["wanted"]) / size
            feature = self.encoder(part["rgb"], jitter=True)
            observation = torch.cat([feature, part["state"]], -1)
            actions = limit_training_targets(part["wanted"], self.space)
            if mask is None:
                loss, action = self.actor.loss(observation, actions)
            else:
                # Weight by active steps across the entire batch, not equally by micro-batch.
                loss, action = self.actor.loss(observation, actions, part["human_mask"])
                share = part["human_mask"].sum() / active
            (loss * share).backward()
            motion = action[..., :-1] if action.shape[-1] == 8 else action[..., :3]
            total, moved = total + loss.detach() * share, moved + motion.norm(dim=-1).mean() * (len(actions) / size)
        self.optimizer.step()
        self.updates += 1
        metrics = {"imitation_loss": total, "action_size": moved}
        if mask is not None:
            metrics["active_step_fraction"] = mask.float().mean()
        return metrics

    def state_dict(self):
        return {"encoder": self.encoder.state_dict(), "actor": self.actor.state_dict(),
                "optimizer": self.optimizer.state_dict(), "updates": self.updates}

    def load_state_dict(self, state):
        self.encoder.load_state_dict(state["encoder"])
        self.actor.load_state_dict(state["actor"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = state["updates"]
