"""Imitation as in Live Imitation (arXiv 2612.16126): large batches, no warm-up, no learning rate decay.

What is imitated is ours: what the residual did and what the human then corrected (replay.py).
"""
import torch

from policy import build_model

LEARNING_RATE = 3e-4
MICRO_BATCH = 240    # The gradient of a batch is added up over parts of this size, to fit one GPU


class Trainer:
    def __init__(self, device, config=None):
        torch.backends.cudnn.benchmark = True    # Every batch has the same image size
        self.encoder, self.actor, self.flat = build_model(device, config)
        self.optimizer = torch.optim.AdamW([
            {"params": self.encoder.parameters(), "weight_decay": 0.0},
            {"params": self.actor.parameters(), "weight_decay": 1e-4},
        ], lr=LEARNING_RATE, fused=self.flat.is_cuda)
        self.updates = 0

    def update(self, batch):
        size, total, moved = len(batch["wanted"]), 0.0, 0.0
        self.optimizer.zero_grad(set_to_none=True)
        for start in range(0, size, MICRO_BATCH):
            part = {name: value[start:start + MICRO_BATCH] for name, value in batch.items()}
            share = len(part["wanted"]) / size
            feature = self.encoder(part["rgb"], jitter=True)
            loss, action = self.actor.loss(torch.cat([feature, part["state"]], -1), part["wanted"].clamp(-1, 1))
            (loss * share).backward()
            motion = action[..., :-1] if action.shape[-1] == 8 else action[..., :3]
            total, moved = total + loss.detach() * share, moved + motion.norm(dim=-1).mean() * share
        self.optimizer.step()
        self.updates += 1
        return {"imitation_loss": total, "action_size": moved}

    def state_dict(self):
        return {"encoder": self.encoder.state_dict(), "actor": self.actor.state_dict(),
                "optimizer": self.optimizer.state_dict(), "updates": self.updates}

    def load_state_dict(self, state):
        self.encoder.load_state_dict(state["encoder"])
        self.actor.load_state_dict(state["actor"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = state["updates"]
