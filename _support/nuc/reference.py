"""Causal third-order joint reference smoothing, evaluated at controller Hz."""

import math
from typing import Tuple, Optional

import torch


class JointReference(torch.nn.Module):
    """Three equal real poles: position, velocity and acceleration stay continuous.

    No trajectory is restarted when a new target arrives. Positive convolution
    weights keep the reference inside the history of received targets (including
    the starting position). This is not a replacement for hardware joint limits.
    """

    __constants__ = ['decay', 'weight1', 'weight2', 'target_weight', 'omega', 'max_tracking_error_rad']

    def __init__(self, initial_position, hz, time_constant_s, max_tracking_error_rad=0.0):
        super().__init__()
        if not math.isfinite(hz) or hz <= 0:
            raise ValueError('Invalid controller frequency')
        if not math.isfinite(time_constant_s) or not 0.005 <= time_constant_s <= 0.2:
            raise ValueError('Smoothing time constant must be between 0.005 and 0.2 seconds')
        self.omega = 1.0 / time_constant_s
        if not math.isfinite(max_tracking_error_rad) or not 0 <= max_tracking_error_rad <= 0.3:
            raise ValueError('Tracking error limit must be between 0 and 0.3 radians (0 disables it)')
        self.max_tracking_error_rad = float(max_tracking_error_rad)
        ratio = self.omega / hz
        self.decay = math.exp(-ratio)
        self.weight1 = self.decay * ratio
        self.weight2 = self.decay * ratio * ratio * 0.5
        self.target_weight = max(0.0, 1.0 - self.decay - self.weight1 - self.weight2)
        initial = initial_position.detach().to(dtype=torch.float64).clone()
        self.register_buffer('stage1', initial.clone())
        self.register_buffer('stage2', initial.clone())
        self.register_buffer('position', initial.clone())

    @torch.jit.export
    def reset(self, measured: torch.Tensor):
        value = measured.detach().to(dtype=torch.float64)
        self.stage1.copy_(value)
        self.stage2.copy_(value)
        self.position.copy_(value)

    def forward(self, target: torch.Tensor, enabled: bool,
                measured: Optional[torch.Tensor] = None,
                limit_enabled: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        value = target.detach().to(dtype=torch.float64)
        if self.max_tracking_error_rad > 0 and limit_enabled:
            if measured is None:
                raise RuntimeError('Measured joint positions are required for tracking error limiting')
            actual = measured.detach().to(dtype=torch.float64)
            lower, upper = actual-self.max_tracking_error_rad, actual+self.max_tracking_error_rad
            value = torch.maximum(lower, torch.minimum(upper, value))
            # Project all filter memory too: a blocked arm must not retain a
            # distant reference that is replayed after contact is released.
            self.stage1.copy_(torch.maximum(lower, torch.minimum(upper, self.stage1)))
            self.stage2.copy_(torch.maximum(lower, torch.minimum(upper, self.stage2)))
            self.position.copy_(torch.maximum(lower, torch.minimum(upper, self.position)))
        if not enabled:
            # Exact legacy position target and zero desired velocity. Keep hidden
            # states at that target so a later enable does not replay old motion.
            self.stage1.copy_(value)
            self.stage2.copy_(value)
            self.position.copy_(value)
            return value.to(dtype=target.dtype), torch.zeros_like(target)
        first = self.decay * self.stage1 + (1.0 - self.decay) * value
        second = (self.decay * self.stage2 + self.weight1 * self.stage1
                  + (1.0 - self.decay - self.weight1) * value)
        position = (self.decay * self.position + self.weight1 * self.stage2
                    + self.weight2 * self.stage1 + self.target_weight * value)
        velocity = self.omega * (second - position)
        self.stage1.copy_(first)
        self.stage2.copy_(second)
        self.position.copy_(position)
        return position.to(dtype=target.dtype), velocity.to(dtype=target.dtype)
