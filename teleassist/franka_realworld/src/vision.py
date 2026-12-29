"""The image encoder of Live Imitation (arXiv 2612.16126): RGB wrist image -> 512 features.

A pre-activation ResNet-34 with GroupNorm, trained from random weights.
"""
import torch
from torch import nn
from torch.nn import functional as F

from diffusion import lecun_normal, linear

FEATURE_SIZE = 512


def pad_same(x, size, stride, value=0.0):
    """Padding as in flax: with a stride the extra row and column are at the end"""
    if stride == 1:
        return F.pad(x, [size // 2] * 4, value=value)
    return F.pad(x, [(size - 2) // 2, (size - 1) // 2] * 2, value=value)    # For even image sizes


class Conv(nn.Conv2d):
    def __init__(self, inputs, outputs, size, stride=1):
        super().__init__(inputs, outputs, size, stride, bias=False)
        lecun_normal(self.weight)

    def forward(self, x):
        size, stride = self.kernel_size[0], self.stride[0]
        return super().forward(pad_same(x, size, stride) if size > 1 else x)


class Block(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(4, inputs, eps=1e-6), Conv(inputs, outputs, 3, stride)
        self.norm2, self.conv2 = nn.GroupNorm(4, outputs, eps=1e-6), Conv(outputs, outputs, 3)
        self.shortcut = nn.Identity() if inputs == outputs and stride == 1 else Conv(inputs, outputs, 1, stride)

    def forward(self, x):
        y = self.conv1(F.relu(self.norm1(x)))
        return self.shortcut(x) + self.conv2(F.relu(self.norm2(y)))


class ImageEncoder(nn.Module):
    """Batched uint8 NHWC images of 128 x 128 -> features in [-1, 1]"""

    def __init__(self, stages=(3, 4, 6, 3)):
        super().__init__()
        self.first = Conv(3, 64, 7, 2)
        blocks, channels = [], 64
        for i, count in enumerate(stages):
            for j in range(count):
                blocks.append(Block(channels, 64 * 2 ** i, 2 if i and not j else 1))
                channels = 64 * 2 ** i
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.GroupNorm(4, channels, eps=1e-6)
        self.output = linear(channels * 4 * 4, FEATURE_SIZE, lecun_normal)
        self.output_norm = nn.LayerNorm(FEATURE_SIZE, eps=1e-6)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]))

    def forward(self, rgb, jitter=False):
        """jitter: change the colours at random, for training"""
        image = rgb.float() / 255
        if jitter:
            image = colour_jitter(image)
        image = ((image - self.mean) / self.std).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
        # Half precision only on the GPU, as in the paper
        with torch.autocast(rgb.device.type, torch.bfloat16, enabled=rgb.device.type == "cuda"):
            x = F.max_pool2d(pad_same(self.first(image), 3, 2, -torch.inf), 3, 2)
            x = F.relu(self.norm(self.blocks(x)))
        return torch.tanh(self.output_norm(self.output(x.float().flatten(1))))


def colour_jitter(image, brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02):
    """Another random change for every NHWC image in [0, 1]"""
    def random(size):
        return 1 + size * (2 * torch.rand(len(image), 1, 1, 1, device=image.device) - 1)

    grey = image.new_tensor([0.299, 0.587, 0.114])
    yiq = image.new_tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
    image = (image * random(brightness)).clamp(0, 1)
    mean = (image @ grey).mean((1, 2))[:, None, None, None]
    image = ((image - mean) * random(contrast) + mean).clamp(0, 1)
    level = (image @ grey)[..., None]
    image = ((image - level) * random(saturation) + level).clamp(0, 1)
    angle = 2 * torch.pi * (random(hue)[:, 0, 0] - 1)
    zero, one, cos, sin = torch.zeros_like(angle), torch.ones_like(angle), angle.cos(), angle.sin()
    turn = torch.stack([torch.cat([one, zero, zero], 1), torch.cat([zero, cos, -sin], 1),
                        torch.cat([zero, sin, cos], 1)], 1)
    change = torch.linalg.inv(yiq) @ turn @ yiq
    return torch.einsum("nij,nhwj->nhwi", change, image).clamp(0, 1)
