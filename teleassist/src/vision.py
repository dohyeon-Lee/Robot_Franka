"""Wrist camera JPEG -> grey 224x224 -> frozen ResNet-18 feature."""
import cv2
import numpy as np
import torch
from torchvision.models import ResNet18_Weights, resnet18

IMAGE_SIZE = 224
FEATURE_SIZE = 512


def grey_image(jpeg):
    """The whole view at its original aspect ratio, with black bars."""
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The wrist image is not a readable JPEG")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = IMAGE_SIZE / max(image.shape)
    height, width = (round(side * scale) for side in image.shape)
    result = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.uint8)
    top, left = (IMAGE_SIZE - height) // 2, (IMAGE_SIZE - width) // 2
    result[top:top + height, left:left + width] = cv2.resize(
        image, (width, height), interpolation=cv2.INTER_AREA)
    return result


class ImageEncoder(torch.nn.Module):
    """Never trained: batch norm stays in eval mode and no gradients are kept."""

    def __init__(self):
        super().__init__()
        self.network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.network.fc = torch.nn.Identity()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1))
        self.eval().requires_grad_(False)

    def forward(self, grey):
        """uint8 (batch, 224, 224) -> (batch, 512)"""
        rgb = grey[:, None].expand(-1, 3, -1, -1).float() / 255
        return self.network((rgb - self.mean) / self.std)
