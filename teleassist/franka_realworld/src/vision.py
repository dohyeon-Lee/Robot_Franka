"""RGB wrist images -> trainable ResNet-18, with fixed BatchNorm statistics."""
import torch
from torchvision.models import ResNet18_Weights, resnet18


class ImageEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.network.fc = torch.nn.Identity()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]))
        # eval changes BatchNorm behavior but preserves gradients, including scale and bias.
        self.eval()

    def forward(self, rgb):
        """Batched uint8 NHWC -> normalized NCHW with channels-last strides."""
        image = (rgb / 255.0 - self.mean) / self.std
        return self.network(image.permute(0, 3, 1, 2))
