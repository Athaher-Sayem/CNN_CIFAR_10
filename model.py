"""A small ResNet for 32 x 32 images."""

import torch
from torch import nn

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def conv(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU())


class Residual(nn.Module):
    """Adds its input to its output, so that deeper networks still learn."""

    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(conv(width, width), conv(width, width))

    def forward(self, x):
        return x + self.layers(x)


class SmallResNet(nn.Module):
    """Takes images with values from 0 to 1. Normalising happens inside, so nobody can forget it."""

    def __init__(self, width=32):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1))
        self.layers = nn.Sequential(
            conv(3, width),
            conv(width, 2 * width), nn.MaxPool2d(2), Residual(2 * width),
            conv(2 * width, 4 * width), nn.MaxPool2d(2),
            conv(4 * width, 8 * width), nn.MaxPool2d(2), Residual(8 * width),
            nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(8 * width, len(CLASSES)),
        )

    def forward(self, x):
        return self.layers((x - self.mean) / self.std)
