import torch.nn as nn
from torchvision import models


def get_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # change first conv layer because our images are grayscale (1 channel)
    model.conv1 = nn.Conv2d(
        in_channels=1, # original ResNet expect --> 3 channels
        out_channels=64,
        kernel_size=7,
        stride=2,
        padding=3,
        bias=False
    )

    # change final layer for binary classification
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 2)

    return model