import os
import torch
import torch.nn as nn
from torchvision import models


class XRayModel(nn.Module):
    def __init__(self, num_classes=2, use_pretrained=True):
        super().__init__()
        weights = models.EfficientNet_V2_S_Weights.DEFAULT if use_pretrained else None
        self.model = models.efficientnet_v2_s(weights=weights)
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


def load_model(weights_path="xray_model.pth", device="cpu"):
    model = XRayModel(num_classes=2, use_pretrained=not os.path.exists(weights_path))
    if os.path.exists(weights_path):
        state_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model