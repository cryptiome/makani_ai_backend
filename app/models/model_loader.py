import torch
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_feature_extractor():
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.fc = nn.Identity()
    model.eval()

    device = get_device()
    model.to(device)

    return model, device