import torch

from app.models.model_loader import load_feature_extractor
from app.services.image_preprocessing import preprocess_image_with_batch_dim


_model = None
_device = None


def get_feature_extractor():
    global _model, _device

    if _model is None or _device is None:
        _model, _device = load_feature_extractor()

    return _model, _device


def extract_feature_vector(image_path):
    model, device = get_feature_extractor()

    image_tensor = preprocess_image_with_batch_dim(image_path).to(device)

    with torch.no_grad():
        features = model(image_tensor)

    features = features.squeeze(0).cpu()
    return features


def extract_feature_vector_as_list(image_path):
    features = extract_feature_vector(image_path)
    return features.tolist()