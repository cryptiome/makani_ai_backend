from pathlib import Path

from PIL import Image
from torchvision import transforms


IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_image_transform():
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


def load_image(image_path: str | Path) -> Image.Image:
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    return image


def preprocess_image(image_path: str | Path):
    image = load_image(image_path)
    transform = get_image_transform()
    tensor = transform(image)
    return tensor


def preprocess_image_with_batch_dim(image_path: str | Path):
    tensor = preprocess_image(image_path)
    return tensor.unsqueeze(0)