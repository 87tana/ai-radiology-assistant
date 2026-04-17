import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch
from PIL import Image
from torchvision import transforms
from src.models.model import get_model


def load_model(model_path, device):
    model = get_model()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])


def predict(image_path, model, device):
    transform = get_transform()

    image = Image.open(image_path).convert("L")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, pred = torch.max(probabilities, 1)

    label_map = {0: "NORMAL", 1: "PNEUMONIA"}

    return {
        "prediction": label_map[pred.item()],
        "confidence": round(confidence.item(), 4)
    }

if __name__ == "__main__":
    device = torch.device("cpu")

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    model_path = os.path.join(project_root, "models", "resnet18_chest_xray.pth")
    test_image = os.path.join(
        project_root,
        "data", "raw", "chest_xray", "test", "NORMAL", "IM-0001-0001.jpeg"
    )

    model = load_model(model_path, device)
    print(predict(test_image, model, device))
