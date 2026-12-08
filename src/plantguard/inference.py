import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "transfer_learning"
    / "resnet50_weights.pth"
)

CLASS_MAPPING_PATH = PROJECT_ROOT / "models" / "class_mapping.json"


class PlantDiseasePredictor:
    def __init__(self, model_path=MODEL_PATH, mapping_path=CLASS_MAPPING_PATH):
        self.device = torch.device("cpu")

        # Load class mapping
        with open(mapping_path, "r", encoding="utf-8") as f:
            mapping = json.load(f)

        self.idx_to_class = {
            int(idx): class_name
            for class_name, idx in mapping["class_to_idx"].items()
        }

        num_classes = len(self.idx_to_class)

        # Initialize ResNet50 architecture
        self.model = models.resnet50(weights=None)
        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            num_classes
        )

        # Load trained weights
        state_dict = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        # Evaluation preprocessing
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def predict(self, image):
        if isinstance(image, (str, Path)):
            image = Image.open(image)

        image = image.convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)

        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)

            confidence, predicted_idx = probabilities.max(dim=1)

        predicted_class = self.idx_to_class[predicted_idx.item()]

        return {
            "predicted_class": predicted_class,
            "confidence": float(confidence.item())
        }