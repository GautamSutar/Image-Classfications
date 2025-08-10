import torch
from torchvision import models
import os

class ImageClassifier:
    def __init__(self, labels_path: str):
        self.model = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)
        self.model.eval()
        with open(labels_path, 'r') as f:
            self.labels = [line.strip() for line in f.readlines()]

    def classify(self, image_tensor: torch.Tensor):
        with torch.no_grad():
            out = self.model(image_tensor)
        _, index = torch.max(out, 1)
        percentage = torch.nn.functional.softmax(out, dim=1)[0] * 100
        return self.labels[index[0]], percentage[index[0]].item()