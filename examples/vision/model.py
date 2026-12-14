"""Small fully convolutional network for an offline input-shape check."""
from torch import nn


class PatchClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 4, stride=4), nn.GELU())
        self.features = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten(1)
        self.classifier = nn.Linear(32, 10)

    def forward(self, image):
        b, c, h, w = image.shape
        if c != 3 or h % 4 or w % 4:
            raise ValueError('Expected three channels and complete 4x4 patches')
        x = self.stem(image)
        x = self.features(x)
        return self.classifier(self.flatten(self.pool(x)))


def build_model(config):
    return PatchClassifier()
