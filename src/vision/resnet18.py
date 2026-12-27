"""ResNet18 transfer learning architecture for EuroSAT land-use classification.

Defaults to `pretrained=False` during bare construction so unit tests and
dry initialization never trigger network downloads unexpectedly. During actual
training, instantiate with `pretrained=True` to load ImageNet weights.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torchvision import models
from torchvision.models import ResNet18_Weights


class EuroSATResNet18(nn.Module):
    """Transfer-learning wrapper around Torchvision's ResNet18."""

    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = False,
        freeze_backbone: bool = False,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

        if freeze_backbone:
            self.freeze_feature_extractor()

    def freeze_feature_extractor(self) -> None:
        """Freeze all backbone layers except the classification head."""
        for name, param in self.backbone.named_parameters():
            param.requires_grad = name.startswith("fc.")

    def unfreeze_layer4_and_head(self) -> None:
        """Unfreeze the final residual stage (`layer4`) and classifier head for fine-tuning."""
        for name, param in self.backbone.named_parameters():
            param.requires_grad = name.startswith(("layer4.", "fc."))

    def unfreeze_all(self) -> None:
        """Unfreeze all parameters for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the final residual block in `layer4` for Grad-CAM explainability."""
        return self.backbone.layer4[-1]

    def forward(self, x: Tensor) -> Tensor:
        return self.backbone(x)


def build_vision_model(
    architecture: str,
    num_classes: int = 10,
    pretrained: bool = False,
    freeze_backbone: bool = False,
    dropout: float = 0.2,
) -> nn.Module:
    """Factory function to instantiate a supported TerraVue vision model."""
    from src.vision.scratch_cnn import ScratchCNN

    arch = architecture.strip().lower()
    if arch in {"scratch", "scratch_cnn", "cnn"}:
        return ScratchCNN(num_classes=num_classes, dropout=dropout)
    if arch in {"resnet18", "resnet"}:
        return EuroSATResNet18(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            dropout=dropout,
        )
    raise ValueError(
        f"Unsupported vision architecture '{architecture}'. "
        "Supported options: 'scratch_cnn', 'resnet18'."
    )
