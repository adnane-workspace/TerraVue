"""Grad-CAM explainability for TerraVue vision models.

Computes class-discriminative saliency maps from any target convolutional layer
with explicit hook lifecycle management to prevent VRAM leaks on 8GB GPUs.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class GradCAM:
    """Gradient-weighted Class Activation Mapping (Grad-CAM)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[Tensor] = None
        self._gradients: Optional[Tensor] = None
        self._forward_handle = self.target_layer.register_forward_hook(self._save_activations)
        self._backward_handle = self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(
        self,
        _module: nn.Module,
        _inputs: Tuple[Tensor, ...],
        output: Tensor,
    ) -> None:
        self._activations = output.detach()

    def _save_gradients(
        self,
        _module: nn.Module,
        _grad_input: Tuple[Optional[Tensor], ...],
        grad_output: Tuple[Optional[Tensor], ...],
    ) -> None:
        if grad_output and grad_output[0] is not None:
            self._gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        """Detach registered forward and backward hooks."""
        self._forward_handle.remove()
        self._backward_handle.remove()

    def __enter__(self) -> GradCAM:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, Tensor]:
        """Generate a normalized Grad-CAM heatmap for a single image tensor.

        Args:
            input_tensor: Tensor of shape `(1, C, H, W)` or `(C, H, W)`.
            target_class: Class index to explain. If `None`, explains the top
                predicted class.

        Returns:
            Tuple of `(heatmap_hw, explained_class_idx, logits)` where
            `heatmap_hw` is a float32 NumPy array in `[0.0, 1.0]` with shape `(H, W)`.
        """
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError(
                f"GradCAM.generate expects a single image tensor (1, C, H, W), "
                f"got shape {tuple(input_tensor.shape)}."
            )

        was_training = self.model.training
        self.model.eval()
        self._activations = None
        self._gradients = None

        try:
            with torch.enable_grad():
                x = input_tensor.clone().detach().requires_grad_(True)
                self.model.zero_grad(set_to_none=True)
                logits = self.model(x)
                class_idx = (
                    int(torch.argmax(logits, dim=1).item())
                    if target_class is None
                    else int(target_class)
                )
                score = logits[0, class_idx]
                score.backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError(
                    "Failed to capture activations or gradients on the target layer. "
                    "Verify that target_layer is executed during model.forward()."
                )

            # Global average pooling of gradients across spatial dimensions (H', W').
            weights = self._gradients.mean(dim=(2, 3), keepdim=True)
            cam = (weights * self._activations).sum(dim=1, keepdim=True)
            cam = F.relu(cam)

            cam = F.interpolate(
                cam,
                size=(input_tensor.shape[2], input_tensor.shape[3]),
                mode="bilinear",
                align_corners=False,
            )
            cam_np = cam.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)

            cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
            if cam_max - cam_min > 1e-8:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)

            return cam_np, class_idx, logits.detach()
        finally:
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()


def overlay_heatmap(
    rgb_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """Blend a `[0, 1]` Grad-CAM heatmap onto an RGB uint8 image.

    Args:
        rgb_image: Base image array of shape `(H, W, 3)` in uint8 `[0, 255]`.
        heatmap: Normalized Grad-CAM map of shape `(H, W)` in float `[0, 1]`.
        alpha: Blending factor for the heatmap overlay.

    Returns:
        Blended RGB uint8 array of shape `(H, W, 3)`.
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected rgb_image of shape (H, W, 3), got {rgb_image.shape}.")
    if heatmap.shape != rgb_image.shape[:2]:
        raise ValueError(
            f"Heatmap shape {heatmap.shape} does not match image spatial shape {rgb_image.shape[:2]}."
        )

    clipped = np.clip(heatmap, 0.0, 1.0)
    # Lightweight jet-like RGB colormap without requiring heavy external GUI backends.
    r = np.clip(1.5 - np.abs(4.0 * clipped - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * clipped - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * clipped - 1.0), 0.0, 1.0)
    colored = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.float32)

    base = rgb_image.astype(np.float32)
    blended = (1.0 - alpha) * base + alpha * colored
    return np.clip(blended, 0, 255).astype(np.uint8)
