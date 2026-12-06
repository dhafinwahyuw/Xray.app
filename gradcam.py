"""Modul Grad-CAM untuk visualisasi area penting pada model CNN."""

from typing import Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn


class GradCAM:
    """Menghasilkan peta Grad-CAM untuk memvisualisasikan area penting."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.gradients: torch.Tensor | None = None
        self.activations: torch.Tensor | None = None

        self._forward_handle = self.target_layer.register_forward_hook(
            self._save_activation
        )
        self._backward_handle = self.target_layer.register_full_backward_hook(
            self._save_gradient
        )

    def _save_activation(
        self, _module: nn.Module, _inputs: tuple, output: torch.Tensor
    ) -> None:
        if isinstance(output, torch.Tensor):
            self.activations = output.detach()

    def _save_gradient(
        self, _module: nn.Module, _grad_input: tuple, grad_output: tuple
    ) -> None:
        if grad_output and grad_output[0] is not None:
            self.gradients = grad_output[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int,
        out_size: Tuple[int, int] = (224, 224),
    ) -> np.ndarray:
        """Menghitung heatmap Grad-CAM ternormalisasi [0.0, 1.0]."""
        width, height = out_size
        self.gradients = None
        self.activations = None

        prev_training = self.model.training
        self.model.eval()

        try:
            with torch.enable_grad():
                self.model.zero_grad(set_to_none=True)
                input_req = input_tensor.detach().requires_grad_(True)
                output = self.model(input_req)

                if output.ndim < 2 or class_idx < 0 or class_idx >= output.shape[1]:
                    return np.zeros((height, width), dtype=np.float32)

                target_score = output[0, class_idx]
                target_score.backward()
        finally:
            self.model.train(prev_training)

        if self.gradients is None or self.activations is None:
            return np.zeros((height, width), dtype=np.float32)

        if self.gradients.ndim != 4 or self.activations.ndim != 4:
            return np.zeros((height, width), dtype=np.float32)

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1)
        cam = torch.relu(cam)[0].detach().cpu().numpy().astype(np.float32)

        max_val = float(np.max(cam)) if cam.size > 0 else 0.0
        if max_val > 0.0:
            cam = cam / max_val
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        cam_uint8 = np.clip(cam * 255.0, 0, 255).astype(np.uint8)
        resized_img = Image.fromarray(cam_uint8, mode="L").resize(
            (width, height), resample=Image.Resampling.BILINEAR
        )
        resized_cam = np.asarray(resized_img, dtype=np.float32) / 255.0
        return np.clip(resized_cam, 0.0, 1.0).astype(np.float32)

    def remove_hooks(self) -> None:
        """Melepas forward dan backward hook dari target layer."""
        self._forward_handle.remove()
        self._backward_handle.remove()