from __future__ import annotations

import math
from typing import Any

import torch

from .constants import ideogram4_comfy_packed_norm


def _channel_vector(values: torch.Tensor) -> torch.Tensor:
    return values.reshape(1, 128, 1, 1)


def _extract_vae_stats(vae: Any) -> tuple[torch.Tensor, torch.Tensor]:
    first_stage = getattr(vae, "first_stage_model", None)
    if first_stage is None:
        raise RuntimeError("Connected VAE has no first_stage_model")

    batch_norm = getattr(first_stage, "bn", None)
    if batch_norm is None:
        raise RuntimeError("Expected a packed Flux.2 VAE with first_stage_model.bn")

    mean = getattr(batch_norm, "running_mean", None)
    variance = getattr(batch_norm, "running_var", None)
    if mean is None or variance is None:
        raise RuntimeError("VAE BatchNorm has no running_mean/running_var")

    mean = mean.detach().float().cpu().reshape(-1).clone()
    variance = variance.detach().float().cpu().reshape(-1).clone()
    if mean.numel() != 128 or variance.numel() != 128:
        raise RuntimeError(
            f"Expected 128 packed VAE channels, got {mean.numel()} means and {variance.numel()} variances"
        )
    if not torch.isfinite(mean).all() or not torch.isfinite(variance).all():
        raise RuntimeError("VAE BatchNorm statistics contain NaN or Inf")

    eps = float(getattr(first_stage, "bn_eps", getattr(batch_norm, "eps", 1.0e-4)))
    if not math.isfinite(eps) or eps <= 0:
        raise RuntimeError("VAE BatchNorm epsilon must be finite and positive")
    scale = torch.sqrt(variance.clamp_min(0.0) + eps)
    if not torch.isfinite(scale).all() or bool(torch.any(scale <= 0)):
        raise RuntimeError("VAE BatchNorm scale must be finite and positive")
    return mean, scale


def _validate_model(model: Any) -> object:
    latent_format = model.get_model_object("latent_format")
    channels = int(getattr(latent_format, "latent_channels", -1))
    spatial_ratio = int(getattr(latent_format, "spacial_downscale_ratio", -1))
    if channels != 128 or spatial_ratio != 16:
        raise RuntimeError(
            "Ideogram 4 VAE Coordinate Bridge requires Ideogram 4 / Flux.2 packed latents "
            f"(128 channels, spatial ratio 16); got {channels} channels and ratio {spatial_ratio}"
        )
    return latent_format


class Ideogram4VAECoordinateFormat:
    _i4_vae_coordinate_bridge = True

    def __init__(
        self,
        base_format: object,
        vae_mean: torch.Tensor,
        vae_scale: torch.Tensor,
    ) -> None:
        self._base_format = base_format
        self._vae_mean = vae_mean.detach().float().cpu().reshape(128).clone()
        self._vae_scale = vae_scale.detach().float().cpu().reshape(128).clone()

    def __getattr__(self, name: str):
        return getattr(self._base_format, name)

    def _stats(self, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        official_mean, official_scale = ideogram4_comfy_packed_norm(
            device=value.device,
            dtype=torch.float32,
        )
        vae_mean = self._vae_mean.to(value.device)
        vae_scale = self._vae_scale.to(value.device)
        return tuple(
            _channel_vector(vector)
            for vector in (official_mean, official_scale, vae_mean, vae_scale)
        )

    def process_in(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 4 or latent.shape[1] != 128:
            return self._base_format.process_in(latent)
        official_mean, official_scale, vae_mean, vae_scale = self._stats(latent)
        native = (latent.float() * vae_scale + vae_mean - official_mean) / official_scale
        return native.to(latent.dtype)

    def process_out(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 4 or latent.shape[1] != 128:
            return self._base_format.process_out(latent)
        official_mean, official_scale, vae_mean, vae_scale = self._stats(latent)
        vae_latent = (latent.float() * official_scale + official_mean - vae_mean) / vae_scale
        return vae_latent.to(latent.dtype)


class Ideogram4VAECoordinateBridge:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (
                    "MODEL",
                    {
                        "tooltip": (
                            "Ideogram 4 / Flux.2 MODEL to calibrate. Connect the returned MODEL to your guider. "
                            "The bridge acts only at latent input/output boundaries, not on denoising steps."
                        )
                    },
                ),
                "vae": (
                    "VAE",
                    {
                        "tooltip": (
                            "The same packed Ideogram 4 / Flux.2 VAE used to encode or decode this workflow. "
                            "The node maps between the model's official latent normalization and this VAE's "
                            "stored BatchNorm statistics."
                        )
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = "model/advanced/ideogram4"
    DESCRIPTION = (
        "Maps Ideogram 4 model latents to the connected packed VAE's coordinate system at sampling boundaries."
    )

    def patch(self, model, vae):
        incoming_format = _validate_model(model)
        if getattr(incoming_format, "_i4_vae_coordinate_bridge", False):
            return (model,)

        vae_mean, vae_scale = _extract_vae_stats(vae)
        bridge = Ideogram4VAECoordinateFormat(incoming_format, vae_mean, vae_scale)
        patched = model.clone()
        patched.add_object_patch("latent_format", bridge)
        return (patched,)


NODE_CLASS_MAPPINGS = {
    "Ideogram4VAECoordinateBridge": Ideogram4VAECoordinateBridge,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Ideogram4VAECoordinateBridge": "Ideogram 4 VAE Coordinate Bridge",
}
