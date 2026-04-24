"""
State feature extraction for the RL router.

The 10-dimensional state vector captures both the current diffusion progress
and the statistical properties of the latent x_t that indicate how much
fine-grained detail the next denoising step needs to preserve.
"""

import torch


def extract_state_features(
    latents: torch.FloatTensor,
    step_idx: int,
    total_steps: int,
) -> torch.FloatTensor:
    """
    Extract a 10-dim state vector from the current latent.

    Args:
        latents:     (1, 4, 32, 32) current noisy latent
        step_idx:    current step index (0 = first/noisiest step)
        total_steps: total number of DDIM steps

    Returns:
        state: (10,) float32 tensor on CPU (router runs on CPU)

    Feature layout:
        [0]  t_norm:       step_idx / total_steps  (0=early/noisy → 1=late/clean)
        [1]  progress:     1 - t_norm              (complement)
        [2]  mean:         spatial mean of |latents|
        [3]  std:          spatial std of latents
        [4]  min:          spatial min (normalized)
        [5]  max:          spatial max (normalized)
        [6]  spatial_var:  variance across spatial positions
        [7]  noise_level:  high-frequency energy proxy (grad magnitude)
        [8]  channel_var:  variance across channels
        [9]  l2_norm:      L2 norm of latent (normalized)
    """
    with torch.no_grad():
        x = latents.float()  # (1, 4, 32, 32)

        t_norm = step_idx / max(total_steps - 1, 1)
        progress = 1.0 - t_norm

        flat = x.view(-1)
        mean = flat.abs().mean().item()
        std = flat.std().item()
        vmin = flat.min().item()
        vmax = flat.max().item()

        # Spatial variance: variance of mean-per-pixel across batch+channels
        spatial = x.mean(dim=1)  # (1, 32, 32)
        spatial_var = spatial.var().item()

        # Noise level: proxy via Laplacian-like high-frequency energy
        dx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean().item()
        dy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean().item()
        noise_level = (dx + dy) / 2.0

        # Channel variance
        channel_means = x.mean(dim=[0, 2, 3])  # (4,)
        channel_var = channel_means.var().item()

        # L2 norm
        l2_norm = flat.norm(p=2).item() / flat.numel()

        # Clamp to reasonable range to avoid NaNs
        features = [
            t_norm,
            progress,
            min(max(mean, -10.0), 10.0),
            min(max(std, 0.0), 10.0),
            min(max(vmin, -10.0), 10.0),
            min(max(vmax, -10.0), 10.0),
            min(max(spatial_var, 0.0), 10.0),
            min(max(noise_level, 0.0), 10.0),
            min(max(channel_var, 0.0), 10.0),
            min(max(l2_norm, 0.0), 10.0),
        ]

    return torch.tensor(features, dtype=torch.float32)
