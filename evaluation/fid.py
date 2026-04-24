"""
FID (Fréchet Inception Distance) computation using torchvision Inception v3.

Used in the final paper evaluation stage to compare generated image
distributions against a reference (either real ImageNet images or
flash-attention-generated images as a proxy).

FID = ||μ_gen - μ_ref||² + Tr(Σ_gen + Σ_ref - 2·sqrt(Σ_gen·Σ_ref))

NOTE: FID is meaningful only with N >= ~1000 images. With small N (e.g. 50)
the covariance estimate is unreliable — use LPIPS or MSE instead.
"""

import warnings
import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg


def _get_inception(device: str):
    """Load Inception v3 with the final FC replaced by Identity (→ 2048-dim pool features)."""
    from torchvision.models import inception_v3, Inception_V3_Weights
    model = inception_v3(weights=Inception_V3_Weights.DEFAULT)
    model.aux_logits = False
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def extract_inception_features(
    images: list,
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    """
    Extract 2048-dim Inception v3 pool features from a list of images.

    Args:
        images:     list of (1, 3, H, W) float tensors in [0, 1]
        device:     'cuda:0' or 'cpu'
        batch_size: images processed per forward pass

    Returns:
        features: (N, 2048) numpy array
    """
    inception = _get_inception(device)
    all_feats = []

    for i in range(0, len(images), batch_size):
        batch = torch.cat(images[i : i + batch_size]).to(device)
        # Inception v3 expects 299×299 input
        batch = F.interpolate(batch, size=(299, 299), mode='bilinear', align_corners=False)
        feats = inception(batch)           # (B, 2048)
        all_feats.append(feats.cpu().float().numpy())

    return np.concatenate(all_feats, axis=0)


def compute_fid_from_features(feats_gen: np.ndarray, feats_ref: np.ndarray) -> float:
    """
    Compute FID given pre-extracted Inception feature matrices.

    Args:
        feats_gen: (N, 2048) generated image features
        feats_ref: (M, 2048) reference image features

    Returns:
        fid: float (lower = better)
    """
    if feats_gen.shape[0] < 100 or feats_ref.shape[0] < 100:
        warnings.warn(
            f"FID computed with only {feats_gen.shape[0]} gen / {feats_ref.shape[0]} ref images. "
            "Results will be noisy — recommend N >= 1000 for reliable FID."
        )

    mu_gen = feats_gen.mean(axis=0)
    mu_ref = feats_ref.mean(axis=0)
    sigma_gen = np.cov(feats_gen, rowvar=False)
    sigma_ref = np.cov(feats_ref, rowvar=False)

    diff = mu_gen - mu_ref
    covmean, _ = linalg.sqrtm(sigma_gen @ sigma_ref, disp=False)

    # Numerical stability: sqrtm can produce tiny imaginary parts
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            warnings.warn("FID: imaginary component in matrix sqrt is large — results may be inaccurate.")
        covmean = covmean.real

    fid = float(diff @ diff + np.trace(sigma_gen + sigma_ref - 2.0 * covmean))
    return fid


def compute_fid(images_gen: list, images_ref: list, device: str, batch_size: int = 32) -> float:
    """
    End-to-end FID computation from image lists.

    Args:
        images_gen: list of (1, 3, H, W) tensors in [0, 1] — generated images
        images_ref: list of (1, 3, H, W) tensors in [0, 1] — reference images
                    (real ImageNet images, or flash-attention generations as proxy)
        device:     GPU device string
        batch_size: Inception forward-pass batch size

    Returns:
        fid: float
    """
    feats_gen = extract_inception_features(images_gen, device, batch_size)
    feats_ref = extract_inception_features(images_ref, device, batch_size)
    return compute_fid_from_features(feats_gen, feats_ref)


def compute_lpips_batch(images_gen: list, images_ref: list, device: str) -> float:
    """
    Compute mean LPIPS between paired image lists (same index = same noise/seed).
    Used during fine-tuning evaluation as a perceptual quality metric.

    Args:
        images_gen: list of (1, 3, H, W) tensors in [0, 1]
        images_ref: list of (1, 3, H, W) tensors in [0, 1]  ← flash-reference

    Returns:
        mean LPIPS score (float, lower = better)
    """
    import lpips
    lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
    scores = []
    with torch.no_grad():
        for gen, ref in zip(images_gen, images_ref):
            gen_norm = (gen.to(device) * 2.0 - 1.0)
            ref_norm = (ref.to(device) * 2.0 - 1.0)
            scores.append(lpips_fn(gen_norm, ref_norm).mean().item())
    return float(np.mean(scores))
