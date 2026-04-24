"""
Baseline experiments: measure FID proxy, latency, and memory
for three fixed attention modes (flash, linear, original).

Usage:
    python evaluation/run_baselines.py \
        --num_samples 50 \
        --output_dir results/256/baselines
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import time

import torch
import torchvision.utils as vutils
from tqdm import tqdm

from core.adaptive_dit import AdaptiveDiT


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="./DiT/DiT-XL-2-256")
    p.add_argument("--num_samples", type=int, default=50, help="images per attention mode")
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--output_dir", default="results/256/baselines")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--save_images", action="store_true")
    p.add_argument("--class_label", type=int, default=207, help="ImageNet class for all samples (207=golden retriever)")
    return p.parse_args()


def measure_mode(model, mode, num_samples, num_inference_steps, class_label, save_dir=None):
    """Run num_samples generations with fixed attention mode, return metrics."""
    latencies = []
    images = []

    for i in tqdm(range(num_samples), desc=f"[{mode}]"):
        image, latency = model.generate_fixed(
            class_label=class_label,
            attn_mode=mode,
            num_inference_steps=num_inference_steps,
            seed=i,
        )
        latencies.append(latency)
        images.append(image.cpu())

        if save_dir and i < 8:
            vutils.save_image(image, os.path.join(save_dir, f"{mode}_sample_{i:02d}.png"))

    # MSE vs flash baseline (computed after collecting flash images)
    return {
        'latencies': latencies,
        'mean_latency': sum(latencies) / len(latencies),
        'images': images,
    }


def compute_mse(images_a, images_b):
    """Mean MSE between two lists of (1,3,H,W) images."""
    mse_vals = []
    for a, b in zip(images_a, images_b):
        mse_vals.append(((a - b) ** 2).mean().item())
    return sum(mse_vals) / len(mse_vals)


def measure_peak_memory(model, mode, class_label, num_inference_steps):
    torch.cuda.reset_peak_memory_stats(model.device)
    model.generate_fixed(class_label=class_label, attn_mode=mode,
                         num_inference_steps=num_inference_steps, seed=0)
    return torch.cuda.max_memory_allocated(model.device) / 1e9  # GB


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    img_dir = os.path.join(args.output_dir, "images") if args.save_images else None
    if img_dir:
        os.makedirs(img_dir, exist_ok=True)

    print(f"Loading model from {args.model_path} ...")
    model = AdaptiveDiT(model_path=args.model_path, device=args.device)

    results = {}
    all_images = {}

    for mode in ('flash', 'linear'):
        print(f"\n--- Running {mode} attention baseline ---")
        data = measure_mode(
            model, mode, args.num_samples, args.num_inference_steps,
            args.class_label, img_dir,
        )
        all_images[mode] = data['images']

        # Peak memory (single run)
        peak_gb = measure_peak_memory(model, mode, args.class_label, args.num_inference_steps)

        results[mode] = {
            'mean_latency': data['mean_latency'],
            'latencies': data['latencies'],
            'peak_memory_gb': peak_gb,
        }

    # Speedup relative to flash
    flash_latency = results['flash']['mean_latency']
    for mode in results:
        results[mode]['speedup_vs_flash'] = flash_latency / results[mode]['mean_latency']

    # Quality proxy: MSE of linear vs flash
    results['linear']['mean_mse_vs_flash'] = compute_mse(all_images['linear'], all_images['flash'])
    results['flash']['mean_mse_vs_flash'] = 0.0

    # Print summary
    print("\n=== Baseline Results ===")
    for mode, r in results.items():
        print(
            f"  {mode:8s}: latency={r['mean_latency']:.3f}s  "
            f"memory={r['peak_memory_gb']:.2f}GB  "
            f"speedup={r['speedup_vs_flash']:.2f}x  "
            f"MSE_vs_flash={r.get('mean_mse_vs_flash', 0):.6f}"
        )

    out_path = os.path.join(args.output_dir, "baseline_results.json")
    # Remove non-serializable image tensors before saving
    save_results = {k: {kk: vv for kk, vv in v.items() if kk != 'images'} for k, v in results.items()}
    with open(out_path, 'w') as f:
        json.dump(save_results, f, indent=2)
    print(f"\nSaved baseline results to {out_path}")


if __name__ == "__main__":
    main()
