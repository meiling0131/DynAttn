"""
Evaluate a trained RL router against baselines.

Metrics reported:
  - Latency / Speedup
  - Linear attention ratio (% of steps using linear)
  - LPIPS vs flash-reference (perceptual quality, per-sample paired)
  - FID vs flash-reference or vs real images (distribution-level, paper metric)

Usage:
    # Standard evaluation (FID vs flash-reference proxy)
    python evaluation/evaluate_rl.py \\
        --router_path results/256/checkpoints/router_lpips.pth \\
        --num_samples 500 \\
        --output_dir results/256/evaluation

    # Paper-quality evaluation with real ImageNet images
    python evaluation/evaluate_rl.py \\
        --router_path results/256/checkpoints/router_lpips.pth \\
        --num_samples 5000 \\
        --real_images_dir /path/to/imagenet/val \\
        --output_dir results/256/evaluation
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json

import torch
import torchvision.utils as vutils
from tqdm import tqdm

from core.adaptive_dit import AdaptiveDiT
from core.agent import DQNAgent
from fid import compute_fid, compute_lpips_batch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="./DiT/DiT-XL-2-256")
    p.add_argument("--router_path", required=True)
    p.add_argument("--num_samples", type=int, default=500,
                   help="Number of images per mode. Use >=1000 for reliable FID.")
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--output_dir", default="results/256/evaluation")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--class_label", type=int, default=207,
                   help="ImageNet class to generate (207=golden retriever). "
                        "Use --multi_class for diverse evaluation.")
    p.add_argument("--multi_class", action="store_true",
                   help="Cycle through 10 representative classes instead of one")
    p.add_argument("--real_images_dir", default=None,
                   help="Optional: directory of real ImageNet images for true FID. "
                        "If not given, flash-generated images are used as FID reference.")
    p.add_argument("--save_images", action="store_true", help="Save generated images to disk")
    p.add_argument("--resume", action="store_true",
                   help="Resume interrupted run: skip agents whose cache already exists in output_dir/cache/")
    return p.parse_args()


# ------------------------------------------------------------------
# Agent helpers
# ------------------------------------------------------------------

class FixedAgent:
    def __init__(self, action): self._a = action
    def select_action(self, state): return self._a

class HeuristicAgent:
    """Linear for noisy steps (early), Flash for clean steps (late)."""
    def __init__(self, threshold=0.7):
        self.threshold = threshold
    def select_action(self, state):
        t_norm = state[0].item()  # feature[0] = step_idx / (total_steps-1)
        return 0 if t_norm < self.threshold else 1


# ------------------------------------------------------------------
# Generation loop
# ------------------------------------------------------------------

def generate_images(model, agent, num_samples, num_inference_steps, class_label,
                    multi_class, save_dir, agent_name, cache_path=None):
    """Generate num_samples images. Returns (images, latencies, linear_ratios, decisions).

    If cache_path is given, results are saved incrementally so interrupted runs can resume.
    """
    EVAL_CLASSES = [207, 388, 980, 417, 291, 130, 985, 354, 928, 724]  # diverse ImageNet classes

    images, latencies, linear_ratios, decisions_all = [], [], [], []
    start_i = 0

    # Load partial cache if resuming
    if cache_path and os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location='cpu')
        images = cached['images']
        latencies = cached['latencies']
        linear_ratios = cached['linear_ratios']
        decisions_all = cached['decisions']
        start_i = len(images)
        print(f"  Resuming {agent_name} from sample {start_i}/{num_samples}")

    for i in tqdm(range(start_i, num_samples), desc=f"[{agent_name}]",
                  initial=start_i, total=num_samples):
        cls = EVAL_CLASSES[i % len(EVAL_CLASSES)] if multi_class else class_label
        result = model.generate(
            class_label=cls,
            router=agent,
            num_inference_steps=num_inference_steps,
            seed=i,
        )
        images.append(result['image'].cpu())
        latencies.append(result['latency'])
        linear_ratios.append(result['linear_ratio'])
        decisions_all.append(result['decisions'])

        if save_dir and i < 16:
            vutils.save_image(result['image'], os.path.join(save_dir, f"{agent_name}_{i:04d}.png"))

        if cache_path:
            torch.save({
                'images': images,
                'latencies': latencies,
                'linear_ratios': linear_ratios,
                'decisions': decisions_all,
            }, cache_path)

    return images, latencies, linear_ratios, decisions_all


# ------------------------------------------------------------------
# Reference image loading (for true FID with real ImageNet images)
# ------------------------------------------------------------------

def load_real_images(real_images_dir, num_samples):
    """Load real images from a directory (jpg/png). Returns list of (1,3,H,W) tensors."""
    import torchvision.transforms as T
    from PIL import Image
    import glob

    transform = T.Compose([T.Resize(256), T.CenterCrop(256), T.ToTensor()])
    paths = sorted(glob.glob(os.path.join(real_images_dir, '**', '*.jpg'), recursive=True) +
                   glob.glob(os.path.join(real_images_dir, '**', '*.png'), recursive=True))
    paths = paths[:num_samples]

    images = []
    for p in tqdm(paths, desc="[loading real images]"):
        img = Image.open(p).convert('RGB')
        images.append(transform(img).unsqueeze(0))
    return images


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    img_dir = os.path.join(args.output_dir, "images") if args.save_images else None
    if img_dir:
        os.makedirs(img_dir, exist_ok=True)

    print(f"Loading model from {args.model_path} ...")
    model = AdaptiveDiT(model_path=args.model_path, device=args.device)

    # Load RL router (greedy at eval)
    ckpt = torch.load(args.router_path, map_location=args.device)
    cfg = ckpt['config']
    rl_agent = DQNAgent(
        state_dim=cfg['state_dim'],
        hidden_dim=cfg.get('hidden_dim', 64),
        num_actions=cfg['num_actions'],
        device=args.device,
    )
    rl_agent.load(args.router_path)
    _orig_select = rl_agent.select_action
    rl_agent.select_action = lambda state: _orig_select(state, greedy=True)

    cache_dir = os.path.join(args.output_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    gen_kwargs = dict(
        num_samples=args.num_samples,
        num_inference_steps=args.num_inference_steps,
        class_label=args.class_label,
        multi_class=args.multi_class,
        save_dir=img_dir,
    )

    agents = {
        'flash':     FixedAgent(1),
        'linear':    FixedAgent(0),
        'heuristic': HeuristicAgent(threshold=0.7),
        'rl_router': rl_agent,
    }

    all_images = {}
    all_latencies = {}
    all_linear_ratios = {}

    for name, agent in agents.items():
        cache_path = os.path.join(cache_dir, f"{name}.pt")
        # Load fully cached result if available (completed in a prior run)
        if args.resume and os.path.exists(cache_path):
            cached = torch.load(cache_path, map_location='cpu')
            if len(cached['images']) == args.num_samples:
                print(f"\n--- {name} (loaded from cache) ---")
                all_images[name] = cached['images']
                all_latencies[name] = cached['latencies']
                all_linear_ratios[name] = cached['linear_ratios']
                continue

        print(f"\n--- {name} ---")
        imgs, lats, ratios, _ = generate_images(
            model, agent, agent_name=name,
            cache_path=cache_path,
            **gen_kwargs,
        )
        all_images[name] = imgs
        all_latencies[name] = lats
        all_linear_ratios[name] = ratios

    # ------------------------------------------------------------------
    # Quality metrics
    # ------------------------------------------------------------------

    # Reference for FID: real images if provided, else flash generations
    if args.real_images_dir:
        print("\n--- Loading real ImageNet images for FID reference ---")
        fid_ref = load_real_images(args.real_images_dir, args.num_samples)
        fid_ref_name = "real"
    else:
        fid_ref = all_images['flash']
        fid_ref_name = "flash"
        print(f"\nNo --real_images_dir given. Using flash-generations as FID reference.")

    print(f"\n--- Computing LPIPS (vs flash, paired by seed) ---")
    lpips_scores = {}
    for name in ('linear', 'heuristic', 'rl_router'):
        lpips_scores[name] = compute_lpips_batch(all_images[name], all_images['flash'], args.device)
    lpips_scores['flash'] = 0.0

    print(f"\n--- Computing FID (vs {fid_ref_name}) ---")
    fid_scores = {}
    for name, imgs in all_images.items():
        fid_scores[name] = compute_fid(imgs, fid_ref, args.device)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    flash_lat = sum(all_latencies['flash']) / len(all_latencies['flash'])

    results = {}
    for name in agents:
        mean_lat = sum(all_latencies[name]) / len(all_latencies[name])
        results[name] = {
            'mean_latency':     mean_lat,
            'speedup':          flash_lat / mean_lat,
            'mean_linear_ratio': sum(all_linear_ratios[name]) / len(all_linear_ratios[name]),
            'lpips_vs_flash':   lpips_scores[name],
            f'fid_vs_{fid_ref_name}': fid_scores[name],
        }

    print("\n=== Evaluation Summary ===")
    print(f"{'':12s}  {'latency':>8s}  {'speedup':>7s}  {'linear%':>7s}  {'LPIPS↓':>7s}  {'FID↓':>7s}")
    for name, r in results.items():
        print(
            f"  {name:12s}  {r['mean_latency']:>8.3f}s  {r['speedup']:>6.2f}x  "
            f"{r['mean_linear_ratio']:>7.2f}  {r['lpips_vs_flash']:>7.4f}  "
            f"{r[f'fid_vs_{fid_ref_name}']:>7.2f}"
        )

    out_path = os.path.join(args.output_dir, "results.json")
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved evaluation results to {out_path}")


if __name__ == "__main__":
    main()
