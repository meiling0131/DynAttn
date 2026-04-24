"""
Train (or fine-tune) the DQN attention router on DiT-XL-2-256.

Two-phase workflow:
  Phase 1 — initial training with MSE reward (fast, explores the policy space):
    python train/train_router.py --quality_metric mse --num_episodes 500 \\
        --save_path results/256/checkpoints/router_mse.pth

  Phase 2 — fine-tuning with LPIPS reward (perceptual alignment):
    python train/train_router.py --quality_metric lpips --num_episodes 200 \\
        --resume_from results/256/checkpoints/router_mse.pth \\
        --epsilon_start 0.1 \\
        --save_path results/256/checkpoints/router_lpips.pth

Results are saved to --results_dir (default: results/256/training/).
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import random
import time

import torch
from tqdm import tqdm

from core.adaptive_dit import AdaptiveDiT
from core.agent import DQNAgent
from environment import DiTInferenceEnv
from replay_buffer import ReplayBuffer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="./DiT/DiT-XL-2-256")
    p.add_argument("--num_episodes", type=int, default=500)
    p.add_argument("--lambda_compute", type=float, default=0.01)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--epsilon_start", type=float, default=1.0)
    p.add_argument("--epsilon_min", type=float, default=0.05)
    p.add_argument("--epsilon_decay", type=float, default=0.995)
    p.add_argument("--hidden_dim", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--replay_capacity", type=int, default=10000)
    p.add_argument("--target_update_freq", type=int, default=10, help="episodes between target network updates")
    p.add_argument("--save_path", default="results/256/checkpoints/router_lambda0.01.pth")
    p.add_argument("--results_dir", default="results/256/training")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--class_labels", nargs="+", type=int, default=None,
                   help="Subset of ImageNet class indices to train on; default: all 1000")
    p.add_argument("--quality_metric", default="mse", choices=["mse", "lpips"],
                   help="Reward quality metric: mse (initial training) or lpips (fine-tuning)")
    p.add_argument("--resume_from", default=None,
                   help="Checkpoint path to resume from (for fine-tuning)")
    return p.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    print(f"Loading model from {args.model_path} ...")
    model = AdaptiveDiT(
        model_path=args.model_path,
        device=args.device,
    )

    env = DiTInferenceEnv(
        adaptive_dit=model,
        lambda_compute=args.lambda_compute,
        num_inference_steps=args.num_inference_steps,
        class_labels=args.class_labels,
        quality_metric=args.quality_metric,
    )

    agent = DQNAgent(
        state_dim=10,
        hidden_dim=args.hidden_dim,
        num_actions=2,
        lr=args.lr,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
        device=args.device,
    )

    # Resume from existing checkpoint (fine-tuning phase)
    if args.resume_from is not None:
        print(f"Resuming from checkpoint: {args.resume_from}")
        ckpt = agent.load(args.resume_from)
        # Override epsilon to the value passed via CLI (allows tighter exploration)
        agent.epsilon = args.epsilon_start
        print(f"  Loaded episode {ckpt['episode']}, reset ε → {agent.epsilon}")

    buffer = ReplayBuffer(capacity=args.replay_capacity)

    # Training stats
    stats = {
        'episode_rewards': [],
        'episode_latencies': [],
        'episode_linear_ratios': [],
        'episode_losses': [],
    }

    print(f"Starting DQN training: {args.num_episodes} episodes, λ={args.lambda_compute}, quality={args.quality_metric}")

    for episode in tqdm(range(1, args.num_episodes + 1)):
        state = env.reset()
        episode_reward = 0.0
        actions_taken = []
        losses = []

        done = False
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            actions_taken.append(action)

            buffer.push(state, action, reward, next_state, float(done))
            episode_reward += reward
            state = next_state

            # Train Q-network if buffer has enough samples
            if len(buffer) >= args.batch_size:
                batch = buffer.sample(args.batch_size)
                loss = agent.update(batch)
                losses.append(loss)

        agent.decay_epsilon()

        if episode % args.target_update_freq == 0:
            agent.update_target()

        linear_ratio = actions_taken.count(0) / len(actions_taken)
        total_latency = sum(env._step_latencies)

        stats['episode_rewards'].append(episode_reward)
        stats['episode_latencies'].append(total_latency)
        stats['episode_linear_ratios'].append(linear_ratio)
        stats['episode_losses'].append(sum(losses) / len(losses) if losses else 0.0)

        if episode % args.log_every == 0:
            avg_reward = sum(stats['episode_rewards'][-args.log_every:]) / args.log_every
            avg_linear = sum(stats['episode_linear_ratios'][-args.log_every:]) / args.log_every
            print(
                f"Ep {episode:4d} | reward={avg_reward:.4f} | "
                f"linear_ratio={avg_linear:.2f} | ε={agent.epsilon:.3f} | "
                f"buffer={len(buffer)}"
            )

    # Save checkpoint
    config = {
        'lambda_compute': args.lambda_compute,
        'quality_metric': args.quality_metric,
        'state_dim': 10,
        'num_actions': 2,
        'hidden_dim': args.hidden_dim,
        'num_inference_steps': args.num_inference_steps,
    }
    agent.save(args.save_path, args.num_episodes, stats, config)
    print(f"Saved router checkpoint to {args.save_path}")

    # Save training stats
    stats_path = os.path.join(args.results_dir, "training_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"Saved training stats to {stats_path}")


if __name__ == "__main__":
    main()
