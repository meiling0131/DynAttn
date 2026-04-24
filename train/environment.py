"""
DiTInferenceEnv: Gym-style RL environment for DiT attention routing.

Episode = one complete image generation (num_inference_steps DDIM steps).
At each step the agent chooses: 0 = linear attention, 1 = flash attention.
Terminal reward = -quality_loss - lambda_compute * total_latency.

quality_metric controls the quality loss function:
  'mse'   — pixel-level MSE vs flash-reference (fast, used during initial training)
  'lpips' — perceptual LPIPS vs flash-reference (slower, used during fine-tuning)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import torch
import random
import torch.nn.functional as F
from typing import Optional

from core.state_features import extract_state_features


class DiTInferenceEnv:
    def __init__(
        self,
        adaptive_dit,
        lambda_compute: float = 0.01,
        num_inference_steps: int = 50,
        class_labels: Optional[list] = None,
        quality_metric: str = 'mse',
    ):
        """
        Args:
            adaptive_dit:        AdaptiveDiT instance
            lambda_compute:      latency penalty weight
            num_inference_steps: DDIM steps per episode
            class_labels:        list of ImageNet class indices to sample from;
                                 if None, samples from all 1000 classes
            quality_metric:      'mse' (training) or 'lpips' (fine-tuning)
        """
        assert quality_metric in ('mse', 'lpips'), "quality_metric must be 'mse' or 'lpips'"
        self.model = adaptive_dit
        self.lambda_compute = lambda_compute
        self.num_steps = num_inference_steps
        self.class_labels = class_labels or list(range(1000))
        self.quality_metric = quality_metric

        # Set up scheduler once
        self.model.scheduler.set_timesteps(num_inference_steps, device=self.model.device)
        self.timesteps = self.model.scheduler.timesteps  # length = num_steps

        # Episode state
        self._latents = None
        self._class_label = None
        self._step_idx = 0
        self._step_latencies = []

        # Reference image (flash-only, same noise) for quality reward
        self._reference_image = None

        # Lazy-init LPIPS only when needed (avoids loading AlexNet for MSE runs)
        self._lpips_fn = None
        if quality_metric == 'lpips':
            self._init_lpips()

    def _init_lpips(self):
        import lpips
        self._lpips_fn = lpips.LPIPS(net='alex').to(self.model.device)
        self._lpips_fn.eval()
        for p in self._lpips_fn.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------
    # Gym-style interface
    # ------------------------------------------------------------------

    def reset(self, seed: Optional[int] = None) -> torch.FloatTensor:
        """
        Start a new episode.
        Generates the reference (flash-only) image for reward computation.

        Returns:
            initial state: (10,) tensor
        """
        if seed is not None:
            torch.manual_seed(seed)
            random.seed(seed)

        self._class_label = random.choice(self.class_labels)
        dtype = next(self.model.transformer.parameters()).dtype

        # Sample initial noise
        self._latents = torch.randn(
            1, self.model.transformer.config.in_channels,
            self.model.transformer.config.sample_size,
            self.model.transformer.config.sample_size,
            device=self.model.device,
            dtype=dtype,
        )

        # Generate reference image (flash-only) from same noise — used for reward
        ref_latents = self._latents.clone()
        with torch.no_grad():
            self.model.scheduler.set_timesteps(self.num_steps, device=self.model.device)
            for t in self.model.scheduler.timesteps:
                ref_latents = self.model.denoise_step(ref_latents, t, self._class_label, 'flash')
            self._reference_image = self.model._decode(ref_latents)

        # Re-set scheduler so the episode starts fresh
        self.model.scheduler.set_timesteps(self.num_steps, device=self.model.device)
        self.timesteps = self.model.scheduler.timesteps

        self._step_idx = 0
        self._step_latencies = []

        return self._get_state()

    def step(self, action: int):
        """
        Execute one denoising step with the chosen attention mode.

        Args:
            action: 0 = linear, 1 = flash

        Returns:
            next_state: (10,) tensor
            reward:     0.0 for all steps except the last
            done:       True when episode ends
            info:       dict with per-step metadata
        """
        assert self._latents is not None, "Call reset() before step()"
        assert 0 <= self._step_idx < self.num_steps

        t = self.timesteps[self._step_idx]
        attn_mode = 'linear' if action == 0 else 'flash'

        t0 = time.time()
        with torch.no_grad():
            self._latents = self.model.denoise_step(self._latents, t, self._class_label, attn_mode)
        step_latency = time.time() - t0
        self._step_latencies.append(step_latency)

        self._step_idx += 1
        done = self._step_idx >= self.num_steps

        if done:
            reward = self._compute_terminal_reward()
        else:
            reward = 0.0

        next_state = self._get_state() if not done else torch.zeros(10)
        info = {'step_latency': step_latency, 'attn_mode': attn_mode}

        return next_state, reward, done, info

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_state(self) -> torch.FloatTensor:
        return extract_state_features(self._latents, self._step_idx, self.num_steps)

    def _compute_terminal_reward(self) -> float:
        """
        R = -quality_loss - lambda_compute * total_latency

        Robust calculation with float32 casting and NaN safety checks.
        """
        with torch.no_grad():
            # [FIX 1] 强制转为 float32 计算，防止 fp16 下平方导致 inf/nan
            rl_image = self.model._decode(self._latents).float()
            ref_image = self._reference_image.float()

            # [FIX 2] 检查生成的图像本身是否已经崩溃
            if torch.isnan(rl_image).any() or torch.isinf(rl_image).any():
                print(f"[Warning] Bad generation at Ep step. Returning max penalty.")
                quality_loss = 1.0  # 给予极差奖励，代替 NaN
            else:
                if self.quality_metric == 'lpips':
                    # LPIPS expects [-1, 1]
                    rl_norm  = rl_image * 2.0 - 1.0
                    ref_norm = ref_image * 2.0 - 1.0
                    quality_loss = self._lpips_fn(rl_norm, ref_norm).mean().item()
                else:
                    # [FIX 3] 使用 F.mse_loss 更加稳定
                    quality_loss = F.mse_loss(rl_image, ref_image).item()

            # [FIX 4] 最终的 NaN 拦截，防止 metrics 函数内部出错
            if torch.isnan(torch.tensor(quality_loss)) or torch.isinf(torch.tensor(quality_loss)):
                quality_loss = 1.0

        total_latency = sum(self._step_latencies)
        reward = -quality_loss - self.lambda_compute * total_latency

        # [FIX 5] 保证输出给 DQN 的 Reward 绝对是一个有效数字
        if torch.isnan(torch.tensor(reward)):
            reward = -10.0

        return float(reward)
