"""
AdaptiveDiT: wraps the DiT-XL-2-256 DiTPipeline and provides:
  - Switchable attention (linear / flash) across all 28 transformer blocks
  - Manual DDIM denoising loop for per-step attention control
  - generate(class_label, router) for RL-guided inference
  - denoise_step(latents, t, class_label, attn_mode) for single-step rollout
"""

import time
from typing import Optional, List

import torch
from diffusers import DiTPipeline

from .switchable import SwitchableAttnProcessor
from .state_features import extract_state_features

MODEL_PATH = "./DiT/DiT-XL-2-256"
NULL_CLASS = 1000  # DiT uses class index 1000 as the unconditional token


class AdaptiveDiT:
    def __init__(
        self,
        model_path: str = MODEL_PATH,
        device: str = "cuda",
        guidance_scale: float = 4.0,
        torch_dtype=torch.float32,
    ):
        self.device = device
        self.guidance_scale = guidance_scale

        # Load the full DiTPipeline (transformer + VAE + scheduler)
        self.pipeline = DiTPipeline.from_pretrained(model_path, torch_dtype=torch_dtype)
        self.pipeline = self.pipeline.to(device)

        self.transformer = self.pipeline.transformer
        self.vae = self.pipeline.vae
        self.scheduler = self.pipeline.scheduler

        # Freeze all DiT parameters — only the router is trainable
        for p in self.transformer.parameters():
            p.requires_grad_(False)
        for p in self.vae.parameters():
            p.requires_grad_(False)

        # Replace attention processors with switchable ones
        self._processors: List[SwitchableAttnProcessor] = []
        self._install_switchable_processors()

    # ------------------------------------------------------------------
    # Attention mode management
    # ------------------------------------------------------------------

    def _install_switchable_processors(self):
        """Replace each transformer block's self-attention processor with a SwitchableAttnProcessor."""
        for block in self.transformer.transformer_blocks:
            proc = SwitchableAttnProcessor(default_mode='flash')
            block.attn1.set_processor(proc)
            self._processors.append(proc)

    def set_all_attention_modes(self, mode: str):
        """Set all attention layers to the same mode ('linear' or 'flash')."""
        for proc in self._processors:
            proc.set_mode(mode)

    # ------------------------------------------------------------------
    # Core denoising step
    # ------------------------------------------------------------------

    @torch.no_grad()
    def denoise_step(
        self,
        latents: torch.FloatTensor,
        t: torch.LongTensor,
        class_label: int,
        attn_mode: str,
    ) -> torch.FloatTensor:
        """
        One DDIM denoising step with the specified attention mode.

        Args:
            latents:     (1, 4, 32, 32) current noisy latent x_t
            t:           scalar timestep tensor on device
            class_label: ImageNet class index (0-999)
            attn_mode:   'flash' or 'linear'

        Returns:
            latents_prev: (1, 4, 32, 32) denoised latent x_{t-1}
        """
        self.set_all_attention_modes(attn_mode)

        # Classifier-free guidance: run conditional + unconditional
        latent_input = latents.repeat(2, 1, 1, 1)
        class_labels = torch.tensor(
            [class_label, NULL_CLASS], dtype=torch.long, device=self.device
        )

        timestep = t.reshape(1).expand(latent_input.shape[0])
        noise_pred = self.transformer(
            latent_input,
            timestep=timestep,
            class_labels=class_labels,
        ).sample

        # DiT uses learn_sigma=True: output has 2x channels (noise + variance).
        # Only the first half is the noise prediction used by the scheduler.
        if noise_pred.shape[1] == latents.shape[1] * 2:
            noise_pred, _ = noise_pred.chunk(2, dim=1)

        noise_cond, noise_uncond = noise_pred.chunk(2)
        noise_guided = noise_uncond + self.guidance_scale * (noise_cond - noise_uncond)

        # Upcast to float32 for numerically stable DDIM arithmetic, then cast back.
        # float16 guided noise can overflow (~65504 max) and produce NaN latents.
        latents_prev = self.scheduler.step(
            noise_guided.float(), t, latents.float()
        ).prev_sample.to(latents.dtype)
        return latents_prev

    # ------------------------------------------------------------------
    # Full generation with fixed attention mode (for baselines)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate_fixed(
        self,
        class_label: int,
        attn_mode: str,
        num_inference_steps: int = 50,
        seed: Optional[int] = None,
    ) -> tuple:
        """
        Generate one image using a fixed attention mode throughout.

        Returns:
            image: (1, 3, 256, 256) float tensor in [0, 1]
            latency: wall-clock time in seconds
        """
        generator = torch.Generator(device=self.device)
        if seed is not None:
            generator.manual_seed(seed)

        latents = torch.randn(
            1, self.transformer.config.in_channels,
            self.transformer.config.sample_size,
            self.transformer.config.sample_size,
            generator=generator,
            device=self.device,
            dtype=next(self.transformer.parameters()).dtype,
        )

        self.scheduler.set_timesteps(num_inference_steps, device=self.device)

        t0 = time.time()
        for t in self.scheduler.timesteps:
            latents = self.denoise_step(latents, t, class_label, attn_mode)
        latency = time.time() - t0

        image = self._decode(latents)
        return image, latency

    # ------------------------------------------------------------------
    # RL-guided generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        class_label: int,
        router,
        num_inference_steps: int = 50,
        seed: Optional[int] = None,
    ) -> dict:
        """
        Generate one image using the RL router to select attention at each step.

        Args:
            class_label: ImageNet class index
            router:      AttentionRouter (or DQNAgent) with .select_action(state) method
            num_inference_steps: DDIM steps

        Returns:
            dict with keys: image, latency, decisions, linear_ratio
        """
        generator = torch.Generator(device=self.device)
        if seed is not None:
            generator.manual_seed(seed)

        latents = torch.randn(
            1, self.transformer.config.in_channels,
            self.transformer.config.sample_size,
            self.transformer.config.sample_size,
            generator=generator,
            device=self.device,
            dtype=next(self.transformer.parameters()).dtype,
        )

        self.scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = self.scheduler.timesteps
        T = len(timesteps)

        decisions = []
        t0 = time.time()

        for step_idx, t in enumerate(timesteps):
            state = extract_state_features(latents, step_idx, T)
            action = router.select_action(state)          # 0 = linear, 1 = flash
            attn_mode = 'linear' if action == 0 else 'flash'
            decisions.append(action)

            latents = self.denoise_step(latents, t, class_label, attn_mode)

        latency = time.time() - t0
        image = self._decode(latents)
        linear_ratio = decisions.count(0) / len(decisions)

        return {
            'image': image,
            'latency': latency,
            'decisions': decisions,
            'linear_ratio': linear_ratio,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _decode(self, latents: torch.FloatTensor) -> torch.FloatTensor:
        """Decode latent → pixel image in [0, 1]."""
        latents = latents.to(self.vae.dtype) / self.vae.config.scaling_factor
        image = self.vae.decode(latents).sample
        image = (image / 2 + 0.5).clamp(0, 1)
        return image

    @property
    def num_attention_layers(self) -> int:
        return len(self._processors)
