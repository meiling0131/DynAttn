# DynAttn: Adaptive Attention for DiT Inference via Reinforcement Learning

Accelerates Diffusion Transformer (DiT) inference by learning to dynamically select between Linear (O(N)) and Flash (O(N²)) attention at each diffusion timestep using a lightweight DQN router.

**Key idea**: Early diffusion steps (high noise) tolerate approximate linear attention; late steps (fine details) need full flash attention. A small Q-network learns this schedule end-to-end.

---

## Dependencies

```bash
pip install -r requirements.txt
```

| Package | Version | Purpose |
|---------|---------|---------|
| torch | 2.5.1 | Core deep learning |
| torchvision | 0.20.1 | Inception v3 (FID), image I/O |
| diffusers | 0.37.1 | DiTPipeline, AttnProcessor API |
| accelerate | 1.13.0 | Diffusers backend |
| safetensors | 0.7.0 | Model weight loading |
| huggingface_hub | 1.10.2 | Model download |
| numpy | 1.24.3 | FID computation |
| scipy | 1.10.1 | Matrix square root for FID |
| lpips | 0.1.4 | Perceptual quality metric |
| Pillow | 12.1.0 | Real image loading for FID |
| tqdm | 4.67.3 | Progress bars |
| PyYAML | 6.0.3 | Config file parsing |

Tested on Python 3.10, CUDA 12.x, single A100 80GB.

---

## Models

Pre-trained DiT-XL/2 weights from Meta AI are included in this repo under `DiT/`:

```
DiT/
├── DiT-XL-2-256/   # transformer/, vae/, scheduler/, model_index.json
└── DiT-XL-2-512/
```

Originally downloaded from HuggingFace (`facebook/DiT-XL-2-256`, `facebook/DiT-XL-2-512`). To re-download if needed:

```bash
huggingface-cli download facebook/DiT-XL-2-256 --local-dir DiT/DiT-XL-2-256
huggingface-cli download facebook/DiT-XL-2-512 --local-dir DiT/DiT-XL-2-512
```

No dataset download is required. The router trains directly on DiT inference rollouts using ImageNet class labels (0–999), which are part of the model's conditioning and require no external data.

---

## Code Structure

```
DynAttn/
├── core/
│   ├── adaptive_dit.py      # AdaptiveDiT: DiTPipeline wrapper with switchable attention
│   ├── attention.py         # LinearAttnProcessor, FlashAttnProcessor
│   ├── switchable.py        # SwitchableAttnProcessor: runtime mode switching
│   ├── state_features.py    # extract_state_features(): 10-dim state vector
│   └── agent.py             # AttentionRouter (Q-network), DQNAgent
├── train/
│   ├── train_router.py      # DQN training loop (entry point)
│   ├── environment.py       # DiTInferenceEnv: Gym-style RL environment
│   └── replay_buffer.py     # Experience replay buffer
├── evaluation/
│   ├── evaluate_rl.py       # Compare router vs baselines (entry point)
│   ├── run_baselines.py     # Flash / Linear fixed-mode benchmarks (entry point)
│   └── fid.py               # FID and LPIPS computation
├── DiT/
│   ├── DiT-XL-2-256/        # Downloaded pre-trained weights (256×256)
│   └── DiT-XL-2-512/        # Downloaded pre-trained weights (512×512)
├── results/
│   ├── 256/                 # checkpoints/, baselines/, evaluation/, training/
│   └── 512/                 # evaluation/
├── configs/
│   └── train_config.yaml    # RL training hyperparameters
└── run.sbatch               # SLURM job script (Purdue Gilbreth, A100)
```

---

## How to Run

All commands assume the working directory is `DynAttn/`.

### Step 1 — Baseline benchmarks

Measures latency, memory, and quality (MSE vs Flash) for fixed attention modes.

```bash
python evaluation/run_baselines.py \
  --num_samples 50 \
  --save_images \
  --output_dir results/256/baselines
```

Output: `results/256/baselines/baseline_results.json`

### Step 2 — Train RL router

Two-phase training: fast MSE reward first, then perceptual LPIPS fine-tuning.

```bash
# Phase 1: MSE reward (500 episodes, ~20 min on A100)
python train/train_router.py \
  --quality_metric mse \
  --num_episodes 500 \
  --lambda_compute 0.01 \
  --save_path results/256/checkpoints/router_mse.pth

# Phase 2: LPIPS fine-tuning (200 episodes)
python train/train_router.py \
  --quality_metric lpips \
  --num_episodes 200 \
  --resume_from results/256/checkpoints/router_mse.pth \
  --epsilon_start 0.1 \
  --save_path results/256/checkpoints/router_lpips.pth
```

`--lambda_compute` controls the quality-latency trade-off (higher = faster but lower quality). Recommended range: 0.001–1.0.

### Step 3 — Evaluate

Compares four agents: Flash (oracle), Linear (speed baseline), Heuristic (threshold rule), RL Router.

```bash
python evaluation/evaluate_rl.py \
  --router_path results/256/checkpoints/router_lpips.pth \
  --num_samples 500 \
  --multi_class \
  --save_images \
  --output_dir results/256/evaluation
```

Output: `results/256/evaluation/results.json` with latency, speedup, LPIPS, and FID per agent.


---

## Code Authorship

### Written from scratch

| File | Description |
|------|-------------|
| `core/adaptive_dit.py` | AdaptiveDiT wrapper: DDIM loop, CFG, switchable processor installation |
| `core/switchable.py` | SwitchableAttnProcessor: runtime delegation to linear/flash |
| `core/state_features.py` | 10-dimensional latent feature extractor for RL state |
| `train/environment.py` | DiTInferenceEnv: episode logic, reference image generation, reward |
| `train/train_router.py` | Two-phase DQN training loop with MSE/LPIPS reward |
| `evaluation/evaluate_rl.py` | Multi-agent evaluation with FID, LPIPS, latency reporting |
| `evaluation/run_baselines.py` | Fixed-mode baseline benchmarking |
| `configs/train_config.yaml` | Hyperparameter config |

### Adapted from prior work (algorithm implemented from scratch following paper)

**`core/attention.py` — lines 13–155**
- `LinearAttnProcessor` (lines 13–83): ELU kernel attention formula from Katharopoulos et al. (2020), *"Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention"*. Formula: φ(Q)(φ(K)ᵀV) / (φ(Q)·Σφ(K)) where φ(x) = elu(x)+1. Adapted to the diffusers `AttnProcessor` interface (call signature, `to_q/k/v`, `to_out`, `residual_connection`).
- `FlashAttnProcessor` (lines 86–155): Wraps `torch.nn.functional.scaled_dot_product_attention` (PyTorch ≥ 2.0). AttnProcessor boilerplate adapted from [diffusers custom attention processor docs](https://huggingface.co/docs/diffusers/using-diffusers/custom_attention_processor).

**`core/agent.py` — lines 15–155**
- `AttentionRouter` + `DQNAgent` (lines 15–155): DQN algorithm from Mnih et al. (2015), *"Human-level control through deep reinforcement learning"*. Standard components: ε-greedy exploration, replay buffer sampling, Huber loss, target network hard update. Implemented from scratch; no external DQN codebase was copied.

**`train/replay_buffer.py` — lines 10–38**
- `ReplayBuffer`: Standard experience replay as described in Mnih et al. (2015). Common implementation pattern (deque-based circular buffer); no specific external source.

**`evaluation/fid.py` — lines 63–95**
- `compute_fid_from_features()` (lines 63–95): FID formula from Heusel et al. (2017), *"GANs Trained by a Two Time-Scale Update Rule..."*. The `scipy.linalg.sqrtm` approach and imaginary-component guard are similar to [pytorch-fid](https://github.com/mseitzer/pytorch-fid) but written independently.

### Downloaded (not written)

| Path | Source |
|------|--------|
| `DiT/DiT-XL-2-256/` | Pre-trained DiT-XL/2 by Peebles & Xie (2023), Meta AI. HuggingFace: [`facebook/DiT-XL-2-256`](https://huggingface.co/facebook/DiT-XL-2-256). Loaded read-only via `DiTPipeline.from_pretrained()`; all weights frozen during training. |
| `DiT/DiT-XL-2-512/` | Same, 512×512 variant. HuggingFace: [`facebook/DiT-XL-2-512`](https://huggingface.co/facebook/DiT-XL-2-512). |

---

## References

- Peebles & Xie (2023). *Scalable Diffusion Models with Transformers.* ICCV 2023.
- Mnih et al. (2015). *Human-level control through deep reinforcement learning.* Nature.
- Katharopoulos et al. (2020). *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention.* ICML 2020.
- Heusel et al. (2017). *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium.* NeurIPS 2017.
