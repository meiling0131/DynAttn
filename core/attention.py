"""
Custom attention processors for DiT: Linear and Flash variants.

Implements the diffusers AttnProcessor interface so they can be set via
`attn_module.set_processor(processor)` on any Attention layer.
"""

import torch
import torch.nn.functional as F
from typing import Optional


class LinearAttnProcessor:
    """
    O(N) kernel attention using ELU feature map: phi(x) = elu(x) + 1.

    Computes: phi(Q) * (phi(K)^T V) / (phi(Q) * sum_k phi(K_k))
    instead of softmax(QK^T/sqrt(d)) * V, reducing O(N^2) to O(N*d^2).
    """

    def __call__(
        self,
        attn,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        temb: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.FloatTensor:
        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            B, C, H, W = hidden_states.shape
            hidden_states = hidden_states.view(B, C, H * W).transpose(1, 2)

        B, N, _ = hidden_states.shape
        kv_src = encoder_hidden_states if encoder_hidden_states is not None else hidden_states

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        q = attn.to_q(hidden_states)
        k = attn.to_k(kv_src)
        v = attn.to_v(kv_src)

        head_dim = attn.head_to_batch_dim(q).shape[-1]
        num_heads = attn.heads

        # (B, heads, N, head_dim)
        q = q.view(B, -1, num_heads, head_dim).transpose(1, 2)
        k = k.view(B, -1, num_heads, head_dim).transpose(1, 2)
        v = v.view(B, -1, num_heads, head_dim).transpose(1, 2)

        # Feature map
        phi_q = F.elu(q) + 1.0  # (B, H, N, d)
        phi_k = F.elu(k) + 1.0  # (B, H, M, d)

        # Numerator: phi(Q) @ (phi(K)^T @ V)  →  (B, H, N, d_v)
        kv = torch.einsum("bhmd,bhmc->bhdc", phi_k, v)   # (B, H, d, d_v)
        num = torch.einsum("bhnd,bhdc->bhnc", phi_q, kv)  # (B, H, N, d_v)

        # Denominator: sum_m phi(K_m), then phi(Q) · that sum  →  (B, H, N, 1)
        k_sum = phi_k.sum(dim=2)                                   # (B, H, d)
        denom = torch.einsum("bhnd,bhd->bhn", phi_q, k_sum).unsqueeze(-1) + 1e-6

        out = num / denom  # (B, H, N, d_v)
        out = out.transpose(1, 2).reshape(B, N, num_heads * head_dim)

        out = attn.to_out[0](out)
        out = attn.to_out[1](out)

        if input_ndim == 4:
            out = out.transpose(-1, -2).reshape(B, C, H, W)

        if attn.residual_connection:
            out = out + residual

        out = out / attn.rescale_output_factor
        return out


class FlashAttnProcessor:
    """
    Memory-efficient O(N^2) attention using torch.nn.functional.scaled_dot_product_attention
    (available in PyTorch >= 2.0, uses Flash Attention kernel automatically when available).
    """

    def __call__(
        self,
        attn,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        temb: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> torch.FloatTensor:
        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            B, C, H, W = hidden_states.shape
            hidden_states = hidden_states.view(B, C, H * W).transpose(1, 2)

        B, N, _ = hidden_states.shape
        kv_src = encoder_hidden_states if encoder_hidden_states is not None else hidden_states

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        q = attn.to_q(hidden_states)
        k = attn.to_k(kv_src)
        v = attn.to_v(kv_src)

        head_dim = attn.head_to_batch_dim(q).shape[-1]
        num_heads = attn.heads
        M = k.shape[1]

        # (B, heads, seq_len, head_dim)
        q = q.view(B, N, num_heads, head_dim).transpose(1, 2)
        k = k.view(B, M, num_heads, head_dim).transpose(1, 2)
        v = v.view(B, M, num_heads, head_dim).transpose(1, 2)

        # F.scaled_dot_product_attention uses Flash Attention when possible
        is_causal = False
        if attention_mask is not None:
            # Convert additive mask to bool mask expected by sdpa
            attention_mask = attention_mask.to(dtype=torch.bool) if attention_mask.dtype == torch.bool else None

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=is_causal,
        )

        out = out.transpose(1, 2).reshape(B, N, num_heads * head_dim)

        out = attn.to_out[0](out)
        out = attn.to_out[1](out)

        if input_ndim == 4:
            out = out.transpose(-1, -2).reshape(B, C, H, W)

        if attn.residual_connection:
            out = out + residual

        out = out / attn.rescale_output_factor
        return out
