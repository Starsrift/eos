"""DeepSeek-V3 Mini Architecture implemented from scratch in pure PyTorch (Eos-DeepSeek).

Implements all 4 core DeepSeek-V3 architectural innovations cleanly for RTX 3070 learning:
1. MLA (Multi-Head Latent Attention) with low-rank KV/Q compression + Decoupled RoPE
2. DeepSeekMoE: Always-on Shared Experts + Fine-Grained Top-K Routed Experts
3. Aux-Loss-Free Load Balancing: Dynamic non-gradient expert bias updated from token load
4. MTP (Multi-Token Prediction): Extra sequential head predicting t+2 via shared LM Head
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_pipeline.from_scratch.model import RMSNorm, apply_rope, precompute_rope_cache


@dataclass
class DeepSeekV3Config:
    vocab_size: int = 1024
    dim: int = 384
    n_layers: int = 6
    n_heads: int = 8

    # --- 1. MLA (Multi-Head Latent Attention) dimensions ---
    q_lora_rank: int = 128       # Low-rank compressed Q latent dim (d_q)
    kv_lora_rank: int = 64       # Low-rank compressed KV latent dim (d_c) -> cached!
    qk_nope_head_dim: int = 32   # Non-RoPE content head dim (d_nope)
    qk_rope_head_dim: int = 16   # Decoupled RoPE head dim (d_rope) -> shared k_rope cached!
    v_head_dim: int = 32         # Value head dim (d_v)

    # --- 2. DeepSeekMoE dimensions ---
    n_dense_layers: int = 1      # First layer dense FFN (just like DeepSeek-V3!)
    dense_mlp_dim: int = 1024
    n_shared_experts: int = 2    # Always-active shared experts
    n_routed_experts: int = 8    # Fine-grained routed experts
    top_k: int = 2               # Active routed experts per token
    moe_expert_dim: int = 384    # Smaller fine-grained expert hidden dim
    bias_update_speed: float = 0.002  # Aux-Loss-Free gamma

    # --- 3. MTP (Multi-Token Prediction) ---
    use_mtp: bool = True
    mtp_loss_weight: float = 0.3

    max_seq_len: int = 256
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def kv_cache_comparison(self, gqa_kv_heads: int = 2, dtype_bytes: int = 2) -> dict[str, Any]:
        """Compare per-token per-layer KV Cache bytes across MHA, GQA, and MLA."""
        head_dim_std = self.dim // self.n_heads
        mha_elements = 2 * self.n_heads * head_dim_std
        gqa_elements = 2 * gqa_kv_heads * head_dim_std
        # MLA caches ONLY compressed c_KV (kv_lora_rank) + shared k_rope (qk_rope_head_dim)
        mla_elements = self.kv_lora_rank + self.qk_rope_head_dim
        return {
            "mha_bytes_per_tok_layer": mha_elements * dtype_bytes,
            "gqa_bytes_per_tok_layer": gqa_elements * dtype_bytes,
            "mla_bytes_per_tok_layer": mla_elements * dtype_bytes,
            "mla_vs_mha_saving_pct": round((1.0 - mla_elements / mha_elements) * 100.0, 1),
            "mla_vs_gqa_saving_pct": round((1.0 - mla_elements / gqa_elements) * 100.0, 1),
        }


class SwiGLUExpert(nn.Module):
    """Single SwiGLU FFN expert."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MultiHeadLatentAttention(nn.Module):
    """DeepSeek-V2/V3 MLA: Joint low-rank KV compression + Decoupled RoPE."""

    def __init__(self, cfg: DeepSeekV3Config) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.kv_lora_rank = cfg.kv_lora_rank
        self.qk_nope_head_dim = cfg.qk_nope_head_dim
        self.qk_rope_head_dim = cfg.qk_rope_head_dim
        self.qk_head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
        self.v_head_dim = cfg.v_head_dim

        # Query low-rank compression (DQ -> RMSNorm -> UQ_nope + QR_rope)
        self.w_dq = nn.Linear(cfg.dim, cfg.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(cfg.q_lora_rank, cfg.norm_eps)
        self.w_uq = nn.Linear(cfg.q_lora_rank, cfg.n_heads * cfg.qk_nope_head_dim, bias=False)
        self.w_qr = nn.Linear(cfg.q_lora_rank, cfg.n_heads * cfg.qk_rope_head_dim, bias=False)

        # KV joint low-rank compression (DKV -> c_KV [cached] + shared k_R [cached])
        self.w_dkv = nn.Linear(cfg.dim, cfg.kv_lora_rank, bias=False)
        self.kv_norm = RMSNorm(cfg.kv_lora_rank, cfg.norm_eps)
        self.w_uk = nn.Linear(cfg.kv_lora_rank, cfg.n_heads * cfg.qk_nope_head_dim, bias=False)
        self.w_uv = nn.Linear(cfg.kv_lora_rank, cfg.n_heads * cfg.v_head_dim, bias=False)

        # Decoupled shared RoPE key projection (1 head shared across all H heads!)
        self.w_kr = nn.Linear(cfg.dim, cfg.qk_rope_head_dim, bias=False)

        self.w_o = nn.Linear(cfg.n_heads * cfg.v_head_dim, cfg.dim, bias=False)
        self.scale = 1.0 / math.sqrt(self.qk_head_dim)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        # 1. Compressed Q path
        c_q = self.q_norm(self.w_dq(x))
        q_nope = self.w_uq(c_q).view(bsz, seq_len, self.n_heads, self.qk_nope_head_dim).transpose(1, 2)
        q_rope = self.w_qr(c_q).view(bsz, seq_len, self.n_heads, self.qk_rope_head_dim).transpose(1, 2)
        q_rope = apply_rope(q_rope, cos, sin)
        q = torch.cat([q_nope, q_rope], dim=-1)  # [B, H, T, d_nope + d_rope]

        # 2. Compressed KV latent path (ONLY c_kv & k_rope need to be cached at inference!)
        c_kv = self.kv_norm(self.w_dkv(x))  # [B, T, kv_lora_rank]
        k_nope = self.w_uk(c_kv).view(bsz, seq_len, self.n_heads, self.qk_nope_head_dim).transpose(1, 2)
        v = self.w_uv(c_kv).view(bsz, seq_len, self.n_heads, self.v_head_dim).transpose(1, 2)

        # Shared single-head k_rope broadcast to all H heads
        k_rope = self.w_kr(x).view(bsz, seq_len, 1, self.qk_rope_head_dim).transpose(1, 2)
        k_rope = apply_rope(k_rope, cos, sin).expand(-1, self.n_heads, -1, -1)
        k = torch.cat([k_nope, k_rope], dim=-1)  # [B, H, T, d_nope + d_rope]

        # 3. Causal Scaled Dot-Product Attention
        # Note: v_head_dim may differ from qk_head_dim — PyTorch SDPA supports arbitrary V dim!
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.v_head_dim)
        return self.w_o(out)


class DeepSeekMoE(nn.Module):
    """DeepSeek-V3 MoE: Shared Experts + Fine-Grained Routed Experts + Aux-Loss-Free Bias."""

    def __init__(self, cfg: DeepSeekV3Config) -> None:
        super().__init__()
        self.n_shared = cfg.n_shared_experts
        self.n_routed = cfg.n_routed_experts
        self.top_k = cfg.top_k
        self.bias_update_speed = cfg.bias_update_speed

        # Always-on shared experts (merged into one wider SwiGLU for GPU efficiency)
        self.shared_experts = SwiGLUExpert(cfg.dim, cfg.moe_expert_dim * cfg.n_shared_experts)

        # Fine-grained routed experts
        self.routed_experts = nn.ModuleList(
            [SwiGLUExpert(cfg.dim, cfg.moe_expert_dim) for _ in range(cfg.n_routed_experts)]
        )

        # Sigmoid affinity router (DeepSeek-V3 style)
        self.gate = nn.Linear(cfg.dim, cfg.n_routed_experts, bias=False)

        # Aux-Loss-Free dynamic routing bias (NOT a trainable gradient parameter!)
        self.register_buffer("expert_bias", torch.zeros(cfg.n_routed_experts))
        self.register_buffer("last_expert_counts", torch.zeros(cfg.n_routed_experts))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        shared_out = self.shared_experts(x)

        flat_x = x.reshape(-1, dim)  # [N, D]
        affinity = torch.sigmoid(self.gate(flat_x).float())  # [N, E]

        # Routing selection uses affinity + expert_bias; weights use pure affinity!
        routing_scores = affinity + self.expert_bias.unsqueeze(0)
        topk_indices = torch.topk(routing_scores, k=self.top_k, dim=-1).indices  # [N, K]

        topk_weights = affinity.gather(dim=-1, index=topk_indices)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-6)
        topk_weights = topk_weights.to(x.dtype)

        # Track per-expert token load for Aux-Loss-Free bias updates
        with torch.no_grad():
            counts = torch.bincount(topk_indices.reshape(-1), minlength=self.n_routed).float()
            self.last_expert_counts.copy_(counts)

        # Dispatch tokens to each routed expert
        routed_out = torch.zeros_like(flat_x)
        for expert_idx, expert in enumerate(self.routed_experts):
            mask = topk_indices == expert_idx  # [N, K]
            token_pos, slot_pos = mask.nonzero(as_tuple=True)
            if token_pos.numel() == 0:
                continue
            expert_in = flat_x[token_pos]
            expert_y = expert(expert_in)
            w = topk_weights[token_pos, slot_pos].unsqueeze(-1)
            routed_out.index_add_(0, token_pos, expert_y * w)

        return shared_out + routed_out.view(bsz, seq_len, dim)

    @torch.no_grad()
    def update_expert_bias(self) -> None:
        """DeepSeek-V3 Aux-Loss-Free step: nudge bias down for overloaded experts, up for underloaded."""
        total = self.last_expert_counts.sum()
        if total <= 0:
            return
        avg_load = total / self.n_routed
        # sign(avg - actual): +1 if underloaded, -1 if overloaded
        error_sign = torch.sign(avg_load - self.last_expert_counts)
        self.expert_bias.add_(self.bias_update_speed * error_sign)


class DeepSeekV3Block(nn.Module):
    def __init__(self, cfg: DeepSeekV3Config, is_moe: bool) -> None:
        super().__init__()
        self.is_moe = is_moe
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = MultiHeadLatentAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.ffn: nn.Module = (
            DeepSeekMoE(cfg) if is_moe else SwiGLUExpert(cfg.dim, cfg.dense_mlp_dim)
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class MTPModule(nn.Module):
    """DeepSeek-V3 Multi-Token Prediction (Depth=1): predicts x_{t+2} from [h_t ; Embed(x_{t+1})]."""

    def __init__(self, cfg: DeepSeekV3Config) -> None:
        super().__init__()
        self.h_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.emb_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.proj = nn.Linear(cfg.dim * 2, cfg.dim, bias=False)
        self.block = DeepSeekV3Block(cfg, is_moe=False)
        self.out_norm = RMSNorm(cfg.dim, cfg.norm_eps)

    def forward(
        self,
        h_prev: torch.Tensor,
        next_token_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        fused = self.proj(torch.cat([self.h_norm(h_prev), self.emb_norm(next_token_emb)], dim=-1))
        return self.out_norm(self.block(fused, cos, sin))


class DeepSeekV3Mini(nn.Module):
    """Complete Eos-DeepSeek-Mini model with MLA, DeepSeekMoE, Aux-Loss-Free, and MTP."""

    def __init__(self, cfg: DeepSeekV3Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList(
            [DeepSeekV3Block(cfg, is_moe=(i >= cfg.n_dense_layers)) for i in range(cfg.n_layers)]
        )
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.mtp = MTPModule(cfg) if cfg.use_mtp else None

        cos, sin = precompute_rope_cache(cfg.max_seq_len, cfg.qk_rope_head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def parameter_stats(self) -> dict[str, Any]:
        """Compute total parameters vs per-token active parameters (sparse MoE efficiency)."""
        total = sum(p.numel() for p in self.parameters())
        inactive_routed = 0
        for layer in self.layers:
            if layer.is_moe:
                moe: DeepSeekMoE = layer.ffn  # type: ignore[assignment]
                per_expert = sum(p.numel() for p in moe.routed_experts[0].parameters())
                inactive_routed += per_expert * (self.cfg.n_routed_experts - self.cfg.top_k)
        # MTP module is training-only (dropped at standard inference unless speculative decoding)
        mtp_params = sum(p.numel() for p in self.mtp.parameters()) if self.mtp is not None else 0
        active_inference = total - inactive_routed - mtp_params
        return {
            "total_params": total,
            "total_params_m": round(total / 1e6, 2),
            "active_params_per_token": active_inference,
            "active_params_m": round(active_inference / 1e6, 2),
            "active_ratio_pct": round((active_inference / max(total, 1)) * 100.0, 1),
            "mtp_params_m": round(mtp_params / 1e6, 2),
        }

    @torch.no_grad()
    def update_moe_biases(self) -> None:
        """Apply Aux-Loss-Free bias update across all MoE layers after optimizer.step()."""
        for layer in self.layers:
            if layer.is_moe:
                layer.ffn.update_expert_bias()  # type: ignore[attr-defined]

    @torch.no_grad()
    def expert_load_summary(self) -> dict[str, Any]:
        """Aggregate routed expert utilization across all MoE layers."""
        total_counts = torch.zeros(self.cfg.n_routed_experts, device=self.rope_cos.device)
        for layer in self.layers:
            if layer.is_moe:
                total_counts += layer.ffn.last_expert_counts.to(total_counts.device)  # type: ignore[attr-defined]
        s = float(total_counts.sum().item())
        if s <= 0:
            return {"distribution_pct": [], "max_to_mean_ratio": 1.0}
        pcts = [round(float(c.item()) / s * 100.0, 1) for c in total_counts]
        mean_val = s / self.cfg.n_routed_experts
        max_ratio = round(float(total_counts.max().item()) / max(mean_val, 1e-6), 2)
        return {"distribution_pct": pcts, "max_to_mean_ratio": max_ratio}

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        mtp_labels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, self.rope_cos, self.rope_sin)
        h_norm = self.norm(h)
        logits = self.lm_head(h_norm)

        main_loss = None
        mtp_loss = None
        total_loss = None

        if labels is not None:
            main_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )
            total_loss = main_loss

            # Multi-Token Prediction (t+2) when mtp_labels are provided
            if self.mtp is not None and mtp_labels is not None:
                # Teacher-forced next token embedding (replace -100 with 0 safely before embed)
                safe_next = labels.clamp(min=0)
                next_emb = self.embed_tokens(safe_next)
                h_mtp = self.mtp(h_norm, next_emb, self.rope_cos, self.rope_sin)
                mtp_logits = self.lm_head(h_mtp)
                mtp_loss = F.cross_entropy(
                    mtp_logits.reshape(-1, mtp_logits.size(-1)),
                    mtp_labels.reshape(-1),
                    ignore_index=-100,
                )
                total_loss = main_loss + self.cfg.mtp_loss_weight * mtp_loss

        return {
            "logits": logits,
            "loss": total_loss,
            "main_loss": main_loss,
            "mtp_loss": mtp_loss,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 48,
        temperature: float = 0.7,
        top_p: float = 0.9,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        out = input_ids
        for _ in range(max_new_tokens):
            ctx = out[:, -self.cfg.max_seq_len :]
            logits = self(ctx)["logits"]
            next_logits = logits[:, -1, :].float()
            if temperature <= 1e-4:
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                mask = cum_probs > top_p
                mask[..., 1:] = mask[..., :-1].clone()
                mask[..., 0] = False
                sorted_logits[mask] = float("-inf")
                probs = F.softmax(sorted_logits, dim=-1)
                sampled = torch.multinomial(probs, num_samples=1)
                next_tok = sorted_idx.gather(-1, sampled)

            out = torch.cat([out, next_tok], dim=-1)
            if eos_token_id is not None and int(next_tok[0, 0].item()) == eos_token_id:
                break
        return out
