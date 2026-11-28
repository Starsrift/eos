"""Modern Decoder-Only Mini-LLM written from scratch in pure PyTorch.

Architecture mirrors Qwen2.5 / Llama 3:
- Pre-Norm RMSNorm
- Rotary Position Embeddings (RoPE)
- Grouped-Query Attention (GQA) with Flash/SDPA Causal Attention
- SwiGLU Feed-Forward Network
- Tied Input/Output Embeddings
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MiniLLMConfig:
    vocab_size: int = 1024
    dim: int = 256
    n_layers: int = 6
    n_q_heads: int = 8
    n_kv_heads: int = 2
    mlp_dim: int = 688
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = True

    @classmethod
    def preset(cls, name: str, vocab_size: int) -> "MiniLLMConfig":
        if name == "tiny":
            # ~3.6M params — ultra-fast learning & convergence in ~10s on RTX 3070
            return cls(
                vocab_size=vocab_size,
                dim=256,
                n_layers=6,
                n_q_heads=8,
                n_kv_heads=2,
                mlp_dim=688,
                max_seq_len=256,
            )
        if name == "mini20m":
            # ~21M params — real 20M Mini-LLM for larger pre-training runs on RTX 3070 (<2GB VRAM)
            return cls(
                vocab_size=vocab_size,
                dim=512,
                n_layers=8,
                n_q_heads=8,
                n_kv_heads=2,
                mlp_dim=1408,
                max_seq_len=512,
            )
        raise ValueError(f"未知预设: {name}，可选 'tiny' 或 'mini20m'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def precompute_rope_cache(
    max_seq_len: int, head_dim: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    return freqs.cos(), freqs.sin()


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply precomputed RoPE to x: [B, H, T, head_dim]."""
    half = x.shape[-1] // 2
    cos_t = cos[None, None, : x.shape[2], :].to(device=x.device, dtype=x.dtype)
    sin_t = sin[None, None, : x.shape[2], :].to(device=x.device, dtype=x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos_t - x2 * sin_t, x1 * sin_t + x2 * cos_t], dim=-1)


class GQAAttention(nn.Module):
    def __init__(self, cfg: MiniLLMConfig) -> None:
        super().__init__()
        assert cfg.dim % cfg.n_q_heads == 0
        assert cfg.n_q_heads % cfg.n_kv_heads == 0
        self.n_q_heads = cfg.n_q_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.group_size = cfg.n_q_heads // cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_q_heads
        self.dropout = cfg.dropout

        self.q_proj = nn.Linear(cfg.dim, cfg.n_q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.group_size > 1:
            k = k.repeat_interleave(self.group_size, dim=1)
            v = v.repeat_interleave(self.group_size, dim=1)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: MiniLLMConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.dim, cfg.mlp_dim, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.mlp_dim, bias=False)
        self.down_proj = nn.Linear(cfg.mlp_dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: MiniLLMConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = GQAAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class MiniLLM(nn.Module):
    """Complete from-scratch Decoder-Only Transformer LLM."""

    def __init__(self, cfg: MiniLLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        cos, sin = precompute_rope_cache(cfg.max_seq_len, cfg.dim // cfg.n_q_heads, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, self.rope_cos, self.rope_sin)
        logits = self.lm_head(self.norm(h))

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_p: float = 0.9,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        out = input_ids
        for _ in range(max_new_tokens):
            ctx = out[:, -self.cfg.max_seq_len :]
            logits, _ = self(ctx)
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
