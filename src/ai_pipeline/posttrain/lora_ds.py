"""LoRA adapter injection, extraction, and lossless weight merging for Eos-DeepSeek (MLA + MoE)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


DEFAULT_DEEPSEEK_LORA_TARGETS = (
    # MLA low-rank projections & output projection
    "w_dq",
    "w_uq",
    "w_dkv",
    "w_uk",
    "w_uv",
    "w_o",
    # Shared experts & dense FFN SwiGLU projections
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen nn.Linear: y = W0(x) + (alpha / r) * B(A(dropout(x)))."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base = base_layer
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / max(r, 1)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((r, base_layer.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((base_layer.out_features, r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_in = self.dropout(x)
        lora_out = (lora_in @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return base_out + lora_out

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        """Merge delta_W = (alpha/r) * (B @ A) permanently into a plain nn.Linear (zero latency)."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta_w = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        merged.weight.copy_(self.base.weight + delta_w.to(self.base.weight.dtype))
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def inject_lora(
    model: nn.Module,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    target_names: tuple[str, ...] = DEFAULT_DEEPSEEK_LORA_TARGETS,
    skip_routed_experts: bool = True,
) -> dict[str, Any]:
    """Freeze all base weights and wrap matching Linear layers with LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)

    replaced: list[str] = []
    for full_name, module in list(model.named_modules()):
        if skip_routed_experts and "routed_experts" in full_name:
            continue
        if "mtp" in full_name:
            continue
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_names:
                full_child = f"{full_name}.{child_name}" if full_name else child_name
                if skip_routed_experts and "routed_experts" in full_child:
                    continue
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                replaced.append(full_child)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "r": r,
        "alpha": alpha,
        "injected_layers": len(replaced),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_ratio_pct": round((trainable_params / max(total_params, 1)) * 100.0, 2),
        "sample_targets": replaced[:8],
    }


def extract_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return ONLY the lightweight LoRA A/B weights."""
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad and ("lora_A" in name or "lora_B" in name)
    }


def merge_lora_weights(model: nn.Module) -> int:
    """Replace all LoRALinear modules in-place with merged standard nn.Linear modules."""
    merged_count = 0
    for _, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merge_to_linear())
                merged_count += 1
    return merged_count
