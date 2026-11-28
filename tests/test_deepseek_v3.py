"""Unit tests for DeepSeek-V3 Mini architecture: MLA, DeepSeekMoE, Aux-Loss-Free, and MTP."""

from __future__ import annotations

import torch

from ai_pipeline.from_scratch.deepseek_v3 import DeepSeekMoE, DeepSeekV3Config, DeepSeekV3Mini


def test_mla_kv_cache_compression_and_sparse_params() -> None:
    cfg = DeepSeekV3Config(vocab_size=512)
    kv = cfg.kv_cache_comparison(gqa_kv_heads=2, dtype_bytes=2)
    assert kv["mla_bytes_per_tok_layer"] < kv["gqa_bytes_per_tok_layer"] < kv["mha_bytes_per_tok_layer"]
    assert kv["mla_vs_mha_saving_pct"] > 80.0

    model = DeepSeekV3Mini(cfg)
    stats = model.parameter_stats()
    assert stats["active_params_per_token"] < stats["total_params"]
    assert stats["mtp_params_m"] > 0


def test_aux_loss_free_expert_bias_update() -> None:
    cfg = DeepSeekV3Config(vocab_size=256, dim=64, n_routed_experts=4, top_k=1, moe_expert_dim=64)
    moe = DeepSeekMoE(cfg)
    # Simulate expert 0 overloaded, experts 1-3 underloaded
    moe.last_expert_counts.copy_(torch.tensor([100.0, 0.0, 0.0, 0.0]))
    moe.update_expert_bias()
    assert float(moe.expert_bias[0].item()) < 0.0
    assert float(moe.expert_bias[1].item()) > 0.0
    assert not moe.expert_bias.requires_grad


def test_deepseek_v3_forward_mtp_backward_and_generate() -> None:
    cfg = DeepSeekV3Config(vocab_size=256, dim=128, n_layers=3, n_heads=4, q_lora_rank=64, kv_lora_rank=32)
    model = DeepSeekV3Mini(cfg)
    chunk = torch.randint(0, 256, (2, 18))
    out = model(chunk[:, :-2], labels=chunk[:, 1:-1], mtp_labels=chunk[:, 2:])
    assert out["logits"].shape == (2, 16, 256)
    assert out["main_loss"] is not None
    assert out["mtp_loss"] is not None
    out["loss"].backward()
    model.update_moe_biases()

    gen = model.generate(chunk[:1, :4], max_new_tokens=6)
    assert gen.shape == (1, 10)
