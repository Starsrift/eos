"""Unit tests for Stage 3 DeepSeek post-training: LoRA inject/merge, Loss Mask, DPO, and GRPO."""

from __future__ import annotations

import copy
from pathlib import Path

import torch

from ai_pipeline.from_scratch.deepseek_v3 import DeepSeekV3Config, DeepSeekV3Mini
from ai_pipeline.from_scratch.tokenizer_train import ensure_seed_corpus, train_bpe_tokenizer
from ai_pipeline.posttrain.dataset_sft import DOMAIN_SFT_PAIRS, verify_loss_mask
from ai_pipeline.posttrain.lora_ds import inject_lora, merge_lora_weights
from ai_pipeline.posttrain.stage3_ds_posttrain import (
    compute_dpo_loss,
    compute_group_advantages,
    grpo_rule_reward,
)


def test_lora_inject_and_lossless_merge() -> None:
    torch.manual_seed(0)
    cfg = DeepSeekV3Config(vocab_size=256, dim=128, n_layers=2, n_heads=4, q_lora_rank=64, kv_lora_rank=32)
    model = DeepSeekV3Mini(cfg)
    info = inject_lora(model, r=8, alpha=16.0, dropout=0.0)
    assert info["injected_layers"] > 0
    assert info["trainable_params"] < info["total_params"]

    # Non-zero lora_B to make merge non-trivial
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.05)

    model.eval()
    x = torch.randint(0, 256, (1, 10))
    with torch.no_grad():
        before = model(x)["logits"].clone()
    merged_count = merge_lora_weights(model)
    assert merged_count == info["injected_layers"]
    with torch.no_grad():
        after = model(x)["logits"]
    assert float((before - after).abs().max().item()) < 1e-4


def test_loss_mask_dpo_and_grpo(tmp_path: Path) -> None:
    corpus = ensure_seed_corpus(tmp_path / "seed.txt", repeat=2)
    tok = train_bpe_tokenizer([corpus], tmp_path / "tok.json", vocab_size=512)
    res = verify_loss_mask(tok, DOMAIN_SFT_PAIRS)
    assert res["loss_mask_verified"] is True
    assert res["masked_prompt_tokens"] > 0 and res["active_assistant_tokens"] > 0

    # DPO loss math check
    cfg = DeepSeekV3Config(vocab_size=512, dim=64, n_layers=2, n_heads=4, q_lora_rank=32, kv_lora_rank=16)
    policy = DeepSeekV3Mini(cfg)
    ref = copy.deepcopy(policy).eval()
    x = torch.randint(0, 512, (2, 12))
    y_c = x.clone()
    y_c[:, :4] = -100
    y_r = torch.randint(0, 512, (2, 12))
    y_r[:, :4] = -100
    loss, stats = compute_dpo_loss(policy, ref, x, y_c, x, y_r, beta=0.1)
    assert float(loss.item()) > 0
    assert abs(stats["margin"]) < 1e-4  # Policy == Ref initially -> margin == 0

    # GRPO group advantage normalization & verifiable reward check
    adv = compute_group_advantages([0.0, 0.5, 0.5, 1.0])
    assert abs(float(adv.mean().item())) < 1e-5
    assert float(adv[-1].item()) > float(adv[0].item())
    assert grpo_rule_reward("[结论]MLA通过低秩压缩潜在向量省显存。", "[结论]", ["潜在", "压缩", "显存"]) == 1.0


def test_identity_pollution_filter(tmp_path: Path) -> None:
    import json

    from ai_pipeline.posttrain.dataset_sft import load_sft_pairs

    raw = tmp_path / "sft.jsonl"
    rows = [
        {"conversations": [{"role": "user", "content": "你是谁？"}, {"role": "assistant", "content": "我是由jingyaogong创建的高效小参数AI模型。"}]},
        {"conversations": [{"role": "user", "content": "春天有什么特点？"}, {"role": "assistant", "content": "春天万物复苏，气温回暖，花草重新发芽生长。"}]},
    ]
    raw.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    pairs = load_sft_pairs(raw)
    assert all("jingyaogong" not in (q + a).lower() for q, a in pairs)
    assert any("Starsrift" in a and "Eos" in a for _, a in pairs)
