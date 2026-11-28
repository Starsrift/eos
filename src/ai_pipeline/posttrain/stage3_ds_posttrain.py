"""Stage 3 End-to-End DeepSeek Post-Training Pipeline on Eos-DeepSeek-29M (RTX 3070).

Executes all 5 Stage-3 steps directly on top of our from-scratch pre-trained `eos_ds_best.pt`:
  Step 1: Real Chinese SFT Data Engineering + Strict Assistant-Only (-100) Loss Mask Verification
  Step 2: MLA + Shared-Expert LoRA SFT (r=16, alpha=32) + Aux-Loss-Free MoE Bias Updates
  Step 3: White-box DPO (Direct Preference Optimization) with frozen reference model
  Step 4: White-box DeepSeek-R1 GRPO (Group Relative Policy Optimization, Zero Critic!)
  Step 5: 4-Way Automated Eval (Base vs SFT vs DPO vs GRPO) + Lossless LoRA Merge & Export

Usage:
    uv run python -m ai_pipeline.posttrain.stage3_ds_posttrain
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from ai_pipeline.config import get_project_root
from ai_pipeline.from_scratch.deepseek_v3 import DeepSeekV3Config, DeepSeekV3Mini
from ai_pipeline.posttrain.dataset_sft import (
    DOMAIN_SFT_PAIRS,
    DPO_PREFERENCE_PAIRS,
    GRPO_TASKS,
    collate_sft_batch,
    download_sft_slice,
    encode_sft_example,
    load_sft_pairs,
    verify_loss_mask,
)
from ai_pipeline.posttrain.lora_ds import extract_lora_state_dict, inject_lora, merge_lora_weights


def _generate_answer(
    model: DeepSeekV3Mini,
    tok: Tokenizer,
    prompt: str,
    device: torch.device,
    max_new: int = 56,
    temperature: float = 0.2,
    top_p: float = 0.9,
) -> str:
    u_id = tok.token_to_id("<|user|>")
    a_id = tok.token_to_id("<|assistant|>")
    eos_id = tok.token_to_id("<|eos|>")
    prefix = [u_id] + tok.encode(prompt).ids + [a_id]
    inp = torch.tensor([prefix], dtype=torch.long, device=device)
    out = model.generate(
        inp,
        max_new_tokens=max_new,
        temperature=temperature,
        top_p=top_p,
        eos_token_id=eos_id,
    )
    gen_ids = out[0][len(prefix) :].tolist()
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def _sequence_logprob_sum(
    model: DeepSeekV3Mini,
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """Compute sum of log-probabilities over non-masked (-100) response tokens per sample."""
    logits = model(x)["logits"].float()  # [B, T, V]
    log_probs = F.log_softmax(logits, dim=-1)
    safe_y = y.clamp(min=0)
    token_lp = log_probs.gather(dim=-1, index=safe_y.unsqueeze(-1)).squeeze(-1)  # [B, T]
    mask = (y != -100).float()
    return (token_lp * mask).sum(dim=-1)  # [B]


def compute_dpo_loss(
    policy_model: DeepSeekV3Mini,
    ref_model: DeepSeekV3Mini,
    chosen_x: torch.Tensor,
    chosen_y: torch.Tensor,
    rejected_x: torch.Tensor,
    rejected_y: torch.Tensor,
    beta: float = 0.1,
    nll_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """DPO + SFT-NLL Anchor (RPO style) to prevent likelihood displacement / fluency collapse."""
    pi_chosen = _sequence_logprob_sum(policy_model, chosen_x, chosen_y)
    pi_rejected = _sequence_logprob_sum(policy_model, rejected_x, rejected_y)

    with torch.no_grad():
        ref_chosen = _sequence_logprob_sum(ref_model, chosen_x, chosen_y)
        ref_rejected = _sequence_logprob_sum(ref_model, rejected_x, rejected_y)

    chosen_rewards = beta * (pi_chosen - ref_chosen)
    rejected_rewards = beta * (pi_rejected - ref_rejected)
    margin = chosen_rewards - rejected_rewards
    dpo_term = -F.logsigmoid(margin).mean()

    # SFT-NLL anchor on chosen responses (per-token average NLL) prevents chosen_reward < 0 collapse
    chosen_lens = (chosen_y != -100).float().sum(dim=-1).clamp(min=1.0)
    nll_anchor = -(pi_chosen / chosen_lens).mean()
    loss = dpo_term + nll_weight * nll_anchor

    acc = (margin > 0).float().mean()
    return loss, {
        "loss": round(float(loss.item()), 4),
        "dpo_term": round(float(dpo_term.item()), 4),
        "nll_anchor": round(float(nll_anchor.item()), 4),
        "chosen_reward": round(float(chosen_rewards.mean().item()), 4),
        "rejected_reward": round(float(rejected_rewards.mean().item()), 4),
        "margin": round(float(margin.mean().item()), 4),
        "accuracy": round(float(acc.item()), 4),
    }


def grpo_rule_reward(text: str, required_prefix: str, keywords: list[str]) -> float:
    """Verifiable rule-based reward R(y) in [0, 1] for DeepSeek-R1 GRPO (no reward model!)."""
    score = 0.0
    clean = text.strip()
    if clean.startswith(required_prefix):
        score += 0.45
    elif required_prefix in clean:
        score += 0.20
    if keywords:
        matched = sum(1 for kw in keywords if kw in clean)
        score += 0.45 * (matched / len(keywords))
    if 12 <= len(clean) <= 90:
        score += 0.10
    return round(score, 4)


def compute_group_advantages(rewards: list[float]) -> torch.Tensor:
    """GRPO group-relative normalized advantage A_i = (r_i - mean) / (std + eps)."""
    r = torch.tensor(rewards, dtype=torch.float32)
    return (r - r.mean()) / (r.std(unbiased=False) + 1e-6)


@torch.no_grad()
def evaluate_checkpoint(
    model: DeepSeekV3Mini,
    ref_model: DeepSeekV3Mini,
    tok: Tokenizer,
    device: torch.device,
    pad_id: int,
    label: str,
) -> dict[str, Any]:
    """Evaluate a checkpoint on 3 axes: Domain QA keyword score, DPO preference win-rate, GRPO format reward."""
    model.eval()
    # 1. Domain QA score (6 core prompts)
    domain_cases = [
        ("什么是MLA注意力？", ["潜在", "压缩", "显存"]),
        ("DeepSeekMoE有哪些特点？", ["共享", "路由", "均衡"]),
        ("什么是GRPO算法？", ["组", "相对", "价值"]),
        ("为什么SFT需要Loss Mask？", ["负一百", "助手", "损失"]),
        ("LoRA为什么能省显存？", ["冻结", "低秩", "显存"]),
        ("什么是MTP多词元预测？", ["多个", "预测", "加速"]),
    ]
    qa_scores = []
    qa_samples = []
    for q, kws in domain_cases:
        ans = _generate_answer(model, tok, q, device, max_new=56, temperature=0.15)
        hit = sum(1 for k in kws if k in ans)
        sc = round(hit / len(kws), 3)
        qa_scores.append(sc)
        qa_samples.append({"q": q, "a": ans, "score": sc})

    # 2. Preference win-rate (does model assign higher log-prob to chosen than rejected?)
    wins = 0
    margins = []
    for item in DPO_PREFERENCE_PAIRS:
        cx, cy = collate_sft_batch([encode_sft_example(tok, item["prompt"], item["chosen"])], pad_id, device)
        rx, ry = collate_sft_batch([encode_sft_example(tok, item["prompt"], item["rejected"])], pad_id, device)
        c_lp = float(_sequence_logprob_sum(model, cx, cy).item())
        r_lp = float(_sequence_logprob_sum(model, rx, ry).item())
        if c_lp > r_lp:
            wins += 1
        margins.append(c_lp - r_lp)

    # 3. GRPO verifiable format + keyword reward
    grpo_rewards = []
    grpo_samples = []
    for task in GRPO_TASKS:
        ans = _generate_answer(model, tok, task["prompt"], device, max_new=48, temperature=0.2)
        rew = grpo_rule_reward(ans, task["required_prefix"], task["keywords"])
        grpo_rewards.append(rew)
        grpo_samples.append({"prompt": task["prompt"], "reply": ans, "reward": rew})

    return {
        "stage": label,
        "domain_qa_avg_score": round(sum(qa_scores) / len(qa_scores), 3),
        "dpo_preference_win_rate": round(wins / len(DPO_PREFERENCE_PAIRS), 3),
        "dpo_avg_logprob_margin": round(sum(margins) / len(margins), 2),
        "grpo_avg_reward": round(sum(grpo_rewards) / len(grpo_rewards), 3),
        "sample_qa": qa_samples[:3],
        "sample_grpo": grpo_samples[:2],
    }


def run_stage3_posttrain(
    sft_steps: int = 240,
    dpo_steps: int = 20,
    grpo_steps: int = 20,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
) -> dict[str, Any]:
    root = get_project_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 3 DS Post-Train] 运行设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    ckpt_path = root / "outputs" / "from_scratch" / "eos_ds_best.pt"
    tok_path = root / "outputs" / "from_scratch" / "eos_ds_tokenizer_6400.json"
    if not ckpt_path.exists() or not tok_path.exists():
        raise FileNotFoundError("未找到阶段 2 预训练基座 eos_ds_best.pt 或 eos_ds_tokenizer_6400.json")

    tok = Tokenizer.from_file(str(tok_path))
    pad_id = tok.token_to_id("<|pad|>")
    eos_id = tok.token_to_id("<|eos|>")
    u_id = tok.token_to_id("<|user|>")
    a_id = tok.token_to_id("<|assistant|>")

    raw_state = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = DeepSeekV3Config(**raw_state["config"])
    model = DeepSeekV3Mini(cfg).to(device)
    model.load_state_dict(raw_state["state_dict"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # =========================================================================
    # Step 1: Real Chinese SFT Data Engineering + Assistant-only Loss Mask (-100)
    # =========================================================================
    print("\n" + "=" * 72)
    print("Step 1：数据工程与 Assistant-Only (-100) Loss Mask 校验")
    print("=" * 72)
    sft_raw = download_sft_slice(root / "data" / "raw" / "minimind_sft_5mb.jsonl", max_mb=5.0)
    all_pairs = load_sft_pairs(sft_raw, max_open_pairs=1200)
    random.seed(42)
    random.shuffle(all_pairs)
    n_val = max(40, int(len(all_pairs) * 0.08))
    val_pairs = all_pairs[:n_val]
    train_pairs = all_pairs[n_val:]
    mask_check = verify_loss_mask(tok, DOMAIN_SFT_PAIRS)
    print(
        f"  SFT 样本总计={len(all_pairs)} (Train={len(train_pairs)} / Val={len(val_pairs)}) | "
        f"Loss Mask 校验通过: 屏蔽提问 {mask_check['masked_prompt_tokens']} tok / "
        f"仅对助手 {mask_check['active_assistant_tokens']} tok 计算 Loss"
    )

    # Frozen Base snapshot for baseline eval
    base_ref = copy.deepcopy(model).eval()
    eval_base = evaluate_checkpoint(model, base_ref, tok, device, pad_id, "1_Base_Pretrained")
    print(
        f"  [Base 基线评测] QA={eval_base['domain_qa_avg_score']:.3f} | "
        f"偏好胜率={eval_base['dpo_preference_win_rate']*100:.1f}% | "
        f"GRPO格式奖励={eval_base['grpo_avg_reward']:.3f}"
    )

    # =========================================================================
    # Step 2: MLA + Shared-Expert LoRA SFT (Keep Aux-Loss-Free MoE Balance)
    # =========================================================================
    print("\n" + "=" * 72)
    print(f"Step 2：Eos-DeepSeek LoRA SFT (r={lora_r}, alpha={lora_alpha}, {sft_steps} steps)")
    print("=" * 72)
    lora_info = inject_lora(model, r=lora_r, alpha=lora_alpha, dropout=0.05)
    print(
        f"  注入 LoRA 层数={lora_info['injected_layers']} | "
        f"可训练参数={lora_info['trainable_params']:,} / {lora_info['total_params']:,} "
        f"({lora_info['trainable_ratio_pct']}%)"
    )

    train_encoded = [encode_sft_example(tok, q, a) for q, a in train_pairs]
    val_encoded = [encode_sft_example(tok, q, a) for q, a in val_pairs[:80]]

    opt_sft = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.2e-3, weight_decay=0.01)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.perf_counter()
    sft_losses = []
    batch_size = 16
    model.train()
    for step in range(sft_steps):
        batch = random.sample(train_encoded, min(batch_size, len(train_encoded)))
        x, y = collate_sft_batch(batch, pad_id, device)
        opt_sft.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(x, labels=y)
            loss = out["loss"]
        scaler.scale(loss).backward()
        scaler.unscale_(opt_sft)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(opt_sft)
        scaler.update()
        model.update_moe_biases()
        sft_losses.append(float(loss.item()))

        if step == 0 or (step + 1) % 60 == 0 or step == sft_steps - 1:
            print(f"  [SFT] step {step+1:3d}/{sft_steps} | loss={loss.item():.4f} | MoE均衡比={model.expert_load_summary()['max_to_mean_ratio']}x")

    # Compute SFT Val Loss
    model.eval()
    with torch.no_grad():
        vx, vy = collate_sft_batch(val_encoded[:32], pad_id, device)
        sft_val_loss = round(float(model(vx, labels=vy)["loss"].item()), 4)
    sft_sec = round(time.perf_counter() - t0, 2)

    adapter_dir = root / "models" / "adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    sft_adapter_path = adapter_dir / "eos_ds_sft_lora.pt"
    torch.save(extract_lora_state_dict(model), sft_adapter_path)

    eval_sft = evaluate_checkpoint(model, base_ref, tok, device, pad_id, "2_After_LoRA_SFT")
    print(
        f"  [SFT 完成] {sft_sec}s | Train Loss {sft_losses[0]:.4f}->{sft_losses[-1]:.4f} | Val={sft_val_loss} | "
        f"QA={eval_sft['domain_qa_avg_score']:.3f} | 偏好胜率={eval_sft['dpo_preference_win_rate']*100:.1f}%"
    )

    # Freeze SFT snapshot as Reference Policy for DPO & GRPO
    sft_ref = copy.deepcopy(model).eval()
    for p in sft_ref.parameters():
        p.requires_grad_(False)

    # =========================================================================
    # Step 3: White-box DPO (Direct Preference Optimization)
    # =========================================================================
    print("\n" + "=" * 72)
    print(f"Step 3：白盒 DPO + SFT-NLL 锚定对齐 (RPO 策略, {dpo_steps} steps, beta=0.1, nll_weight=0.25)")
    print("=" * 72)
    opt_dpo = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=6e-5, weight_decay=0.0)
    dpo_encoded = [
        (
            encode_sft_example(tok, item["prompt"], item["chosen"]),
            encode_sft_example(tok, item["prompt"], item["rejected"]),
        )
        for item in DPO_PREFERENCE_PAIRS
    ]

    t1 = time.perf_counter()
    dpo_history = []
    model.train()
    for step in range(dpo_steps):
        sub = random.sample(dpo_encoded, min(5, len(dpo_encoded)))
        cx, cy = collate_sft_batch([s[0] for s in sub], pad_id, device)
        rx, ry = collate_sft_batch([s[1] for s in sub], pad_id, device)

        opt_dpo.zero_grad(set_to_none=True)
        dpo_loss, stats = compute_dpo_loss(model, sft_ref, cx, cy, rx, ry, beta=0.1)
        dpo_loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt_dpo.step()
        model.update_moe_biases()
        dpo_history.append(stats)

        if step == 0 or (step + 1) % 15 == 0 or step == dpo_steps - 1:
            print(
                f"  [DPO] step {step+1:2d}/{dpo_steps} | loss={stats['loss']:.4f} | "
                f"margin={stats['margin']:+.3f} | acc={stats['accuracy']*100:.0f}%"
            )

    dpo_sec = round(time.perf_counter() - t1, 2)
    dpo_adapter_path = adapter_dir / "eos_ds_dpo_lora.pt"
    torch.save(extract_lora_state_dict(model), dpo_adapter_path)

    eval_dpo = evaluate_checkpoint(model, sft_ref, tok, device, pad_id, "3_After_DPO")
    print(
        f"  [DPO 完成] {dpo_sec}s | QA={eval_dpo['domain_qa_avg_score']:.3f} | "
        f"偏好胜率={eval_dpo['dpo_preference_win_rate']*100:.1f}% (margin={eval_dpo['dpo_avg_logprob_margin']:+.2f})"
    )

    # =========================================================================
    # Step 4: White-box DeepSeek-R1 GRPO (Group Relative Policy Optimization, Zero Critic!)
    # =========================================================================
    print("\n" + "=" * 72)
    print(f"Step 4：白盒 DeepSeek-R1 GRPO 强化学习对齐 ({grpo_steps} steps, G=4, Zero Critic)")
    print("=" * 72)
    grpo_ref = copy.deepcopy(model).eval()
    for p in grpo_ref.parameters():
        p.requires_grad_(False)

    opt_grpo = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=6e-5, weight_decay=0.0)
    group_size = 4
    kl_beta = 0.08
    clip_eps = 0.2
    t2 = time.perf_counter()
    grpo_history = []

    for step in range(grpo_steps):
        task = GRPO_TASKS[step % len(GRPO_TASKS)]
        prefix_ids = [u_id] + tok.encode(task["prompt"]).ids + [a_id]
        prefix_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=device)

        # 1. Sample G=4 candidate completions from current policy (no Critic!)
        model.eval()
        rollouts_x: list[list[int]] = []
        rollouts_y: list[list[int]] = []
        rewards: list[float] = []
        with torch.no_grad():
            for _ in range(group_size):
                gen = model.generate(
                    prefix_tensor,
                    max_new_tokens=44,
                    temperature=0.85,
                    top_p=0.92,
                    eos_token_id=eos_id,
                )[0].tolist()
                if len(gen) <= len(prefix_ids):
                    gen = prefix_ids + [eos_id]
                reply_txt = tok.decode(gen[len(prefix_ids) :], skip_special_tokens=True)
                rew = grpo_rule_reward(reply_txt, task["required_prefix"], task["keywords"])
                rewards.append(rew)
                # Build causal (x, y) masking prompt tokens with -100
                x_i = gen[:-1]
                y_i = [-100] * (len(prefix_ids) - 1) + gen[len(prefix_ids) :]
                rollouts_x.append(x_i)
                rollouts_y.append(y_i)

        advantages = compute_group_advantages(rewards).to(device)  # [G]
        gx, gy = collate_sft_batch(list(zip(rollouts_x, rollouts_y)), pad_id, device)

        # Compute old & ref log-probs under no_grad
        with torch.no_grad():
            old_lp = _sequence_logprob_sum(model, gx, gy)
            ref_lp = _sequence_logprob_sum(grpo_ref, gx, gy)

        # 2. Policy gradient update (2 inner PPO/GRPO epochs)
        model.train()
        last_loss = 0.0
        for _ in range(2):
            opt_grpo.zero_grad(set_to_none=True)
            new_lp = _sequence_logprob_sum(model, gx, gy)
            # Token-normalized ratio for numerical stability
            resp_lens = (gy != -100).float().sum(dim=-1).clamp(min=1.0)
            log_ratio = ((new_lp - old_lp) / resp_lens).clamp(-5.0, 5.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
            # Unbiased KL estimator approximation: exp(ref - new) - (ref - new) - 1
            kl_diff = ((ref_lp - new_lp) / resp_lens).clamp(-5.0, 5.0)
            kl_pen = (torch.exp(kl_diff) - kl_diff - 1.0).mean()

            grpo_loss = -torch.min(surr1, surr2).mean() + kl_beta * kl_pen
            grpo_loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt_grpo.step()
            model.update_moe_biases()
            last_loss = float(grpo_loss.item())

        mean_rew = round(sum(rewards) / len(rewards), 4)
        grpo_history.append({"step": step + 1, "mean_reward": mean_rew, "rewards": rewards, "loss": round(last_loss, 4)})
        if step == 0 or (step + 1) % 6 == 0 or step == grpo_steps - 1:
            print(f"  [GRPO] step {step+1:2d}/{grpo_steps} | 组平均奖励={mean_rew:.3f} (组内={rewards}) | loss={last_loss:.4f}")

    grpo_sec = round(time.perf_counter() - t2, 2)
    grpo_adapter_path = adapter_dir / "eos_ds_grpo_lora.pt"
    torch.save(extract_lora_state_dict(model), grpo_adapter_path)

    eval_grpo = evaluate_checkpoint(model, grpo_ref, tok, device, pad_id, "4_After_GRPO")
    print(
        f"  [GRPO 完成] {grpo_sec}s | QA={eval_grpo['domain_qa_avg_score']:.3f} | "
        f"偏好胜率={eval_grpo['dpo_preference_win_rate']*100:.1f}% | "
        f"GRPO格式奖励={eval_grpo['grpo_avg_reward']:.3f}"
    )

    # =========================================================================
    # Step 5: Lossless LoRA Merge & Standalone Export Verification
    # =========================================================================
    print("\n" + "=" * 72)
    print("Step 5：LoRA 权重无损合并与独立部署导出校验")
    print("=" * 72)
    model.eval()
    probe_ids = torch.tensor([[u_id] + tok.encode("什么是MLA注意力？").ids + [a_id]], device=device)
    with torch.no_grad():
        logits_before = model(probe_ids)["logits"].float().clone()

    merged_layers = merge_lora_weights(model)
    with torch.no_grad():
        logits_after = model(probe_ids)["logits"].float()
    max_merge_err = float((logits_before - logits_after).abs().max().item())

    export_dir = root / "models" / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    export_path = export_dir / "eos_ds_29m_merged.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, export_path)

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    print(
        f"  已无损合并 {merged_layers} 个 LoRA 层 | 合并前后最大 Logits 误差={max_merge_err:.2e} | "
        f"峰值显存={peak_vram_mb} MiB"
    )
    print(f"  独立导出权重: {export_path}")

    report = {
        "base_checkpoint": str(ckpt_path),
        "peak_vram_mb": peak_vram_mb,
        "loss_mask_check": mask_check,
        "lora_info": lora_info,
        "sft": {
            "steps": sft_steps,
            "sec": sft_sec,
            "train_loss_start": round(sft_losses[0], 4),
            "train_loss_end": round(sft_losses[-1], 4),
            "val_loss": sft_val_loss,
            "adapter_path": str(sft_adapter_path),
        },
        "dpo": {
            "steps": dpo_steps,
            "sec": dpo_sec,
            "start": dpo_history[0],
            "end": dpo_history[-1],
            "adapter_path": str(dpo_adapter_path),
        },
        "grpo": {
            "steps": grpo_steps,
            "sec": grpo_sec,
            "group_size": group_size,
            "mean_reward_first_4": round(sum(h["mean_reward"] for h in grpo_history[:4]) / 4, 3),
            "mean_reward_last_4": round(sum(h["mean_reward"] for h in grpo_history[-4:]) / 4, 3),
            "adapter_path": str(grpo_adapter_path),
        },
        "merge_export": {
            "merged_layers": merged_layers,
            "max_logit_error": max_merge_err,
            "export_path": str(export_path),
        },
        "four_way_eval": [eval_base, eval_sft, eval_dpo, eval_grpo],
    }

    eval_out = root / "outputs" / "eval" / "stage3_ds_eval.json"
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] 阶段 3 四版本对比评测报告已保存: {eval_out}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 DeepSeek Post-Training (LoRA SFT -> DPO -> GRPO -> Merge)")
    parser.add_argument("--sft-steps", type=int, default=240)
    parser.add_argument("--dpo-steps", type=int, default=20)
    parser.add_argument("--grpo-steps", type=int, default=20)
    parser.add_argument("--lora-r", type=int, default=16)
    args = parser.parse_args()

    run_stage3_posttrain(
        sft_steps=args.sft_steps,
        dpo_steps=args.dpo_steps,
        grpo_steps=args.grpo_steps,
        lora_r=args.lora_r,
    )


if __name__ == "__main__":
    main()
