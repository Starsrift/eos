"""Train and benchmark Eos-DeepSeek-Mini (MLA + DeepSeekMoE + Aux-Loss-Free + MTP) on RTX 3070.

Usage:
    uv run python -m ai_pipeline.from_scratch.train_deepseek
    uv run python -m ai_pipeline.from_scratch.train_deepseek --steps 200 --batch-size 16 --seq-len 96
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from ai_pipeline.config import get_project_root
from ai_pipeline.from_scratch.deepseek_v3 import DeepSeekV3Config, DeepSeekV3Mini
from ai_pipeline.from_scratch.pretrain import MINI_SFT_PAIRS
from ai_pipeline.from_scratch.tokenizer_train import ensure_seed_corpus, train_bpe_tokenizer


def _cosine_lr(step: int, total_steps: int, max_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return max_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(progress, 1.0))))


def _sample(model: DeepSeekV3Mini, tok: Tokenizer, prompt: str, device: torch.device, max_new: int = 44) -> str:
    ids = tok.encode(prompt).ids or [tok.token_to_id("<|bos|>") or 1]
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        inp,
        max_new_tokens=max_new,
        temperature=0.7,
        top_p=0.9,
        eos_token_id=tok.token_to_id("<|eos|>"),
    )
    return tok.decode(out[0].tolist(), skip_special_tokens=True)


def run_deepseek_experiment(
    vocab_size: int = 1024,
    steps: int = 180,
    batch_size: int = 16,
    seq_len: int = 96,
    lr: float = 1.8e-3,
    corpus_path: Path | None = None,
) -> dict[str, Any]:
    root = get_project_root()
    out_dir = root / "outputs" / "from_scratch"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DeepSeek-V3 Exp] 运行设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # 1. Reuse or train custom BPE tokenizer
    corpus_file = corpus_path or ensure_seed_corpus(root / "data" / "processed" / "stage2_seed_corpus.txt")
    tok_path = out_dir / "tokenizer.json"
    if tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
    else:
        tok = train_bpe_tokenizer([corpus_file], tok_path, vocab_size=vocab_size)
    actual_vocab = tok.get_vocab_size()
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|eos|>")

    raw_lines = [ln.strip() for ln in corpus_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    stream: list[int] = []
    for ln in raw_lines:
        stream.append(bos_id)
        stream.extend(tok.encode(ln).ids)
        stream.append(eos_id)
    data_tensor = torch.tensor(stream, dtype=torch.long)

    # 2. Initialize Eos-DeepSeek-Mini
    cfg = DeepSeekV3Config(vocab_size=actual_vocab, max_seq_len=max(256, seq_len + 64))
    torch.manual_seed(42)
    model = DeepSeekV3Mini(cfg).to(device)
    pstats = model.parameter_stats()
    kv_cmp = cfg.kv_cache_comparison(gqa_kv_heads=2, dtype_bytes=2)

    print(
        f"[架构总览] Eos-DeepSeek-Mini | 总参数={pstats['total_params_m']}M | "
        f"单 Token 激活参数={pstats['active_params_m']}M ({pstats['active_ratio_pct']}%) | "
        f"MTP={pstats['mtp_params_m']}M"
    )
    print(
        f"[MLA KV Cache 压缩] 每层每 Token: MHA={kv_cmp['mha_bytes_per_tok_layer']}B | "
        f"GQA(8:2)={kv_cmp['gqa_bytes_per_tok_layer']}B | "
        f"MLA={kv_cmp['mla_bytes_per_tok_layer']}B "
        f"(比 MHA 省 {kv_cmp['mla_vs_mha_saving_pct']}% / 比 GQA 省 {kv_cmp['mla_vs_gqa_saving_pct']}%)"
    )

    test_prompt = "分组查询注意力GQA"
    before_text = _sample(model, tok, test_prompt, device, max_new=36)
    print(f"[Step 0 随机权重生成] {before_text!r}")

    # 3. Pre-training with MLA + DeepSeekMoE + Aux-Loss-Free + MTP (predict t+1 & t+2!)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    warmup = max(12, steps // 10)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"\n[预训练启动] steps={steps}, batch={batch_size}, seq_len={seq_len}, MTP_weight={cfg.mtp_loss_weight}...")
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    max_start = max(1, len(data_tensor) - seq_len - 3)

    model.train()
    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # Slice length = seq_len + 2 so we have x (t), y1 (t+1), y2 (t+2 for MTP!)
        starts = torch.randint(0, max_start, (batch_size,))
        chunk = torch.stack([data_tensor[s : s + seq_len + 2] for s in starts]).to(device, non_blocking=True)
        x = chunk[:, :-2]
        y_next1 = chunk[:, 1:-1]
        y_next2 = chunk[:, 2:]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(x, labels=y_next1, mtp_labels=y_next2)
            loss = out["loss"]

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        # DeepSeek-V3 Aux-Loss-Free dynamic expert bias update (zero loss penalty!)
        model.update_moe_biases()

        if step == 0 or (step + 1) % max(1, steps // 9) == 0 or step == steps - 1:
            elapsed = time.perf_counter() - t0
            tok_s = ((step + 1) * batch_size * seq_len) / max(elapsed, 1e-6)
            vram_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
            load_info = model.expert_load_summary()
            rec = {
                "step": step + 1,
                "total_loss": round(float(loss.item()), 4),
                "main_loss": round(float(out["main_loss"].item()), 4),
                "mtp_loss": round(float(out["mtp_loss"].item()), 4),
                "tok_per_sec": round(tok_s, 0),
                "vram_mb": vram_mb,
                "expert_max_to_mean": load_info["max_to_mean_ratio"],
            }
            history.append(rec)
            print(
                f"  step {rec['step']:3d}/{steps} | main={rec['main_loss']:.4f} | "
                f"mtp={rec['mtp_loss']:.4f} | {rec['tok_per_sec']:6.0f} tok/s | "
                f"VRAM={rec['vram_mb']} MiB | MoE均衡比={rec['expert_max_to_mean']}x"
            )

    pretrain_sec = round(time.perf_counter() - t0, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    )
    final_load = model.expert_load_summary()
    after_text = _sample(model, tok, test_prompt, device, max_new=44)

    print(f"\n[预训练完成] 耗时 {pretrain_sec}s | 峰值显存 {peak_vram_mb} MiB")
    print(f"[8 路由专家负载均衡] 各专家分布(%) = {final_load['distribution_pct']} (理想均分 12.5%，max/mean={final_load['max_to_mean_ratio']}x)")
    print(f"[预训练后续写] {after_text!r}")

    # 4. Mini-SFT verification
    u_id, a_id, pad_id = tok.token_to_id("<|user|>"), tok.token_to_id("<|assistant|>"), tok.token_to_id("<|pad|>")
    sft_rows = []
    for q, a in MINI_SFT_PAIRS:
        p_ids = [u_id] + tok.encode(q).ids + [a_id]
        a_ids = tok.encode(a).ids + [eos_id]
        full = p_ids + a_ids
        sft_rows.append((full[:-1], [-100] * (len(p_ids) - 1) + a_ids))

    max_len = max(len(r[0]) for r in sft_rows)
    xs = torch.tensor([r[0] + [pad_id] * (max_len - len(r[0])) for r in sft_rows], device=device)
    ys = torch.tensor([r[1] + [-100] * (max_len - len(r[1])) for r in sft_rows], device=device)

    sft_opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.01)
    model.train()
    sft_losses = []
    for _ in range(60):
        sft_opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            s_out = model(xs, labels=ys)
            s_loss = s_out["loss"]
        scaler.scale(s_loss).backward()
        scaler.step(sft_opt)
        scaler.update()
        model.update_moe_biases()
        sft_losses.append(round(float(s_loss.item()), 4))

    sft_reply = _sample(model, tok, "<|user|>什么是GQA？<|assistant|>", device, max_new=44)
    print(f"[轻量 SFT] Loss {sft_losses[0]} -> {sft_losses[-1]} | 实测回答: {sft_reply!r}")

    ckpt_path = out_dir / "eos_deepseek_v3_mini.pt"
    torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict()}, ckpt_path)

    report = {
        "architecture": "Eos-DeepSeek-V3-Mini (MLA + DeepSeekMoE + Aux-Loss-Free + MTP)",
        "config": cfg.to_dict(),
        "parameter_stats": pstats,
        "kv_cache_comparison": kv_cmp,
        "pretrain_steps": steps,
        "pretrain_sec": pretrain_sec,
        "peak_vram_mb": peak_vram_mb,
        "main_loss_start": history[0]["main_loss"],
        "main_loss_end": history[-1]["main_loss"],
        "mtp_loss_start": history[0]["mtp_loss"],
        "mtp_loss_end": history[-1]["mtp_loss"],
        "expert_load": final_load,
        "before_pretrain": before_text,
        "after_pretrain": after_text,
        "sft": {
            "loss_start": sft_losses[0],
            "loss_end": sft_losses[-1],
            "sample_reply": sft_reply,
        },
        "history": history,
        "checkpoint": str(ckpt_path),
    }
    report_path = out_dir / "deepseek_v3_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] DeepSeek-V3 实验权重: {ckpt_path}")
    print(f"[Done] DeepSeek-V3 实验报告: {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Eos-DeepSeek-V3-Mini on RTX 3070")
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--corpus", type=Path, default=None)
    args = parser.parse_args()

    run_deepseek_experiment(
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        corpus_path=args.corpus,
    )


if __name__ == "__main__":
    main()
