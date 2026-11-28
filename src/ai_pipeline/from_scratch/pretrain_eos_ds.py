"""Real-Corpus From-Scratch Pre-training for Eos-DeepSeek (MLA + DeepSeekMoE + Aux-Loss-Free + MTP).

Production-style single-GPU pre-training loop tuned for RTX 3070 (6GB VRAM budget):
- uint16 memory-mapped Train/Val binary token shards
- Byte-Level BPE vocab_size=6400
- Decoupled AdamW weight decay (no decay on 1D norms/biases)
- Gradient accumulation + AMP FP16 + GradScaler + Warmup/Cosine LR + Grad Clip 1.0
- Aux-Loss-Free dynamic expert bias updates after each optimizer step
- MTP (Multi-Token Prediction, t+1 and t+2)
- Held-out Validation Loss & Perplexity (PPL) tracking + best/latest checkpoint resume
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

from ai_pipeline.config import get_project_root
from ai_pipeline.from_scratch.corpus_builder import (
    build_memmap_dataset,
    download_corpus_slice,
    extract_clean_documents,
)
from ai_pipeline.from_scratch.deepseek_v3 import DeepSeekV3Config, DeepSeekV3Mini


def _cosine_lr(step: int, total_steps: int, max_lr: float, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return max_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _sample_batch(
    memmap: np.memmap, batch_size: int, seq_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_start = len(memmap) - seq_len - 3
    starts = np.random.randint(0, max_start, size=(batch_size,))
    chunk_np = np.stack([memmap[s : s + seq_len + 2].astype(np.int64) for s in starts])
    chunk = torch.from_numpy(chunk_np).to(device, non_blocking=True)
    return chunk[:, :-2], chunk[:, 1:-1], chunk[:, 2:]


@torch.no_grad()
def evaluate_val(
    model: DeepSeekV3Mini,
    val_data: np.memmap,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    eval_batches: int = 20,
) -> dict[str, float]:
    model.eval()
    use_amp = device.type == "cuda"
    main_losses = []
    mtp_losses = []
    for _ in range(eval_batches):
        x, y1, y2 = _sample_batch(val_data, batch_size, seq_len, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(x, labels=y1, mtp_labels=y2)
        main_losses.append(float(out["main_loss"].item()))
        if out["mtp_loss"] is not None:
            mtp_losses.append(float(out["mtp_loss"].item()))
    model.train()

    avg_main = sum(main_losses) / max(len(main_losses), 1)
    avg_mtp = sum(mtp_losses) / max(len(mtp_losses), 1) if mtp_losses else 0.0
    ppl = math.exp(min(avg_main, 20.0))
    return {
        "val_main_loss": round(avg_main, 4),
        "val_mtp_loss": round(avg_mtp, 4),
        "val_ppl": round(ppl, 2),
    }


def _generate_prompt(
    model: DeepSeekV3Mini, tok: Tokenizer, prompt: str, device: torch.device, max_new: int = 48
) -> str:
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|eos|>")
    ids = [bos_id] + tok.encode(prompt).ids
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(inp, max_new_tokens=max_new, temperature=0.75, top_p=0.9, eos_token_id=eos_id)
    return tok.decode(out[0].tolist(), skip_special_tokens=True)


def _build_adamw_groups(model: DeepSeekV3Mini, weight_decay: float) -> list[dict[str, Any]]:
    decay, no_decay = [], []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay.append(param)
        else:
            no_decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def run_eos_ds_pretrain(
    max_mb: float = 30.0,
    vocab_size: int = 6400,
    steps: int = 600,
    micro_batch: int = 16,
    grad_accum: int = 2,
    seq_len: int = 256,
    lr: float = 1.0e-3,
    eval_every: int = 100,
    resume: bool = False,
    raw_jsonl_override: Path | None = None,
) -> dict[str, Any]:
    root = get_project_root()
    data_raw_dir = root / "data" / "raw"
    data_proc_dir = root / "data" / "processed"
    out_dir = root / "outputs" / "from_scratch"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_jsonl = raw_jsonl_override or (data_raw_dir / f"minimind_pretrain_{int(max_mb)}mb.jsonl")
    clean_txt = data_proc_dir / f"eos_ds_corpus_{int(max_mb)}mb.txt"
    tok_path = out_dir / f"eos_ds_tokenizer_{vocab_size}.json"
    train_bin = data_proc_dir / f"eos_ds_train_{vocab_size}.bin"
    val_bin = data_proc_dir / f"eos_ds_val_{vocab_size}.bin"
    meta_path = data_proc_dir / f"eos_ds_meta_{vocab_size}.json"

    # 1. Corpus download, cleaning, BPE-6400 training, and uint16 memmap shards
    if raw_jsonl_override is None:
        download_corpus_slice(raw_jsonl, max_mb=max_mb)
    if not clean_txt.exists():
        cinfo = extract_clean_documents(raw_jsonl, clean_txt)
        print(
            f"[Clean] 清洗去重完成: 保留 {cinfo['kept_docs']:,} 篇文档 "
            f"(共 {cinfo['total_chars']:,} 字符)"
        )
    meta = build_memmap_dataset(
        clean_txt_path=clean_txt,
        tokenizer_path=tok_path,
        train_bin_path=train_bin,
        val_bin_path=val_bin,
        meta_path=meta_path,
        vocab_size=vocab_size,
    )

    tok = Tokenizer.from_file(str(tok_path))
    train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Eos-DeepSeek Pretrain] 运行设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # 2. Build Eos-DeepSeek model (DeepSeek-V3 Native: MLA + DeepSeekMoE + Aux-Loss-Free + MTP)
    cfg = DeepSeekV3Config(
        vocab_size=meta["vocab_size"],
        dim=384,
        n_layers=6,
        n_heads=8,
        q_lora_rank=128,
        kv_lora_rank=64,
        qk_nope_head_dim=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        n_dense_layers=1,
        dense_mlp_dim=1024,
        n_shared_experts=2,
        n_routed_experts=8,
        top_k=2,
        moe_expert_dim=384,
        bias_update_speed=0.002,
        use_mtp=True,
        mtp_loss_weight=0.3,
        max_seq_len=max(256, seq_len + 64),
    )
    torch.manual_seed(42)
    np.random.seed(42)
    model = DeepSeekV3Mini(cfg).to(device)
    pstats = model.parameter_stats()
    kv_cmp = cfg.kv_cache_comparison(gqa_kv_heads=2, dtype_bytes=2)

    optimizer = torch.optim.AdamW(
        _build_adamw_groups(model, weight_decay=0.1),
        lr=lr,
        betas=(0.9, 0.95),
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    latest_ckpt = out_dir / "eos_ds_latest.pt"
    best_ckpt = out_dir / "eos_ds_best.pt"
    report_path = out_dir / "eos_ds_pretrain_report.json"
    start_step = 0
    best_val_loss = float("inf")
    prev_history: list[dict[str, Any]] = []

    if resume and latest_ckpt.exists():
        state = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state.get("step", 0))
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        # Advance RNG seed on resume so continued training draws fresh batches
        torch.manual_seed(42 + start_step)
        np.random.seed(42 + start_step)
        if report_path.exists():
            try:
                prev_history = json.loads(report_path.read_text(encoding="utf-8")).get("history", [])
            except Exception:
                prev_history = []
        print(f"[Resume] 已从断点恢复: step={start_step}, best_val_loss={best_val_loss:.4f} (已切换新随机种子 {42 + start_step})")

    tokens_per_step = micro_batch * grad_accum * seq_len
    print(
        f"[Model] Eos-DeepSeek | 总参数={pstats['total_params_m']}M | "
        f"单 Token 激活={pstats['active_params_m']}M ({pstats['active_ratio_pct']}%) | "
        f"MLA KV={kv_cmp['mla_bytes_per_tok_layer']}B (比 MHA 省 {kv_cmp['mla_vs_mha_saving_pct']}%)"
    )
    print(
        f"[Train Config] steps={start_step}->{start_step + steps} | "
        f"micro_batch={micro_batch} x grad_accum={grad_accum} x seq_len={seq_len} "
        f"= {tokens_per_step:,} tok/step | 总计处理 {tokens_per_step * steps / 1e6:.2f}M tokens"
    )

    sample_prompts = ["人工智能", "中国的首都", "在计算机科学中"]
    before_samples = {p: _generate_prompt(model, tok, p, device, max_new=36) for p in sample_prompts}
    init_val = evaluate_val(model, val_data, micro_batch, seq_len, device, eval_batches=12)
    print(
        f"[Step {start_step} 基线] Val Loss={init_val['val_main_loss']:.4f} | "
        f"Val PPL={init_val['val_ppl']:.1f} (理论随机词表 PPL={meta['vocab_size']})"
    )
    print(f"  随机生成示例: {before_samples['人工智能']!r}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    total_target_steps = start_step + steps
    warmup_steps = max(20, int(total_target_steps * 0.08))
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []

    model.train()
    for step in range(start_step, total_target_steps):
        cur_lr = _cosine_lr(step, total_target_steps, lr, warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        acc_main = 0.0
        acc_mtp = 0.0
        for _ in range(grad_accum):
            x, y1, y2 = _sample_batch(train_data, micro_batch, seq_len, device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(x, labels=y1, mtp_labels=y2)
                loss = out["loss"] / grad_accum
            scaler.scale(loss).backward()
            acc_main += float(out["main_loss"].item()) / grad_accum
            acc_mtp += float(out["mtp_loss"].item()) / grad_accum if out["mtp_loss"] is not None else 0.0

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        # DeepSeek-V3 Aux-Loss-Free dynamic expert bias update
        model.update_moe_biases()

        done_steps = step - start_step + 1
        should_eval = (done_steps == 1) or (done_steps % eval_every == 0) or (step == total_target_steps - 1)
        if should_eval:
            elapsed = time.perf_counter() - t0
            tok_per_sec = (done_steps * tokens_per_step) / max(elapsed, 1e-6)
            vram_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
            val_metrics = evaluate_val(model, val_data, micro_batch, seq_len, device, eval_batches=16)
            moe_load = model.expert_load_summary()

            rec = {
                "step": step + 1,
                "tokens_seen_m": round(((step + 1) * tokens_per_step) / 1e6, 2),
                "train_main_loss": round(acc_main, 4),
                "train_mtp_loss": round(acc_mtp, 4),
                "val_main_loss": val_metrics["val_main_loss"],
                "val_ppl": val_metrics["val_ppl"],
                "lr": round(cur_lr, 6),
                "tok_per_sec": round(tok_per_sec, 0),
                "vram_mb": vram_mb,
                "moe_max_to_mean": moe_load["max_to_mean_ratio"],
            }
            history.append(rec)
            print(
                f"  step {rec['step']:4d}/{total_target_steps} ({rec['tokens_seen_m']:4.2f}M tok) | "
                f"train={rec['train_main_loss']:.4f} (mtp={rec['train_mtp_loss']:.4f}) | "
                f"val={rec['val_main_loss']:.4f} (PPL={rec['val_ppl']:6.1f}) | "
                f"{rec['tok_per_sec']:6.0f} tok/s | MoE={rec['moe_max_to_mean']}x"
            )

            if val_metrics["val_main_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_main_loss"]
                torch.save(
                    {
                        "step": step + 1,
                        "best_val_loss": best_val_loss,
                        "config": cfg.to_dict(),
                        "state_dict": model.state_dict(),
                    },
                    best_ckpt,
                )

    total_sec = round(time.perf_counter() - t0, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    )
    final_load = model.expert_load_summary()

    # Save resumable latest checkpoint
    torch.save(
        {
            "step": total_target_steps,
            "best_val_loss": best_val_loss,
            "config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        latest_ckpt,
    )

    after_samples = {p: _generate_prompt(model, tok, p, device, max_new=48) for p in sample_prompts}
    print(f"\n[预训练完成] 耗时 {total_sec}s | 峰值显存 {peak_vram_mb} MiB | Best Val Loss={best_val_loss:.4f} (PPL={math.exp(min(best_val_loss, 20.0)):.2f})")
    print(f"[8 路由专家均衡] 分布(%)={final_load['distribution_pct']} | max/mean={final_load['max_to_mean_ratio']}x")
    print("[真实中文续写实测]")
    for p, txt in after_samples.items():
        print(f"  Prompt {p!r} -> {txt!r}")

    report = {
        "model_name": "Eos-DeepSeek-RealCorpus",
        "corpus_meta": meta,
        "config": cfg.to_dict(),
        "parameter_stats": pstats,
        "kv_cache_comparison": kv_cmp,
        "steps_completed": total_target_steps,
        "tokens_per_step": tokens_per_step,
        "total_tokens_seen": total_target_steps * tokens_per_step,
        "train_sec": total_sec,
        "peak_vram_mb": peak_vram_mb,
        "init_val": init_val,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_ppl": round(math.exp(min(best_val_loss, 20.0)), 2),
        "expert_load": final_load,
        "before_samples": before_samples,
        "after_samples": after_samples,
        "history": prev_history + history,
        "best_checkpoint": str(best_ckpt),
        "latest_checkpoint": str(latest_ckpt),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] 报告已保存: {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-Corpus From-Scratch Pre-training for Eos-DeepSeek")
    parser.add_argument("--max-mb", type=float, default=30.0, help="Corpus download size in MB (default: 30)")
    parser.add_argument("--vocab-size", type=int, default=6400, help="Custom BPE vocab size (default: 6400)")
    parser.add_argument("--steps", type=int, default=600, help="Optimizer steps to run")
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true", help="Resume from eos_ds_latest.pt")
    args = parser.parse_args()

    run_eos_ds_pretrain(
        max_mb=args.max_mb,
        vocab_size=args.vocab_size,
        steps=args.steps,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        lr=args.lr,
        eval_every=args.eval_every,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
