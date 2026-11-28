"""Stage 2 End-to-End From-Scratch Mini-LLM Pre-training & Mini-SFT Runner.

Usage:
    uv run python -m ai_pipeline.from_scratch.pretrain
    uv run python -m ai_pipeline.from_scratch.pretrain --preset mini20m --steps 300 --run-sft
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
from ai_pipeline.from_scratch.model import MiniLLM, MiniLLMConfig
from ai_pipeline.from_scratch.tokenizer_train import ensure_seed_corpus, train_bpe_tokenizer

MINI_SFT_PAIRS = [
    ("什么是RMSNorm？", "RMSNorm通过均方根缩放来稳定深层网络的激活分布，比LayerNorm计算更高效。"),
    ("什么是GQA？", "分组查询注意力GQA让多个查询头共享少量键值头，能大幅压缩推理阶段的KV缓存显存。"),
    ("为什么用QLoRA？", "四比特NF4量化结合LoRA即QLoRA技术，可以在单卡RTX3070上稳定微调十亿级模型。"),
    ("因果掩码有什么作用？", "因果掩码将注意力分数矩阵的上三角设为负无穷，确保模型绝对不能偷看未来的正确答案。"),
    ("多模态模型怎么看图？", "多模态视觉语言模型先用ViT视觉编码器提取图像块特征，再经投影层对齐到语言空间与文本拼接输入。"),
]


def _cosine_lr(step: int, total_steps: int, max_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return max_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(progress, 1.0))))


def _sample_text(model: MiniLLM, tok: Tokenizer, prompt: str, device: torch.device, max_new: int = 48) -> str:
    ids = tok.encode(prompt).ids
    if not ids:
        ids = [tok.token_to_id("<|bos|>") or 1]
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    eos_id = tok.token_to_id("<|eos|>")
    out = model.generate(inp, max_new_tokens=max_new, temperature=0.7, top_p=0.9, eos_token_id=eos_id)
    return tok.decode(out[0].tolist(), skip_special_tokens=True)


def run_from_scratch(
    preset: str = "tiny",
    vocab_size: int = 1024,
    steps: int = 160,
    batch_size: int = 16,
    seq_len: int = 96,
    lr: float = 1.5e-3,
    corpus_path: Path | None = None,
    run_sft: bool = True,
) -> dict[str, Any]:
    root = get_project_root()
    out_dir = root / "outputs" / "from_scratch"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2] 运行设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # 1. Corpus & Custom BPE Tokenizer
    corpus_file = corpus_path or ensure_seed_corpus(root / "data" / "processed" / "stage2_seed_corpus.txt")
    tok_path = out_dir / "tokenizer.json"
    print(f"[Step 1] 从 0 训练自定义 BPE 分词器 (vocab_size={vocab_size}) <- {corpus_file}")
    tok = train_bpe_tokenizer([corpus_file], tok_path, vocab_size=vocab_size)
    actual_vocab = tok.get_vocab_size()
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|eos|>")
    print(f"         完成！实际词表大小={actual_vocab} | 保存至 {tok_path}")

    # Encode full corpus into 1D token stream separated by <|eos|>
    raw_lines = [ln.strip() for ln in corpus_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    stream: list[int] = []
    for ln in raw_lines:
        stream.append(bos_id)
        stream.extend(tok.encode(ln).ids)
        stream.append(eos_id)
    data_tensor = torch.tensor(stream, dtype=torch.long)
    print(f"         语料总 Token 数: {len(data_tensor):,} (样本行: {len(raw_lines)})")

    # 2. Initialize MiniLLM from random weights
    cfg = MiniLLMConfig.preset(preset, vocab_size=actual_vocab)
    cfg.max_seq_len = max(cfg.max_seq_len, seq_len + 64)
    torch.manual_seed(42)
    model = MiniLLM(cfg).to(device)
    n_params = model.count_parameters()
    print(
        f"[Step 2] 随机初始化 MiniLLM ({preset}): "
        f"参数量={n_params:,} ({n_params/1e6:.2f}M) | "
        f"dim={cfg.dim}, layers={cfg.n_layers}, GQA={cfg.n_q_heads}:{cfg.n_kv_heads}"
    )

    test_prompt = "分组查询注意力GQA"
    before_text = _sample_text(model, tok, test_prompt, device, max_new=36)
    print(f"[Step 0 预训练前（纯随机权重）] {before_text!r}")

    # 3. Pre-training loop (AMP FP16 + AdamW + Warmup/Cosine + Grad Clip)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    warmup = max(10, steps // 10)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"\n[Step 3] 开始从 0 预训练 ({steps} steps, batch={batch_size}, seq_len={seq_len}, AMP={use_amp})...")
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    max_start = max(1, len(data_tensor) - seq_len - 2)

    model.train()
    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, lr, warmup)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        starts = torch.randint(0, max_start, (batch_size,))
        batch = torch.stack([data_tensor[s : s + seq_len + 1] for s in starts]).to(device, non_blocking=True)
        x, y = batch[:, :-1], batch[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _, loss = model(x, labels=y)

        assert loss is not None
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step == 0 or (step + 1) % max(1, steps // 8) == 0 or step == steps - 1:
            elapsed = time.perf_counter() - t0
            tok_per_sec = ((step + 1) * batch_size * seq_len) / max(elapsed, 1e-6)
            vram_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
            rec = {
                "step": step + 1,
                "loss": round(float(loss.item()), 4),
                "lr": round(cur_lr, 6),
                "tok_per_sec": round(tok_per_sec, 0),
                "vram_mb": vram_mb,
            }
            history.append(rec)
            print(
                f"  step {rec['step']:4d}/{steps} | loss={rec['loss']:.4f} | "
                f"lr={rec['lr']:.5f} | {rec['tok_per_sec']:.0f} tok/s | VRAM={rec['vram_mb']} MiB"
            )

    pretrain_sec = round(time.perf_counter() - t0, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    )
    after_pretrain_text = _sample_text(model, tok, test_prompt, device, max_new=44)
    print(f"\n[预训练完成] 耗时 {pretrain_sec}s | 峰值显存 {peak_vram_mb} MiB")
    print(f"[预训练后续写] {after_pretrain_text!r}")

    # 4. Optional Mini-SFT with Assistant-only Loss Mask (-100)
    sft_result: dict[str, Any] | None = None
    if run_sft:
        print("\n[Step 4] 轻量 SFT 对话微调（Prompt 标签=-100，仅对 <|assistant|> 回复算 Loss）...")
        u_id = tok.token_to_id("<|user|>")
        a_id = tok.token_to_id("<|assistant|>")
        pad_id = tok.token_to_id("<|pad|>")

        sft_samples: list[tuple[list[int], list[int]]] = []
        for q, a in MINI_SFT_PAIRS:
            prompt_ids = [u_id] + tok.encode(q).ids + [a_id]
            ans_ids = tok.encode(a).ids + [eos_id]
            full = prompt_ids + ans_ids
            # Shift for causal LM: input = full[:-1], target = full[1:]
            x_ids = full[:-1]
            y_ids = [-100] * (len(prompt_ids) - 1) + ans_ids
            sft_samples.append((x_ids, y_ids))

        max_len = max(len(x) for x, _ in sft_samples)
        xs = torch.tensor(
            [x + [pad_id] * (max_len - len(x)) for x, _ in sft_samples],
            dtype=torch.long,
            device=device,
        )
        ys = torch.tensor(
            [y + [-100] * (max_len - len(y)) for _, y in sft_samples],
            dtype=torch.long,
            device=device,
        )

        sft_opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
        model.train()
        sft_losses = []
        for _ in range(60):
            sft_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                _, s_loss = model(xs, labels=ys)
            assert s_loss is not None
            scaler.scale(s_loss).backward()
            scaler.step(sft_opt)
            scaler.update()
            sft_losses.append(round(float(s_loss.item()), 4))

        sft_prompt = "<|user|>什么是GQA？<|assistant|>"
        sft_reply = _sample_text(model, tok, sft_prompt, device, max_new=44)
        print(f"  SFT Loss: {sft_losses[0]} -> {sft_losses[-1]}")
        print(f"  [SFT 对话实测] Q: 什么是GQA？ -> {sft_reply!r}")
        sft_result = {
            "loss_start": sft_losses[0],
            "loss_end": sft_losses[-1],
            "sample_prompt": "什么是GQA？",
            "sample_reply": sft_reply,
        }

    # Save checkpoint & report
    model_name = "Eos-23M" if preset == "mini20m" else f"Eos-{preset}"
    ckpt_path = out_dir / f"{model_name.lower().replace('-', '_')}.pt"
    torch.save({"model_name": model_name, "config": cfg.to_dict(), "state_dict": model.state_dict()}, ckpt_path)

    report = {
        "model_name": model_name,
        "preset": preset,
        "params": n_params,
        "params_m": round(n_params / 1e6, 2),
        "vocab_size": actual_vocab,
        "pretrain_steps": steps,
        "pretrain_sec": pretrain_sec,
        "peak_vram_mb": peak_vram_mb,
        "loss_start": history[0]["loss"],
        "loss_end": history[-1]["loss"],
        "before_pretrain": before_text,
        "after_pretrain": after_pretrain_text,
        "sft": sft_result,
        "history": history,
        "checkpoint": str(ckpt_path),
        "tokenizer": str(tok_path),
    }
    report_path = out_dir / "stage2_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] 模型权重已保存: {ckpt_path}")
    print(f"[Done] 阶段 2 实测报告: {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: From-scratch Mini-LLM Pre-training + Mini-SFT")
    parser.add_argument("--preset", choices=["tiny", "mini20m"], default="tiny")
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--no-sft", action="store_true")
    args = parser.parse_args()

    run_from_scratch(
        preset=args.preset,
        vocab_size=args.vocab_size,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        corpus_path=args.corpus,
        run_sft=not args.no_sft,
    )


if __name__ == "__main__":
    main()
