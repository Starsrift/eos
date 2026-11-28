"""Stage 1 Lab: Download and dissect Base LLM (Qwen2.5-1.5B-Instruct) on RTX 3070.

Covers all 5 core Stage-1 learning experiments:
1. Download base weights locally into models/base/Qwen2.5-1.5B-Instruct
2. Tokenizer dissection (Chinese / English / Code compression, special tokens, chat template)
3. Model architecture & parameter breakdown (Embedding, GQA Attention, SwiGLU MLP, Norm)
4. Real RTX 3070 VRAM comparison: FP16 vs 4-bit NF4 + KV Cache growth
5. Hand-written autoregressive decoding from raw logits (Top-5 probs, Temperature, Top-P, KV Cache speed)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

from ai_pipeline.config import get_project_root, load_yaml


def _flush_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _gpu_mem_mb() -> dict[str, float]:
    import torch

    if not torch.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_mb": 0.0}
    torch.cuda.synchronize()
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 1),
        "peak_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
    }


def download_base_model(repo_id: str, local_dir: Path, endpoint: str | None = None) -> Path:
    """Download base LLM weights into local_dir using huggingface_hub snapshot_download."""
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint

    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    # Remove placeholder .gitkeep only in check; keep it for git hygiene
    existing_safetensors = list(local_dir.glob("*.safetensors"))
    if existing_safetensors and (local_dir / "config.json").exists():
        print(f"[Download] 本地权重已存在，跳过下载: {local_dir}")
        return local_dir

    print(f"[Download] 正在下载 {repo_id} -> {local_dir}")
    print(f"[Download] HF_ENDPOINT = {os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        ignore_patterns=["*.gguf", "*.bin", "original/*"],
    )
    total_gb = sum(p.stat().st_size for p in local_dir.rglob("*") if p.is_file()) / (1024**3)
    print(f"[Download] 下载完成！本地占用空间: {total_gb:.2f} GB")
    return local_dir


def exp1_tokenizer(model_dir: Path) -> dict[str, Any]:
    """Experiment 1: Dissect BPE tokenizer, compression ratio, special tokens, and chat template."""
    from transformers import AutoTokenizer

    print("\n" + "=" * 72)
    print("实验 1：Tokenizer 分词器拆解")
    print("=" * 72)

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    samples = {
        "中文": "在单卡 RTX 3070 上学习大模型训练全流程，先把模型拆开看懂。",
        "English": "Learning end-to-end LLM training on a single RTX 3070 GPU.",
        "Python代码": "def rope_rotate(x, cos, sin): return (x * cos) + (rotate_half(x) * sin)",
    }

    sample_stats: dict[str, Any] = {}
    for label, text in samples.items():
        ids = tok.encode(text, add_special_tokens=False)
        pieces = [tok.decode([i]) for i in ids]
        chars_per_tok = round(len(text) / max(len(ids), 1), 2)
        sample_stats[label] = {
            "char_count": len(text),
            "token_count": len(ids),
            "chars_per_token": chars_per_tok,
            "first_8_ids": ids[:8],
            "first_8_pieces": pieces[:8],
        }
        print(
            f"  [{label}] 字符={len(text):2d} | Token={len(ids):2d} | "
            f"平均 {chars_per_tok} 字符/Token"
        )
        print(f"    切分示例: {pieces[:10]}")

    messages = [
        {"role": "system", "content": "你是一个简洁精准的 AI 导师。"},
        {"role": "user", "content": "什么是注意力机制？"},
    ]
    formatted = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    print("\n  [Chat Template 渲染结果]")
    for line in formatted.splitlines():
        print(f"    {line}")

    special_info = {
        "vocab_size": tok.vocab_size,
        "len_tokenizer": len(tok),
        "eos_token": tok.eos_token,
        "eos_token_id": tok.eos_token_id,
        "pad_token": tok.pad_token,
        "pad_token_id": tok.pad_token_id,
    }
    print(f"\n  [词表与特殊 Token] {special_info}")
    return {"special": special_info, "samples": sample_stats}


def _count_params_by_group(model: Any) -> dict[str, Any]:
    groups = {
        "embedding": 0,
        "attention": 0,
        "mlp_swiglu": 0,
        "rmsnorm": 0,
        "lm_head": 0,
        "other": 0,
    }
    total = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        low = name.lower()
        if "embed_tokens" in low:
            groups["embedding"] += n
        elif "self_attn" in low:
            groups["attention"] += n
        elif "mlp" in low:
            groups["mlp_swiglu"] += n
        elif "norm" in low:
            groups["rmsnorm"] += n
        elif "lm_head" in low:
            groups["lm_head"] += n
        else:
            groups["other"] += n

    breakdown = {
        k: {
            "params_m": round(v / 1e6, 2),
            "ratio_pct": round((v / max(total, 1)) * 100.0, 2),
        }
        for k, v in groups.items()
        if v > 0
    }
    return {"total_params_b": round(total / 1e9, 3), "total_params": total, "breakdown": breakdown}


def exp2_and_3_architecture_and_vram(model_dir: Path, run_fp16: bool = True) -> dict[str, Any]:
    """Experiments 2 & 3: Architecture breakdown + FP16 vs 4-bit NF4 VRAM & KV Cache."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print("\n" + "=" * 72)
    print("实验 2 & 3：模型结构剖析 + FP16 vs 4-bit NF4 显存实测")
    print("=" * 72)

    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    arch = {
        "architecture": cfg.architectures[0] if getattr(cfg, "architectures", None) else "unknown",
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads_Q": cfg.num_attention_heads,
        "num_key_value_heads_KV": cfg.num_key_value_heads,
        "gqa_ratio": f"{cfg.num_attention_heads}:{cfg.num_key_value_heads}",
        "head_dim": cfg.hidden_size // cfg.num_attention_heads,
        "intermediate_size_MLP": cfg.intermediate_size,
        "hidden_act": getattr(cfg, "hidden_act", "silu"),
        "vocab_size": cfg.vocab_size,
        "max_position_embeddings": cfg.max_position_embeddings,
        "rope_theta": getattr(cfg, "rope_theta", None),
        "tie_word_embeddings": getattr(cfg, "tie_word_embeddings", None),
    }
    print("  [核心超参数]")
    for k, v in arch.items():
        print(f"    {k:26s}: {v}")

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    result: dict[str, Any] = {"architecture": arch}

    # --- FP16 measurement ---
    if run_fp16:
        _flush_gpu()
        t0 = time.perf_counter()
        model_fp16 = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            torch_dtype=torch.float16,
            device_map="cuda:0",
            trust_remote_code=True,
        )
        load_sec = round(time.perf_counter() - t0, 2)
        fp16_mem = _gpu_mem_mb()
        param_stats = _count_params_by_group(model_fp16)

        print(
            f"\n  [FP16 加载] 耗时 {load_sec}s | "
            f"Allocated={fp16_mem['allocated_mb']} MiB | Peak={fp16_mem['peak_mb']} MiB"
        )
        print(f"  [参数量分布] 总计 {param_stats['total_params_b']}B ({param_stats['total_params']:,})")
        for grp, info in param_stats["breakdown"].items():
            print(f"    - {grp:12s}: {info['params_m']:7.2f}M ({info['ratio_pct']:5.2f}%)")

        result["params"] = param_stats
        result["fp16_vram"] = {**fp16_mem, "load_sec": load_sec}

        del model_fp16
        _flush_gpu()

    # --- 4-bit NF4 measurement ---
    _flush_gpu()
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    t0 = time.perf_counter()
    model_4bit = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        quantization_config=bnb_cfg,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model_4bit.eval()
    load_4bit_sec = round(time.perf_counter() - t0, 2)
    mem_4bit = _gpu_mem_mb()
    print(
        f"\n  [4-bit NF4 加载] 耗时 {load_4bit_sec}s | "
        f"Allocated={mem_4bit['allocated_mb']} MiB | Peak={mem_4bit['peak_mb']} MiB"
    )
    if run_fp16 and "fp16_vram" in result:
        saved = round(result["fp16_vram"]["allocated_mb"] - mem_4bit["allocated_mb"], 1)
        pct = round((saved / max(result["fp16_vram"]["allocated_mb"], 1)) * 100.0, 1)
        print(f"  [量化收益] 相比 FP16 节省显存 {saved} MiB (-{pct}%)")

    result["nf4_4bit_vram"] = {**mem_4bit, "load_sec": load_4bit_sec}

    # --- KV Cache growth experiment ---
    print("\n  [KV Cache 显存增量实验 (4-bit NF4)]")
    kv_results = []
    for seq_len in (128, 512, 1024, 2048):
        torch.cuda.empty_cache()
        base_alloc = torch.cuda.memory_allocated()
        dummy_ids = torch.randint(100, 5000, (1, seq_len), device="cuda")
        with torch.no_grad():
            out = model_4bit(input_ids=dummy_ids, use_cache=True)
            torch.cuda.synchronize()
            after_alloc = torch.cuda.memory_allocated()
            kv_delta_mb = round((after_alloc - base_alloc) / (1024 * 1024), 1)
            # Theoretical FP16 KV cache size: 2 (K+V) * layers * kv_heads * head_dim * seq_len * 2 bytes
            theo_kv_mb = round(
                (2 * cfg.num_hidden_layers * cfg.num_key_value_heads * (cfg.hidden_size // cfg.num_attention_heads) * seq_len * 2)
                / (1024 * 1024),
                2,
            )
            kv_results.append(
                {"seq_len": seq_len, "measured_delta_mb": kv_delta_mb, "theoretical_kv_mb": theo_kv_mb}
            )
            print(
                f"    seq_len={seq_len:4d} -> 理论 KV Cache={theo_kv_mb:6.2f} MiB | "
                f"实测激活+KV增量={kv_delta_mb:6.1f} MiB"
            )
            del out, dummy_ids
    result["kv_cache"] = kv_results

    # --- Experiment 4: Hand-written logits inspection + autoregressive decoding ---
    print("\n" + "=" * 72)
    print("实验 4：手写底层 Logits 推理 + Top-5 概率 + KV Cache 速度对比")
    print("=" * 72)

    prompt = "大语言模型中的注意力机制（Attention）的核心作用是"
    inputs = tok(prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        logits = model_4bit(**inputs).logits  # shape: [1, seq_len, vocab_size]
        next_logits = logits[0, -1, :]
        probs = torch.softmax(next_logits.float(), dim=-1)
        top_probs, top_ids = torch.topk(probs, k=5)

    top5 = [
        {"rank": i + 1, "token_id": int(tid), "token": tok.decode([int(tid)]), "prob": round(float(p), 4)}
        for i, (tid, p) in enumerate(zip(top_ids, top_probs))
    ]
    print(f"  输入前缀: {prompt!r}")
    print(f"  Logits 形状: {tuple(logits.shape)}  (batch=1, seq={logits.shape[1]}, vocab={logits.shape[2]})")
    print("  预测下一个 Token 的 Top-5 概率分布:")
    for item in top5:
        print(f"    #{item['rank']} id={item['token_id']:6d} | prob={item['prob']*100:5.2f}% | {item['token']!r}")

    def manual_decode(use_cache: bool, max_new_tokens: int = 36, temperature: float = 0.7, top_p: float = 0.9) -> dict[str, Any]:
        torch.manual_seed(42)
        gen_ids = inputs["input_ids"].clone()
        past_key_values = None
        t_start = time.perf_counter()

        with torch.no_grad():
            for _ in range(max_new_tokens):
                if use_cache and past_key_values is not None:
                    step_input = gen_ids[:, -1:]
                else:
                    step_input = gen_ids

                out = model_4bit(
                    input_ids=step_input,
                    past_key_values=past_key_values if use_cache else None,
                    use_cache=use_cache,
                )
                if use_cache:
                    past_key_values = out.past_key_values

                step_logits = out.logits[:, -1, :].float() / max(temperature, 1e-5)
                sorted_logits, sorted_indices = torch.sort(step_logits, descending=True)
                cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

                # Top-P (nucleus) filtering
                remove_mask = cum_probs > top_p
                remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                remove_mask[..., 0] = False
                sorted_logits[remove_mask] = float("-inf")

                next_probs = torch.softmax(sorted_logits, dim=-1)
                sampled_idx = torch.multinomial(next_probs, num_samples=1)
                next_token = sorted_indices.gather(-1, sampled_idx)
                gen_ids = torch.cat([gen_ids, next_token], dim=-1)

                if int(next_token.item()) == tok.eos_token_id:
                    break

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t_start
        new_tokens = gen_ids.shape[1] - inputs["input_ids"].shape[1]
        text = tok.decode(gen_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        return {
            "use_cache": use_cache,
            "new_tokens": new_tokens,
            "elapsed_sec": round(elapsed, 3),
            "tokens_per_sec": round(new_tokens / max(elapsed, 1e-6), 2),
            "generated_text": text,
        }

    no_cache_res = manual_decode(use_cache=False, max_new_tokens=36)
    with_cache_res = manual_decode(use_cache=True, max_new_tokens=36)
    speedup = round(with_cache_res["tokens_per_sec"] / max(no_cache_res["tokens_per_sec"], 1e-6), 2)

    print(
        f"\n  [无 KV Cache] {no_cache_res['new_tokens']} tokens | "
        f"{no_cache_res['elapsed_sec']}s | {no_cache_res['tokens_per_sec']} tok/s"
    )
    print(
        f"  [有 KV Cache] {with_cache_res['new_tokens']} tokens | "
        f"{with_cache_res['elapsed_sec']}s | {with_cache_res['tokens_per_sec']} tok/s "
        f"(加速 {speedup}x)"
    )
    print(f"  [手写 Top-P 采样生成] {prompt}{with_cache_res['generated_text']}")

    result["logits_top5"] = top5
    result["manual_decode"] = {
        "without_kv_cache": no_cache_res,
        "with_kv_cache": with_cache_res,
        "kv_cache_speedup": speedup,
    }

    del model_4bit
    _flush_gpu()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Lab: Download and dissect Base LLM")
    parser.add_argument("--download-only", action="store_true", help="Only download model weights")
    parser.add_argument("--skip-fp16", action="store_true", help="Skip FP16 loading comparison")
    parser.add_argument("--endpoint", type=str, default=None, help="Optional HF_ENDPOINT mirror URL")
    args = parser.parse_args()

    root = get_project_root()
    cfg = load_yaml(root / "configs" / "base_model.yaml")
    model_cfg = cfg["model"]
    repo_id = model_cfg["repo_id"]
    local_dir = root / model_cfg["local_dir"]

    download_base_model(repo_id=repo_id, local_dir=local_dir, endpoint=args.endpoint)
    if args.download_only:
        return

    report: dict[str, Any] = {"repo_id": repo_id, "local_dir": str(local_dir)}
    report["tokenizer"] = exp1_tokenizer(local_dir)
    report.update(exp2_and_3_architecture_and_vram(local_dir, run_fp16=not args.skip_fp16))

    out_path = root / "outputs" / "logs" / "stage1_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] 阶段 1 实测报告已保存: {out_path}")


if __name__ == "__main__":
    main()
