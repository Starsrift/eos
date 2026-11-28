"""Stage 4 RTX 3070 Serving Benchmark: MLA Compressed KV Cache, MTP Speculative, Quantization, RAG & Agent."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from ai_pipeline.config import get_project_root
from ai_pipeline.from_scratch.deepseek_v3 import DeepSeekV3Config, DeepSeekV3Mini
from ai_pipeline.monitor.gpu_monitor import GpuMonitor
from ai_pipeline.serving.mla_engine import (
    forward_with_mla_cache,
    generate_with_mla_cache,
    generate_with_mtp_speculative,
)
from ai_pipeline.serving.rag_agent import EosAgent, LocalKnowledgeRAG


def run_stage4_benchmark() -> dict[str, Any]:
    root = get_project_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 4 Serving Benchmark] 设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    ckpt_path = root / "models" / "exports" / "eos_ds_29m_merged.pt"
    tok_path = root / "outputs" / "from_scratch" / "eos_ds_tokenizer_6400.json"
    tok = Tokenizer.from_file(str(tok_path))
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = DeepSeekV3Config(**state["config"])

    # 1. FP32 vs FP16 model memory comparison
    model_fp32 = DeepSeekV3Mini(cfg).to(device).eval()
    model_fp32.load_state_dict(state["state_dict"])
    fp32_weight_mb = round(sum(p.numel() * p.element_size() for p in model_fp32.parameters()) / (1024 * 1024), 2)

    model = model_fp32.half() if device.type == "cuda" else model_fp32
    fp16_weight_mb = round(sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024), 2)

    # 2. Verify MLA Compressed Cache bit-level equivalence vs uncached full forward
    u_id, a_id, eos_id = tok.token_to_id("<|user|>"), tok.token_to_id("<|assistant|>"), tok.token_to_id("<|eos|>")
    prompt_str = "什么是MLA注意力？"
    prefix_ids = [u_id] + tok.encode(prompt_str).ids + [a_id]
    inp = torch.tensor([prefix_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        full_logits = model(inp)["logits"].float()
        # Prefill first half, decode second half incrementally with MLA cache
        split = len(prefix_ids) // 2
        _, _, cache = forward_with_mla_cache(model, inp[:, :split], cache=None)
        inc_logits, _, cache = forward_with_mla_cache(model, inp[:, split:], cache=cache)
        max_cache_err = float((full_logits[:, split:, :] - inc_logits.float()).abs().max().item())
    print(f"[1. MLA 缓存等价性校验] 增量缓存 vs 全量重算最大 Logits 误差 = {max_cache_err:.2e}")

    # 3. Benchmark: Uncached Greedy vs Compressed MLA KV Cache vs MTP Speculative Decoding
    max_new = 64
    # Warmup
    _ = generate_with_mla_cache(model, inp, max_new_tokens=8, temperature=0.0, eos_token_id=eos_id)

    # 3a. Uncached baseline
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    uncached_out = model.generate(inp, max_new_tokens=max_new, temperature=0.0, eos_token_id=eos_id)
    if device.type == "cuda":
        torch.cuda.synchronize()
    uncached_sec = time.perf_counter() - t0
    uncached_new = int(uncached_out.shape[1] - inp.shape[1])
    uncached_tps = round(uncached_new / max(uncached_sec, 1e-6), 2)

    # 3b. MLA Compressed Cache
    mla_res = generate_with_mla_cache(model, inp, max_new_tokens=max_new, temperature=0.0, eos_token_id=eos_id)

    # 3c. MTP Speculative Decoding (Lossless!)
    mtp_res = generate_with_mtp_speculative(model, inp, max_new_tokens=max_new, eos_token_id=eos_id)

    exact_match_mla = torch.equal(uncached_out, mla_res["full_ids"])
    exact_match_mtp = torch.equal(mla_res["full_ids"], mtp_res["full_ids"])
    mla_speedup = round(mla_res["tokens_per_sec"] / max(uncached_tps, 1e-6), 2)

    print(
        f"[2. 推理速度对比 ({mla_res['new_tokens']} tokens)]\n"
        f"    - 无缓存重算      : {uncached_sec:.4f}s | {uncached_tps:6.2f} tok/s\n"
        f"    - MLA 压缩缓存    : {mla_res['elapsed_sec']:.4f}s | {mla_res['tokens_per_sec']:6.2f} tok/s "
        f"(加速 {mla_speedup}x | Cache={mla_res['mla_cache_bytes']}B vs MHA={mla_res['mha_equiv_bytes']}B, 省 {mla_res['cache_saving_pct']}%)\n"
        f"    - MTP 投机解码    : {mtp_res['elapsed_sec']:.4f}s | {mtp_res['tokens_per_sec']:6.2f} tok/s "
        f"(接受率 {mtp_res['acceptance_rate_pct']}% | {mtp_res['tokens_per_forward']} tok/forward | 前向次数 {mtp_res['forward_calls']} vs {mla_res['forward_calls']})\n"
        f"    - 逐 Token 无损一致: MLA={exact_match_mla}, MTP={exact_match_mtp}"
    )

    # 4. RAG + Agent Live Verification
    rag = LocalKnowledgeRAG(root)
    mon = GpuMonitor(history_max_points=4)
    agent = EosAgent(rag=rag, gpu_snapshot_fn=lambda: mon.snapshot(record_history=False))
    agent_res = agent.plan_and_execute("当前GPU显存还剩多少？MLA注意力省多少显存？顺便算一下 8192 - 1285", enable_rag=True, enable_tools=True)
    mon.close()
    print(
        f"[3. 本地 RAG + Agent 校验] 索引文档块={len(rag.chunks)} | "
        f"触发工具={[t['tool'] for t in agent_res['tool_traces']]} | "
        f"RAG命中={[h['source'] for h in agent_res['rag_hits']]}"
    )

    report = {
        "checkpoint": str(ckpt_path),
        "weights_mb": {"fp32": fp32_weight_mb, "fp16": fp16_weight_mb},
        "mla_cache_equivalence_max_err": max_cache_err,
        "exact_token_match": {"mla_vs_uncached": exact_match_mla, "mtp_vs_mla": exact_match_mtp},
        "decoding_benchmark": {
            "prompt": prompt_str,
            "generated_text": tok.decode(mla_res["generated_ids"][0].tolist(), skip_special_tokens=True),
            "uncached": {"sec": round(uncached_sec, 4), "tok_per_sec": uncached_tps, "new_tokens": uncached_new},
            "mla_compressed_cache": {
                "sec": mla_res["elapsed_sec"],
                "tok_per_sec": mla_res["tokens_per_sec"],
                "speedup_vs_uncached": mla_speedup,
                "forward_calls": mla_res["forward_calls"],
                "mla_cache_bytes": mla_res["mla_cache_bytes"],
                "mha_equiv_bytes": mla_res["mha_equiv_bytes"],
                "cache_saving_pct": mla_res["cache_saving_pct"],
            },
            "mtp_speculative": {
                "sec": mtp_res["elapsed_sec"],
                "tok_per_sec": mtp_res["tokens_per_sec"],
                "forward_calls": mtp_res["forward_calls"],
                "draft_proposed": mtp_res["draft_proposed"],
                "draft_accepted": mtp_res["draft_accepted"],
                "acceptance_rate_pct": mtp_res["acceptance_rate_pct"],
                "tokens_per_forward": mtp_res["tokens_per_forward"],
            },
        },
        "rag_agent_check": {
            "indexed_chunks": len(rag.chunks),
            "triggered_tools": [t["tool"] for t in agent_res["tool_traces"]],
            "tool_traces": agent_res["tool_traces"],
        },
    }

    out_path = root / "outputs" / "eval" / "stage4_serving_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] 阶段 4 推理优化与系统压测报告已保存: {out_path}")
    return report


if __name__ == "__main__":
    run_stage4_benchmark()
