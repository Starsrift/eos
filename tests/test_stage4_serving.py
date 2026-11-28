"""Unit tests for Stage 4: MLA Compressed KV Cache equivalence, Lossless MTP Speculative, RAG & Agent."""

from __future__ import annotations

import torch

from ai_pipeline.config import get_project_root
from ai_pipeline.from_scratch.deepseek_v3 import DeepSeekV3Config, DeepSeekV3Mini
from ai_pipeline.serving.mla_engine import (
    forward_with_mla_cache,
    generate_with_mla_cache,
    generate_with_mtp_speculative,
)
from ai_pipeline.serving.rag_agent import EosAgent, LocalKnowledgeRAG, safe_calculate


def test_mla_compressed_cache_and_lossless_mtp_speculative() -> None:
    torch.manual_seed(123)
    cfg = DeepSeekV3Config(vocab_size=256, dim=128, n_layers=3, n_heads=4, q_lora_rank=64, kv_lora_rank=32)
    model = DeepSeekV3Mini(cfg).eval()

    x = torch.randint(0, 256, (1, 12))
    with torch.no_grad():
        full_logits = model(x)["logits"]
        # Prefill 7 tokens, then decode 5 tokens with MLA compressed cache
        _, _, cache = forward_with_mla_cache(model, x[:, :7], cache=None)
        inc_logits, _, cache = forward_with_mla_cache(model, x[:, 7:], cache=cache)

    assert float((full_logits[:, 7:, :] - inc_logits).abs().max().item()) < 1e-4
    # Exact compressed byte count: n_layers * seq_len * (kv_lora_rank + qk_rope_head_dim) * 4 bytes (fp32)
    expected_bytes = cfg.n_layers * 12 * (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * 4
    assert cache.total_bytes() == expected_bytes

    # Lossless greedy equivalence: Uncached == MLA Cache == MTP Speculative
    prompt = x[:, :5]
    uncached = model.generate(prompt, max_new_tokens=10, temperature=0.0)
    mla_res = generate_with_mla_cache(model, prompt, max_new_tokens=10, temperature=0.0)
    mtp_res = generate_with_mtp_speculative(model, prompt, max_new_tokens=10)

    assert torch.equal(uncached, mla_res["full_ids"])
    assert torch.equal(mla_res["full_ids"], mtp_res["full_ids"])


def test_local_rag_and_safe_agent_tools() -> None:
    root = get_project_root()
    rag = LocalKnowledgeRAG(root)
    assert len(rag.chunks) > 5
    hits = rag.search("DeepSeek MLA KV Cache 压缩", top_k=2)
    assert len(hits) >= 1

    assert safe_calculate("8192 - 1285") == 6907.0
    assert safe_calculate("(160 / 1536) * 100") > 10.0

    fake_gpu = lambda: {
        "gpus": [
            {
                "name": "RTX 3070",
                "utilization_gpu_pct": 12.0,
                "memory_used_mb": 1500.0,
                "memory_free_mb": 6692.0,
                "memory_total_mb": 8192.0,
                "temperature_c": 40.0,
                "power_draw_w": 30.0,
            }
        ]
    }
    agent = EosAgent(rag=rag, gpu_snapshot_fn=fake_gpu)
    out = agent.plan_and_execute("当前GPU显存多少？算 6144 - 1285，解释 MLA", enable_rag=True, enable_tools=True)
    tools = {t["tool"] for t in out["tool_traces"]}
    assert {"get_gpu_status", "calculate", "search_knowledge_base"}.issubset(tools)
