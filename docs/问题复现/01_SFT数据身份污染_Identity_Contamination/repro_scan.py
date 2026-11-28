"""Issue 01 minimal reproduction & verification script: SFT Identity Contamination.

Scans `data/raw/minimind_sft_5mb.jsonl` to reproduce the exact raw identity contamination
rate (lines containing third-party creator strings such as `jingyaogong`), then verifies
that `load_sft_pairs()` strips 100% of polluted samples and injects Eos (Starsrift) identity.
"""

from __future__ import annotations

import json
from pathlib import Path

from ai_pipeline.config import get_project_root
from ai_pipeline.posttrain.dataset_sft import (
    IDENTITY_POLLUTION_KEYWORDS,
    load_sft_pairs,
)


def main() -> None:
    root = get_project_root()
    raw_path = root / "data" / "raw" / "minimind_sft_5mb.jsonl"
    if not raw_path.exists():
        print(f"[Skip] 未找到原始 SFT 切片: {raw_path}")
        return

    total = 0
    hits: list[tuple[int, list[str], str, str]] = []
    with raw_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for idx, line in enumerate(fh, 1):
            total += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            convs = obj.get("conversations") or obj.get("messages") or []
            if len(convs) < 2:
                continue
            q = str(convs[0].get("content", "")).strip()
            a = str(convs[1].get("content", "")).strip()
            low = (q + " " + a).lower()
            matched = [kw for kw in IDENTITY_POLLUTION_KEYWORDS if kw in low]
            if matched:
                hits.append((idx, matched, q, a))

    ratio = (len(hits) / max(total, 1)) * 100.0
    print(f"=== [复现] 原始开源 SFT 切片扫描 ({raw_path.name}) ===")
    print(f"总行数: {total} | 命中第三方身份污染: {len(hits)} 条 ({ratio:.1f}%)")
    for line_no, kws, q, a in hits[:3]:
        print(f"  Line {line_no} {kws}: Q={q[:40]!r} -> A={a[:60]!r}")

    cleaned_pairs = load_sft_pairs(raw_path)
    remaining_polluted = sum(
        1
        for q, a in cleaned_pairs
        if any(kw in (q + " " + a).lower() for kw in IDENTITY_POLLUTION_KEYWORDS)
    )
    eos_identity_count = sum(1 for _, a in cleaned_pairs if "Starsrift" in a and "Eos" in a)

    print("\n=== [验证] 经 load_sft_pairs() 清洗与身份注入后 ===")
    print(f"清洗后总训练对: {len(cleaned_pairs)}")
    print(f"残留第三方身份污染: {remaining_polluted} 条")
    print(f"Eos (Starsrift) 原生身份样本: {eos_identity_count} 条")
    assert remaining_polluted == 0, "仍检测到第三方身份污染样本！"
    assert eos_identity_count > 0, "未检测到 Eos 原生身份样本！"
    print("[PASS] 身份污染已 100% 清除，Eos 原生身份校验通过。")


if __name__ == "__main__":
    main()
