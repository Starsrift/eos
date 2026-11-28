"""Unit tests for real-corpus memmap builder and Eos-DeepSeek pre-training pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ai_pipeline.from_scratch.corpus_builder import build_memmap_dataset, extract_clean_documents


def test_extract_clean_documents_and_memmap(tmp_path: Path) -> None:
    raw = tmp_path / "raw.jsonl"
    records = [
        {"text": "大语言模型预训练需要高质量去重的中文语料，以及高效的字节级BPE分词器进行切分。" + f"样本编号{i}。"}
        for i in range(40)
    ]
    # Include a duplicate and a short noisy line
    records.append(records[0])
    records.append({"text": "太短"})
    raw.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")

    clean = tmp_path / "clean.txt"
    cinfo = extract_clean_documents(raw, clean, min_chars=20)
    assert cinfo["kept_docs"] == 40

    tok_path = tmp_path / "tok.json"
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    meta_path = tmp_path / "meta.json"
    meta = build_memmap_dataset(
        clean_txt_path=clean,
        tokenizer_path=tok_path,
        train_bin_path=train_bin,
        val_bin_path=val_bin,
        meta_path=meta_path,
        vocab_size=512,
        val_ratio=0.1,
    )
    assert meta["train_tokens"] > 0 and meta["val_tokens"] > 0
    arr = np.memmap(train_bin, dtype=np.uint16, mode="r")
    assert len(arr) == meta["train_tokens"]
