"""Real Chinese corpus downloader, BPE-6400 tokenizer trainer, and uint16 memmap builder.

Downloads a configurable slice (default 30MB, scalable up to full 1.24GB) of the open-source
Chinese pre-training corpus from ModelScope, cleans & deduplicates documents, trains a custom
Byte-Level BPE tokenizer (vocab_size=6400), and encodes Train (95%) / Val (5%) into uint16
memory-mapped binary shards for zero-copy GPU pre-training.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from ai_pipeline.from_scratch.tokenizer_train import train_bpe_tokenizer

DEFAULT_MODELSCOPE_CORPUS_URL = (
    "https://modelscope.cn/datasets/gongjy/minimind_dataset/resolve/master/pretrain_t2t_mini.jsonl"
)


def download_corpus_slice(
    raw_jsonl_path: Path,
    url: str = DEFAULT_MODELSCOPE_CORPUS_URL,
    max_mb: float = 30.0,
) -> Path:
    """Stream up to `max_mb` megabytes of a JSONL corpus and trim the trailing partial line."""
    raw_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    target_bytes = int(max_mb * 1024 * 1024)

    if raw_jsonl_path.exists() and raw_jsonl_path.stat().st_size >= int(target_bytes * 0.9):
        mb = raw_jsonl_path.stat().st_size / (1024 * 1024)
        print(f"[Corpus] 本地原始语料已存在 ({mb:.1f} MB)，跳过下载: {raw_jsonl_path}")
        return raw_jsonl_path

    print(f"[Corpus] 正在从 ModelScope 流式拉取 {max_mb:.0f} MB 真实中文预训练语料...")
    t0 = time.perf_counter()
    req = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes=0-{target_bytes - 1}",
            "User-Agent": "Mozilla/5.0",
        },
    )
    buf = bytearray()
    with urllib.request.urlopen(req, timeout=60) as resp:
        while len(buf) < target_bytes:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) >= target_bytes:
                del buf[target_bytes:]
                break

    # Trim after last newline so every JSONL line is complete
    last_nl = buf.rfind(b"\n")
    if last_nl != -1:
        del buf[last_nl + 1 :]

    raw_jsonl_path.write_bytes(bytes(buf))
    dt = time.perf_counter() - t0
    mb_got = len(buf) / (1024 * 1024)
    print(f"[Corpus] 下载完成: {mb_got:.2f} MB，耗时 {dt:.2f}s ({mb_got / max(dt, 1e-6):.1f} MB/s)")
    return raw_jsonl_path


def extract_clean_documents(
    raw_jsonl_path: Path,
    clean_txt_path: Path,
    min_chars: int = 30,
) -> dict[str, Any]:
    """Parse JSONL records (`text` field), deduplicate via MD5, and write clean UTF-8 lines."""
    clean_txt_path.parent.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[bytes] = set()
    kept_docs = 0
    total_lines = 0
    total_chars = 0

    with (
        raw_jsonl_path.open("r", encoding="utf-8", errors="ignore") as fin,
        clean_txt_path.open("w", encoding="utf-8") as fout,
    ):
        for line in fin:
            total_lines += 1
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            text = str(obj.get("text", "")).strip()
            # Strip common MiniMind special wrapper tokens if present
            text = text.replace("<|im_start|>", "").replace("<|im_end|>", "").strip()
            text = " ".join(text.splitlines()).strip()
            if len(text) < min_chars:
                continue

            digest = hashlib.md5(text.encode("utf-8")).digest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)

            fout.write(text + "\n")
            kept_docs += 1
            total_chars += len(text)

    return {
        "total_raw_lines": total_lines,
        "kept_docs": kept_docs,
        "total_chars": total_chars,
        "clean_txt_path": str(clean_txt_path),
    }


def build_memmap_dataset(
    clean_txt_path: Path,
    tokenizer_path: Path,
    train_bin_path: Path,
    val_bin_path: Path,
    meta_path: Path,
    vocab_size: int = 6400,
    val_ratio: float = 0.05,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Train BPE tokenizer (vocab_size=6400) and encode corpus into uint16 train/val memmaps."""
    if (
        not force_rebuild
        and tokenizer_path.exists()
        and train_bin_path.exists()
        and val_bin_path.exists()
        and meta_path.exists()
    ):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("vocab_size") == vocab_size:
            print(f"[Dataset] 已存在可复用的 memmap 数据集与词表 ({meta['total_tokens']:,} tokens)")
            return meta

    t0 = time.perf_counter()
    print(f"[Tokenizer] 正在真实中文语料上从 0 训练 Byte-Level BPE (vocab_size={vocab_size})...")
    tok: Tokenizer = train_bpe_tokenizer(
        corpus_files=[clean_txt_path],
        output_path=tokenizer_path,
        vocab_size=vocab_size,
        min_frequency=2,
    )
    actual_vocab = tok.get_vocab_size()
    assert actual_vocab < 65535, "uint16 memmap requires vocab_size < 65535"
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|eos|>")
    print(f"[Tokenizer] 训练完成 ({time.perf_counter() - t0:.2f}s) | 词表大小={actual_vocab}")

    # Batch-encode lines in chunks for fast Rust tokenizer throughput
    t1 = time.perf_counter()
    all_ids: list[int] = []
    total_chars = 0
    doc_count = 0
    batch_lines: list[str] = []

    def flush_batch(lines: list[str]) -> None:
        nonlocal doc_count
        encs = tok.encode_batch(lines)
        for enc in encs:
            all_ids.append(bos_id)
            all_ids.extend(enc.ids)
            all_ids.append(eos_id)
            doc_count += 1

    with clean_txt_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            total_chars += len(s)
            batch_lines.append(s)
            if len(batch_lines) >= 2048:
                flush_batch(batch_lines)
                batch_lines.clear()
        if batch_lines:
            flush_batch(batch_lines)

    arr = np.array(all_ids, dtype=np.uint16)
    n_total = len(arr)
    n_val = min(max(1, int(n_total * val_ratio)), max(1, n_total // 2))
    n_train = n_total - n_val

    train_bin_path.parent.mkdir(parents=True, exist_ok=True)
    arr[:n_train].tofile(train_bin_path)
    arr[n_train:].tofile(val_bin_path)

    chars_per_token = round(total_chars / max(n_total, 1), 2)
    meta = {
        "vocab_size": actual_vocab,
        "doc_count": doc_count,
        "total_chars": total_chars,
        "total_tokens": n_total,
        "train_tokens": n_train,
        "val_tokens": n_val,
        "chars_per_token": chars_per_token,
        "tokenizer_path": str(tokenizer_path),
        "train_bin": str(train_bin_path),
        "val_bin": str(val_bin_path),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Dataset] 编码完成 ({time.perf_counter() - t1:.2f}s) | "
        f"总计 {n_total:,} tokens (Train={n_train:,} / Val={n_val:,}) | "
        f"压缩率 {chars_per_token} 字符/Token"
    )
    return meta
