"""Dataset validation and formatting utilities for Base LLM & Multimodal VLM SFT."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class DatasetReport:
    path: str
    total_records: int
    text_records: int
    multimodal_records: int
    valid_records: int
    errors: list[str]


def validate_sft_dataset(jsonl_path: Path) -> DatasetReport:
    """Validate chat-formatted JSONL dataset for text and multimodal fine-tuning."""
    errors: list[str] = []
    total = 0
    text_count = 0
    vlm_count = 0
    valid = 0

    if not jsonl_path.exists():
        return DatasetReport(
            path=str(jsonl_path),
            total_records=0,
            text_records=0,
            multimodal_records=0,
            valid_records=0,
            errors=[f"文件不存在: {jsonl_path}"],
        )

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            total += 1
            try:
                item: dict[str, Any] = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_no}: JSON 解析失败 ({exc})")
                continue

            messages = item.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                errors.append(f"Line {line_no}: messages 字段缺失或少于 2 轮对话")
                continue

            modality = item.get("modality", "text")
            if modality == "multimodal" or "image" in item:
                vlm_count += 1
            else:
                text_count += 1
            valid += 1

    return DatasetReport(
        path=str(jsonl_path),
        total_records=total,
        text_records=text_count,
        multimodal_records=vlm_count,
        valid_records=valid,
        errors=errors,
    )
