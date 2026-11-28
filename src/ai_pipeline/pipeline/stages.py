"""Inspection of the 5-stage AI full-lifecycle pipeline status."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from ai_pipeline.config import PipelineConfig
from ai_pipeline.pipeline.data_prep import validate_sft_dataset


def _count_files(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for p in path.rglob("*") if p.is_file() and p.name != ".gitkeep")


def get_pipeline_overview(root: Path, cfg: PipelineConfig) -> dict[str, Any]:
    sample_ds = root / "data" / "sample_sft.jsonl"
    ds_report = validate_sft_dataset(sample_ds)

    deps = {
        pkg: bool(importlib.util.find_spec(pkg))
        for pkg in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "datasets", "PIL")
    }
    base_count = _count_files(root / cfg.paths.models_base)
    vlm_count = _count_files(root / cfg.paths.models_multimodal)
    adapter_count = _count_files(root / cfg.paths.models_adapters)
    eval_count = _count_files(root / cfg.paths.outputs_eval)
    export_count = _count_files(root / cfg.paths.models_exports)

    stages = [
        {
            "step": 1,
            "key": "data_prep",
            "title": "数据准备与校验",
            "status": "ready" if ds_report.valid_records > 0 else "pending",
            "summary": f"示例数据已就绪（{ds_report.valid_records} 条有效样本：文本 {ds_report.text_records} / 多模态 {ds_report.multimodal_records}）",
            "module": "src/ai_pipeline/pipeline/data_prep.py",
        },
        {
            "step": 2,
            "key": "models",
            "title": "基础模型 + 多模态模型底座",
            "status": "ready" if (deps["torch"] and deps["transformers"]) else "needs_deps",
            "summary": (
                f"本地权重文件：Base ({base_count}) / VLM ({vlm_count})"
                if deps["torch"] and deps["transformers"]
                else "配置已就绪（Qwen2.5-1.5B + Qwen2-VL-2B，均 <=6GB），待安装 PyTorch + Transformers"
            ),
            "module": "src/ai_pipeline/models/",
        },
        {
            "step": 3,
            "key": "training",
            "title": "4-bit QLoRA / SFT 微调",
            "status": "completed" if adapter_count > 0 else ("ready" if deps["peft"] else "needs_deps"),
            "summary": (
                f"已产出 {adapter_count} 个 Adapter 文件"
                if adapter_count > 0
                else "已内置 8GB 显存安全参数（NF4 + Grad Checkpoint + Batch=1×8）"
            ),
            "module": "src/ai_pipeline/pipeline/trainer.py",
        },
        {
            "step": 4,
            "key": "evaluation",
            "title": "自动评测与基准对比",
            "status": "completed" if eval_count > 0 else "ready",
            "summary": (
                f"已生成 {eval_count} 份评测报告"
                if eval_count > 0
                else "支持文本与多模态用例评测并导出 JSON 报告"
            ),
            "module": "src/ai_pipeline/pipeline/evaluator.py",
        },
        {
            "step": 5,
            "key": "export",
            "title": "权重合并与量化导出",
            "status": "completed" if export_count > 0 else "ready",
            "summary": (
                f"已导出 {export_count} 个部署产物"
                if export_count > 0
                else "支持 CPU 内存合并 LoRA 权重避免 8GB 显存 OOM"
            ),
            "module": "src/ai_pipeline/pipeline/exporter.py",
        },
    ]

    return {
        "project": cfg.project.model_dump(),
        "dependencies": deps,
        "stages": stages,
    }
