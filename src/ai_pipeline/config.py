"""Configuration loading for ai-pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


def get_project_root() -> Path:
    """Resolve the project root directory containing configs/."""
    # src/ai_pipeline/config.py -> parents[2] is project root
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "configs").exists():
        return candidate
    return Path.cwd()


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8080
    gpu_poll_interval_sec: float = 1.0
    history_max_points: int = 120


class PathsConfig(BaseModel):
    data_raw: str = "data/raw"
    data_processed: str = "data/processed"
    models_base: str = "models/base"
    models_multimodal: str = "models/multimodal"
    models_adapters: str = "models/adapters"
    models_exports: str = "models/exports"
    outputs_logs: str = "outputs/logs"
    outputs_eval: str = "outputs/eval"


class VramBudgetConfig(BaseModel):
    total_mb: int = 8192
    max_model_vram_mb: int = 6144
    recommended_max_training_mb: int = 6144
    warning_threshold_pct: int = 75
    critical_threshold_pct: int = 90


class ProjectMeta(BaseModel):
    name: str = "ai-pipeline"
    description: str = "本地 AI 全流程研发与实时 GPU 监控平台"
    hardware_profile: str = "NVIDIA GeForce RTX 3070 (8GB VRAM)"


class PipelineConfig(BaseModel):
    project: ProjectMeta = Field(default_factory=ProjectMeta)
    server: ServerConfig = Field(default_factory=ServerConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    vram_budget: VramBudgetConfig = Field(default_factory=VramBudgetConfig)


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def load_pipeline_config(root: Path | None = None) -> PipelineConfig:
    project_root = root or get_project_root()
    raw = load_yaml(project_root / "configs" / "pipeline.yaml")
    return PipelineConfig.model_validate(raw)


def load_model_configs(root: Path | None = None) -> dict[str, dict[str, Any]]:
    project_root = root or get_project_root()
    return {
        "base": load_yaml(project_root / "configs" / "base_model.yaml"),
        "multimodal": load_yaml(project_root / "configs" / "multimodal_model.yaml"),
    }
