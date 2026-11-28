"""Unified registry for Base LLM and Multimodal VLM with real-time VRAM fit analysis."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from ai_pipeline.config import load_model_configs


def _check_ai_runtime() -> dict[str, bool]:
    return {
        pkg: bool(importlib.util.find_spec(pkg))
        for pkg in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "datasets", "PIL")
    }


class ModelRegistry:
    """Tracks configured base and multimodal models, local weight presence, and VRAM compatibility."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root

    def list_models(
        self,
        total_vram_mb: float = 8192.0,
        free_vram_mb: float | None = None,
    ) -> list[dict[str, Any]]:
        configs = load_model_configs(self.project_root)
        runtime = _check_ai_runtime()
        runtime_ready = runtime["torch"] and runtime["transformers"]
        training_ready = runtime_ready and runtime["peft"] and runtime["accelerate"]

        items: list[dict[str, Any]] = []
        for role_key in ("base", "multimodal"):
            raw = configs.get(role_key, {})
            m = raw.get("model", {})
            if not m:
                continue

            local_rel = m.get("local_dir", "")
            local_path = self.project_root / local_rel if local_rel else None
            local_ready = bool(
                local_path
                and local_path.exists()
                and any(p.name != ".gitkeep" for p in local_path.iterdir())
            )

            adapter_rel = raw.get("training", {}).get("output_dir", "")
            adapter_path = self.project_root / adapter_rel if adapter_rel else None
            adapter_ready = bool(
                adapter_path
                and adapter_path.exists()
                and any(p.name != ".gitkeep" for p in adapter_path.iterdir())
            )

            infer_mb = float(m.get("estimated_vram_inference_mb", 2500))
            qlora_mb = float(m.get("estimated_vram_qlora_mb", 5000))
            budget_mb = min(total_vram_mb, 6144.0)
            available = free_vram_mb if free_vram_mb is not None else total_vram_mb

            items.append(
                {
                    "id": m.get("id", role_key),
                    "role": m.get("role", role_key),
                    "name": m.get("name", role_key),
                    "repo_id": m.get("repo_id", ""),
                    "modality": m.get("modality", "text"),
                    "supported_inputs": m.get("supported_inputs", ["text"]),
                    "local_dir": local_rel,
                    "local_weights_present": local_ready,
                    "adapter_dir": adapter_rel,
                    "adapter_present": adapter_ready,
                    "quantization": "4-bit NF4" if raw.get("quantization", {}).get("load_in_4bit") else "FP16",
                    "lora_rank": raw.get("lora", {}).get("r", 16),
                    "estimated_disk_gb": float(m.get("estimated_disk_gb", 4.0)),
                    "estimated_vram_inference_mb": infer_mb,
                    "estimated_vram_qlora_mb": qlora_mb,
                    "fits_inference_now": available >= infer_mb,
                    "fits_qlora_card": budget_mb >= qlora_mb,
                    "fits_qlora_now": available >= qlora_mb,
                    "runtime_ready": runtime_ready,
                    "training_ready": training_ready,
                }
            )
        return items
