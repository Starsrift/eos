"""LoRA adapter merging and model export utilities."""

from __future__ import annotations

from pathlib import Path

from ai_pipeline.models.base_llm import _require_ai_deps


def merge_and_export_lora(
    base_model_source: str,
    adapter_dir: Path,
    export_dir: Path,
) -> Path:
    """Merge trained LoRA adapter into base weights and save safetensors export."""
    _require_ai_deps()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    export_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model_source, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_source,
        torch_dtype=torch.float16,
        device_map="cpu",  # Merge on CPU RAM to avoid 8GB VRAM OOM
        trust_remote_code=True,
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(export_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(export_dir))
    return export_dir
