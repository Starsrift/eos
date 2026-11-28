"""Multimodal VLM loader and inference wrapper (text + image) tuned for 8GB VRAM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ai_pipeline.config import get_project_root, load_yaml
from ai_pipeline.models.base_llm import _require_ai_deps


class MultimodalVLM:
    """Unified wrapper for Vision-Language Models (e.g., Qwen2.5-VL-3B-Instruct)."""

    def __init__(self, config_path: Path | None = None) -> None:
        root = get_project_root()
        self.config_path = config_path or (root / "configs" / "multimodal_model.yaml")
        self.config: dict[str, Any] = load_yaml(self.config_path)
        self.model: Any = None
        self.processor: Any = None

    @property
    def model_source(self) -> str:
        model_cfg = self.config.get("model", {})
        local_dir = get_project_root() / model_cfg.get("local_dir", "")
        if local_dir.exists() and any(p.name != ".gitkeep" for p in local_dir.iterdir()):
            return str(local_dir)
        return str(model_cfg.get("repo_id", "Qwen/Qwen2-VL-2B-Instruct"))

    def load(self, adapter_path: str | Path | None = None) -> None:
        """Load multimodal VLM with pixel budget and 4-bit quantization for 8GB VRAM."""
        _require_ai_deps()
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        q_cfg = self.config.get("quantization", {})
        v_cfg = self.config.get("vision", {})

        model_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "trust_remote_code": True,
        }
        if q_cfg.get("load_in_4bit", False):
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=q_cfg.get("bnb_4bit_quant_type", "nf4"),
                bnb_4bit_use_double_quant=bool(q_cfg.get("bnb_4bit_use_double_quant", True)),
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            model_kwargs["torch_dtype"] = torch.float16

        src = self.model_source
        self.processor = AutoProcessor.from_pretrained(
            src,
            min_pixels=v_cfg.get("min_pixels", 200704),
            max_pixels=v_cfg.get("max_pixels", 501760),
            trust_remote_code=True,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(src, **model_kwargs)

        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(adapter_path))

        self.model.eval()

    def generate(
        self,
        prompt: str,
        image_path: str | Path | None = None,
        max_new_tokens: int = 256,
    ) -> str:
        """Run text-only or image+text multimodal generation."""
        if self.model is None or self.processor is None:
            self.load()

        import torch
        from PIL import Image

        content: list[dict[str, Any]] = []
        images = None
        if image_path is not None:
            img = Image.open(image_path).convert("RGB")
            images = [img]
            content.append({"type": "image"})
        content.append({"type": "text", "text": prompt})

        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=images,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)

        trimmed = outputs[0][inputs["input_ids"].shape[-1] :]
        return self.processor.decode(trimmed, skip_special_tokens=True).strip()
