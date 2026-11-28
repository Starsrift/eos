"""Base LLM loader and inference wrapper configured for 6GB VRAM (4-bit NF4 / LoRA)."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

from ai_pipeline.config import get_project_root, load_yaml


def _require_ai_deps() -> None:
    missing = []
    for mod in ("torch", "transformers"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise RuntimeError(
            f"缺少模型运行依赖: {', '.join(missing)}。"
            "请先安装 CUDA 版 PyTorch 并执行 `uv sync --extra ai`。"
        )


class BaseLLM:
    """Unified wrapper for local/HuggingFace base language models with optional LoRA adapter."""

    def __init__(self, config_path: Path | None = None) -> None:
        root = get_project_root()
        self.config_path = config_path or (root / "configs" / "base_model.yaml")
        self.config: dict[str, Any] = load_yaml(self.config_path)
        self.model: Any = None
        self.tokenizer: Any = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    @property
    def model_name(self) -> str:
        return str(self.config.get("model", {}).get("name", "Qwen2.5-1.5B-Instruct"))

    @property
    def quantization_label(self) -> str:
        return "4-bit NF4" if self.config.get("quantization", {}).get("load_in_4bit") else "FP16"

    @property
    def model_source(self) -> str:
        model_cfg = self.config.get("model", {})
        local_dir = get_project_root() / model_cfg.get("local_dir", "")
        if local_dir.exists() and any(p.name != ".gitkeep" for p in local_dir.iterdir()):
            return str(local_dir)
        return str(model_cfg.get("repo_id", "Qwen/Qwen2.5-1.5B-Instruct"))

    @staticmethod
    def gpu_allocated_mb() -> float:
        try:
            import torch

            if torch.cuda.is_available():
                return round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
        except Exception:
            pass
        return 0.0

    def load(self, adapter_path: str | Path | None = None) -> dict[str, Any]:
        """Load base LLM using 4-bit quantization when enabled, plus optional PEFT adapter."""
        if self.is_loaded and adapter_path is None:
            return {
                "loaded": True,
                "already_loaded": True,
                "model_name": self.model_name,
                "quantization": self.quantization_label,
                "vram_allocated_mb": self.gpu_allocated_mb(),
            }

        _require_ai_deps()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.perf_counter()
        q_cfg = self.config.get("quantization", {})
        model_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "trust_remote_code": True,
        }

        if q_cfg.get("load_in_4bit", False):
            from transformers import BitsAndBytesConfig

            compute_dtype = (
                torch.bfloat16
                if q_cfg.get("bnb_4bit_compute_dtype") == "bfloat16"
                else torch.float16
            )
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=q_cfg.get("bnb_4bit_quant_type", "nf4"),
                bnb_4bit_use_double_quant=bool(q_cfg.get("bnb_4bit_use_double_quant", True)),
                bnb_4bit_compute_dtype=compute_dtype,
            )
        else:
            model_kwargs["dtype"] = torch.float16

        src = self.model_source
        self.tokenizer = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(src, **model_kwargs)

        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(adapter_path))

        self.model.eval()
        return {
            "loaded": True,
            "already_loaded": False,
            "model_name": self.model_name,
            "quantization": self.quantization_label,
            "load_sec": round(time.perf_counter() - t0, 2),
            "vram_allocated_mb": self.gpu_allocated_mb(),
        }

    def unload(self) -> dict[str, Any]:
        """Unload model from GPU and release CUDA cache."""
        self.model = None
        self.tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        return {
            "loaded": False,
            "vram_allocated_mb": self.gpu_allocated_mb(),
        }

    def chat(
        self,
        prompt: str,
        system_prompt: str = "你是一个简洁、专业、注重底层原理的 AI 工程导师。",
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        use_chat_template: bool = True,
    ) -> dict[str, Any]:
        """Generate a response and return detailed latency/throughput/VRAM telemetry."""
        if not self.is_loaded:
            self.load()

        import torch

        if use_chat_template and hasattr(self.tokenizer, "apply_chat_template"):
            messages = []
            if system_prompt.strip():
                messages.append({"role": "system", "content": system_prompt.strip()})
            messages.append({"role": "user", "content": prompt})
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            mode = "chat_template"
        else:
            text = prompt
            mode = "raw_completion"

        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max(1, min(int(max_new_tokens), 1024)),
                do_sample=temperature > 0.01,
                temperature=max(float(temperature), 1e-5),
                top_p=max(0.05, min(float(top_p), 1.0)),
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        generated_ids = outputs[0][prompt_tokens:]
        generated_tokens = int(generated_ids.shape[-1])
        reply = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        return {
            "reply": reply,
            "mode": mode,
            "model_name": self.model_name,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "elapsed_sec": round(elapsed, 2),
            "tokens_per_sec": round(generated_tokens / max(elapsed, 1e-6), 2),
            "vram_allocated_mb": self.gpu_allocated_mb(),
        }

    def generate(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.7) -> str:
        """Simple text generation convenience wrapper."""
        return self.chat(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )["reply"]
