"""Stage 3: DeepSeek-V3/R1 white-box post-training stack (LoRA SFT, DPO, GRPO, Eval, Merge)."""

from ai_pipeline.posttrain.lora_ds import LoRALinear, inject_lora, merge_lora_weights

__all__ = ["LoRALinear", "inject_lora", "merge_lora_weights"]
