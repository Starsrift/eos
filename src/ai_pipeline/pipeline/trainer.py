"""QLoRA / SFT training pipeline for Base LLM & Multimodal VLM (8GB VRAM safe defaults)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ai_pipeline.config import get_project_root, load_yaml
from ai_pipeline.models.base_llm import _require_ai_deps
from ai_pipeline.pipeline.data_prep import validate_sft_dataset


class QLoRATrainerPipeline:
    """Builds and runs a memory-efficient 4-bit QLoRA SFT job for RTX 3070 8GB."""

    def __init__(self, target: str = "base") -> None:
        if target not in ("base", "multimodal"):
            raise ValueError("target 必须为 'base' 或 'multimodal'")
        self.target = target
        self.root = get_project_root()
        cfg_file = "base_model.yaml" if target == "base" else "multimodal_model.yaml"
        self.config: dict[str, Any] = load_yaml(self.root / "configs" / cfg_file)

    def build_plan(self) -> dict[str, Any]:
        """Dry-run validation and training plan summary without loading weights."""
        train_cfg = self.config.get("training", {})
        dataset_path = self.root / train_cfg.get("dataset_path", "data/sample_sft.jsonl")
        report = validate_sft_dataset(dataset_path)
        return {
            "target": self.target,
            "model_name": self.config.get("model", {}).get("name"),
            "repo_id": self.config.get("model", {}).get("repo_id"),
            "quantization": self.config.get("quantization", {}),
            "lora": self.config.get("lora", {}),
            "training": train_cfg,
            "dataset_valid_records": report.valid_records,
            "dataset_errors": report.errors,
        }

    def run(self) -> Path:
        """Execute QLoRA SFT using Transformers + PEFT."""
        _require_ai_deps()
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )

        plan = self.build_plan()
        if plan["dataset_errors"]:
            raise ValueError(f"数据集校验失败: {plan['dataset_errors']}")

        model_cfg = self.config["model"]
        q_cfg = self.config["quantization"]
        lora_cfg = self.config["lora"]
        train_cfg = self.config["training"]

        output_dir = self.root / train_cfg["output_dir"]
        output_dir.mkdir(parents=True, exist_ok=True)

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=bool(q_cfg.get("load_in_4bit", True)),
            bnb_4bit_quant_type=q_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=bool(q_cfg.get("bnb_4bit_use_double_quant", True)),
            bnb_4bit_compute_dtype=torch.float16,
        )

        source = model_cfg["repo_id"]
        tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            source,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)

        peft_config = LoraConfig(
            r=int(lora_cfg.get("r", 16)),
            lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
            lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
            target_modules=list(lora_cfg.get("target_modules", ["q_proj", "v_proj"])),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)

        dataset_path = str(self.root / train_cfg["dataset_path"])
        raw_ds = load_dataset("json", data_files=dataset_path, split="train")
        max_len = int(train_cfg.get("max_seq_length", 1024))

        def tokenize_fn(example: dict[str, Any]) -> dict[str, Any]:
            text = tokenizer.apply_chat_template(example["messages"], tokenize=False)
            return tokenizer(text, truncation=True, max_length=max_len)

        tokenized = raw_ds.map(tokenize_fn, remove_columns=raw_ds.column_names)

        args = TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 1)),
            gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 8)),
            learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
            num_train_epochs=float(train_cfg.get("num_train_epochs", 3)),
            fp16=bool(train_cfg.get("fp16", True)),
            gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
            logging_steps=int(train_cfg.get("logging_steps", 5)),
            save_strategy="epoch",
            report_to="none",
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=tokenized,
            data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        )
        trainer.train()
        model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
        return output_dir
