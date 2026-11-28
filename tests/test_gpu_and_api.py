"""Automated verification tests for GPU telemetry, configs, AI pipeline, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from ai_pipeline.config import get_project_root, load_pipeline_config
from ai_pipeline.pipeline.data_prep import validate_sft_dataset
from ai_pipeline.pipeline.evaluator import EvalCase, run_keyword_eval
from ai_pipeline.pipeline.trainer import QLoRATrainerPipeline
from ai_pipeline.server import create_app


def test_config_and_dataset_validation() -> None:
    root = get_project_root()
    cfg = load_pipeline_config(root)
    assert cfg.project.name == "ai-pipeline"
    assert cfg.vram_budget.total_mb == 8192

    report = validate_sft_dataset(root / "data" / "sample_sft.jsonl")
    assert report.total_records == 2
    assert report.valid_records == 2
    assert report.text_records == 1
    assert report.multimodal_records == 1
    assert report.errors == []


def test_trainer_dry_run_plan_and_evaluator(tmp_path: Path) -> None:
    base_plan = QLoRATrainerPipeline(target="base").build_plan()
    vlm_plan = QLoRATrainerPipeline(target="multimodal").build_plan()
    assert base_plan["dataset_valid_records"] == 2
    assert base_plan["quantization"]["load_in_4bit"] is True
    assert base_plan["model_name"] == "Qwen2.5-1.5B-Instruct"
    assert vlm_plan["model_name"] == "Qwen2-VL-2B-Instruct"

    out = tmp_path / "eval.json"
    eval_report = run_keyword_eval(
        cases=[EvalCase(id="c1", prompt="test", expected_keywords=["qlora", "8gb"])],
        infer_fn=lambda _p, _img: "使用 QLoRA 可以在 8GB 显存上微调",
        output_file=out,
    )
    assert eval_report["average_score"] == 1.0
    assert out.exists()


def test_fastapi_rest_and_websocket() -> None:
    app = create_app()
    with TestClient(app) as client:
        # Health
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # Dashboard HTML
        home = client.get("/")
        assert home.status_code == 200
        assert "AI Pipeline Console" in home.text

        # Real-time GPU telemetry
        gpu_resp = client.get("/api/gpu")
        assert gpu_resp.status_code == 200
        gpu_data = gpu_resp.json()
        assert gpu_data["gpu_count"] >= 1
        assert gpu_data["gpus"][0]["memory_total_mb"] > 0
        assert "system" in gpu_data

        # Models registry
        models_resp = client.get("/api/models")
        assert models_resp.status_code == 200
        roles = {m["role"] for m in models_resp.json()["models"]}
        assert roles == {"base", "multimodal"}

        # Pipeline overview
        pipe_resp = client.get("/api/pipeline")
        assert pipe_resp.status_code == 200
        assert len(pipe_resp.json()["stages"]) == 5

        # Chat status API
        chat_st = client.get("/api/chat/status")
        assert chat_st.status_code == 200
        assert chat_st.json()["loaded"] is False

        # WebSocket live stream
        with client.websocket_connect("/ws/gpu") as ws:
            msg = ws.receive_json()
            assert msg["gpu_count"] >= 1
            assert len(msg["models"]) == 2
            assert "chat_status" in msg


def test_from_scratch_mini_llm_forward_and_generate() -> None:
    import torch

    from ai_pipeline.from_scratch.model import MiniLLM, MiniLLMConfig

    cfg = MiniLLMConfig.preset("tiny", vocab_size=512)
    model = MiniLLM(cfg)
    assert model.count_parameters() > 1_000_000
    x = torch.randint(0, 512, (2, 16))
    logits, loss = model(x[:, :-1], labels=x[:, 1:])
    assert logits.shape == (2, 15, 512)
    assert loss is not None and float(loss.item()) > 0
    gen = model.generate(x[:1, :4], max_new_tokens=6)
    assert gen.shape == (1, 10)
