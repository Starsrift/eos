"""FastAPI server providing real-time GPU WebSocket telemetry, live Base LLM chat, and AI pipeline APIs."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ai_pipeline.config import get_project_root, load_pipeline_config
from ai_pipeline.models.base_llm import BaseLLM
from ai_pipeline.models.registry import ModelRegistry
from ai_pipeline.monitor.gpu_monitor import GpuMonitor
from ai_pipeline.pipeline.stages import get_pipeline_overview


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    system_prompt: str = "你是一个简洁、专业、注重底层原理的 AI 工程导师。"
    max_new_tokens: int = Field(default=256, ge=8, le=1024)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    use_chat_template: bool = True


def create_app(project_root: Path | None = None) -> FastAPI:
    root = project_root or get_project_root()
    cfg = load_pipeline_config(root)

    monitor = GpuMonitor(
        history_max_points=cfg.server.history_max_points,
        warning_vram_pct=cfg.vram_budget.warning_threshold_pct,
        critical_vram_pct=cfg.vram_budget.critical_threshold_pct,
        disk_path=str(root.anchor or root),
    )
    registry = ModelRegistry(project_root=root)
    base_llm = BaseLLM(config_path=root / "configs" / "base_model.yaml")
    llm_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        monitor.snapshot(record_history=True)
        try:
            yield
        finally:
            if base_llm.is_loaded:
                base_llm.unload()
            monitor.close()

    app = FastAPI(
        title="AI Pipeline & Real-Time GPU Telemetry Console",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.monitor = monitor
    app.state.registry = registry
    app.state.base_llm = base_llm
    app.state.config = cfg
    app.state.project_root = root

    web_dir = root / "web"
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "project": cfg.project.name,
            "gpu_backend": monitor.backend,
            "base_llm_loaded": base_llm.is_loaded,
        }

    @app.get("/api/gpu")
    async def get_gpu_snapshot() -> dict[str, Any]:
        return monitor.snapshot(record_history=True)

    @app.get("/api/models")
    async def get_models() -> dict[str, Any]:
        snap = monitor.snapshot(record_history=False)
        free_vram_mb = snap["gpus"][0]["memory_free_mb"] if snap["gpus"] else 0.0
        total_vram_mb = (
            snap["gpus"][0]["memory_total_mb"] if snap["gpus"] else float(cfg.vram_budget.total_mb)
        )
        return {
            "gpu_vram_total_mb": total_vram_mb,
            "gpu_vram_free_mb": free_vram_mb,
            "models": registry.list_models(
                total_vram_mb=total_vram_mb,
                free_vram_mb=free_vram_mb,
            ),
        }

    @app.get("/api/pipeline")
    async def get_pipeline() -> dict[str, Any]:
        return get_pipeline_overview(root, cfg)

    # --- Live Base LLM Interactive Chat APIs ---
    @app.get("/api/chat/status")
    async def chat_status() -> dict[str, Any]:
        return {
            "loaded": base_llm.is_loaded,
            "busy": llm_lock.locked(),
            "model_name": base_llm.model_name,
            "quantization": base_llm.quantization_label,
            "vram_allocated_mb": base_llm.gpu_allocated_mb(),
        }

    @app.post("/api/chat/load")
    async def chat_load() -> dict[str, Any]:
        async with llm_lock:
            try:
                return await asyncio.to_thread(base_llm.load)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/chat/unload")
    async def chat_unload() -> dict[str, Any]:
        async with llm_lock:
            return await asyncio.to_thread(base_llm.unload)

    @app.post("/api/chat/generate")
    async def chat_generate(req: ChatRequest) -> dict[str, Any]:
        async with llm_lock:
            try:
                return await asyncio.to_thread(
                    base_llm.chat,
                    req.prompt,
                    req.system_prompt,
                    req.max_new_tokens,
                    req.temperature,
                    req.top_p,
                    req.use_chat_template,
                )
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.websocket("/ws/gpu")
    async def ws_gpu_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        interval = max(0.25, float(cfg.server.gpu_poll_interval_sec))
        try:
            while True:
                payload = monitor.snapshot(record_history=True)
                free_vram_mb = payload["gpus"][0]["memory_free_mb"] if payload["gpus"] else 0.0
                total_vram_mb = (
                    payload["gpus"][0]["memory_total_mb"]
                    if payload["gpus"]
                    else float(cfg.vram_budget.total_mb)
                )
                payload["models"] = registry.list_models(
                    total_vram_mb=total_vram_mb,
                    free_vram_mb=free_vram_mb,
                )
                payload["chat_status"] = {
                    "loaded": base_llm.is_loaded,
                    "busy": llm_lock.locked(),
                    "model_name": base_llm.model_name,
                    "quantization": base_llm.quantization_label,
                    "vram_allocated_mb": base_llm.gpu_allocated_mb(),
                }
                await websocket.send_json(payload)
                await asyncio.sleep(interval)
        except WebSocketDisconnect:
            return
        except Exception:
            return

    return app


app = create_app()


def main() -> None:
    cfg = load_pipeline_config()
    uvicorn.run(
        "ai_pipeline.server:app",
        host=cfg.server.host,
        port=cfg.server.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
