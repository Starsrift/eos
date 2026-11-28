"""FastAPI server providing real-time GPU WebSocket telemetry, dual-engine LLM chat (Eos-DeepSeek-29M + Qwen2.5-1.5B), RAG & Agent APIs."""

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
from ai_pipeline.serving.mla_engine import EosDeepSeekEngine
from ai_pipeline.serving.rag_agent import EosAgent, LocalKnowledgeRAG


class ModelSelectRequest(BaseModel):
    engine: str = Field(default="eos_deepseek", pattern="^(eos_deepseek|qwen_base)$")


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    engine: str = Field(default="eos_deepseek", pattern="^(eos_deepseek|qwen_base)$")
    system_prompt: str = "你是一个简洁、专业、注重底层原理的 AI 工程导师。"
    max_new_tokens: int = Field(default=160, ge=8, le=1024)
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    use_chat_template: bool = True
    enable_rag: bool = False
    enable_tools: bool = False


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
    eos_engine = EosDeepSeekEngine(project_root=root)
    rag = LocalKnowledgeRAG(project_root=root)
    agent = EosAgent(rag=rag, gpu_snapshot_fn=lambda: monitor.snapshot(record_history=False))
    llm_lock = asyncio.Lock()

    def _chat_status_dict() -> dict[str, Any]:
        active = "eos_deepseek" if eos_engine.is_loaded else ("qwen_base" if base_llm.is_loaded else None)
        return {
            "loaded": eos_engine.is_loaded or base_llm.is_loaded,
            "active_engine": active,
            "busy": llm_lock.locked(),
            "model_name": (
                eos_engine.model_name
                if eos_engine.is_loaded
                else (base_llm.model_name if base_llm.is_loaded else eos_engine.model_name)
            ),
            "quantization": (
                "FP16 (MLA Cache)"
                if eos_engine.is_loaded
                else (base_llm.quantization_label if base_llm.is_loaded else "FP16 / 4-bit NF4")
            ),
            "vram_allocated_mb": base_llm.gpu_allocated_mb(),
            "engines": {
                "eos_deepseek": {"available": eos_engine.is_available, "loaded": eos_engine.is_loaded},
                "qwen_base": {"available": True, "loaded": base_llm.is_loaded},
            },
            "rag_chunks": len(rag.chunks),
        }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        monitor.snapshot(record_history=True)
        try:
            yield
        finally:
            if eos_engine.is_loaded:
                eos_engine.unload()
            if base_llm.is_loaded:
                base_llm.unload()
            monitor.close()

    app = FastAPI(
        title="Eos · DeepSeek-V3 Native AI Pipeline & Real-Time GPU Console",
        version="0.4.0",
        lifespan=lifespan,
    )
    app.state.monitor = monitor
    app.state.registry = registry
    app.state.base_llm = base_llm
    app.state.eos_engine = eos_engine
    app.state.rag = rag
    app.state.agent = agent
    app.state.config = cfg
    app.state.project_root = root

    web_dir = root / "web"
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(
            web_dir / "index.html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "project": cfg.project.name,
            "gpu_backend": monitor.backend,
            "base_llm_loaded": base_llm.is_loaded,
            "eos_deepseek_loaded": eos_engine.is_loaded,
            "rag_chunks": len(rag.chunks),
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

    # --- Live Dual-Engine Chat + RAG + Agent APIs ---
    @app.get("/api/chat/status")
    async def chat_status() -> dict[str, Any]:
        return _chat_status_dict()

    @app.post("/api/chat/load")
    async def chat_load(req: ModelSelectRequest | None = None) -> dict[str, Any]:
        engine = req.engine if req is not None else "eos_deepseek"
        async with llm_lock:
            try:
                if engine == "eos_deepseek":
                    if base_llm.is_loaded:
                        await asyncio.to_thread(base_llm.unload)
                    return await asyncio.to_thread(eos_engine.load)
                if eos_engine.is_loaded:
                    await asyncio.to_thread(eos_engine.unload)
                return await asyncio.to_thread(base_llm.load)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/chat/unload")
    async def chat_unload() -> dict[str, Any]:
        async with llm_lock:
            if eos_engine.is_loaded:
                await asyncio.to_thread(eos_engine.unload)
            if base_llm.is_loaded:
                await asyncio.to_thread(base_llm.unload)
            return {"loaded": False, "vram_allocated_mb": base_llm.gpu_allocated_mb()}

    @app.post("/api/chat/generate")
    async def chat_generate(req: ChatRequest) -> dict[str, Any]:
        async with llm_lock:
            try:
                tool_info: dict[str, Any] = {"tool_traces": [], "rag_hits": [], "augmented_prompt": req.prompt}
                if req.enable_rag or req.enable_tools:
                    tool_info = await asyncio.to_thread(
                        agent.plan_and_execute,
                        req.prompt,
                        req.enable_rag,
                        req.enable_tools,
                    )

                if req.engine == "eos_deepseek":
                    if base_llm.is_loaded:
                        await asyncio.to_thread(base_llm.unload)
                    # Keep prompt concise for 29M self-trained model; attach RAG/tool traces cleanly alongside reply
                    res = await asyncio.to_thread(
                        eos_engine.chat,
                        req.prompt,
                        req.max_new_tokens,
                        req.temperature,
                        req.top_p,
                        req.use_chat_template,
                    )
                else:
                    if eos_engine.is_loaded:
                        await asyncio.to_thread(eos_engine.unload)
                    res = await asyncio.to_thread(
                        base_llm.chat,
                        tool_info["augmented_prompt"],
                        req.system_prompt,
                        req.max_new_tokens,
                        req.temperature,
                        req.top_p,
                        req.use_chat_template,
                    )

                res["tool_traces"] = tool_info["tool_traces"]
                res["rag_hits"] = tool_info["rag_hits"]
                return res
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
                payload["chat_status"] = _chat_status_dict()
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
