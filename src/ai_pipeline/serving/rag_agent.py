"""Lightweight Local RAG (BM25/char-bigram over Eos docs) + Safe Function-Calling Agent."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable


def _tokenize_mixed(text: str) -> list[str]:
    """Tokenize mixed Chinese + English text into English words + Chinese bigrams."""
    low = text.lower()
    en_words = re.findall(r"[a-z0-9_\-\.]{2,}", low)
    zh_chars = re.findall(r"[\u4e00-\u9fff]", low)
    zh_bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
    return en_words + zh_chars + zh_bigrams


@dataclass
class DocChunk:
    source: str
    title: str
    content: str
    tf: Counter[str]
    length: int


class LocalKnowledgeRAG:
    """Zero-dependency BM25 retriever indexing Eos project documentation (`docs/` & `README.md`)."""

    def __init__(self, project_root: Path) -> None:
        self.root = project_root
        self.chunks: list[DocChunk] = []
        self.df: Counter[str] = Counter()
        self.avgdl: float = 1.0
        self.reindex()

    def reindex(self) -> int:
        self.chunks.clear()
        self.df.clear()
        md_files: list[Path] = []
        if (self.root / "README.md").exists():
            md_files.append(self.root / "README.md")
        docs_dir = self.root / "docs"
        if docs_dir.exists():
            md_files.extend(sorted(docs_dir.rglob("*.md")))

        for path in md_files:
            rel = str(path.relative_to(self.root)).replace("\\", "/")
            text = path.read_text(encoding="utf-8", errors="ignore")
            cur_title = path.stem
            # Split by markdown headings / blank lines into crisp 150-500 char chunks
            sections = re.split(r"\n(?=#{1,3}\s)", text)
            for sec in sections:
                sec = sec.strip()
                if len(sec) < 35:
                    continue
                first_line = sec.splitlines()[0].lstrip("#").strip()
                if first_line:
                    cur_title = first_line[:80]
                snippet = sec[:480]
                toks = _tokenize_mixed(snippet)
                if not toks:
                    continue
                tf = Counter(toks)
                self.chunks.append(
                    DocChunk(
                        source=rel,
                        title=cur_title,
                        content=snippet,
                        tf=tf,
                        length=len(toks),
                    )
                )
                for term in tf:
                    self.df[term] += 1

        if self.chunks:
            self.avgdl = sum(c.length for c in self.chunks) / len(self.chunks)
        return len(self.chunks)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        if not self.chunks:
            return []
        q_toks = _tokenize_mixed(query)
        if not q_toks:
            return []

        n_docs = len(self.chunks)
        k1, b = 1.5, 0.75
        scored: list[tuple[float, DocChunk]] = []

        for chunk in self.chunks:
            score = 0.0
            for term in set(q_toks):
                f = chunk.tf.get(term, 0)
                if f == 0:
                    continue
                df = self.df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = f + k1 * (1.0 - b + b * (chunk.length / max(self.avgdl, 1.0)))
                score += idf * (f * (k1 + 1.0)) / max(denom, 1e-6)
            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {
                "source": c.source,
                "title": c.title,
                "score": round(sc, 2),
                "snippet": c.content[:260].replace("\n", " "),
            }
            for sc, c in scored[:top_k]
        ]


# Safe AST calculator (no eval!)
_SAFE_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def safe_calculate(expr: str) -> float:
    """Safely evaluate basic arithmetic expressions via Python AST."""
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 16:
                raise ValueError("指数过大")
            return float(_SAFE_OPS[type(node.op)](_eval(node.left), right))
        raise ValueError(f"不支持的表达式节点: {type(node).__name__}")

    return round(_eval(tree), 4)


@dataclass
class ToolTrace:
    tool: str
    arguments: dict[str, Any]
    result: Any


class EosAgent:
    """Lightweight tool-calling router combining Live GPU Telemetry, Safe Calculator, and Local RAG."""

    def __init__(
        self,
        rag: LocalKnowledgeRAG,
        gpu_snapshot_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.rag = rag
        self.gpu_snapshot_fn = gpu_snapshot_fn

    def plan_and_execute(
        self,
        query: str,
        enable_rag: bool = True,
        enable_tools: bool = True,
    ) -> dict[str, Any]:
        traces: list[ToolTrace] = []
        context_blocks: list[str] = []

        if enable_tools:
            # 1. Live GPU status tool trigger
            if any(k in query.lower() for k in ("gpu", "显存", "显卡", "温度", "功耗", "vram")) and self.gpu_snapshot_fn:
                snap = self.gpu_snapshot_fn()
                gpus = snap.get("gpus") or []
                if gpus:
                    g = gpus[0]
                    summary = {
                        "gpu": g["name"],
                        "util_pct": g["utilization_gpu_pct"],
                        "vram_used_mb": g["memory_used_mb"],
                        "vram_free_mb": g["memory_free_mb"],
                        "vram_total_mb": g["memory_total_mb"],
                        "temp_c": g["temperature_c"],
                        "power_w": g["power_draw_w"],
                    }
                    traces.append(ToolTrace(tool="get_gpu_status", arguments={}, result=summary))
                    context_blocks.append(
                        f"[实时GPU工具返回] {g['name']} | 利用率 {g['utilization_gpu_pct']}% | "
                        f"显存 {g['memory_used_mb']}/{g['memory_total_mb']} MiB (剩余 {g['memory_free_mb']} MiB) | "
                        f"温度 {g['temperature_c']}°C | 功耗 {g['power_draw_w']}W"
                    )

            # 2. Arithmetic calculator tool trigger
            math_match = re.search(r"([0-9]+(?:\.[0-9]+)?(?:\s*[\+\-\*/]\s*[0-9]+(?:\.[0-9]+)?)+)", query)
            if math_match:
                expr = math_match.group(1)
                try:
                    val = safe_calculate(expr)
                    traces.append(ToolTrace(tool="calculate", arguments={"expr": expr}, result=val))
                    context_blocks.append(f"[计算器工具返回] {expr} = {val}")
                except Exception:
                    pass

        # 3. Local RAG knowledge retrieval
        rag_hits: list[dict[str, Any]] = []
        if enable_rag:
            rag_hits = self.rag.search(query, top_k=2)
            if rag_hits:
                traces.append(
                    ToolTrace(
                        tool="search_knowledge_base",
                        arguments={"query": query, "top_k": 2},
                        result=[{"source": h["source"], "score": h["score"]} for h in rag_hits],
                    )
                )
                for idx, hit in enumerate(rag_hits, start=1):
                    context_blocks.append(f"[知识库#{idx} {hit['source']}] {hit['snippet']}")

        augmented_prompt = query
        if context_blocks:
            augmented_prompt = (
                "以下是系统实时检索/工具返回的参考信息，请结合参考信息准确简洁地回答用户问题：\n"
                + "\n".join(context_blocks)
                + f"\n\n用户问题：{query}"
            )

        return {
            "augmented_prompt": augmented_prompt,
            "tool_traces": [asdict(t) for t in traces],
            "rag_hits": rag_hits,
            "context_summary": "\n".join(context_blocks),
        }
