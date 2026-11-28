"""Evaluation runner for Base LLM and Multimodal VLM checkpoints."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


@dataclass
class EvalCase:
    id: str
    prompt: str
    expected_keywords: list[str]
    image_path: str | None = None


@dataclass
class EvalResult:
    case_id: str
    response: str
    matched_keywords: list[str]
    score: float


def run_keyword_eval(
    cases: list[EvalCase],
    infer_fn: Callable[[str, str | None], str],
    output_file: Path | None = None,
) -> dict:
    """Evaluate a model callable on structured prompts and optionally save JSON report."""
    results: list[EvalResult] = []
    for case in cases:
        response = infer_fn(case.prompt, case.image_path)
        matched = [kw for kw in case.expected_keywords if kw.lower() in response.lower()]
        score = round(len(matched) / max(len(case.expected_keywords), 1), 3)
        results.append(
            EvalResult(
                case_id=case.id,
                response=response,
                matched_keywords=matched,
                score=score,
            )
        )

    avg_score = round(sum(r.score for r in results) / max(len(results), 1), 3)
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_cases": len(results),
        "average_score": avg_score,
        "results": [asdict(r) for r in results],
    }

    if output_file is not None:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return report
