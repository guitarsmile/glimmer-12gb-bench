"""Cells C3 (Document-Grounded QA & Anti-Hallucination Across Output Budgets) and C4 (4-Chart Multimodal Inspection)."""

from __future__ import annotations

import base64
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench.provenance import sha256_file
from bench.runtimes import RunningServer, chat_completion_instrumented
from bench.telemetry import TelemetrySampler
from fixtures.generate_vision_charts import VISION_CASES, ensure_vision_charts


def normalize_typographic_punctuation(text: str) -> str:
    """Normalizes Unicode non-breaking hyphens/dashes and non-breaking spaces before semantic regex grading."""
    out = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", text)
    return re.sub(r"[\u00a0\u202f]", " ", out)


def evaluate_regex_contract(
    answer: str,
    must_match_all: list[str],
    must_not_match: list[str],
) -> tuple[bool, list[str], list[str]]:
    """Evaluates strict boundary-aware positive & negative semantic regex contracts over full answer text."""
    matched: list[str] = []
    failures: list[str] = []
    if not answer or not answer.strip():
        return False, [], ["empty_answer_content"]
    norm_answer = normalize_typographic_punctuation(answer)
    for pat in must_match_all:
        if re.search(pat, norm_answer, flags=re.IGNORECASE | re.DOTALL):
            matched.append(pat)
        else:
            failures.append(f"missing_required_pattern: {pat}")
    for pat in must_not_match:
        if re.search(pat, norm_answer, flags=re.IGNORECASE | re.DOTALL):
            failures.append(f"matched_forbidden_pattern: {pat}")
    return len(failures) == 0, matched, failures


def run_rag_grounding_suite(
    server: RunningServer,
    corpus_path: Path,
    *,
    code_sha256: str,
    window_preflight_ok: bool,
    max_tokens_budgets: list[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Runs 12-case full-context Document-Grounded QA across strict (640) and unconstrained (1536) token budgets."""
    budgets = max_tokens_budgets or [640, 1536]
    corpus_data = json.loads(corpus_path.read_text(encoding="utf-8"))
    docs_block = "\n\n".join(
        f"[{d['doc_id']}] {d['title']}\n{d['text']}" for d in corpus_data["documents"]
    )
    system_prompt = (
        "You are a strict infrastructure auditor answering questions over a provided full-context reference corpus "
        "(no external retrieval stage). Answer ONLY from the provided corpus documents. "
        "Always cite document IDs like `[DOC-02]`. When a newer ACTIVE ADR supersedes an older SUPERSEDED ADR, "
        "report the ACTIVE architecture as current. If a service, ADR, or metric is absent from the corpus, "
        "explicitly state that it is not found in the provided documents and do not invent values or speculate."
    )

    records: list[dict[str, Any]] = []
    suite_telemetry_by_budget: dict[str, Any] = {}

    for budget in budgets:
        sampler = TelemetrySampler(interval_s=0.25, server_pid=server.pid)
        sampler.start()
        try:
            for case in corpus_data["cases"]:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": f"### Reference Corpus\n{docs_block}\n\n### Question\n{case['question']}",
                    },
                ]
                started_utc = datetime.now(timezone.utc).isoformat()
                res = chat_completion_instrumented(server, messages, max_tokens=budget, temperature=0.0)
                completed_utc = datetime.now(timezone.utc).isoformat()
                passed, matched, reasons = evaluate_regex_contract(
                    res["content"], case["must_match_all"], case["must_not_match"]
                )
                records.append(
                    {
                        "run_id": str(uuid.uuid4()),
                        "code_sha256": code_sha256,
                        "started_at_utc": started_utc,
                        "completed_at_utc": completed_utc,
                        "target_id": server.target.target_id,
                        "max_tokens_budget": budget,
                        "case_id": case["case_id"],
                        "category": case["category"],
                        "passed": passed,
                        "matched_patterns": matched,
                        "failure_reasons": reasons,
                        "finish_reason": res["finish_reason"],
                        "ttft_s": res["ttft_s"],
                        "time_to_first_answer_s": res["time_to_first_answer_s"],
                        "decode_wall_s": res["decode_wall_s"],
                        "total_wall_s": res["total_wall_s"],
                        "decode_tok_s": res["decode_tok_s"],
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "reasoning_tokens": res["reasoning_tokens"],
                        "reasoning_token_source": res["reasoning_token_source"],
                        "answer_tokens": res["answer_tokens"],
                        "answer_content": res["content"],
                        "reasoning_content": res["reasoning_content"],
                        "raw_usage": res["raw_usage"],
                        "server_timings": res["server_timings"],
                        "server_placement": server.extra_meta,
                        "window_preflight_ok": window_preflight_ok,
                    }
                )
        finally:
            suite_telemetry_by_budget[str(budget)] = sampler.stop()

    return records, suite_telemetry_by_budget


def run_multimodal_vision_suite(
    server: RunningServer,
    charts_dir: Path,
    *,
    code_sha256: str,
    window_preflight_ok: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ensure_vision_charts(charts_dir)
    records: list[dict[str, Any]] = []
    sampler = TelemetrySampler(interval_s=0.25, server_pid=server.pid)
    sampler.start()
    try:
        for case in VISION_CASES:
            img_path = charts_dir / case["filename"]
            img_bytes = img_path.read_bytes()
            img_sha256 = sha256_file(img_path)
            b64 = base64.b64encode(img_bytes).decode("ascii")
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": case["question"]},
                    ],
                }
            ]
            started_utc = datetime.now(timezone.utc).isoformat()
            res = chat_completion_instrumented(server, messages, max_tokens=1536, temperature=0.0)
            completed_utc = datetime.now(timezone.utc).isoformat()
            passed, matched, reasons = evaluate_regex_contract(
                res["content"], case["must_match_all"], case["must_not_match"]
            )
            records.append(
                {
                    "run_id": str(uuid.uuid4()),
                    "code_sha256": code_sha256,
                    "started_at_utc": started_utc,
                    "completed_at_utc": completed_utc,
                    "target_id": server.target.target_id,
                    "case_id": case["case_id"],
                    "chart_filename": case["filename"],
                    "chart_sha256": img_sha256,
                    "passed": passed,
                    "matched_patterns": matched,
                    "failure_reasons": reasons,
                    "finish_reason": res["finish_reason"],
                    "ttft_s": res["ttft_s"],
                    "time_to_first_answer_s": res["time_to_first_answer_s"],
                    "decode_wall_s": res["decode_wall_s"],
                    "total_wall_s": res["total_wall_s"],
                    "decode_tok_s": res["decode_tok_s"],
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "reasoning_tokens": res["reasoning_tokens"],
                    "reasoning_token_source": res["reasoning_token_source"],
                    "answer_tokens": res["answer_tokens"],
                    "answer_content": res["content"],
                    "reasoning_content": res["reasoning_content"],
                    "raw_usage": res["raw_usage"],
                    "server_timings": res["server_timings"],
                    "server_placement": server.extra_meta,
                    "window_preflight_ok": window_preflight_ok,
                }
            )
    finally:
        hw = sampler.stop()
    return records, hw
