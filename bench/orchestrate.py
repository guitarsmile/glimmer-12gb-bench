#!/usr/bin/env python3
"""Deterministic orchestrator for glimmer-12gb-bench (Contract v1.1).

Executes Cells C0..C4 with per-window fail-closed isolation checks, 5x5 position-balanced
Latin-square target ordering, strict provenance-verified `--resume`, and unique per-replicate logs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.config import (
    ACTIVE_BENCH_TARGETS,
    CONTRACT_VERSION,
    EVALUATED_TARGETS,
    PINNED_MODELS,
    SEED,
    position_balanced_latin_square,
)
from bench.provenance import (
    compute_code_fingerprint,
    run_preflight_checks,
    verify_model_inventory,
)
from bench.runtimes import start_target_server
from bench.tasks_agentic import run_agentic_suite_for_target
from bench.tasks_rag_vision import run_multimodal_vision_suite, run_rag_grounding_suite
from bench.tasks_speed import (
    run_cell0_admission_and_roofline,
    run_context_needle_sweep_for_target,
    run_speed_workloads_on_server,
)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _validate_resume_envelope(
    existing: dict[str, Any],
    *,
    expected_cell_id: str,
    expected_code_sha: str,
) -> list[dict[str, Any]]:
    """Fail-closed guard preventing `--resume` across mismatched contract versions or edited source code."""
    if not existing:
        return []
    obs_ver = existing.get("contract_version")
    obs_cell = existing.get("cell_id")
    obs_sha = existing.get("code_sha256")
    obs_seed = existing.get("seed")
    if obs_ver != CONTRACT_VERSION or obs_cell != expected_cell_id or obs_sha != expected_code_sha or obs_seed != SEED:
        raise RuntimeError(
            f"FAIL-CLOSED RESUME REJECTED for {expected_cell_id}: existing artifact has "
            f"(version={obs_ver}, cell={obs_cell}, sha={str(obs_sha)[:16]}, seed={obs_seed}) vs current "
            f"(version={CONTRACT_VERSION}, cell={expected_cell_id}, sha={expected_code_sha[:16]}, seed={SEED})"
        )
    sessions = list(existing.get("session_history") or [])
    return sessions


def _envelope(
    cell_id: str,
    initial_preflight: dict[str, Any],
    code_fp: dict[str, Any],
    model_inventory: dict[str, Any],
    session_history: list[dict[str, Any]],
    payload: dict[str, Any],
) -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "cell_id": cell_id,
        "seed": SEED,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_sha256": code_fp["code_sha256"],
        "tracked_file_count": code_fp["tracked_file_count"],
        "tracked_files": code_fp["files"],
        "model_inventory": model_inventory,
        "preflight": initial_preflight,
        "session_history": session_history,
        **payload,
    }


def _require_window_preflight(context_label: str) -> dict[str, Any]:
    pf = run_preflight_checks(require_clean_gpu=True)
    if not pf["ok"]:
        raise RuntimeError(
            f"FAIL-CLOSED WINDOW PREFLIGHT FAILED before {context_label}:\n"
            + "\n".join(f"  - {f}" for f in pf["failures"])
        )
    return pf


def execute_c0(
    results_dir: Path,
    preflight: dict[str, Any],
    code_fp: dict[str, Any],
    inv: dict[str, Any],
) -> None:
    out_file = results_dir / "c0_admission_roofline.json"
    t_start_utc = datetime.now(timezone.utc).isoformat()
    print("[C0] Running Admission, GGUF Header & Analytical Roofline cell...", flush=True)
    payload = run_cell0_admission_and_roofline(results_dir / "logs" / "c0")
    sessions = [{"started_at_utc": t_start_utc, "updated_at_utc": datetime.now(timezone.utc).isoformat(), "resumed": False}]
    atomic_write_json(out_file, _envelope("c0_admission_roofline", preflight, code_fp, inv, sessions, payload))
    print(f"[C0] Saved -> {out_file}", flush=True)


def execute_c1(
    results_dir: Path,
    preflight: dict[str, Any],
    code_fp: dict[str, Any],
    inv: dict[str, Any],
    targets: list[str],
    replicates: int,
    resume: bool,
) -> None:
    out_file = results_dir / "c1_sustained_speed_and_context.json"
    existing: dict[str, Any] = {}
    sessions: list[dict[str, Any]] = []
    if out_file.is_file():
        if not resume:
            print(f"[C1] Overwriting existing {out_file.name} (clean non-resumed run).", flush=True)
        else:
            existing = json.loads(out_file.read_text(encoding="utf-8"))
            sessions = _validate_resume_envelope(
                existing, expected_cell_id="c1_sustained_speed_and_context", expected_code_sha=code_fp["code_sha256"]
            )
            if existing.get("replicates") != replicates or existing.get("targets") != targets:
                raise RuntimeError("FAIL-CLOSED RESUME REJECTED: C1 targets or replicates count changed.")

    session_entry = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "resumed": bool(existing),
    }
    sessions = [*sessions, session_entry]

    speed_runs: list[dict[str, Any]] = list(existing.get("speed_runs", []))
    done_pairs = {(r["target_id"], r["replicate"]) for r in speed_runs}
    placements_by_rep: list[dict[str, Any]] = list(existing.get("server_placements_by_replicate", []))
    needle_runs: list[dict[str, Any]] = list(existing.get("context_needle_runs", []))

    latin_orders = [position_balanced_latin_square(targets, r) for r in range(replicates)]

    for rep in range(replicates):
        order = latin_orders[rep]
        print(f"[C1] Speed replicate {rep + 1}/{replicates} order: {order}", flush=True)
        for pos_idx, tid in enumerate(order):
            if (tid, rep) in done_pairs:
                print(f"  [skip-resumed] {tid} rep={rep}", flush=True)
                continue
            win_pf = _require_window_preflight(f"C1 speed rep={rep} pos={pos_idx} target={tid}")
            print(f"  [run] {tid} rep={rep} pos={pos_idx}...", flush=True)
            srv = start_target_server(
                tid,
                results_dir / "logs" / "c1_speed",
                ctx_size=16384,
                reasoning_effort="low",
                enable_vision=False,
                log_tag=f"rep{rep}_pos{pos_idx}",
            )
            try:
                placements_by_rep.append(
                    {
                        "replicate": rep,
                        "position": pos_idx,
                        "target_id": tid,
                        **srv.extra_meta,
                    }
                )
                recs = run_speed_workloads_on_server(
                    srv,
                    replicate_idx=rep,
                    code_sha256=code_fp["code_sha256"],
                    window_preflight=win_pf,
                )
                speed_runs.extend(recs)
            finally:
                srv.stop()
            session_entry["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            atomic_write_json(
                out_file,
                _envelope(
                    "c1_sustained_speed_and_context",
                    preflight,
                    code_fp,
                    inv,
                    sessions,
                    {
                        "targets": targets,
                        "replicates": replicates,
                        "design": "position_balanced_cyclic_latin_square" if replicates == len(targets) else "cyclic_rotated_replicates",
                        "latin_square_orders": latin_orders,
                        "server_placements_by_replicate": placements_by_rep,
                        "speed_runs": speed_runs,
                        "context_needle_runs": needle_runs,
                    },
                ),
            )
            time.sleep(2.0)

    done_needle_targets = {r["target_id"] for r in needle_runs}
    for tid in targets:
        if tid in done_needle_targets:
            print(f"  [skip-resumed-needle] {tid}", flush=True)
            continue
        print(f"[C1-Needle] Context scaling & SWA-2048 two-needle sweep for {tid}...", flush=True)
        n_recs = run_context_needle_sweep_for_target(
            tid,
            results_dir / "logs" / "c1_needle",
            code_sha256=code_fp["code_sha256"],
            context_depths=[2048, 8192, 16384, 32768],
        )
        needle_runs.extend(n_recs)
        session_entry["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(
            out_file,
            _envelope(
                "c1_sustained_speed_and_context",
                preflight,
                code_fp,
                inv,
                sessions,
                {
                    "targets": targets,
                    "replicates": replicates,
                    "design": "position_balanced_cyclic_latin_square" if replicates == len(targets) else "cyclic_rotated_replicates",
                    "latin_square_orders": latin_orders,
                    "server_placements_by_replicate": placements_by_rep,
                    "speed_runs": speed_runs,
                    "context_needle_runs": needle_runs,
                },
            ),
        )
        time.sleep(2.0)
    print(f"[C1] Completed -> {out_file}", flush=True)


def execute_c2(
    results_dir: Path,
    preflight: dict[str, Any],
    code_fp: dict[str, Any],
    inv: dict[str, Any],
    targets: list[str],
    efforts: list[str],
    resume: bool,
) -> None:
    out_file = results_dir / "c2_agentic_coding.json"
    existing: dict[str, Any] = {}
    sessions: list[dict[str, Any]] = []
    if out_file.is_file() and resume:
        existing = json.loads(out_file.read_text(encoding="utf-8"))
        sessions = _validate_resume_envelope(
            existing, expected_cell_id="c2_agentic_coding", expected_code_sha=code_fp["code_sha256"]
        )
    session_entry = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "resumed": bool(existing)}
    sessions = [*sessions, session_entry]

    runs: list[dict[str, Any]] = list(existing.get("agentic_runs", []))
    placements: dict[str, Any] = dict(existing.get("server_placements", {}))
    done_keys = {(r["target_id"], r["reasoning_effort"]) for r in runs}

    for effort in efforts:
        for tid in targets:
            if (tid, effort) in done_keys:
                print(f"[C2] [skip-resumed] {tid} effort={effort}", flush=True)
                continue
            win_pf = _require_window_preflight(f"C2 agentic target={tid} effort={effort}")
            print(f"[C2] Running 4-task hermetic agentic coding suite: {tid} (effort={effort})...", flush=True)
            srv = start_target_server(
                tid,
                results_dir / "logs" / "c2_agentic",
                ctx_size=32768,
                reasoning_effort=effort,
                enable_vision=False,
                log_tag=f"c2_{effort}",
            )
            try:
                placements[f"{tid}:{effort}"] = srv.extra_meta
                recs = run_agentic_suite_for_target(
                    tid,
                    srv,
                    reasoning_effort=effort,
                    code_sha256=code_fp["code_sha256"],
                    window_preflight_ok=win_pf["ok"],
                )
                runs.extend(recs)
            finally:
                srv.stop()
            session_entry["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            atomic_write_json(
                out_file,
                _envelope(
                    "c2_agentic_coding",
                    preflight,
                    code_fp,
                    inv,
                    sessions,
                    {
                        "targets": targets,
                        "efforts": efforts,
                        "server_placements": placements,
                        "agentic_runs": runs,
                    },
                ),
            )
            time.sleep(2.0)
    print(f"[C2] Completed -> {out_file}", flush=True)


def execute_c3(
    results_dir: Path,
    preflight: dict[str, Any],
    code_fp: dict[str, Any],
    inv: dict[str, Any],
    targets: list[str],
    resume: bool,
) -> None:
    out_file = results_dir / "c3_rag_grounding.json"
    corpus_path = ROOT / "fixtures" / "rag_corpus.json"
    budgets = [640, 1536]
    existing: dict[str, Any] = {}
    sessions: list[dict[str, Any]] = []
    if out_file.is_file() and resume:
        existing = json.loads(out_file.read_text(encoding="utf-8"))
        sessions = _validate_resume_envelope(
            existing, expected_cell_id="c3_rag_grounding", expected_code_sha=code_fp["code_sha256"]
        )
    session_entry = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "resumed": bool(existing)}
    sessions = [*sessions, session_entry]

    runs: list[dict[str, Any]] = list(existing.get("rag_runs", []))
    suite_telemetry: dict[str, Any] = dict(existing.get("suite_telemetry", {}))
    placements: dict[str, Any] = dict(existing.get("server_placements", {}))
    done_targets = {r["target_id"] for r in runs}

    for tid in targets:
        if tid in done_targets:
            print(f"[C3] [skip-resumed] {tid}", flush=True)
            continue
        win_pf = _require_window_preflight(f"C3 document-grounded QA target={tid}")
        print(f"[C3] Running 12-case Document-Grounded QA suite (budgets={budgets}): {tid}...", flush=True)
        srv = start_target_server(
            tid,
            results_dir / "logs" / "c3_rag",
            ctx_size=16384,
            reasoning_effort="low",
            enable_vision=False,
            log_tag="c3_docqa",
        )
        try:
            placements[tid] = srv.extra_meta
            recs, hw_by_budget = run_rag_grounding_suite(
                srv,
                corpus_path,
                code_sha256=code_fp["code_sha256"],
                window_preflight_ok=win_pf["ok"],
                max_tokens_budgets=budgets,
            )
            runs.extend(recs)
            suite_telemetry[tid] = hw_by_budget
        finally:
            srv.stop()
        session_entry["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(
            out_file,
            _envelope(
                "c3_rag_grounding",
                preflight,
                code_fp,
                inv,
                sessions,
                {
                    "workload_type": "full_context_document_grounded_qa_no_retrieval_stage",
                    "targets": targets,
                    "max_tokens_budgets": budgets,
                    "primary_budget": 640,
                    "unconstrained_control_budget": 1536,
                    "server_placements": placements,
                    "suite_telemetry": suite_telemetry,
                    "rag_runs": runs,
                },
            ),
        )
        time.sleep(2.0)
    print(f"[C3] Completed -> {out_file}", flush=True)


def execute_c4(
    results_dir: Path,
    preflight: dict[str, Any],
    code_fp: dict[str, Any],
    inv: dict[str, Any],
    resume: bool,
) -> None:
    """Runs multimodal visual chart inspection across vision-capable targets in llama.cpp & Basalt."""
    out_file = results_dir / "c4_multimodal_vision.json"
    charts_dir = results_dir / "vision_charts"
    vision_targets = ["glimmer15_int4_dflash", "qwen4_q4km_moe", "qwen4_basalt_nvfp4"]
    existing: dict[str, Any] = {}
    sessions: list[dict[str, Any]] = []
    if out_file.is_file() and resume:
        existing = json.loads(out_file.read_text(encoding="utf-8"))
        sessions = _validate_resume_envelope(
            existing, expected_cell_id="c4_multimodal_vision", expected_code_sha=code_fp["code_sha256"]
        )
    session_entry = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "resumed": bool(existing)}
    sessions = [*sessions, session_entry]

    runs: list[dict[str, Any]] = list(existing.get("vision_runs", []))
    suite_telemetry: dict[str, Any] = dict(existing.get("suite_telemetry", {}))
    placements: dict[str, Any] = dict(existing.get("server_placements", {}))
    done_targets = {r["target_id"] for r in runs}

    for tid in vision_targets:
        if tid in done_targets:
            print(f"[C4] [skip-resumed] {tid}", flush=True)
            continue
        spec = EVALUATED_TARGETS[tid]
        if spec.engine == "llamacpp" and not spec.mmproj_artifact:
            continue
        win_pf = _require_window_preflight(f"C4 multimodal vision target={tid}")
        print(f"[C4] Running 4-chart Multimodal Technical Inspection: {tid}...", flush=True)
        srv = start_target_server(
            tid,
            results_dir / "logs" / "c4_vision",
            ctx_size=16384,
            reasoning_effort="low",
            enable_vision=True,
            log_tag="c4_vision",
        )
        try:
            placements[tid] = srv.extra_meta
            recs, hw = run_multimodal_vision_suite(
                srv,
                charts_dir,
                code_sha256=code_fp["code_sha256"],
                window_preflight_ok=win_pf["ok"],
            )
            runs.extend(recs)
            suite_telemetry[tid] = hw
        finally:
            srv.stop()
        session_entry["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(
            out_file,
            _envelope(
                "c4_multimodal_vision",
                preflight,
                code_fp,
                inv,
                sessions,
                {
                    "targets": vision_targets,
                    "server_placements": placements,
                    "suite_telemetry": suite_telemetry,
                    "vision_runs": runs,
                },
            ),
        )
        time.sleep(2.0)
    print(f"[C4] Completed -> {out_file}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Orchestrate glimmer-12gb-bench Contract v1.1.")
    ap.add_argument("--cell", choices=["all", "c0", "c1", "c2", "c3", "c4"], default="all")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--replicates", type=int, default=5, help="5x5 position-balanced Latin-square replicates for C1.")
    ap.add_argument("--targets", nargs="*", default=ACTIVE_BENCH_TARGETS)
    ap.add_argument("--efforts", nargs="*", default=["low"], help="Reasoning effort levels for C2.")
    ap.add_argument("--resume", action="store_true", help="Resume only if existing JSON matches current code_sha256.")
    ap.add_argument("--verify-hashes", action="store_true", help="Re-hash all model & runtime archives before running.")
    args = ap.parse_args()

    live_c0_probe_possible = PINNED_MODELS["glimmer15_basalt_nvfp4"]["local_path"].is_file()
    need_gpu_gate = (args.cell != "c0") or live_c0_probe_possible
    preflight = run_preflight_checks(require_clean_gpu=need_gpu_gate)
    if not preflight["ok"]:
        raise SystemExit("PREFLIGHT FAILED:\n" + "\n".join(f"  - {f}" for f in preflight["failures"]))

    inv = verify_model_inventory(verify_hashes=args.verify_hashes)
    if not inv["ok"]:
        raise SystemExit(f"MODEL INVENTORY INCOMPLETE: missing {inv['missing_or_invalid']}")

    code_fp = compute_code_fingerprint(ROOT)
    print(f"[provenance] contract={CONTRACT_VERSION} code_sha256={code_fp['code_sha256']} ({code_fp['tracked_file_count']} files)")

    if args.cell in ("all", "c0"):
        execute_c0(args.results_dir, preflight, code_fp, inv)
    if args.cell in ("all", "c1"):
        execute_c1(args.results_dir, preflight, code_fp, inv, args.targets, args.replicates, args.resume)
    if args.cell in ("all", "c2"):
        execute_c2(args.results_dir, preflight, code_fp, inv, args.targets, args.efforts, args.resume)
    if args.cell in ("all", "c3"):
        execute_c3(args.results_dir, preflight, code_fp, inv, args.targets, args.resume)
    if args.cell in ("all", "c4"):
        execute_c4(args.results_dir, preflight, code_fp, inv, args.resume)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
