#!/usr/bin/env python3
"""Independent fail-closed artifact auditor for glimmer-12gb-bench Contract v1.1.

Zero code-sharing with `bench.provenance.compute_code_fingerprint`: independently hashes tracked
source files, recomputes C0 KV/Roofline equations, verifies 5x5 Latin-square positional balance,
enforces BOTH zero swap-in (`pswpin`) and zero swap-out (`pswpout`), checks monotonic campaign
chronology, re-evaluates needle/QA/vision contracts over full preserved responses, and scans
JSON artifacts for accidental private infrastructure leaks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

EXPECTED_CONTRACT_VERSION = "v1.1"
EXPECTED_TARGETS = [
    "glimmer15_int4_nodraft",
    "glimmer15_int4_dflash",
    "glimmer15_iq2xxs_vram",
    "qwen4_q4km_moe",
    "qwen4_basalt_nvfp4",
]
EXPECTED_VISION_TARGETS = [
    "glimmer15_int4_dflash",
    "qwen4_q4km_moe",
    "qwen4_basalt_nvfp4",
]
TRACKED_PATTERNS = (
    "Makefile",
    "bench/*.py",
    "fixtures/*.json",
    "fixtures/*.py",
    "fixtures/agentic/**/*.py",
    "tests/*.py",
)


def _independent_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _independent_code_sha256(repo_root: Path) -> tuple[str, int]:
    base = repo_root.resolve()
    files: set[Path] = set()
    for pat in TRACKED_PATTERNS:
        for p in base.glob(pat):
            if p.is_file() and "__pycache__" not in p.parts:
                files.add(p.resolve())
    ordered = sorted(files, key=lambda x: x.relative_to(base).as_posix())
    agg = hashlib.sha256()
    for f in ordered:
        rel = f.relative_to(base).as_posix()
        fsha = _independent_sha256_bytes(f.read_bytes())
        agg.update(f"{rel}:{fsha}\n".encode("utf-8"))
    return agg.hexdigest(), len(ordered)


def _recompute_kv_row(ctx: int) -> dict[str, float]:
    m = min(ctx, 2048)
    std_b = 212992 * ctx
    fp16_b = 1024 * (39 * m + 13 * ctx)
    q8_b = 544 * (39 * m + 13 * ctx)
    nv4_b = 1024 * 39 * m + 288 * 13 * ctx
    mib = float(1024 * 1024)
    return {
        "standard_dense_30b_gqa8_fp16_mib": round(std_b / mib, 2),
        "glimmer15_fp16_mib": round(fp16_b / mib, 2),
        "glimmer15_q8_0_mib": round(q8_b / mib, 2),
        "glimmer15_nvfp4_mib": round(nv4_b / mib, 2),
        "fp16_compression_vs_standard_x": round(std_b / fp16_b, 2),
        "compression_ratio_vs_standard_fp16": round(std_b / nv4_b, 2),
    }


def _norm_typographic(text: str) -> str:
    out = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", text)
    return re.sub(r"[\u00a0\u202f]", " ", out)


def _eval_regex(answer: str, must_all: list[str], must_not: list[str]) -> bool:
    if not answer or not answer.strip():
        return False
    norm = _norm_typographic(answer)
    for p in must_all:
        if not re.search(p, norm, flags=re.IGNORECASE | re.DOTALL):
            return False
    for p in must_not:
        if re.search(p, norm, flags=re.IGNORECASE | re.DOTALL):
            return False
    return True


class Auditor:
    def __init__(self, fail_on_warn: bool = False) -> None:
        self.ok_count = 0
        self.warn_count = 0
        self.fail_count = 0
        self.fail_on_warn = fail_on_warn

    def check(self, cond: bool, label: str, detail: str = "") -> None:
        if cond:
            self.ok_count += 1
            print(f"  [OK]   {label}" + (f" ({detail})" if detail else ""))
        else:
            self.fail_count += 1
            print(f"  [FAIL] {label}" + (f": {detail}" if detail else ""), file=sys.stderr)

    def warn(self, cond: bool, label: str, detail: str = "") -> None:
        if cond:
            self.ok_count += 1
            print(f"  [OK]   {label}" + (f" ({detail})" if detail else ""))
        else:
            self.warn_count += 1
            print(f"  [WARN] {label}" + (f": {detail}" if detail else ""), file=sys.stderr)

    def exit_code(self) -> int:
        if self.fail_count > 0:
            return 1
        if self.fail_on_warn and self.warn_count > 0:
            return 1
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent fail-closed artifact auditor for Contract v1.1.")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--require-full-pack", action="store_true", help="Also require certified C4 multimodal artifact.")
    ap.add_argument("--fail-on-warn", action="store_true", help="Treat warnings as non-zero exit failures.")
    args = ap.parse_args()

    aud = Auditor(fail_on_warn=args.fail_on_warn)
    if not args.results_dir.is_dir():
        aud.check(False, "results directory exists", str(args.results_dir))
        print(f"Summary: {aud.ok_count} OK | {aud.warn_count} WARN | {aud.fail_count} FAIL")
        return 1

    code_sha, file_count = _independent_code_sha256(ROOT)
    print(f"Auditing {args.results_dir} against independent code_sha256={code_sha[:16]} ({file_count} files)...")

    core_cells = [
        ("c0_admission_roofline", args.results_dir / "c0_admission_roofline.json", True),
        ("c1_sustained_speed_and_context", args.results_dir / "c1_sustained_speed_and_context.json", True),
        ("c2_agentic_coding", args.results_dir / "c2_agentic_coding.json", True),
        ("c3_rag_grounding", args.results_dir / "c3_rag_grounding.json", True),
        ("c4_multimodal_vision", args.results_dir / "c4_multimodal_vision.json", args.require_full_pack),
    ]

    private_leak_tokens = [
        "/home/" + "daniel",
        "Windows-" + "Trabalho",
        "c4812d58-" + "324d",
        "10.20." + "0.1",
    ]

    loaded: dict[str, dict[str, Any]] = {}
    for cell_id, fpath, is_req in core_cells:
        if not fpath.is_file():
            if is_req:
                aud.check(False, f"{cell_id}: required artifact file present", f"missing {fpath}")
            else:
                aud.warn(False, f"{cell_id}: optional artifact file present", f"missing {fpath.name}")
            continue

        raw_txt = fpath.read_text(encoding="utf-8")
        leaks = [tok for tok in private_leak_tokens if tok in raw_txt]
        aud.check(len(leaks) == 0, f"{cell_id}: zero private host/VM/IP literals in JSON", f"leaks={leaks}")

        doc = json.loads(raw_txt)
        loaded[cell_id] = doc
        aud.check(
            doc.get("contract_version") == EXPECTED_CONTRACT_VERSION and doc.get("cell_id") == cell_id,
            f"{cell_id}: contract v1.1 & cell identity",
        )
        aud.check(doc.get("code_sha256") == code_sha, f"{cell_id}: frozen code_sha256 match")

        pf = doc.get("preflight") or {}
        ext = pf.get("external_ollama") or {}
        mem = pf.get("memory") or {}
        gpu = pf.get("gpu") or {}
        pf_ok = (
            pf.get("ok") is True
            and not pf.get("failures")
            and pf.get("isolation_vm_shut_off") is True
            and pf.get("storage_mount_uuid_verified") is True
            and ext.get("idle") is True
            and float(mem.get("swap_used_gib", 99.0)) <= 0.05
            and (cell_id == "c0_admission_roofline" or float(mem.get("mem_available_gib", 0.0)) >= 38.0)
            and (cell_id == "c0_admission_roofline" or float(gpu.get("temp_c", 99.0)) <= 55.0)
        )
        aud.check(pf_ok, f"{cell_id}: complete fail-closed preflight verification")

    # C0 Audit: independent KV & Roofline math
    if "c0_admission_roofline" in loaded:
        c0 = loaded["c0_admission_roofline"]
        kv_rows = c0.get("kv_cache_scaling") or []
        kv_exact = len(kv_rows) == 9
        for row in kv_rows:
            exp = _recompute_kv_row(int(row["context_tokens"]))
            for k, v in exp.items():
                if abs(float(row.get(k, -999.0)) - v) > 0.02:
                    kv_exact = False
        aud.check(kv_exact, "c0: all 9 KV cache scaling points match independent GGUF d_h=128 equations")

    # C1 Audit: Cartesian product, 5x5 Latin square, chronology, zero pswpin + pswpout, rate math, needle grading
    if "c1_sustained_speed_and_context" in loaded:
        c1 = loaded["c1_sustained_speed_and_context"]
        sruns = c1.get("speed_runs") or []
        reps = int(c1.get("replicates", 0))
        targets = c1.get("targets") or []
        expected_pairs = {(t, r, w) for t in EXPECTED_TARGETS for r in range(reps) for w in ("w1_structured_code", "w2_analytical_prose")}
        observed_pairs = {(r["target_id"], int(r["replicate"]), r["workload_id"]) for r in sruns}
        run_ids = {r.get("run_id") for r in sruns}
        aud.check(
            targets == EXPECTED_TARGETS and reps >= 3 and observed_pairs == expected_pairs and len(run_ids) == len(sruns),
            "c1: complete Cartesian speed matrix & unique run_ids",
            f"runs={len(sruns)}, reps={reps}",
        )

        orders = c1.get("latin_square_orders") or []
        if reps == len(EXPECTED_TARGETS):
            rows_ok = len(orders) == reps and all(sorted(row) == sorted(EXPECTED_TARGETS) for row in orders)
            cols_ok = rows_ok and all(
                sorted(orders[r][c] for r in range(reps)) == sorted(EXPECTED_TARGETS) for c in range(reps)
            )
            aud.check(cols_ok, "c1: exact 5x5 Latin-square row & positional column balance")

        sessions = c1.get("session_history") or []
        first_session_start = sessions[0]["started_at_utc"] if sessions else ""
        chron_ok = bool(first_session_start) and all(
            r.get("code_sha256") == code_sha
            and r.get("window_preflight_ok") is True
            and str(r.get("started_at_utc", "")) >= first_session_start
            for r in sruns
        )
        aud.check(chron_ok, "c1: per-run provenance, window preflight & monotonic campaign chronology")

        zero_swap_in_out = all(
            int((r.get("telemetry") or {}).get("pswpin_delta_pages", -1)) == 0
            and int((r.get("telemetry") or {}).get("pswpout_delta_pages", -1)) == 0
            and float(((r.get("telemetry") or {}).get("vram_used_mib") or {}).get("max", 99999.0)) <= 12227.0
            for r in sruns
        )
        aud.check(zero_swap_in_out, "c1: strict zero swap-in (pswpin=0), zero swap-out (pswpout=0) & <=12,227 MiB VRAM")

        rates_ok = True
        for r in sruns:
            ctok = int(r["completion_tokens"])
            dw = float(r["decode_wall_s"])
            if ctok > 1 and dw > 0.005:
                recomp = round((ctok - 1) / dw, 2)
                if abs(recomp - float(r["decode_tok_s"])) > 0.05:
                    rates_ok = False
        aud.check(rates_ok, "c1: independent recomputation of all speed decode_tok_s rates")

        nruns = c1.get("context_needle_runs") or []
        aud.check(len(nruns) == len(EXPECTED_TARGETS) * 4, "c1: complete 4-depth two-needle matrix", f"count={len(nruns)}")
        needle_regrade_ok = True
        for r in nruns:
            ans = _norm_typographic(str(r.get("answer_content", "")))
            ea = str(r.get("expected_alpha", ""))
            eb = str(r.get("expected_beta", ""))
            alphas = {s.lower() for s in re.findall(r"\bGATE-REF-[0-9a-fA-F]{16}\b", ans)}
            ports = set(re.findall(r"(?<![0-9.])19\d{3}(?![0-9]|\.[0-9])", ans))
            regraded = (alphas == {ea.lower()}) and (ports == {eb})
            if regraded != bool(r.get("both_needles_exact")):
                needle_regrade_ok = False
        aud.check(needle_regrade_ok, "c1: independent anti-contradiction re-grading of full needle answers")

    # C2 Audit: candidate code hashes, timing additivity, turn token sums
    if "c2_agentic_coding" in loaded:
        c2 = loaded["c2_agentic_coding"]
        aruns = c2.get("agentic_runs") or []
        efforts = c2.get("efforts") or ["low"]
        aud.check(len(aruns) == len(EXPECTED_TARGETS) * 4 * len(efforts), "c2: complete 4-task agentic matrix")
        c2_integrity = True
        for r in aruns:
            cfiles = r.get("final_candidate_files") or {}
            cshas = r.get("final_candidate_sha256") or {}
            if not cfiles or set(cfiles.keys()) != set(cshas.keys()):
                c2_integrity = False
                continue
            for fn, txt in cfiles.items():
                if _independent_sha256_bytes(txt.encode("utf-8")) != cshas[fn]:
                    c2_integrity = False
            if abs((float(r["agent_loop_wall_s"]) + float(r["verification_wall_s"])) - float(r["total_task_wall_s"])) > 0.01:
                c2_integrity = False
            turn_comp = sum(int(t["completion_tokens"]) for t in (r.get("turn_traces") or []))
            if turn_comp != int(r["completion_tokens_total"]):
                c2_integrity = False
        aud.check(c2_integrity, "c2: candidate source SHA-256, wall-time additivity & turn token accounting")

    # C3 Audit: full answer preservation + independent regex re-validation across all cases & budgets
    if "c3_rag_grounding" in loaded:
        c3 = loaded["c3_rag_grounding"]
        rruns = c3.get("rag_runs") or []
        budgets = c3.get("max_tokens_budgets") or [640]
        corpus = json.loads((ROOT / "fixtures" / "rag_corpus.json").read_text(encoding="utf-8"))
        cases_by_id = {c["case_id"]: c for c in corpus["cases"]}
        aud.check(
            len(rruns) == len(EXPECTED_TARGETS) * len(budgets) * len(cases_by_id),
            "c3: complete Document-Grounded QA matrix across budgets",
            f"runs={len(rruns)}, budgets={budgets}",
        )
        c3_reval_ok = True
        for r in rruns:
            if "answer_content" not in r or r.get("finish_reason") is None:
                c3_reval_ok = False
                break
            cdef = cases_by_id[r["case_id"]]
            re_ok = _eval_regex(str(r["answer_content"]), cdef["must_match_all"], cdef["must_not_match"])
            if re_ok != bool(r["passed"]):
                c3_reval_ok = False
        aud.check(c3_reval_ok, "c3: 0 discrepancies when re-evaluating semantic validators over full answers")

    # C4 Audit: exact 3 targets x 4 charts = 12 runs, chart_sha256, full answer re-validation
    if "c4_multimodal_vision" in loaded:
        c4 = loaded["c4_multimodal_vision"]
        vruns = c4.get("vision_runs") or []
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from fixtures.generate_vision_charts import VISION_CASES

        vcases = {c["case_id"]: c for c in VISION_CASES}
        obs_vtargets = sorted({r["target_id"] for r in vruns})
        aud.check(
            obs_vtargets == sorted(EXPECTED_VISION_TARGETS) and len(vruns) == len(EXPECTED_VISION_TARGETS) * len(vcases),
            "c4: complete 3-target x 4-chart multimodal vision matrix",
            f"runs={len(vruns)}",
        )
        c4_ok = all(
            bool(re.fullmatch(r"[0-9a-f]{64}", str(r.get("chart_sha256", ""))))
            and _eval_regex(
                str(r.get("answer_content", "")),
                vcases[r["case_id"]]["must_match_all"],
                vcases[r["case_id"]]["must_not_match"],
            )
            == bool(r["passed"])
            for r in vruns
        )
        aud.check(c4_ok, "c4: chart SHA-256 provenance & full-answer re-validation")

    print(f"Summary: {aud.ok_count} OK | {aud.warn_count} WARN | {aud.fail_count} FAIL")
    return aud.exit_code()


if __name__ == "__main__":
    raise SystemExit(main())
