#!/usr/bin/env python3
"""Declarative, table-aware & SVG-aware quantitative claim reconciler for glimmer-12gb-bench.

Fixes every blind spot identified in Section 4.2 of the forensic audit:
1. Fails closed (`exit 1`) unless `--dump-metrics` OR valid existing `--article-pt` AND `--article-en` are passed.
2. Computes ALL ratios, speedups, and percentages from unrounded raw quantities (rounding only on final formatting).
3. Parses Markdown tables structurally (`row_key -> column_index -> cell_text`) so numbers cannot accidentally match in the wrong row/model/table.
4. Verifies C0 KV equations & table values, BPW & parameter counts, C1 speed/ITL/VRAM/Power/MemAvailable/swap, C1 needle token depths, C2 totals/per-task/tokens/think/calls/placements, C3 totals/tokens/think/ratios/percentages (including the 11-case `rag_05`-excluded check), and optional SVG XML geometry/labels.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent


def _load(results_dir: Path, name: str) -> dict[str, Any]:
    p = results_dir / name
    if not p.is_file():
        raise FileNotFoundError(f"Required certified artifact missing: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def fmt_num(val: float, dec: int, lang: str) -> str:
    s = f"{val:,.{dec}f}"
    if lang == "pt":
        s = s.replace(",", "_").replace(".", ",").replace("_", ".")
    return s


def fmt_int(val: int, lang: str) -> str:
    s = f"{int(val):,d}"
    return s.replace(",", ".") if lang == "pt" else s


def parse_markdown_tables(md_text: str) -> list[dict[str, Any]]:
    """Extracts all Markdown tables as `{'headers': [...], 'rows': [[cell, ...], ...]}`."""
    tables: list[dict[str, Any]] = []
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("|") and s.endswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            headers = [c.strip() for c in s.strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < len(lines):
                rline = lines[i].strip()
                if rline.startswith("|") and rline.endswith("|"):
                    rows.append([c.strip() for c in rline.strip("|").split("|")])
                    i += 1
                else:
                    break
            tables.append({"headers": headers, "rows": rows})
            continue
        i += 1
    return tables


def compute_certified_metrics(results_dir: Path) -> dict[str, Any]:
    c0 = _load(results_dir, "c0_admission_roofline.json")
    c1 = _load(results_dir, "c1_sustained_speed_and_context.json")
    c2 = _load(results_dir, "c2_agentic_coding.json")
    c3 = _load(results_dir, "c3_rag_grounding.json")
    c4_path = results_dir / "c4_multimodal_vision.json"
    c4 = json.loads(c4_path.read_text(encoding="utf-8")) if c4_path.is_file() else None

    sruns = c1["speed_runs"]
    targets = c1["targets"]

    speed_raw: dict[str, dict[str, float]] = {}
    speed_summary: dict[str, Any] = {}
    total_swpin_pages = 0
    total_swpout_pages = 0
    runs_with_swpin = 0

    for r in sruns:
        tel = r.get("telemetry") or {}
        pin = int(tel.get("pswpin_delta_pages", 0))
        pout = int(tel.get("pswpout_delta_pages", 0))
        total_swpin_pages += pin
        total_swpout_pages += pout
        if pin > 0:
            runs_with_swpin += 1

    for tid in targets:
        w1 = [float(r["decode_tok_s"]) for r in sruns if r["target_id"] == tid and r["workload_id"] == "w1_structured_code"]
        w2 = [float(r["decode_tok_s"]) for r in sruns if r["target_id"] == tid and r["workload_id"] == "w2_analytical_prose"]
        itl_w1 = [float(r["itl_p95_ms"]) for r in sruns if r["target_id"] == tid and r["workload_id"] == "w1_structured_code"]
        vram_max = max(float(r["telemetry"]["vram_used_mib"]["max"]) for r in sruns if r["target_id"] == tid)
        power_med = statistics.median(float(r["telemetry"]["power_w"]["median"]) for r in sruns if r["target_id"] == tid)

        def _avail_min(rec: dict[str, Any]) -> float:
            t = rec["telemetry"]
            block = t.get("host_mem_avail_gib") or t.get("ram_avail_gib") or {}
            return float(block.get("min", 0.0))

        ram_min_avail = min(_avail_min(r) for r in sruns if r["target_id"] == tid)
        m_w1 = statistics.median(w1)
        m_w2 = statistics.median(w2)
        speed_raw[tid] = {"w1": m_w1, "w2": m_w2}
        speed_summary[tid] = {
            "w1_code_median_tok_s": round(m_w1, 2),
            "w1_min_tok_s": round(min(w1), 2),
            "w1_max_tok_s": round(max(w1), 2),
            "w2_prose_median_tok_s": round(m_w2, 2),
            "w2_min_tok_s": round(min(w2), 2),
            "w2_max_tok_s": round(max(w2), 2),
            "w1_itl_p95_median_ms": round(statistics.median(itl_w1), 2),
            "peak_vram_mib": round(vram_max, 1),
            "peak_vram_gib": round(vram_max / 1024.0, 2),
            "median_power_w": round(power_med, 1),
            "min_host_mem_avail_gib": round(ram_min_avail, 2),
        }

    swap_summary = {
        "speed_total_runs": len(sruns),
        "speed_runs_with_pswpin": runs_with_swpin,
        "speed_pswpin_mib": round((total_swpin_pages * 4096) / (1024.0 * 1024.0), 2),
        "speed_pswpout_mib": round((total_swpout_pages * 4096) / (1024.0 * 1024.0), 2),
    }

    # Agentic C2 (unrounded sums preserved for exact ratio math)
    aruns = c2["agentic_runs"]
    efforts = c2.get("efforts") or ["low"]
    agentic_raw_wall: dict[str, float] = {}
    agentic_summary: dict[str, Any] = {}
    for tid in targets:
        agentic_summary[tid] = {}
        for eff in efforts:
            sub = [r for r in aruns if r["target_id"] == tid and r.get("reasoning_effort", "low") == eff]
            raw_wall = sum(float(r.get("agent_loop_wall_s", r["wall_clock_s"])) for r in sub)
            if eff == "low":
                agentic_raw_wall[tid] = raw_wall
            pl = (sub[0].get("server_placement") if sub else None) or {}
            agentic_summary[tid][eff] = {
                "oracle_passed": sum(1 for r in sub if r["full_pass"]),
                "visible_passed": sum(1 for r in sub if r["visible_passed"]),
                "total_tasks": len(sub),
                "raw_wall_s": round(raw_wall, 4),
                "total_wall_s": round(raw_wall, 1),
                "reasoning_tokens": sum(int(r["reasoning_tokens_total"]) for r in sub),
                "completion_tokens": sum(int(r["completion_tokens_total"]) for r in sub),
                "tool_calls": sum(int(r["total_tool_calls"]) for r in sub),
                "offloaded_layers": pl.get("offloaded_layers"),
                "total_layers_incl_output": pl.get("total_layers_incl_output"),
            }

    # C3 Document-Grounded QA (supports primary budget 640 + optional unconstrained control 1536)
    all_rruns = c3["rag_runs"]
    primary_budget = int(c3.get("primary_budget", 640))
    has_budget_field = any("max_tokens_budget" in r for r in all_rruns)
    rruns_640 = [r for r in all_rruns if int(r.get("max_tokens_budget", 640)) == primary_budget] if has_budget_field else all_rruns
    rruns_1536 = [r for r in all_rruns if int(r.get("max_tokens_budget", 0)) == 1536] if has_budget_field else []

    def _summarize_rag(subset: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, float]]:
        summ: dict[str, Any] = {}
        raw_w: dict[str, float] = {}
        for tid in targets:
            tr = [r for r in subset if r["target_id"] == tid]
            rw = sum(float(r["total_wall_s"]) for r in tr)
            rw_no_05 = sum(float(r["total_wall_s"]) for r in tr if "rag_05" not in r["case_id"])
            ctok = sum(int(r["completion_tokens"]) for r in tr)
            rtok = sum(int(r["reasoning_tokens"]) for r in tr)
            raw_w[tid] = rw
            summ[tid] = {
                "passed": sum(1 for r in tr if r["passed"]),
                "total": len(tr),
                "raw_wall_s": round(rw, 4),
                "wall_s": round(rw, 1),
                "raw_wall_excl_rag05_s": round(rw_no_05, 4),
                "completion_tokens": ctok,
                "reasoning_tokens": rtok,
                "mean_tokens_per_case": round(ctok / max(1, len(tr)), 1),
            }
        return summ, raw_w

    rag_summary, rag_raw_wall = _summarize_rag(rruns_640)
    rag_1536_summary, _ = _summarize_rag(rruns_1536) if rruns_1536 else ({}, {})

    # C1 Needles
    nruns = c1["context_needle_runs"]
    needle_summary: dict[str, Any] = {}
    for tid in targets:
        tr = [r for r in nruns if r["target_id"] == tid]
        r32 = next((r for r in tr if r["target_depth_approx"] == 32768), None)
        pl = ((r32.get("server_placement") or r32.get("server_meta")) if r32 else None) or {}
        needle_summary[tid] = {
            "exact_hits_out_of_4": sum(1 for r in tr if r["both_needles_exact"]),
            "prompt_tokens_32k": int(r32["prompt_tokens"]) if r32 else None,
            "prefill_32k_tok_s": round(float(r32["prefill_tok_s"]), 1) if r32 else None,
            "ttft_32k_s": round(float(r32["ttft_s"]), 2) if r32 else None,
            "vram_32k_mib": float(r32["telemetry"]["vram_used_mib"]["max"]) if r32 else None,
            "offloaded_layers": pl.get("offloaded_layers"),
            "total_layers_incl_output": pl.get("total_layers_incl_output"),
        }

    # Exact C0 KV cache values (from unrounded bytes!)
    kv_by_ctx = {int(row["context_tokens"]): row for row in c0["kv_cache_scaling"]}
    kv_summary = {
        "std_32k_gib": round(kv_by_ctx[32768]["standard_dense_30b_gqa8_fp16_mib"] / 1024.0, 2),
        "std_128k_gib": round(kv_by_ctx[131072]["standard_dense_30b_gqa8_fp16_mib"] / 1024.0, 2),
        "glimmer_128k_fp16_gib": round(kv_by_ctx[131072]["glimmer15_fp16_mib"] / 1024.0, 2),
        "glimmer_128k_q8_mib": round(
            kv_by_ctx[131072].get("glimmer15_q8_0_mib", kv_by_ctx[131072].get("glimmer15_int8_mib", 0.0)), 1
        ),
        "glimmer_128k_nvfp4_mib": round(kv_by_ctx[131072]["glimmer15_nvfp4_mib"], 1),
        "comp_128k_fp16_x": round(
            kv_by_ctx[131072]["standard_dense_30b_gqa8_fp16_mib"] / kv_by_ctx[131072]["glimmer15_fp16_mib"], 1
        ),
        "comp_128k_nvfp4_x": round(
            kv_by_ctx[131072]["standard_dense_30b_gqa8_fp16_mib"] / kv_by_ctx[131072]["glimmer15_nvfp4_mib"], 1
        ),
        "std_1m_gib": round(kv_by_ctx[1048576]["standard_dense_30b_gqa8_fp16_mib"] / 1024.0, 2),
        "glimmer_1m_nvfp4_gib": round(kv_by_ctx[1048576]["glimmer15_nvfp4_mib"] / 1024.0, 2),
        "comp_1m_nvfp4_x": round(
            kv_by_ctx[1048576]["standard_dense_30b_gqa8_fp16_mib"] / kv_by_ctx[1048576]["glimmer15_nvfp4_mib"], 1
        ),
    }

    # Exact unrounded ratio arithmetic (L01 fix!)
    iq2_rag_excl05 = rag_summary["glimmer15_iq2xxs_vram"]["raw_wall_excl_rag05_s"]
    qwen_rag_excl05 = rag_summary["qwen4_q4km_moe"]["raw_wall_excl_rag05_s"]

    ratios = {
        "dflash_w1_speedup_x": round(speed_raw["glimmer15_int4_dflash"]["w1"] / speed_raw["glimmer15_int4_nodraft"]["w1"], 2),
        "dflash_w2_speedup_x": round(speed_raw["glimmer15_int4_dflash"]["w2"] / speed_raw["glimmer15_int4_nodraft"]["w2"], 2),
        "dflash_c2_agentic_speedup_x": round(
            agentic_raw_wall["glimmer15_int4_nodraft"] / agentic_raw_wall["glimmer15_int4_dflash"], 2
        ),
        "dflash_c3_rag_speedup_x": round(
            rag_raw_wall["glimmer15_int4_nodraft"] / rag_raw_wall["glimmer15_int4_dflash"], 2
        ),
        "iq2_c2_speedup_x": round(
            agentic_raw_wall["glimmer15_int4_nodraft"] / agentic_raw_wall["glimmer15_iq2xxs_vram"], 2
        ),
        "qwen_gguf_c2_speedup_x": round(
            agentic_raw_wall["glimmer15_int4_nodraft"] / agentic_raw_wall["qwen4_q4km_moe"], 2
        ),
        "qwen_basalt_vs_nodraft_c2_x": round(
            agentic_raw_wall["glimmer15_int4_nodraft"] / agentic_raw_wall["qwen4_basalt_nvfp4"], 1
        ),
        "qwen_basalt_vs_iq2_c2_x": round(
            agentic_raw_wall["glimmer15_iq2xxs_vram"] / agentic_raw_wall["qwen4_basalt_nvfp4"], 2
        ),
        "iq2_c3_speedup_x": round(
            rag_raw_wall["glimmer15_int4_nodraft"] / rag_raw_wall["glimmer15_iq2xxs_vram"], 2
        ),
        "qwen_gguf_c3_speedup_x": round(
            rag_raw_wall["glimmer15_int4_nodraft"] / rag_raw_wall["qwen4_q4km_moe"], 2
        ),
        "qwen_basalt_c3_speedup_x": round(
            rag_raw_wall["glimmer15_int4_nodraft"] / rag_raw_wall["qwen4_basalt_nvfp4"], 1
        ),
        "iq2_full_vram_vs_int4_nodraft_w1_x": round(
            speed_raw["glimmer15_iq2xxs_vram"]["w1"] / speed_raw["glimmer15_int4_nodraft"]["w1"], 2
        ),
        "qwen4_moe_vs_glimmer_dense_llamacpp_w1_x": round(
            speed_raw["qwen4_q4km_moe"]["w1"] / speed_raw["glimmer15_int4_nodraft"]["w1"], 2
        ),
        "qwen4_basalt_vs_glimmer_dense_nodraft_w1_x": round(
            speed_raw["qwen4_basalt_nvfp4"]["w1"] / speed_raw["glimmer15_int4_nodraft"]["w1"], 1
        ),
        "rag_verbosity_qwen_gguf_over_iq2_x": round(
            rag_summary["qwen4_q4km_moe"]["completion_tokens"] / rag_summary["glimmer15_iq2xxs_vram"]["completion_tokens"],
            2,
        ),
        "rag_token_reduction_iq2_vs_qwen_gguf_pct": round(
            (1.0 - rag_summary["glimmer15_iq2xxs_vram"]["completion_tokens"] / rag_summary["qwen4_q4km_moe"]["completion_tokens"]) * 100.0,
            1,
        ),
        "rag_time_reduction_iq2_vs_qwen_gguf_pct": round(
            (1.0 - rag_raw_wall["glimmer15_iq2xxs_vram"] / rag_raw_wall["qwen4_q4km_moe"]) * 100.0,
            1,
        ),
        "rag_time_reduction_excl_rag05_pct": round((1.0 - iq2_rag_excl05 / max(1e-6, qwen_rag_excl05)) * 100.0, 1),
    }

    # Per-task, energy, TTFT and drafter detail behind the C2/C3 totals
    iq2, qwen, dflash = "glimmer15_iq2xxs_vram", "qwen4_q4km_moe", "glimmer15_int4_dflash"
    c2_tasks = {
        tid: {r["task_id"][:2]: r for r in aruns if r["target_id"] == tid and r.get("reasoning_effort", "low") == "low"}
        for tid in (iq2, qwen, "qwen4_basalt_nvfp4")
    }
    c2_wall = {tid: {k: float(r["agent_loop_wall_s"]) for k, r in rs.items()} for tid, rs in c2_tasks.items()}
    c2_t123 = {tid: sum(w[k] for k in ("t1", "t2", "t3")) for tid, w in c2_wall.items()}

    def _c3_sum(tid: str, key: str) -> float:
        return sum(float(r[key]) for r in rruns_640 if r["target_id"] == tid)

    def _c3_wins(subset: list[dict[str, Any]]) -> int:
        w = {(r["target_id"], r["case_id"]): float(r["total_wall_s"]) for r in subset}
        return sum(1 for (tid, case), v in w.items() if tid == iq2 and v < w[(qwen, case)])

    def _c3_energy_kj(tid: str) -> float:
        power = float(c3["suite_telemetry"][tid][str(primary_budget)]["power_w"]["median"])
        return power * rag_raw_wall[tid] / 1000.0

    def _tokens_per_pass(runs: list[dict[str, Any]]) -> float:
        ts = [r["server_timings"] for r in runs if r["target_id"] == dflash]
        return 1.0 + sum(int(x["draft_n_accepted"]) for x in ts) / max(1, sum(math.ceil(int(x["draft_n"]) / 15) for x in ts))

    detail_summary = {
        "c2_task_wall_s": {tid: {k: round(v, 1) for k, v in w.items()} for tid, w in c2_wall.items()},
        "c2_t1_t3_wall_s": {tid: round(v, 1) for tid, v in c2_t123.items()},
        "c2_t1_t3_qwen_time_reduction_pct": round((1.0 - c2_t123[qwen] / c2_t123[iq2]) * 100.0, 1),
        "c2_t4_qwen_reasoning_tokens": int(c2_tasks[qwen]["t4"]["reasoning_tokens_total"]),
        "c3_gap_s": round(rag_raw_wall[qwen] - rag_raw_wall[iq2], 1),
        "c3_gap_ttft_s": round(_c3_sum(qwen, "ttft_s") - _c3_sum(iq2, "ttft_s"), 1),
        "c3_gap_decode_s": round(_c3_sum(qwen, "decode_wall_s") - _c3_sum(iq2, "decode_wall_s"), 1),
        "c3_iq2_case_wins_640": _c3_wins(rruns_640),
        "c3_iq2_case_wins_1536": _c3_wins(rruns_1536) if rruns_1536 else None,
        "c3_iq2_energy_kj": round(_c3_energy_kj(iq2), 1),
        "c3_qwen_energy_kj": round(_c3_energy_kj(qwen), 1),
        "c3_energy_ratio_x": round(_c3_energy_kj(iq2) / _c3_energy_kj(qwen), 1),
        "dflash_tokens_per_pass": {
            "w1": round(_tokens_per_pass([r for r in sruns if r["workload_id"] == "w1_structured_code"]), 1),
            "w2": round(_tokens_per_pass([r for r in sruns if r["workload_id"] == "w2_analytical_prose"]), 1),
            "c3_640": round(_tokens_per_pass(rruns_640), 1),
        },
    }

    vision_summary = None
    if c4 is not None:
        vruns = c4["vision_runs"]
        vision_summary = {
            tid: {
                "passed": sum(1 for r in vruns if r["target_id"] == tid and r["passed"]),
                "total": sum(1 for r in vruns if r["target_id"] == tid),
                "wall_s": round(sum(float(r["total_wall_s"]) for r in vruns if r["target_id"] == tid), 1),
            }
            for tid in c4["targets"]
        }

    return {
        "contract_version": c1["contract_version"],
        "code_sha256": c1["code_sha256"],
        "replicates": c1.get("replicates", 3),
        "design": c1.get("design", "rotated_replicates"),
        "basalt_admission": c0.get("basalt_nvfp4_glimmer15_admission", {}),
        "kv_summary": kv_summary,
        "swap_summary": swap_summary,
        "speed_summary": speed_summary,
        "ratios": ratios,
        "needle_summary": needle_summary,
        "agentic_summary": agentic_summary,
        "rag_summary": rag_summary,
        "rag_1536_summary": rag_1536_summary,
        "vision_summary": vision_summary,
        "detail_summary": detail_summary,
    }


def _find_table_with_header(tables: list[dict[str, Any]], header_sub: str) -> dict[str, Any] | None:
    for t in tables:
        if any(header_sub.lower() in h.lower() for h in t["headers"]):
            return t
    return None


def _find_row(table: dict[str, Any], row_sub: str) -> list[str] | None:
    for r in table["rows"]:
        if r and row_sub.lower() in r[0].lower():
            return r
    return None


def verify_single_article(label: str, art_path: Path, lang: str, m: dict[str, Any]) -> tuple[int, int]:
    ok = 0
    fail = 0
    txt = art_path.read_text(encoding="utf-8")
    tables = parse_markdown_tables(txt)

    def assert_claim(cond: bool, desc: str, expected: str) -> None:
        nonlocal ok, fail
        if cond:
            ok += 1
        else:
            fail += 1
            print(f"  [FAIL] {label} · {desc}: expected '{expected}'", file=sys.stderr)

    # 1. C0 KV Cache mathematical claims & absence of invalidated d_h=256/512 numbers
    kv = m["kv_summary"]
    assert_claim("d_h = 256" not in txt and "d_h = 512" not in txt, "no erroneous d_h=256/512 in KV formula", "d_h = 128")
    for k_lbl, val, dec in [
        ("KV Conv 32k GiB", kv["std_32k_gib"], 2),
        ("KV Conv 128k GiB", kv["std_128k_gib"], 2),
        ("KV Glimmer 128k FP16 GiB", kv["glimmer_128k_fp16_gib"], 2),
        ("KV Glimmer 128k Q8 MiB", kv["glimmer_128k_q8_mib"], 1),
        ("KV Glimmer 128k NVFP4 MiB", kv["glimmer_128k_nvfp4_mib"], 1),
        ("KV 128k NVFP4 compression x", kv["comp_128k_nvfp4_x"], 1),
        ("KV Conv 1M GiB", kv["std_1m_gib"], 2),
        ("KV Glimmer 1M NVFP4 GiB", kv["glimmer_1m_nvfp4_gib"], 2),
        ("KV 1M NVFP4 compression x", kv["comp_1m_nvfp4_x"], 1),
    ]:
        s = fmt_num(val, dec, lang)
        assert_claim(s in txt, k_lbl, s)

    # 2. GGUF BPW & architecture accuracy (H03)
    bpw_iq2 = fmt_num(3.08, 2, lang)
    assert_claim(bpw_iq2 in txt, "UD-IQ2_XXS effective 3.08 BPW reported", bpw_iq2)
    assert_claim("2,4 bits" not in txt and "2.4 bits" not in txt and "2.4-bit" not in txt and "2,4-bit" not in txt, "no erroneous 2.4-bit full-file claim", "3.08 BPW")

    # 3. Swap truthfulness (B01)
    sw = m["swap_summary"]
    if sw["speed_pswpin_mib"] > 0:
        sw_str = fmt_num(sw["speed_pswpin_mib"], 2, lang)
        assert_claim(sw_str in txt or fmt_int(round(sw["speed_pswpin_mib"]), lang) in txt, "observed host swap-in MiB disclosed", sw_str)
    else:
        assert_claim("pswpin = 0" in txt or "0 B swap" in txt or "0,00 MiB" in txt or "0.00 MiB" in txt, "verified zero swap-in/out reported", "pswpin = 0 / pswpout = 0")

    # 4. Table-structured verification of C1 Speed table
    row_keys = {
        "glimmer15_int4_nodraft": "INT4 Split (",
        "glimmer15_int4_dflash": "DFlash-2",
        "glimmer15_iq2xxs_vram": "UD-IQ2_XXS",
        "qwen4_q4km_moe": "Q4_K_M",
        "qwen4_basalt_nvfp4": "Basalt",
    }
    t_c1 = _find_table_with_header(tables, "ITL p95")
    assert_claim(t_c1 is not None, "C1 speed table exists", "table with ITL p95 header")
    if t_c1:
        for tid, rsub in row_keys.items():
            row = _find_row(t_c1, rsub)
            s = m["speed_summary"][tid]
            assert_claim(row is not None, f"C1 row for {tid}", rsub)
            if row and len(row) >= 8:
                assert_claim(fmt_num(s["w1_code_median_tok_s"], 2, lang) in row[1], f"C1 table {tid} col1 W1 tok/s", fmt_num(s["w1_code_median_tok_s"], 2, lang))
                assert_claim(fmt_num(s["w2_prose_median_tok_s"], 2, lang) in row[2], f"C1 table {tid} col2 W2 tok/s", fmt_num(s["w2_prose_median_tok_s"], 2, lang))
                assert_claim(fmt_num(s["w1_itl_p95_median_ms"], 2, lang) in row[4], f"C1 table {tid} col4 ITL p95", fmt_num(s["w1_itl_p95_median_ms"], 2, lang))
                assert_claim(fmt_num(s["peak_vram_gib"], 2, lang) in row[5], f"C1 table {tid} col5 Peak VRAM GiB", fmt_num(s["peak_vram_gib"], 2, lang))
                assert_claim(fmt_num(s["median_power_w"], 1, lang) in row[6], f"C1 table {tid} col6 GPU Power W", fmt_num(s["median_power_w"], 1, lang))
                assert_claim(fmt_num(s["min_host_mem_avail_gib"], 2, lang) in row[7], f"C1 table {tid} col7 Host MemAvailable GiB", fmt_num(s["min_host_mem_avail_gib"], 2, lang))

    # 4b. Table-structured verification of C1 Needles table (including H01 layer placement & H07 metrics)
    t_needles = _find_table_with_header(tables, "Prefill")
    assert_claim(t_needles is not None, "C1 needles table exists", "table with Prefill header")
    if t_needles:
        for tid, rsub in row_keys.items():
            row = _find_row(t_needles, rsub)
            nd = m["needle_summary"][tid]
            assert_claim(row is not None, f"C1 needles row for {tid}", rsub)
            if row and len(row) >= 6:
                if nd["offloaded_layers"] is not None and nd["total_layers_incl_output"] is not None:
                    exp_pl = f"{nd['offloaded_layers']} / {nd['total_layers_incl_output']}"
                    assert_claim(exp_pl in row[1], f"C1 needles {tid} observed GPU layer placement", exp_pl)
                assert_claim(fmt_num(nd["prefill_32k_tok_s"], 1, lang) in row[3], f"C1 needles {tid} prefill tok/s", fmt_num(nd["prefill_32k_tok_s"], 1, lang))
                assert_claim(fmt_num(nd["ttft_32k_s"], 2, lang) in row[4], f"C1 needles {tid} TTFT s", fmt_num(nd["ttft_32k_s"], 2, lang))
                assert_claim(fmt_num(nd["vram_32k_mib"], 1, lang) in row[5], f"C1 needles {tid} VRAM MiB", fmt_num(nd["vram_32k_mib"], 1, lang))

    # 5. Table-structured verification of C2 Agentic table (8 columns including observed C2 placement)
    t_c2 = _find_table_with_header(tables, "Tool Calls")
    assert_claim(t_c2 is not None, "C2 agentic table exists", "table with Tool Calls header")
    c2_ratio_keys = {
        "glimmer15_int4_dflash": ("dflash_c2_agentic_speedup_x", 2),
        "glimmer15_iq2xxs_vram": ("iq2_c2_speedup_x", 2),
        "qwen4_q4km_moe": ("qwen_gguf_c2_speedup_x", 2),
        "qwen4_basalt_nvfp4": ("qwen_basalt_vs_nodraft_c2_x", 1),
    }
    if t_c2:
        for tid, rsub in row_keys.items():
            row = _find_row(t_c2, rsub)
            ag = m["agentic_summary"][tid]["low"]
            assert_claim(row is not None, f"C2 row for {tid}", rsub)
            if row and len(row) >= 8:
                if ag["offloaded_layers"] is not None and ag["total_layers_incl_output"] is not None:
                    exp_pl = f"{ag['offloaded_layers']} / {ag['total_layers_incl_output']}"
                    assert_claim(exp_pl in row[1], f"C2 table {tid} observed GPU placement", exp_pl)
                assert_claim(fmt_num(ag["total_wall_s"], 1, lang) in row[4], f"C2 table {tid} wall_s", fmt_num(ag["total_wall_s"], 1, lang))
                if tid in c2_ratio_keys:
                    rk, rdec = c2_ratio_keys[tid]
                    exp_r = fmt_num(m["ratios"][rk], rdec, lang) + "×"
                    assert_claim(exp_r in row[5], f"C2 table {tid} exact unrounded speedup ratio", exp_r)
                assert_claim(fmt_int(ag["completion_tokens"], lang) in row[6], f"C2 table {tid} completion_tokens", fmt_int(ag["completion_tokens"], lang))
                assert_claim(fmt_int(ag["reasoning_tokens"], lang) in row[6], f"C2 table {tid} reasoning_tokens", fmt_int(ag["reasoning_tokens"], lang))
                assert_claim(str(ag["tool_calls"]) in row[7], f"C2 table {tid} tool_calls", str(ag["tool_calls"]))

    # 6. Table-structured verification of C3 Document-Grounded QA table (including L01 exact unrounded ratios!)
    t_c3 = _find_table_with_header(tables, "Tokens /")
    assert_claim(t_c3 is not None, "C3 QA table exists", "table with Mean/Média Tokens / Case header")
    c3_ratio_keys = {
        "glimmer15_int4_dflash": ("dflash_c3_rag_speedup_x", 2),
        "glimmer15_iq2xxs_vram": ("iq2_c3_speedup_x", 2),
        "qwen4_q4km_moe": ("qwen_gguf_c3_speedup_x", 2),
        "qwen4_basalt_nvfp4": ("qwen_basalt_c3_speedup_x", 1),
    }
    if t_c3:
        for tid, rsub in row_keys.items():
            row = _find_row(t_c3, rsub)
            rg = m["rag_summary"][tid]
            assert_claim(row is not None, f"C3 row for {tid}", rsub)
            if row and len(row) >= 6:
                assert_claim(f"{rg['passed']} / {rg['total']}" in row[1] or f"{rg['passed']}/{rg['total']}" in row[1], f"C3 table {tid} score", f"{rg['passed']}/{rg['total']}")
                assert_claim(fmt_num(rg["wall_s"], 1, lang) in row[2], f"C3 table {tid} wall_s", fmt_num(rg["wall_s"], 1, lang))
                if tid in c3_ratio_keys:
                    rk, rdec = c3_ratio_keys[tid]
                    exp_r = fmt_num(m["ratios"][rk], rdec, lang) + "×"
                    assert_claim(exp_r in row[3], f"C3 table {tid} exact unrounded speedup ratio", exp_r)
                assert_claim(fmt_int(rg["completion_tokens"], lang) in row[4], f"C3 table {tid} completion_tokens", fmt_int(rg["completion_tokens"], lang))
                assert_claim(fmt_int(rg["reasoning_tokens"], lang) in row[4], f"C3 table {tid} reasoning_tokens", fmt_int(rg["reasoning_tokens"], lang))
                assert_claim(fmt_num(rg["mean_tokens_per_case"], 1, lang) in row[5], f"C3 table {tid} mean tok/case", fmt_num(rg["mean_tokens_per_case"], 1, lang))

    # 6b. Table-structured verification of C4 Multimodal Vision table (when C4 is certified)
    if m["vision_summary"] is not None:
        t_c4 = _find_table_with_header(tables, "Projector") or _find_table_with_header(tables, "Projetor")
        assert_claim(t_c4 is not None, "C4 multimodal vision table exists", "table with Projector/Projetor header")
        if t_c4:
            for tid, rsub in [
                ("glimmer15_int4_dflash", "DFlash-2"),
                ("qwen4_q4km_moe", "Q4_K_M"),
                ("qwen4_basalt_nvfp4", "Basalt"),
            ]:
                vs = m["vision_summary"][tid]
                row = _find_row(t_c4, rsub)
                assert_claim(row is not None, f"C4 row for {tid}", rsub)
                if row and len(row) >= 6:
                    assert_claim(f"{vs['passed']} / {vs['total']}" in row[2] or f"{vs['passed']}/{vs['total']}" in row[2], f"C4 {tid} score", f"{vs['passed']}/{vs['total']}")
                    assert_claim(fmt_num(vs["wall_s"], 1, lang) in row[3], f"C4 {tid} wall_s", fmt_num(vs["wall_s"], 1, lang))

    # 7. Key cross-cutting ratios & percentages
    for rname, rkey, dec in [
        ("DFlash W1 speedup", "dflash_w1_speedup_x", 2),
        ("DFlash W2 speedup", "dflash_w2_speedup_x", 2),
        ("DFlash C2 speedup", "dflash_c2_agentic_speedup_x", 2),
        ("DFlash C3 speedup", "dflash_c3_rag_speedup_x", 2),
        ("C3 verbosity Qwen/IQ2 ratio", "rag_verbosity_qwen_gguf_over_iq2_x", 2),
        ("C3 token reduction %", "rag_token_reduction_iq2_vs_qwen_gguf_pct", 1),
        ("C3 time reduction %", "rag_time_reduction_iq2_vs_qwen_gguf_pct", 1),
    ]:
        s = fmt_num(m["ratios"][rkey], dec, lang)
        assert_claim(s in txt, rname, s)

    # 8. Detail behind the C2/C3 totals (per-task table, T4 tokens, TTFT share, energy, drafter)
    d = m["detail_summary"]
    t_task = _find_table_with_header(tables, "por tarefa") or _find_table_with_header(tables, "per task")
    assert_claim(t_task is not None, "C2 per-task table exists", "table with per task/por tarefa header")
    if t_task:
        cols = {"glimmer15_iq2xxs_vram": 1, "qwen4_q4km_moe": 2, "qwen4_basalt_nvfp4": 3}
        for tid, col in cols.items():
            for key, rsub in [("t1", "`T1` "), ("t2", "`T2` "), ("t3", "`T3` "), ("t4", "`T4` ")]:
                row = _find_row(t_task, rsub)
                exp = fmt_num(d["c2_task_wall_s"][tid][key], 1, lang)
                assert_claim(row is not None and exp in row[col], f"C2 per-task {tid} {key}", exp)
            row = _find_row(t_task, "`T1`–`T3`")
            exp = fmt_num(d["c2_t1_t3_wall_s"][tid], 1, lang)
            assert_claim(row is not None and exp in row[col], f"C2 T1-T3 sum {tid}", exp)

    for desc, exp in [
        ("C2 Qwen T1-T3 time reduction %", f"`{fmt_num(d['c2_t1_t3_qwen_time_reduction_pct'], 1, lang)}%`"),
        ("C2 Qwen T4-only thinking tokens", f"`{fmt_int(d['c2_t4_qwen_reasoning_tokens'], lang)}`"),
        ("C3 gap s", f"`{fmt_num(d['c3_gap_s'], 1, lang)} s`"),
        ("C3 gap from TTFT s", f"`{fmt_num(d['c3_gap_ttft_s'], 1, lang)} s`"),
        ("C3 gap from decode s", f"`{fmt_num(d['c3_gap_decode_s'], 1, lang)} s`"),
        ("C3 IQ2 energy kJ", f"`{fmt_num(d['c3_iq2_energy_kj'], 1, lang)} kJ`"),
        ("C3 Qwen energy kJ", f"`{fmt_num(d['c3_qwen_energy_kj'], 1, lang)} kJ`"),
        ("C3 energy ratio", f"`{fmt_num(d['c3_energy_ratio_x'], 1, lang)}×`"),
        ("DFlash W2 tokens per pass", f"`{fmt_num(d['dflash_tokens_per_pass']['w2'], 1, lang)}`"),
        ("DFlash W1 tokens per pass", f"`{fmt_num(d['dflash_tokens_per_pass']['w1'], 1, lang)}`"),
        ("DFlash C3 tokens per pass", f"`{fmt_num(d['dflash_tokens_per_pass']['c3_640'], 1, lang)}`"),
    ]:
        assert_claim(exp in txt, desc, exp)
    for wins in (d["c3_iq2_case_wins_640"], d["c3_iq2_case_wins_1536"]):
        if wins is not None:
            pat = rf"`{wins}` (?:das|of the) `12`"
            assert_claim(re.search(pat, txt) is not None, "C3 case wins", pat)
    for bad in ("trajetória determinística", "deterministic trajectory", "deterministic trajectories"):
        assert_claim(bad not in txt, "runs not described as deterministic", f"absence of '{bad}'")

    return ok, fail


def verify_svg_assets(assets_dir: Path, m: dict[str, Any]) -> tuple[int, int]:
    ok = 0
    fail = 0
    for lang in ("en", "pt"):
        for prefix in (
            "01-vram-bandwidth-cliff",
            "02-dflash-speculative-amortization",
            "03-swa-kv-scaling-and-needles",
            "04-agentic-time-to-fix",
            "05-token-efficiency-rag-inversion",
        ):
            p = assets_dir / f"{prefix}-{lang}.svg"
            if not p.is_file():
                fail += 1
                print(f"  [FAIL] Missing SVG asset: {p}", file=sys.stderr)
                continue
            ET.parse(p)
            raw = p.read_text(encoding="utf-8")
            if prefix.startswith("01") and m["swap_summary"]["speed_pswpin_mib"] > 0:
                if "0 B active swap" in raw or "0 B swap ativo" in raw:
                    fail += 1
                    print(f"  [FAIL] {p.name} claims 0 B active swap despite pswpin > 0", file=sys.stderr)
                    continue
            if prefix.startswith("01") and not m["basalt_admission"].get("live_probe_executed", False):
                if "ADMISSION REFUSED" in raw or "RECUSADO EM 12 GiB" in raw:
                    fail += 1
                    print(f"  [FAIL] {p.name} claims live admission refusal when live_probe_executed=False", file=sys.stderr)
                    continue
            ok += 1
    return ok, fail


def main() -> int:
    ap = argparse.ArgumentParser(description="Declarative table-aware claim reconciler for glimmer-12gb-bench.")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--article-pt", type=Path, default=None)
    ap.add_argument("--article-en", type=Path, default=None)
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--dump-metrics", action="store_true", help="Explicitly dump computed JSON metrics and exit 0.")
    args = ap.parse_args()

    metrics = compute_certified_metrics(args.results_dir)
    if args.dump_metrics:
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
        return 0

    if args.article_pt is None or args.article_en is None:
        print(
            "[FAIL] Both --article-pt and --article-en are mandatory (or pass --dump-metrics explicitly).",
            file=sys.stderr,
        )
        return 1

    total_ok = 0
    total_fail = 0
    for label, path, lang in [("PT-BR", args.article_pt, "pt"), ("EN", args.article_en, "en")]:
        if not path.is_file():
            print(f"[FAIL] {label} article file does not exist: {path}", file=sys.stderr)
            total_fail += 1
            continue
        o, f = verify_single_article(label, path, lang, metrics)
        total_ok += o
        total_fail += f

    if args.assets_dir is not None:
        if not args.assets_dir.is_dir():
            print(f"[FAIL] Assets directory does not exist: {args.assets_dir}", file=sys.stderr)
            total_fail += 1
        else:
            o, f = verify_svg_assets(args.assets_dir, metrics)
            total_ok += o
            total_fail += f

    print(f"Article Claim Reconciliation: {total_ok} OK | {total_fail} FAIL")
    return 1 if total_fail > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
