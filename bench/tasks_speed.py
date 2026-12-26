"""Cells C0 (Admission, GGUF Binary Headers & Sensitivity Roofline) and C1 (Sustained Fixed-Budget Speed & Multi-Needle)."""

from __future__ import annotations

import hashlib
import random
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench.config import (
    HARDWARE_SPECS,
    PINNED_MODELS,
    SEED,
    analytical_decode_roofline_tok_s,
    glimmer15_kv_cache_bytes,
    standard_dense_kv_cache_bytes,
)
from bench.provenance import read_gguf_header_summary, run_preflight_checks
from bench.runtimes import (
    RunningServer,
    chat_completion_instrumented,
    probe_basalt_admission,
    start_target_server,
)
from bench.telemetry import TelemetrySampler

SPEED_PROMPTS: list[dict[str, Any]] = [
    {
        "workload_id": "w1_structured_code",
        "title": "Fixed-Budget Sustained Generation — Structured Python Protocol & State Machine",
        "effort": "low",
        "max_tokens": 768,
        "messages": [
            {
                "role": "system",
                "content": "You are a systems engineer. Output clean, self-contained Python 3.12 code with type annotations and docstrings.",
            },
            {
                "role": "user",
                "content": (
                    "Implement a deterministic Python module containing:\n"
                    "1. `TokenBucketCluster` with per-route burst, monotonic refill, and JSON snapshot export/import.\n"
                    "2. `FrameCodec` encoding big-endian length-prefixed frames with CRC32 validation and streaming incremental feed.\n"
                    "3. Six thorough `unittest.TestCase` methods exercising edge cases. Output the complete module."
                ),
            },
        ],
    },
    {
        "workload_id": "w2_analytical_prose",
        "title": "Fixed-Budget Sustained Generation — Systems Memory-Hierarchy Analysis",
        "effort": "low",
        "max_tokens": 768,
        "messages": [
            {
                "role": "system",
                "content": "You are a computer architecture researcher writing concise, direct technical prose.",
            },
            {
                "role": "user",
                "content": (
                    "Write a detailed 4-section technical analysis comparing memory-bandwidth bottlenecks during single-stream "
                    "autoregressive LLM decoding across GDDR7 VRAM, PCIe 5.0 x16 interconnects, and dual-channel DDR5 host memory. "
                    "Contrast dense transformers, sparse Mixture-of-Experts routing, sliding-window KV rings, and block speculative verification."
                ),
            },
        ],
    },
]


def build_deterministic_needle_prompt(approx_tokens: int, seed_tag: int) -> dict[str, Any]:
    """Builds a deterministic synthetic telemetry digest containing two distinct facts at ~18% and ~82% block depth.

    Fact Alpha: 16-hex cryptographic audit digest (`GATE-REF-<16hex>`, 64 bits of entropy).
    Fact Beta: 5-digit loopback TCP port (`19100..19999`).
    Distinct `seed_tag` values per depth guarantee facts are never reused across context depths.
    """
    rng = random.Random(SEED + approx_tokens * 31 + seed_tag)
    hex_digest = f"{rng.getrandbits(64):016x}"
    code_alpha = f"GATE-REF-{hex_digest}"
    port_beta = str(rng.randint(19100, 19999))

    num_blocks = max(12, approx_tokens // 80)
    idx_a = max(1, int(round(num_blocks * 0.18)))
    idx_b = min(num_blocks - 2, int(round(num_blocks * 0.82)))

    blocks: list[str] = [
        "# Synthetic Telemetry & Architecture Digest — Verification Corpus\n"
        "Answer the question at the end using ONLY the exact facts embedded in the modules below.\n"
    ]
    subsystems = ["ingest_gateway", "catalog_wal", "compaction_worker", "shard_router", "kv_allocator", "fence_hook"]
    for i in range(num_blocks):
        sub = subsystems[i % len(subsystems)]
        h = hashlib.sha256(f"{approx_tokens}:{seed_tag}:{i}".encode()).hexdigest()[:12]
        if i == idx_a:
            blocks.append(
                f"## Module {i:04d} ({sub}_{h})\n"
                f"CRITICAL AUDIT FACT ALPHA: The quorum verification digest for vault partition `zeta-09` "
                f"is `{code_alpha}`. Retain this exact identifier for post-incident verification.\n"
            )
        elif i == idx_b:
            blocks.append(
                f"## Module {i:04d} ({sub}_{h})\n"
                f"CRITICAL AUDIT FACT BETA: The isolated mTLS diagnostic listener on `zeta-09` binds strictly to "
                f"loopback TCP port `{port_beta}` with zero external exposure.\n"
            )
        else:
            lat = 1.5 + (i % 37) * 0.25
            tput = 1200 + (i * 73) % 8400
            blocks.append(
                f"## Module {i:04d} ({sub}_{h})\n"
                f"Routine steady-state telemetry for worker `{sub}` batch `{i}`: median commit latency `{lat:.2f} ms`, "
                f"sustained throughput `{tput} ops/s`, batch_tag `{h}`, buffer watermark nominal, zero retries observed.\n"
            )

    blocks.append(
        "\n## Verification Question\n"
        "For vault partition `zeta-09`, reply on a single compact line stating:\n"
        "1) the exact quorum verification digest, and 2) the exact loopback TCP port number."
    )
    prompt_text = "\n".join(blocks)
    pos_a = prompt_text.index(code_alpha)
    pos_b = prompt_text.index(port_beta)
    total_chars = max(1, len(prompt_text))
    return {
        "prompt_text": prompt_text,
        "expected_alpha": code_alpha,
        "expected_beta": port_beta,
        "num_blocks": num_blocks,
        "block_index_alpha": idx_a,
        "block_index_beta": idx_b,
        "char_fraction_alpha": round(pos_a / total_chars, 4),
        "char_fraction_beta": round(pos_b / total_chars, 4),
        "char_span_between_needles": pos_b - pos_a,
    }


def grade_two_needle_response(answer: str, expected_alpha: str, expected_beta: str) -> dict[str, Any]:
    """Strict boundary + anti-contradiction evaluator for two-needle retrieval."""
    norm = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", answer or "")
    found_alphas = set(re.findall(r"\bGATE-REF-[0-9a-fA-F]{16}\b", norm))
    found_ports = set(re.findall(r"(?<![0-9.])19\d{3}(?![0-9]|\.[0-9])", norm))

    alpha_exact = {s.lower() for s in found_alphas} == {expected_alpha.lower()}
    beta_exact = found_ports == {expected_beta}
    contradictory_alpha = sorted(s for s in found_alphas if s.lower() != expected_alpha.lower())
    contradictory_ports = sorted(s for s in found_ports if s != expected_beta)

    return {
        "needle_alpha_hit": alpha_exact,
        "needle_beta_hit": beta_exact,
        "both_needles_exact": bool(alpha_exact and beta_exact),
        "contradictory_alphas": contradictory_alpha,
        "contradictory_ports": contradictory_ports,
    }


def run_cell0_admission_and_roofline(out_dir: Path) -> dict[str, Any]:
    """Computes binary-verified GGUF header metadata, logical vs physical KV scaling, and Roofline sensitivity curves."""
    out_dir.mkdir(parents=True, exist_ok=True)

    gguf_headers: dict[str, Any] = {}
    for mkey in ("glimmer15_int4_q4k", "glimmer15_ud_iq2_xxs", "glimmer15_dflash_int4", "qwen4_35b_a3b_q4km"):
        mpath: Path = PINNED_MODELS[mkey]["local_path"]
        if mpath.is_file():
            gguf_headers[mkey] = read_gguf_header_summary(mpath)

    contexts = [2048, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
    kv_scaling: list[dict[str, Any]] = []
    for ctx in contexts:
        # Exact logical KV occupancy from GGUF header: 52 layers (39 SWA-2048 + 13 Global), 2 KV heads, d_k = d_v = 128
        kv_fp16 = glimmer15_kv_cache_bytes(ctx, global_bytes_per_pos=13 * 1024, swa_bytes_per_layer_pos=1024)
        kv_q8_0 = glimmer15_kv_cache_bytes(ctx, global_bytes_per_pos=13 * 544, swa_bytes_per_layer_pos=544)
        kv_nvfp4_hybrid = glimmer15_kv_cache_bytes(ctx, global_bytes_per_pos=13 * 288, swa_bytes_per_layer_pos=1024)
        kv_std_gqa8 = standard_dense_kv_cache_bytes(ctx)
        kv_scaling.append(
            {
                "context_tokens": ctx,
                "standard_dense_30b_gqa8_fp16_mib": round(kv_std_gqa8 / (1024**2), 2),
                "glimmer15_fp16_mib": round(kv_fp16 / (1024**2), 2),
                "glimmer15_q8_0_mib": round(kv_q8_0 / (1024**2), 2),
                "glimmer15_nvfp4_mib": round(kv_nvfp4_hybrid / (1024**2), 2),
                "fp16_compression_vs_standard_x": round(kv_std_gqa8 / max(1, kv_fp16), 2),
                "compression_ratio_vs_standard_fp16": round(kv_std_gqa8 / max(1, kv_nvfp4_hybrid), 2),
            }
        )

    runtime_physical_kv_notes = {
        "basalt_v0_10_0_ring_4096": {
            "description": "Basalt v0.10.0 allocates 4,096-slot circular BF16 rings for the 39 local SWA layers (156.0 MiB fixed) + 288 B/layer/pos NVFP4 for the 13 global layers.",
            "local_ring_bf16_mib": 156.0,
            "at_1m_total_kv_mib": round(156.0 + (1048576 * 13 * 288) / (1024**2), 2),
        },
        "llamacpp_b13636_swa_padded": {
            "description": "llama.cpp b13636 allocates a 2,560-cell padded ring for the 39 SWA layers (~51.80 MiB in Q8_0) + full-context cells for the 13 global layers (~248.62 MiB at 36,864 context in Q8_0).",
            "swa_cells_allocated": 2560,
            "at_36864_q8_0_total_kv_mib": 300.42,
        },
    }

    # First-order Roofline sensitivity regimes anchored to observed buffer placements (MiB = 2^20 B, GB/s = 10^9 B/s)
    mib = float(1024**2)
    gib = float(1024**3)
    roofline_sensitivity = {
        "glimmer15_int4_observed_34gpu_19cpu_nodraft": {
            "vram_mapped_mib": 9291.43,
            "ram_mapped_mib": 5655.65,
            "spec_tokens_per_step": 1.0,
            "roofline_tok_s": round(analytical_decode_roofline_tok_s(9291.43 * mib, 5655.65 * mib), 2),
        },
        "glimmer15_int4_observed_24gpu_29cpu_dflash_k2_4": {
            "vram_mapped_mib": 6694.46,
            "drafter_vram_mib": 1784.23,
            "ram_mapped_mib": 8253.00,
            "spec_tokens_per_step": 2.4,
            "roofline_tok_s": round(
                analytical_decode_roofline_tok_s(
                    6694.46 * mib,
                    8253.00 * mib,
                    speculative_tokens_per_step=2.4,
                    drafter_vram_bytes=1784.23 * mib,
                ),
                2,
            ),
        },
        "glimmer15_iq2xxs_observed_53gpu_embd_cpu": {
            "vram_mapped_mib": 9679.40,
            "ram_active_mib": 0.0,
            "spec_tokens_per_step": 1.0,
            "roofline_tok_s": round(analytical_decode_roofline_tok_s(9679.40 * mib, 0.0), 2),
        },
        "qwen4_moe_q4km_active_slice_band_low_ddr5": {
            "vram_active_gib": 1.50,
            "ram_active_gib": 0.85,
            "note": "Parametric MoE active-slice illustration (attention+shared in GDDR7; routed 8/256 experts + PLE row lookup in DDR5/L3).",
            "spec_tokens_per_step": 1.0,
            "roofline_tok_s": round(analytical_decode_roofline_tok_s(1.50 * gib, 0.85 * gib), 2),
        },
        "qwen4_moe_q4km_active_slice_band_high_ddr5": {
            "vram_active_gib": 1.65,
            "ram_active_gib": 1.35,
            "note": "Conservative uncached DDR5 MoE active-slice assumption (no 96 MiB 3D V-Cache reuse across tokens).",
            "spec_tokens_per_step": 1.0,
            "roofline_tok_s": round(analytical_decode_roofline_tok_s(1.65 * gib, 1.35 * gib), 2),
        },
    }

    basalt_glimmer_pack = PINNED_MODELS["glimmer15_basalt_nvfp4"]["local_path"]
    basalt_admission: dict[str, Any] = {
        "documented_main_card_weights_gib": 14.6,
        "documented_drafter_gib": 1.74,
        "rtx_5070_total_vram_gib": round(HARDWARE_SPECS["gpu_vram_total_mib"] / 1024.0, 3),
        "fits_single_12gib_card_theoretically": False,
        "live_probe_executed": False,
        "admission_status": "theoretical_budget_exceeded_not_live_probed",
    }
    if basalt_glimmer_pack.is_file():
        probe = probe_basalt_admission(basalt_glimmer_pack, out_dir / "basalt_glimmer15_admission.log")
        basalt_admission["live_probe_executed"] = True
        basalt_admission["admission_status"] = "live_probe_admitted" if probe["admitted"] else "live_probe_refused"
        basalt_admission["live_probe"] = probe

    return {
        "cell": "c0_admission_and_roofline",
        "hardware_specs": HARDWARE_SPECS,
        "gguf_architecture_headers": gguf_headers,
        "kv_cache_scaling": kv_scaling,
        "runtime_physical_kv_notes": runtime_physical_kv_notes,
        "analytical_roofline": roofline_sensitivity,
        "basalt_nvfp4_glimmer15_admission": basalt_admission,
    }


def run_speed_workloads_on_server(
    server: RunningServer,
    replicate_idx: int,
    code_sha256: str,
    window_preflight: dict[str, Any],
) -> list[dict[str, Any]]:
    """Runs warmup + W1/W2 fixed-budget generation workloads with 250 ms hardware & process RSS telemetry."""
    _ = chat_completion_instrumented(
        server,
        [{"role": "user", "content": "Reply with the single word READY."}],
        max_tokens=32,
        temperature=0.0,
    )

    records: list[dict[str, Any]] = []
    for wl in SPEED_PROMPTS:
        started_utc = datetime.now(timezone.utc).isoformat()
        sampler = TelemetrySampler(interval_s=0.25, server_pid=server.pid)
        sampler.start()
        try:
            res = chat_completion_instrumented(
                server,
                wl["messages"],
                max_tokens=wl["max_tokens"],
                temperature=0.0,
            )
        finally:
            hw = sampler.stop()
        completed_utc = datetime.now(timezone.utc).isoformat()
        records.append(
            {
                "run_id": str(uuid.uuid4()),
                "code_sha256": code_sha256,
                "started_at_utc": started_utc,
                "completed_at_utc": completed_utc,
                "target_id": server.target.target_id,
                "replicate": replicate_idx,
                "workload_id": wl["workload_id"],
                "max_tokens_budget": wl["max_tokens"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "reasoning_tokens": res["reasoning_tokens"],
                "reasoning_token_source": res["reasoning_token_source"],
                "answer_tokens": res["answer_tokens"],
                "ttft_s": res["ttft_s"],
                "time_to_first_answer_s": res["time_to_first_answer_s"],
                "decode_wall_s": res["decode_wall_s"],
                "total_wall_s": res["total_wall_s"],
                "prefill_tok_s": res["prefill_tok_s"],
                "decode_tok_s": res["decode_tok_s"],
                "itl_p50_ms": res["itl_p50_ms"],
                "itl_p95_ms": res["itl_p95_ms"],
                "chunk_count": res["chunk_count"],
                "tokens_per_chunk_mean": res["tokens_per_chunk_mean"],
                "finish_reason": res["finish_reason"],
                "server_timings": res["server_timings"],
                "raw_usage": res["raw_usage"],
                "server_placement": server.extra_meta,
                "window_preflight_ok": window_preflight["ok"],
                "telemetry": hw,
            }
        )
    return records


def run_context_needle_sweep_for_target(
    target_id: str,
    log_dir: Path,
    code_sha256: str,
    context_depths: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Measures first-event TTFT, effective prefill, VRAM growth, and strict two-needle retrieval across depths."""
    depths = context_depths or [2048, 8192, 16384, 32768]
    max_ctx = max(depths) + 4096
    win_pf = run_preflight_checks(require_clean_gpu=True)
    if not win_pf["ok"]:
        raise RuntimeError(f"Window preflight failed before C1 needle {target_id}: {win_pf['failures']}")

    server = start_target_server(
        target_id,
        log_dir,
        ctx_size=max_ctx,
        reasoning_effort="low",
        enable_vision=False,
        log_tag="c1_needle",
    )
    results: list[dict[str, Any]] = []
    try:
        _ = chat_completion_instrumented(
            server,
            [{"role": "user", "content": "Say OK."}],
            max_tokens=24,
            temperature=0.0,
        )
        for depth_idx, depth in enumerate(depths):
            spec = build_deterministic_needle_prompt(depth, seed_tag=101 + depth_idx * 17)
            started_utc = datetime.now(timezone.utc).isoformat()
            sampler = TelemetrySampler(interval_s=0.25, server_pid=server.pid)
            sampler.start()
            try:
                res = chat_completion_instrumented(
                    server,
                    [{"role": "user", "content": spec["prompt_text"]}],
                    max_tokens=256,
                    temperature=0.0,
                )
            finally:
                hw = sampler.stop()
            completed_utc = datetime.now(timezone.utc).isoformat()
            ans = res["content"]
            grade = grade_two_needle_response(ans, spec["expected_alpha"], spec["expected_beta"])
            est_token_span = int(
                round(res["prompt_tokens"] * (spec["char_fraction_beta"] - spec["char_fraction_alpha"]))
            )
            results.append(
                {
                    "run_id": str(uuid.uuid4()),
                    "code_sha256": code_sha256,
                    "started_at_utc": started_utc,
                    "completed_at_utc": completed_utc,
                    "target_id": target_id,
                    "target_depth_approx": depth,
                    "configured_ctx_size": max_ctx,
                    "prompt_tokens": res["prompt_tokens"],
                    "estimated_needle_token_span": est_token_span,
                    "char_fraction_alpha": spec["char_fraction_alpha"],
                    "char_fraction_beta": spec["char_fraction_beta"],
                    "completion_tokens": res["completion_tokens"],
                    "reasoning_tokens": res["reasoning_tokens"],
                    "reasoning_token_source": res["reasoning_token_source"],
                    "answer_tokens": res["answer_tokens"],
                    "ttft_s": res["ttft_s"],
                    "prefill_tok_s": res["prefill_tok_s"],
                    "decode_tok_s": res["decode_tok_s"],
                    "total_wall_s": res["total_wall_s"],
                    "finish_reason": res["finish_reason"],
                    **grade,
                    "expected_alpha": spec["expected_alpha"],
                    "expected_beta": spec["expected_beta"],
                    "answer_content": ans,
                    "reasoning_content": res["reasoning_content"],
                    "raw_usage": res["raw_usage"],
                    "server_timings": res["server_timings"],
                    "server_placement": server.extra_meta,
                    "window_preflight_ok": win_pf["ok"],
                    "telemetry": hw,
                }
            )
    finally:
        server.stop()
    return results
