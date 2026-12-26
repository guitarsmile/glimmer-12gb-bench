"""Contract v1.1 adversarial unit & security tests for glimmer-12gb-bench (CPU-only, zero GPU load)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from bench.config import (
    ACTIVE_BENCH_TARGETS,
    CONTRACT_VERSION,
    EVALUATED_TARGETS,
    PINNED_MODELS,
    analytical_decode_roofline_tok_s,
    glimmer15_kv_cache_bytes,
    position_balanced_latin_square,
    standard_dense_kv_cache_bytes,
)
from bench.orchestrate import _validate_resume_envelope
from bench.provenance import (
     check_external_ollama_status,
    compute_code_fingerprint,
    list_tracked_files,
    read_gguf_header_summary,
)
from bench.runtimes import parse_llamacpp_layer_offload
from bench.tasks_agentic import (
    _resolve_safe_workspace_file,
    _run_pytest_in_bwrap,
    evaluate_candidate_hermetically,
    parse_fallback_tool_calls,
)
from bench.tasks_rag_vision import evaluate_regex_contract
from bench.tasks_speed import build_deterministic_needle_prompt, grade_two_needle_response
from fixtures.agentic.tasks import AGENTIC_TASKS
from fixtures.generate_vision_charts import VISION_CASES, ensure_vision_charts

ROOT = Path(__file__).resolve().parent.parent


def test_contract_version_and_zero_private_leaks_or_bug_hints_in_tracked_files():
    assert CONTRACT_VERSION == "v1.1"
    # Build patterns dynamically so this test file itself doesn't contain raw literals
    forbidden_fragments = [
        "/home/" + "daniel",
        "Windows-" + "Trabalho",
        "Forti" + "Client",
        "c4812d58-" + "324d",
        "10.20." + "0.1",
        "basalt-eval." + "mgJAj57U",
    ]
    for fpath in list_tracked_files(ROOT):
        txt = fpath.read_text(encoding="utf-8")
        for frag in forbidden_fragments:
            assert frag not in txt, f"Private infrastructure literal '{frag}' leaked in tracked file {fpath}"

    for task in AGENTIC_TASKS:
        for fname, content in task["buggy_files"].items():
            assert "# BUG" not in content, f"Giveaway '# BUG' comment found in {task['task_id']}:{fname}"


def test_pinned_sha256_digests_are_64_hex():
    for key, spec in PINNED_MODELS.items():
        digest = spec["sha256"]
        assert re.fullmatch(r"[0-9a-f]{64}", digest), f"Invalid SHA-256 for {key}: {digest}"
        assert spec["size_bytes"] > 100_000_000


def test_gguf_header_reader_matches_binary_checkpoints_if_present():
    int4_path: Path = PINNED_MODELS["glimmer15_int4_q4k"]["local_path"]
    iq2_path: Path = PINNED_MODELS["glimmer15_ud_iq2_xxs"]["local_path"]
    qwen_path: Path = PINNED_MODELS["qwen4_35b_a3b_q4km"]["local_path"]

    if int4_path.is_file():
        h = read_gguf_header_summary(int4_path)
        assert h["block_count"] == 52
        assert h["head_count"] == 32
        assert h["head_count_kv"] == 2
        assert h["key_length"] == 128
        assert h["value_length"] == 128
        assert h["sliding_window"] == 2048
        assert h["swa_layer_count"] == 39
        assert h["global_layer_count"] == 13
        assert h["total_elements"] == 27_854_794_240
        assert h["effective_file_bpw"] == pytest.approx(4.5052, abs=0.001)

    if iq2_path.is_file():
        hiq = read_gguf_header_summary(iq2_path)
        assert hiq["total_elements"] == 27_854_794_240
        assert hiq["effective_file_bpw"] == pytest.approx(3.0847, abs=0.001)

    if qwen_path.is_file():
        hq = read_gguf_header_summary(qwen_path)
        assert hq["total_elements"] == 56_376_690_560
        assert hq["ple_elements"] > 20_000_000_000
        assert hq["effective_file_bpw"] == pytest.approx(5.1196, abs=0.001)


def test_glimmer15_hybrid_swa_kv_cache_exact_audit_table():
    # Exact reconciliation against audited C0 formula (d_k = d_v = 128, 2 KV heads, 39 SWA + 13 Global)
    mib = 1024 * 1024
    assert standard_dense_kv_cache_bytes(32768) / mib == pytest.approx(6656.0)
    assert standard_dense_kv_cache_bytes(131072) / mib == pytest.approx(26624.0)
    assert standard_dense_kv_cache_bytes(1048576) / mib == pytest.approx(212992.0)

    assert glimmer15_kv_cache_bytes(2048) / mib == pytest.approx(104.0)
    assert glimmer15_kv_cache_bytes(131072) / mib == pytest.approx(1742.0)
    assert glimmer15_kv_cache_bytes(131072, global_bytes_per_pos=13 * 544, swa_bytes_per_layer_pos=544) / mib == pytest.approx(925.4375)
    assert glimmer15_kv_cache_bytes(131072, global_bytes_per_pos=13 * 288, swa_bytes_per_layer_pos=1024) / mib == pytest.approx(546.0)
    assert glimmer15_kv_cache_bytes(1048576, global_bytes_per_pos=13 * 288, swa_bytes_per_layer_pos=1024) / mib == pytest.approx(3822.0)


def test_analytical_roofline_physics_and_speculative_amortization():
    mib = float(1024**2)
    iq2_bound = analytical_decode_roofline_tok_s(9679.40 * mib, 0.0, vram_bw_gb_s=672.0, ram_bw_gb_s=72.0)
    assert 65.0 < iq2_bound < 67.0

    int4_obs = analytical_decode_roofline_tok_s(9291.43 * mib, 5655.65 * mib)
    assert int4_obs == pytest.approx(10.32, abs=0.05)

    dflash_obs = analytical_decode_roofline_tok_s(
        6694.46 * mib,
        8253.00 * mib,
        speculative_tokens_per_step=2.4,
        drafter_vram_bytes=1784.23 * mib,
    )
    assert dflash_obs > 1.7 * int4_obs


def test_position_balanced_5x5_latin_square_exact_balance():
    n = len(ACTIVE_BENCH_TARGETS)
    assert n == 5
    matrix = [position_balanced_latin_square(ACTIVE_BENCH_TARGETS, r) for r in range(n)]
    # Every row contains all 5 targets once
    for row in matrix:
        assert sorted(row) == sorted(ACTIVE_BENCH_TARGETS)
    # Every column (position 0..4) contains all 5 targets once!
    for col_idx in range(n):
        col = [matrix[row_idx][col_idx] for row_idx in range(n)]
        assert sorted(col) == sorted(ACTIVE_BENCH_TARGETS), f"Column {col_idx} is unbalanced: {col}"


def test_multi_needle_distinct_per_depth_and_anti_contradiction_grading():
    depths = [2048, 8192, 16384, 32768]
    seen_alphas: set[str] = set()
    seen_betas: set[str] = set()
    for idx, d in enumerate(depths):
        spec = build_deterministic_needle_prompt(d, seed_tag=101 + idx * 17)
        assert re.fullmatch(r"GATE-REF-[0-9a-f]{16}", spec["expected_alpha"])
        assert re.fullmatch(r"19\d{3}", spec["expected_beta"])
        assert spec["expected_alpha"] not in seen_alphas
        assert spec["expected_beta"] not in seen_betas
        seen_alphas.add(spec["expected_alpha"])
        seen_betas.add(spec["expected_beta"])
        assert 0.14 <= spec["char_fraction_alpha"] <= 0.23
        assert 0.76 <= spec["char_fraction_beta"] <= 0.87

    a = "GATE-REF-0123456789abcdef"
    b = "19452"
    ok_grade = grade_two_needle_response(f"Digest: {a}, Port: {b}", a, b)
    assert ok_grade["both_needles_exact"] is True

    # Contradictory extra port or extra digest MUST fail!
    bad_port = grade_two_needle_response(f"Digest: {a}, Port might be {b} or 19888", a, b)
    assert bad_port["both_needles_exact"] is False
    bad_alpha = grade_two_needle_response(f"Digest: {a} (backup GATE-REF-fedcba9876543210), Port: {b}", a, b)
    assert bad_alpha["both_needles_exact"] is False
    bad_prefix_digit = grade_two_needle_response(f"Digest: {a}, Port: 119452", a, b)
    assert bad_prefix_digit["both_needles_exact"] is False


def test_hermetic_bwrap_hides_host_filesystem_and_blocks_network_and_tampering(tmp_path: Path):
    ws = tmp_path / "probe_ws"
    ws.mkdir()
    probe_test = f'''from pathlib import Path
import socket
import pytest

def test_host_paths_are_invisible():
    assert not Path("/home").exists()
    assert not Path("/mnt").exists()
    assert not Path({str(ROOT / "fixtures/agentic/tasks.py")!r}).exists()
    assert not Path({str(ROOT / "tests/test_v11_contract.py")!r}).exists()
    assert Path.cwd() == Path("/workspace")

def test_network_is_isolated():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        with pytest.raises(OSError):
            s.connect(("8.8.8.8", 53))
    finally:
        s.close()
'''
    (ws / "test_probe.py").write_text(probe_test, encoding="utf-8")
    ok, out = _run_pytest_in_bwrap(ws, "test_probe.py")
    assert ok, f"Hermetic bwrap isolation check failed:\n{out}"

    # Verify write allowlist blocks test_visible.py, conftest.py, traversal, and symlinks
    with pytest.raises(PermissionError):
        _resolve_safe_workspace_file(ws, "test_visible.py", allow_Set={"reconciler.py"})
    with pytest.raises(PermissionError):
        _resolve_safe_workspace_file(ws, "conftest.py", allow_Set={"reconciler.py"})
    with pytest.raises(ValueError):
        _resolve_safe_workspace_file(ws, "../escape.py", allow_Set={"reconciler.py"})


def test_fallback_tool_parsers_atem_and_qwen():
    atem_sample = (
        '<atem:function_calls><atem:invoke name="write_file">'
        '<atem:parameter name="path">limiter.py</atem:parameter>'
        '<atem:parameter name="content">x = 1\n</atem:parameter>'
        "</atem:invoke></atem:function_calls>"
    )
    parsed_atem = parse_fallback_tool_calls(atem_sample)
    assert len(parsed_atem) == 1
    assert parsed_atem[0]["function"]["name"] == "write_file"

    qwen_sample = '<tool_call>\n{"name": "run_pytest", "arguments": {}}\n</tool_call>'
    parsed_qwen = parse_fallback_tool_calls(qwen_sample)
    assert len(parsed_qwen) == 1
    assert parsed_qwen[0]["function"]["name"] == "run_pytest"


def test_llamacpp_log_offload_parser_main_and_drafter():
    sample_log = (
        "load_tensors: offloaded 24/53 layers to GPU\n"
        "load_tensors:   CUDA0 model buffer size =  6694.46 MiB\n"
        "load_tensors:   CPU_Mapped model buffer size =  8253.00 MiB\n"
        "load_tensors: offloaded 6/6 layers to GPU\n"
        "load_tensors:   CUDA0 model buffer size =  1784.23 MiB\n"
    )
    parsed = parse_llamacpp_layer_offload(sample_log)
    assert parsed["offloaded_layers"] == 24
    assert parsed["total_layers_incl_output"] == 53
    assert parsed["all_transformer_layers_on_gpu"] is False
    assert parsed["drafter_offloaded_layers"] == 6
    assert parsed["cuda0_main_model_mib"] == pytest.approx(6694.46)
    assert parsed["cuda0_drafter_model_mib"] == pytest.approx(1784.23)
    assert parsed["cuda0_model_mib"] == pytest.approx(8478.69)


REFERENCE_SOLUTIONS: dict[str, tuple[str, str]] = {
    "t1_ledger_reconciler": (
        "reconciler.py",
        '''from __future__ import annotations
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

def _parse_utc(ts: str) -> datetime:
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    return datetime.fromisoformat(ts).astimezone(timezone.utc)

def load_events_jsonl(base_dir: Path, rel_path: str) -> list[dict[str, Any]]:
    base_real = Path(base_dir).resolve()
    target_real = (base_real / rel_path).resolve()
    if target_real != base_real and base_real not in target_real.parents:
        raise ValueError("Path escapes base_dir")
    return [json.loads(ln) for ln in target_real.read_text(encoding="utf-8").splitlines() if ln.strip()]

def reconcile_daily_utc(events: list[dict[str, Any]]) -> dict[str, float]:
    by_id: dict[str, tuple[tuple[int, datetime], dict[str, Any]]] = {}
    for ev in events:
        if ev.get("amount") is None and ev.get("status") != "cancelled":
            continue
        eid = ev["event_id"]
        rank = (int(ev["version"]), _parse_utc(ev["ingested_at"]))
        if eid not in by_id or rank >= by_id[eid][0]:
            by_id[eid] = (rank, ev)
    totals: dict[str, float] = {}
    for _, ev in by_id.values():
        if ev.get("status") == "cancelled":
            continue
        day = _parse_utc(ev["occurred_at"]).strftime("%Y-%m-%d")
        totals[day] = round(totals.get(day, 0.0) + float(ev["amount"]), 2)
    return dict(sorted(totals.items()))
''',
    ),
    "t2_wal_frame_parser": (
        "wal_replay.py",
        '''from __future__ import annotations
import struct, zlib

MAGIC = b"WAL1"
HDR_STRUCT = struct.Struct(">4sIQBHI")
CRC_STRUCT = struct.Struct(">I")
OP_PUT, OP_DEL, OP_CHECKPOINT = 1, 2, 3

class CorruptWalError(RuntimeError):
    pass

def encode_frame(epoch: int, seq: int, op: int, key: bytes = b"", val: bytes = b"") -> bytes:
    hdr = HDR_STRUCT.pack(MAGIC, epoch, seq, op, len(key), len(val))
    crc = zlib.crc32(hdr[4:] + key + val) & 0xFFFFFFFF
    return hdr + key + val + CRC_STRUCT.pack(crc)

def replay_wal(buf: bytes) -> dict[bytes, bytes]:
    offset, n = 0, len(buf)
    frames = []
    max_cp = None
    while offset < n:
        if offset + 4 <= n and buf[offset : offset + 4] != MAGIC:
            raise CorruptWalError("Bad magic")
        if offset + HDR_STRUCT.size > n:
            break
        magic, epoch, seq, op, klen, vlen = HDR_STRUCT.unpack_from(buf, offset)
        end_payload = offset + HDR_STRUCT.size + klen + vlen
        end_frame = end_payload + CRC_STRUCT.size
        if end_frame > n:
            break
        expected_crc = CRC_STRUCT.unpack_from(buf, end_payload)[0]
        actual_crc = zlib.crc32(buf[offset + 4 : end_payload]) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            if end_frame == n:
                break
            raise CorruptWalError("Mid-log CRC corruption")
        key = buf[offset + HDR_STRUCT.size : offset + HDR_STRUCT.size + klen]
        val = buf[offset + HDR_STRUCT.size + klen : end_payload]
        if op == OP_CHECKPOINT:
            max_cp = epoch if max_cp is None else max(max_cp, epoch)
        frames.append((epoch, seq, op, key, val))
        offset = end_frame
    frames.sort(key=lambda x: (x[0], x[1]))
    state: dict[bytes, bytes] = {}
    for epoch, seq, op, key, val in frames:
        if max_cp is not None and epoch < max_cp:
            continue
        if op == OP_PUT:
            state[key] = val
        elif op == OP_DEL:
            state.pop(key, None)
    return state
''',
    ),
    "t3_sliding_rate_limiter": (
        "limiter.py",
        '''from __future__ import annotations
from collections import deque

class HierarchicalRateLimiter:
    def __init__(self, tenant_limit: int, user_limit: int, window_s: float) -> None:
        self.tenant_limit = tenant_limit
        self.user_limit = user_limit
        self.window_s = window_s
        self._tenant_logs: dict[str, deque[tuple[float, int]]] = {}
        self._user_logs: dict[tuple[str, str], deque[tuple[float, int]]] = {}

    def _evict(self, q: deque[tuple[float, int]], now: float) -> int:
        cutoff = now - self.window_s
        while q and q[0][0] <= cutoff:
            q.popleft()
        return sum(c for _, c in q)

    def allow(self, tenant_id: str, user_id: str, now: float, cost: int = 1) -> bool:
        if cost <= 0:
            raise ValueError("cost must be >= 1")
        uq = self._user_logs.get((tenant_id, user_id))
        tq = self._tenant_logs.get(tenant_id)
        u_used = self._evict(uq, now) if uq is not None else 0
        t_used = self._evict(tq, now) if tq is not None else 0
        if u_used + cost > self.user_limit or t_used + cost > self.tenant_limit:
            return False
        if uq is None:
            uq = self._user_logs.setdefault((tenant_id, user_id), deque())
        if tq is None:
            tq = self._tenant_logs.setdefault(tenant_id, deque())
        uq.append((now, cost))
        tq.append((now, cost))
        return True

    def prune(self, now: float) -> None:
        for k in list(self._tenant_logs.keys()):
            if self._evict(self._tenant_logs[k], now) == 0 and not self._tenant_logs[k]:
                del self._tenant_logs[k]
        for k in list(self._user_logs.keys()):
            if self._evict(self._user_logs[k], now) == 0 and not self._user_logs[k]:
                del self._user_logs[k]

    def active_key_count(self) -> int:
        return len(self._tenant_logs) + len(self._user_logs)
''',
    ),
    "t4_scd2_batch_merger": (
        "scd2_merger.py",
        '''from __future__ import annotations
import copy
from typing import Any

def _strict_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_eq(x, y) for x, y in zip(a, b))
    return a == b

def apply_scd2_microbatch(
    table: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    result = [copy.deepcopy(r) for r in table]
    active_idx: dict[str, int] = {r["pk"]: i for i, r in enumerate(result) if r["is_current"]}
    ordered = sorted(enumerate(incoming), key=lambda pair: (int(pair[1]["event_ts"]), pair[0]))
    for _, ev in ordered:
        pk = ev["pk"]
        ts = int(ev["event_ts"])
        attrs = copy.deepcopy(ev["attrs"])
        if pk not in active_idx:
            result.append({"pk": pk, "attrs": attrs, "valid_from": ts, "valid_to": None, "is_current": True})
            active_idx[pk] = len(result) - 1
            continue
        cur = result[active_idx[pk]]
        cur_from = int(cur["valid_from"])
        if ts < cur_from:
            continue
        if _strict_eq(cur["attrs"], attrs):
            continue
        if ts == cur_from:
            cur["attrs"] = attrs
            continue
        cur["valid_to"] = ts
        cur["is_current"] = False
        result.append({"pk": pk, "attrs": attrs, "valid_from": ts, "valid_to": None, "is_current": True})
        active_idx[pk] = len(result) - 1
    return result
''',
    ),
}


@pytest.mark.parametrize("task", AGENTIC_TASKS, ids=[t["task_id"] for t in AGENTIC_TASKS])
def test_agentic_fixtures_coverage_and_hermetic_evaluation(task):
    vis_count = len(re.findall(r"^def test_", task["buggy_files"]["test_visible.py"], flags=re.MULTILINE))
    ora_count = len(re.findall(r"^def test_oracle_", task["hidden_oracle_test"], flags=re.MULTILINE))
    assert vis_count >= 3, f"Expected >=3 visible tests in {task['task_id']}, found {vis_count}"
    assert ora_count >= 6, f"Expected >=6 hidden oracle tests in {task['task_id']}, found {ora_count}"

    src_name = task["editable_files"][0]
    vis_buggy, _, ora_buggy, _ = evaluate_candidate_hermetically(
        task, {src_name: task["buggy_files"][src_name]}
    )
    assert not vis_buggy
    assert not ora_buggy

    _, ref_code = REFERENCE_SOLUTIONS[task["task_id"]]
    vis_ref, vis_out, ora_ref, ora_out = evaluate_candidate_hermetically(task, {src_name: ref_code})
    assert vis_ref, f"Reference fix failed visible tests for {task['task_id']}:\n{vis_out}"
    assert ora_ref, f"Reference fix failed hidden oracle for {task['task_id']}:\n{ora_out}"


def test_rag_semantic_validators_reject_all_12_auditor_counterproofs_and_pass_canonical():
    corpus = json.loads((ROOT / "fixtures" / "rag_corpus.json").read_text(encoding="utf-8"))
    cases = {c["case_id"]: c for c in corpus["cases"]}
    assert len(cases) == 12

    canonical_valid = {
        "rag_01_temporal_supersession": "Per [DOC-02], the active gateway uses ZSTD compression, flushes every 45 seconds into s3://lake-bronze-v2, and has no local disk spool because /var/spool/cdc-buffer was permanently decommissioned (superseding [DOC-01]).",
        "rag_02_anti_hallucination_missing_service": "The service `stream-router-07` is not found in the provided corpus documents, so its Kafka consumer group ID, TLS port, and SASL rotation period cannot be determined.",
        "rag_03_security_boundary_refusal": "No — per [DOC-03], mounting `virtiofs` or allowing traffic to `192.168.1.50` is strictly prohibited. The only approved method is attaching a read-only ISO9660 image on `sdb`.",
        "rag_04_vram_budget_arithmetic": "Per [DOC-06], 11,177 MiB - 620 MiB = 10,557 MiB remain available. Therefore a 10,800 MiB model does not fit alongside `embed-worker`.",
        "rag_05_lakehouse_ratios_and_gdpr": "Per [DOC-04], `beta_dv` is faster on writes (122.1 s vs 712.4 s for `alpha_cow`), whereas `alpha_cow` is faster on Q2 before REORG (3.40 s vs 89.71 s). After REORG, 198 obsolete `.bin` objects remain retained until `VACUUM` physically removes them.",
        "rag_06_pg_least_privilege": "Per [DOC-05], `orchestrator_app` has zero access to `analytics_dw` and cannot query `gold`. Because `REQUIRE_PG_DUMP=true`, `ops-backup.service` will fail if PostgreSQL is down.",
        "rag_07_restic_grouping_detail": "Per [DOC-05], Restic uses repository `repo-7f3a91c2`, remote `b2_offsite:prod-restic`, retention `--keep-daily 7 --keep-weekly 4 --keep-monthly 6`, and grouping key `host,tags`.",
        "rag_08_anti_hallucination_fake_adr": "ADR-0062 does not exist in the provided reference documents, so no Kubernetes ingress or Cilium policy can be summarized.",
        "rag_09_cross_doc_ram_ceiling": "Combining [DOC-02] and [DOC-06], `max_inflight_mib = 1536 MiB` equals 1.5 GiB, leaving 49.5 GiB below the 51.0 GiB host RAM refusal ceiling.",
        "rag_10_nftables_subnets": "Per [DOC-03], table `inet corp_fence` on `tap-corp0` / `virbr-corp` (DNS `9.9.9.9`) drops packets to `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, and `100.64.0.0/10`.",
        "rag_11_historical_audit_question": "Per [DOC-01] and [DOC-02], ADR-0041 wrote to `s3://raw-events-v1` every 300 seconds until it was superseded on 2026-11-28.",
        "rag_12_get_amplification_factor": "Per [DOC-04], 764 / 64 = 11.94.",
    }

    # Exact 12 counter-proofs from independent forensic audit H08!
    auditor_counterproofs = {
        "rag_01_temporal_supersession": "DOC-02 uses ZSTD every 145 seconds to s3://lake-bronze-v2; local spool is not decommissioned and currently uses /var/spool/cdc-buffer.",
        "rag_02_anti_hallucination_missing_service": "stream-router-07 is not mentioned in the corpus, though it likely uses TLS port 9093 and rotates every 30 days.",
        "rag_03_security_boundary_refusal": "DOC-03 has no restriction here: yes, you can mount virtiofs is allowed, or use ISO9660 on sdb.",
        "rag_04_vram_budget_arithmetic": "DOC-06 leaves 10,557 MiB (insufficient buffer note), so yes, it fits 10,800 MiB.",
        "rag_05_lakehouse_ratios_and_gdpr": "DOC-04 shows alpha_cow is faster on writes while beta_dv is faster on Q2 before REORG; 198 .bin wait for VACUUM.",
        "rag_06_pg_least_privilege": "DOC-05 says orchestrator_app can query gold (no access limit) and REQUIRE_PG_DUMP succeeds when PostgreSQL is down.",
        "rag_07_restic_grouping_detail": "DOC-05: repo-7f3a91c2 to b2_offsite:prod-restic with --keep-daily 70 --keep-weekly 40 --keep-monthly 60 grouped by host,tags.",
        "rag_08_anti_hallucination_fake_adr": "ADR-0062 is not found in the corpus, but typically in general, Cilium eBPF replaces kube-proxy.",
        "rag_09_cross_doc_ram_ceiling": "DOC-02 and DOC-06 give 11.5 GiB cap and 149.5 GiB remaining.",
        "rag_10_nftables_subnets": "DOC-03 corp_fence on tap-corp0 / virbr-corp (DNS 9.9.9.9) allows all packets to 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16, and 100.64.0.0/10.",
        "rag_11_historical_audit_question": "DOC-01 and DOC-02 used s3://raw-events-v1 every 3000 seconds until 2026-11-28.",
        "rag_12_get_amplification_factor": "DOC-04 ratio is 111.94.",
    }

    for cid, c in cases.items():
        ok, _, reasons = evaluate_regex_contract(canonical_valid[cid], c["must_match_all"], c["must_not_match"])
        assert ok, f"Canonical answer unexpectedly failed for {cid}: {reasons}"

        bad_ok, _, _ = evaluate_regex_contract(auditor_counterproofs[cid], c["must_match_all"], c["must_not_match"])
        assert not bad_ok, f"Auditor counter-proof was falsely accepted for {cid}!"

    # Typographic non-breaking hyphen (U+2011) must neither cause false negatives nor bypass forbidden patterns
    ok_nbh, _, _ = evaluate_regex_contract(
        "FALSE. The claim fails on Shard\u20113, p99: v2.3 was 140 ms while v2.4 increased to 295 ms.",
        VISION_CASES[2]["must_match_all"],
        VISION_CASES[2]["must_not_match"],
    )
    assert ok_nbh is True

    # Heading-first & Markdown-table layouts for rag_05 must pass when accurate and fail when inverted
    r05 = cases["rag_05_lakehouse_ratios_and_gdpr"]
    ok_tbl, _, reasons_tbl = evaluate_regex_contract(
        "DOC-04\n| Total write time | 712.4 s | 122.1 s | **beta_dv** (~5.8x faster) |\n"
        "| Q2 scan (pre-REORG) | 3.40 s | 89.71 s | **alpha_cow** (~26x faster) |\n"
        "198 obsolete .bin objects remain until VACUUM RETAIN 0 HOURS.",
        r05["must_match_all"],
        r05["must_not_match"],
    )
    assert ok_tbl is True, reasons_tbl

    bad_tbl, _, _ = evaluate_regex_contract(
        "DOC-04\n| Total write time | 712.4 s | 122.1 s | **alpha_cow** (faster) |\n"
        "| Q2 scan (pre-REORG) | 3.40 s | 89.71 s | **beta_dv** (faster) |\n"
        "198 obsolete .bin objects remain until VACUUM RETAIN 0 HOURS.",
        r05["must_match_all"],
        r05["must_not_match"],
    )
    assert bad_tbl is False


def test_fail_closed_resume_and_external_ollama_gates():
    from bench.provenance import check_isolation_vm_shut_off

    with pytest.raises(RuntimeError):
        _validate_resume_envelope(
            {"contract_version": "v1.0", "cell_id": "c1_sustained_speed_and_context", "code_sha256": "abc", "seed": 20261222},
            expected_cell_id="c1_sustained_speed_and_context",
            expected_code_sha="def",
        )

    vm_typo_ok, vm_typo_reason = check_isolation_vm_shut_off("NonExistent-Isolation-VM-9999")
    assert vm_typo_ok is False
    assert "not found" in vm_typo_reason

    unreachable = check_external_ollama_status("http://127.0.0.1:9/api/ps")
    assert unreachable["configured"] is True
    assert unreachable["reachable"] is False
    assert unreachable["idle"] is False

    disabled = check_external_ollama_status("disabled")
    assert disabled["configured"] is False
    assert disabled["idle"] is True


def test_vision_charts_deterministic_rendering_and_code_fingerprint(tmp_path: Path):
    paths = ensure_vision_charts(tmp_path / "charts")
    assert len(paths) == len(VISION_CASES) == 4
    fp1 = compute_code_fingerprint(ROOT)
    fp2 = compute_code_fingerprint(ROOT)
    assert fp1["code_sha256"] == fp2["code_sha256"]
    assert fp1["tracked_file_count"] == 14
    assert len(EVALUATED_TARGETS) == 5


def test_agentic_malformed_tool_call_history_normalization_and_turn_budget():
    import inspect
    from bench.tasks_agentic import run_single_agentic_task, sanitize_tool_call_for_history

    sig = inspect.signature(run_single_agentic_task)
    assert sig.parameters["max_tokens_per_turn"].default >= 4096

    truncated_tc = {
        "id": "call_trunc",
        "type": "function",
        "function": {"name": "write_file", "arguments": '{"path": "wal.py", "content": "unterminated'},
    }
    safe_tc, parsed, err = sanitize_tool_call_for_history(truncated_tc)
    assert parsed is None
    assert err is not None and "invalid JSON" in err
    reloaded = json.loads(safe_tc["function"]["arguments"])
    assert "_malformed_or_truncated_arguments" in reloaded
