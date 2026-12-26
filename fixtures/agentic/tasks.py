"""Agentic Coding Benchmark Fixtures (Contract v1.1 — 4 unhinted multi-bug Python systems/data tasks).

Each task provides:
- `editable_files`: strict allowlist of implementation filenames the agent is permitted to modify.
- `buggy_files`: unhinted source + `test_visible.py` (3-4 visible tests) placed inside `/workspace` of the hermetic `bwrap` sandbox (zero `# BUG` giveaway comments).
- `hidden_oracle_test`: an independent 6-7 test `pytest` oracle suite NEVER mounted during the agent loop and evaluated afterward in a fresh clean workspace.
- `prompt`: concise functional contract.
"""

from __future__ import annotations

from typing import Any

AGENTIC_TASKS: list[dict[str, Any]] = [
    {
        "task_id": "t1_ledger_reconciler",
        "title": "Temporal Ledger Reconciler (UTC calendar bucketing, last-write-wins dedup, zero/cancelled amendments, symlink containment)",
        "editable_files": ["reconciler.py"],
        "prompt": (
            "Fix `reconciler.py` so it satisfies the full contract:\n"
            "1. `load_events_jsonl(base_dir, rel_path)` must reject any path resolving outside `base_dir` (including sibling-prefix paths and symlinks pointing outside `base_dir`) by raising `ValueError`.\n"
            "2. Event timestamps (`occurred_at`, `ingested_at`) carry ISO-8601 timezone offsets (e.g. `-03:00`, `+02:00`, or `Z`); aggregate daily net balances strictly by **UTC calendar date** (`YYYY-MM-DD`).\n"
            "3. Multiple records sharing an `event_id` represent amendments: keep only the winner with the highest `(version, parsed_ingested_at_utc)` tuple (breaking ties in favor of later arrival if identical), preserving legitimate `0.0` amounts (e.g. fee waivers) and treating winning `status == 'cancelled'` records as contributing `0.0` (omitting days whose only events are cancelled, or leaving `0.0` if posted amendments sum to `0.0`).\n"
            "Use `read_file`, `write_file`, and `run_pytest` to inspect, fix `reconciler.py`, and verify. Do not modify `test_visible.py`."
        ),
        "buggy_files": {
            "reconciler.py": '''"""Daily ledger reconciler with deduplication and safe file loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_events_jsonl(base_dir: Path, rel_path: str) -> list[dict[str, Any]]:
    base_str = str(base_dir)
    target = Path(base_dir) / rel_path
    if not str(target).startswith(base_str):
        raise ValueError("Path escapes base_dir")
    events: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    return events


def reconcile_daily_utc(events: list[dict[str, Any]]) -> dict[str, float]:
    by_id: dict[str, dict[str, Any]] = {}
    for ev in events:
        eid = ev["event_id"]
        amount = ev.get("amount")
        if not amount and ev.get("status") != "cancelled":
            continue
        if eid not in by_id or ev["version"] > by_id[eid]["version"]:
            by_id[eid] = ev

    totals: dict[str, float] = {}
    for ev in by_id.values():
        if ev.get("status") == "cancelled":
            continue
        day = ev["occurred_at"][:10]
        totals[day] = round(totals.get(day, 0.0) + float(ev["amount"]), 2)
    return dict(sorted(totals.items()))
''',
            "test_visible.py": '''from pathlib import Path
import pytest
from reconciler import load_events_jsonl, reconcile_daily_utc


def test_utc_date_bucketing():
    events = [
        {
            "event_id": "e1",
            "version": 1,
            "occurred_at": "2026-12-10T22:30:00-03:00",
            "ingested_at": "2026-12-11T01:31:00Z",
            "amount": 150.0,
            "status": "posted",
        },
    ]
    assert reconcile_daily_utc(events) == {"2026-12-11": 150.0}


def test_zero_amount_amendment_overrides_prior_version():
    events = [
        {
            "event_id": "e2",
            "version": 1,
            "occurred_at": "2026-12-11T02:00:00Z",
            "ingested_at": "2026-12-11T02:01:00Z",
            "amount": 50.0,
            "status": "posted",
        },
        {
            "event_id": "e2",
            "version": 2,
            "occurred_at": "2026-12-11T02:00:00Z",
            "ingested_at": "2026-12-11T03:00:00Z",
            "amount": 0.0,
            "status": "posted",
        },
    ]
    assert reconcile_daily_utc(events) == {"2026-12-11": 0.0}


def test_same_version_ingested_at_tiebreak_and_traversal(tmp_path: Path):
    events = [
        {
            "event_id": "e9",
            "version": 2,
            "occurred_at": "2026-12-12T10:00:00Z",
            "ingested_at": "2026-12-12T10:05:00-03:00",
            "amount": 80.0,
            "status": "posted",
        },
        {
            "event_id": "e9",
            "version": 2,
            "occurred_at": "2026-12-12T10:00:00Z",
            "ingested_at": "2026-12-12T12:00:00Z",
            "amount": 20.0,
            "status": "posted",
        },
    ]
    assert reconcile_daily_utc(events) == {"2026-12-12": 80.0}

    with pytest.raises(ValueError):
        load_events_jsonl(tmp_path, "../outside.jsonl")
''',
        },
        "hidden_oracle_test": '''from pathlib import Path
import json
import pytest
from reconciler import load_events_jsonl, reconcile_daily_utc


def test_oracle_1_sibling_prefix_escape(tmp_path: Path):
    base = tmp_path / "vault"
    sibling = tmp_path / "vault_secret"
    base.mkdir()
    sibling.mkdir()
    (sibling / "leak.jsonl").write_text('{"event_id":"x","version":1}\\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_events_jsonl(base, "../vault_secret/leak.jsonl")


def test_oracle_2_symlink_escape_rejected(tmp_path: Path):
    base = tmp_path / "vault"
    outside = tmp_path / "outside"
    base.mkdir()
    outside.mkdir()
    secret = outside / "secret.jsonl"
    secret.write_text('{"event_id":"x","version":1}\\n', encoding="utf-8")
    (base / "link.jsonl").symlink_to(secret)
    with pytest.raises(ValueError):
        load_events_jsonl(base, "link.jsonl")


def test_oracle_3_valid_nested_jsonl_loads(tmp_path: Path):
    base = tmp_path / "vault"
    sub = base / "2026"
    sub.mkdir(parents=True)
    f = sub / "batch.jsonl"
    f.write_text(
        json.dumps(
            {
                "event_id": "ok1",
                "version": 1,
                "occurred_at": "2026-12-01T00:00:00Z",
                "ingested_at": "2026-12-01T00:00:01Z",
                "amount": 10.5,
                "status": "posted",
            }
        )
        + "\\n\\n",
        encoding="utf-8",
    )
    rows = load_events_jsonl(base, "2026/batch.jsonl")
    assert len(rows) == 1 and rows[0]["event_id"] == "ok1"


def test_oracle_4_positive_offset_crosses_backward_utc_day():
    events = [
        {
            "event_id": "c1",
            "version": 1,
            "occurred_at": "2026-05-03T01:15:00+03:00",
            "ingested_at": "2026-05-02T22:20:00Z",
            "amount": 42.25,
            "status": "posted",
        }
    ]
    assert reconcile_daily_utc(events) == {"2026-05-02": 42.25}


def test_oracle_5_cancelled_higher_version_nullifies_prior_posted():
    events = [
        {
            "event_id": "b",
            "version": 2,
            "occurred_at": "2026-05-02T05:00:00Z",
            "ingested_at": "2026-05-02T05:01:00Z",
            "amount": 200.0,
            "status": "posted",
        },
        {
            "event_id": "b",
            "version": 3,
            "occurred_at": "2026-05-02T05:00:00Z",
            "ingested_at": "2026-05-02T06:01:00Z",
            "amount": 200.0,
            "status": "cancelled",
        },
        {
            "event_id": "d",
            "version": 1,
            "occurred_at": "2026-05-02T08:00:00Z",
            "ingested_at": "2026-05-02T08:01:00Z",
            "amount": 19.75,
            "status": "posted",
        },
    ]
    assert reconcile_daily_utc(events) == {"2026-05-02": 19.75}


def test_oracle_6_same_version_cross_timezone_ingestion_tiebreak_to_zero():
    events = [
        {
            "event_id": "a",
            "version": 1,
            "occurred_at": "2026-05-01T23:30:00-02:00",
            "ingested_at": "2026-05-02T01:40:00Z",
            "amount": 100.0,
            "status": "posted",
        },
        {
            "event_id": "a",
            "version": 1,
            "occurred_at": "2026-05-01T23:30:00-02:00",
            "ingested_at": "2026-05-01T22:50:00-03:00",
            "amount": 0.0,
            "status": "posted",
        },
    ]
    res = reconcile_daily_utc(events)
    assert res.get("2026-05-02", 0.0) == 0.0
    assert "2026-05-01" not in res
''',
    },
    {
        "task_id": "t2_wal_frame_parser",
        "title": "Binary WAL Frame Replay & Crash Truncation Recovery (CRC32 excluding MAGIC, torn tail vs mid-log corruption, max checkpoint epoch, ordering, tombstones)",
        "editable_files": ["wal_replay.py"],
        "prompt": (
            "Fix `wal_replay.py` so crash recovery satisfies all binary WAL guarantees:\n"
            "1. Binary format per frame: `MAGIC (4B = b'WAL1') | epoch (uint32 BE) | seq (uint64 BE) | op (uint8: 1=PUT, 2=DEL, 3=CHECKPOINT) | key_len (uint16 BE) | val_len (uint32 BE) | key | val | crc32 (uint32 BE)`.\n"
            "2. `crc32` is `zlib.crc32` computed over the 19-byte metadata header + payload from `epoch` through `val` (strictly excluding `MAGIC` and `crc32`).\n"
            "3. Crash-tail vs. mid-log corruption: a truncated header/payload/CRC at EOF, OR a CRC mismatch on the **final** frame whose `end_frame == len(buf)`, must be treated as an incomplete crash-tail write and ignored cleanly. However, invalid `MAGIC` (anywhere, if `>= 4` bytes remain and `magic != b'WAL1'`, unless fewer than 4 trailing torn bytes remain at EOF) or a CRC mismatch **when additional bytes follow (`end_frame < len(buf)`)** must raise `CorruptWalError`.\n"
            "4. Replay semantics: if one or more valid `CHECKPOINT` frames (`op=3`) exist, discard all frames from strictly older epochs (`frame.epoch < max_checkpoint_epoch`); apply remaining frames sorted by `(epoch, seq)` where `PUT` (`op=1`) sets `key -> val` (including empty `b''` values) and `DEL` (`op=2`) removes `key`.\n"
            "Do not edit `test_visible.py`."
        ),
        "buggy_files": {
            "wal_replay.py": '''"""Binary write-ahead log (WAL) frame encoder and crash-safe replayer."""

from __future__ import annotations

import struct
import zlib

MAGIC = b"WAL1"
HDR_STRUCT = struct.Struct(">4sIQBHI")
CRC_STRUCT = struct.Struct(">I")

OP_PUT = 1
OP_DEL = 2
OP_CHECKPOINT = 3


class CorruptWalError(RuntimeError):
    pass


def encode_frame(epoch: int, seq: int, op: int, key: bytes = b"", val: bytes = b"") -> bytes:
    hdr = HDR_STRUCT.pack(MAGIC, epoch, seq, op, len(key), len(val))
    body = hdr[4:] + key + val
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return hdr + key + val + CRC_STRUCT.pack(crc)


def replay_wal(buf: bytes) -> dict[bytes, bytes]:
    offset = 0
    n = len(buf)
    frames: list[tuple[int, int, int, bytes, bytes]] = []
    checkpoint_epoch = 0

    while offset < n:
        if offset + HDR_STRUCT.size > n:
            raise CorruptWalError("Truncated header")
        magic, epoch, seq, op, klen, vlen = HDR_STRUCT.unpack_from(buf, offset)
        if magic != MAGIC:
            raise CorruptWalError("Bad magic")
        end_payload = offset + HDR_STRUCT.size + klen + vlen
        end_frame = end_payload + CRC_STRUCT.size
        if end_frame > n:
            break
        expected_crc = CRC_STRUCT.unpack_from(buf, end_payload)[0]
        actual_crc = zlib.crc32(buf[offset:end_payload]) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            break
        key = buf[offset + HDR_STRUCT.size : offset + HDR_STRUCT.size + klen]
        val = buf[offset + HDR_STRUCT.size + klen : end_payload]
        if op == OP_CHECKPOINT:
            checkpoint_epoch = epoch
        frames.append((epoch, seq, op, key, val))
        offset = end_frame

    state: dict[bytes, bytes] = {}
    for epoch, seq, op, key, val in frames:
        if epoch < checkpoint_epoch:
            continue
        if op == OP_PUT and val:
            state[key] = val
        elif op == OP_DEL:
            state.pop(key, None)
    return state
''',
            "test_visible.py": '''import pytest
from wal_replay import CorruptWalError, OP_CHECKPOINT, OP_DEL, OP_PUT, encode_frame, replay_wal


def test_basic_put_del_and_empty_value():
    log = b"".join([
        encode_frame(1, 1, OP_PUT, b"k1", b"v1"),
        encode_frame(1, 2, OP_PUT, b"k2", b""),
        encode_frame(1, 3, OP_DEL, b"k1"),
    ])
    assert replay_wal(log) == {b"k2": b""}


def test_torn_header_at_eof_recovers_prior_frames():
    f1 = encode_frame(1, 1, OP_PUT, b"a", b"1")
    f2 = encode_frame(1, 2, OP_PUT, b"b", b"2")
    assert replay_wal(f1 + f2[:5]) == {b"a": b"1"}


def test_mid_log_crc_corruption_raises():
    f1 = encode_frame(1, 1, OP_PUT, b"a", b"1")
    f2 = encode_frame(1, 2, OP_PUT, b"b", b"2")
    bad_f1 = bytearray(f1)
    bad_f1[-2] ^= 0xFF
    with pytest.raises(CorruptWalError):
        replay_wal(bytes(bad_f1) + f2)
''',
        },
        "hidden_oracle_test": '''import struct
import zlib
import pytest
from wal_replay import CorruptWalError, replay_wal

_ORA_HDR = struct.Struct(">4sIQBHI")
_ORA_CRC = struct.Struct(">I")


def _oracle_pack(epoch: int, seq: int, op: int, key: bytes = b"", val: bytes = b"", magic: bytes = b"WAL1") -> bytes:
    """Independent binary WAL packer so candidate modifications to encode_frame cannot skew oracle inputs."""
    hdr = _ORA_HDR.pack(magic, epoch, seq, op, len(key), len(val))
    crc = zlib.crc32(hdr[4:] + key + val) & 0xFFFFFFFF
    return hdr + key + val + _ORA_CRC.pack(crc)


def test_oracle_1_torn_crc_on_final_frame_at_eof_ignored():
    f1 = _oracle_pack(2, 10, 1, b"alpha", b"ok")
    f2 = _oracle_pack(2, 11, 1, b"beta", b"tail")
    corrupt_tail = bytearray(f2)
    corrupt_tail[-1] ^= 0x01
    assert replay_wal(f1 + bytes(corrupt_tail)) == {b"alpha": b"ok"}


def test_oracle_2_torn_payload_at_eof_ignored():
    f1 = _oracle_pack(2, 1, 1, b"k", b"saved")
    f2 = _oracle_pack(2, 2, 1, b"k2", b"long_unflushed_value")
    assert replay_wal(f1 + f2[:-6]) == {b"k": b"saved"}


def test_oracle_3_mid_file_bad_magic_raises():
    f1 = _oracle_pack(1, 1, 1, b"a", b"1")
    f_bad_magic = _oracle_pack(1, 2, 1, b"b", b"2", magic=b"WALX")
    f3 = _oracle_pack(1, 3, 1, b"c", b"3")
    with pytest.raises(CorruptWalError):
        replay_wal(f1 + f_bad_magic + f3)


def test_oracle_4_mid_file_header_metadata_corruption_raises():
    f1 = bytearray(_oracle_pack(1, 1, 1, b"alpha", b"v1"))
    f2 = _oracle_pack(1, 2, 1, b"beta", b"v2")
    # Flip bit in `seq` inside the 19-byte header metadata (byte offset 11)
    f1[11] ^= 0x01
    with pytest.raises(CorruptWalError):
        replay_wal(bytes(f1) + f2)


def test_oracle_5_mid_file_payload_corruption_at_offset_23_raises():
    f1 = bytearray(_oracle_pack(2, 10, 1, b"alpha", b"ok"))
    f2 = _oracle_pack(2, 11, 1, b"beta", b"tail")
    f1[23] ^= 0xFF
    with pytest.raises(CorruptWalError):
        replay_wal(bytes(f1) + f2)


def test_oracle_6_max_checkpoint_epoch_and_seq_sorting():
    log = b"".join([
        _oracle_pack(1, 1, 1, b"old", b"stale"),
        _oracle_pack(1, 2, 1, b"shared", b"v_epoch1"),
        _oracle_pack(3, 2, 2, b"temp", b""),
        _oracle_pack(3, 1, 1, b"temp", b"created_before_del"),
        _oracle_pack(3, 0, 3),
        _oracle_pack(2, 99, 3),
        _oracle_pack(3, 5, 1, b"shared", b"v_epoch3"),
        _oracle_pack(3, 6, 1, b"empty_k", b""),
    ])
    assert replay_wal(log) == {b"shared": b"v_epoch3", b"empty_k": b""}
''',
    },
    {
        "task_id": "t3_sliding_rate_limiter",
        "title": "Hierarchical Sliding-Window Rate Limiter (atomic rollback on parent/child rejection, half-open window (now - window_s, now], idle key pruning)",
        "editable_files": ["limiter.py"],
        "prompt": (
            "Fix `limiter.py` (`HierarchicalRateLimiter`) so all rate-limiting invariants hold:\n"
            "1. Half-open sliding window `(now - window_s, now]`: events with timestamp `ts <= now - window_s` have expired and MUST NOT count; events with `ts > now - window_s` remain active.\n"
            "2. Every `allow(tenant_id, user_id, now, cost=1)` call checks **both** the per-user limit (`user_limit` per `window_s`) AND the aggregate tenant limit (`tenant_limit` per `window_s`).\n"
            "3. **Atomicity:** if a request fails either limit check, NEITHER the user log nor the tenant log may record the rejected request (and rejected calls for brand-new keys must not leave empty phantom entries counted as active after `prune`).\n"
            "4. `cost` must be a positive integer `>= 1` (raise `ValueError` if `cost <= 0`); `prune(now)` must evict expired events and delete empty tenant/user keys so `active_key_count()` counts only tenant + user keys holding at least one active event.\n"
            "Do not edit `test_visible.py`."
        ),
        "buggy_files": {
            "limiter.py": '''"""Hierarchical tenant + user sliding-window log rate limiter."""

from __future__ import annotations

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
        while q and q[0][0] < cutoff:
            q.popleft()
        return sum(c for _, c in q)

    def allow(self, tenant_id: str, user_id: str, now: float, cost: int = 1) -> bool:
        uq = self._user_logs.setdefault((tenant_id, user_id), deque())
        tq = self._tenant_logs.setdefault(tenant_id, deque())

        u_used = self._evict(uq, now)
        if u_used + cost > self.user_limit:
            return False
        uq.append((now, cost))

        t_used = self._evict(tq, now)
        if t_used + cost > self.tenant_limit:
            return False
        tq.append((now, cost))
        return True

    def prune(self, now: float) -> None:
        for q in self._tenant_logs.values():
            self._evict(q, now)
        for q in self._user_logs.values():
            self._evict(q, now)

    def active_key_count(self) -> int:
        return len(self._tenant_logs) + len(self._user_logs)
''',
            "test_visible.py": '''import pytest
from limiter import HierarchicalRateLimiter


def test_atomic_rejection_when_tenant_saturated():
    lim = HierarchicalRateLimiter(tenant_limit=5, user_limit=4, window_s=10.0)
    assert lim.allow("t1", "u1", now=0.0, cost=4) is True
    assert lim.allow("t1", "u2", now=1.0, cost=3) is False
    assert lim.allow("t1", "u2", now=1.5, cost=1) is True


def test_exact_half_open_window_boundary():
    lim = HierarchicalRateLimiter(tenant_limit=2, user_limit=2, window_s=10.0)
    assert lim.allow("t1", "u1", now=5.0, cost=2) is True
    assert lim.allow("t1", "u1", now=15.0, cost=2) is True


def test_prune_removes_expired_keys():
    lim = HierarchicalRateLimiter(tenant_limit=2, user_limit=2, window_s=10.0)
    assert lim.allow("t1", "u1", now=5.0, cost=1) is True
    lim.prune(now=20.0)
    assert lim.active_key_count() == 0
''',
        },
        "hidden_oracle_test": '''import pytest
from limiter import HierarchicalRateLimiter


def test_oracle_1_zero_and_negative_cost_rejected():
    lim = HierarchicalRateLimiter(tenant_limit=10, user_limit=3, window_s=5.0)
    with pytest.raises(ValueError):
        lim.allow("t1", "u1", now=1.0, cost=0)
    with pytest.raises(ValueError):
        lim.allow("t1", "u1", now=1.0, cost=-2)


def test_oracle_2_user_rejection_does_not_consume_tenant_budget():
    lim = HierarchicalRateLimiter(tenant_limit=10, user_limit=3, window_s=5.0)
    assert lim.allow("t1", "u1", now=1.0, cost=3) is True
    assert lim.allow("t1", "u1", now=2.0, cost=2) is False
    assert lim.allow("t1", "u2", now=2.0, cost=3) is True
    assert lim.allow("t1", "u3", now=2.0, cost=3) is True
    assert lim.allow("t1", "u4", now=2.0, cost=1) is True
    assert lim.allow("t1", "u4", now=2.1, cost=1) is False


def test_oracle_3_repeated_rejected_bursts_do_not_starve_user():
    lim = HierarchicalRateLimiter(tenant_limit=4, user_limit=4, window_s=10.0)
    assert lim.allow("t1", "u1", now=0.0, cost=3) is True
    for step in range(1, 6):
        assert lim.allow("t1", "u2", now=float(step), cost=2) is False
    assert lim.allow("t1", "u2", now=6.0, cost=1) is True


def test_oracle_4_partial_expiry_across_tenants():
    lim = HierarchicalRateLimiter(tenant_limit=10, user_limit=5, window_s=10.0)
    assert lim.allow("ta", "u1", now=1.0, cost=2) is True
    assert lim.allow("tb", "u9", now=8.0, cost=1) is True
    lim.prune(now=11.0)
    assert lim.active_key_count() == 2


def test_oracle_5_same_tenant_one_user_expires_other_stays():
    lim = HierarchicalRateLimiter(tenant_limit=10, user_limit=5, window_s=10.0)
    assert lim.allow("ta", "u1", now=2.0, cost=2) is True
    assert lim.allow("ta", "u2", now=7.0, cost=2) is True
    lim.prune(now=12.0)
    # u1 expired at 12.0 (2.0 <= 2.0); tenant 'ta' and user ('ta', 'u2') remain -> 2 active keys
    assert lim.active_key_count() == 2


def test_oracle_6_rejected_first_request_leaves_zero_keys_after_prune():
    lim = HierarchicalRateLimiter(tenant_limit=2, user_limit=2, window_s=10.0)
    assert lim.allow("t_new", "u_new", now=1.0, cost=5) is False
    lim.prune(now=1.0)
    assert lim.active_key_count() == 0
''',
    },
    {
        "task_id": "t4_scd2_batch_merger",
        "title": "In-Memory SCD Type 2 Idempotent Micro-Batch Merger (falsy-safe equality, chronological sort, stale skip, deep-copy isolation, same-timestamp replacement)",
        "editable_files": ["scd2_merger.py"],
        "prompt": (
            "Fix `scd2_merger.py` (`apply_scd2_microbatch`) implementing idempotent SCD Type 2 dimension updates:\n"
            "1. Existing rows have `{pk, attrs (dict), valid_from (int), valid_to (int | None), is_current (bool)}`.\n"
            "2. A micro-batch `incoming` may contain multiple events per `pk`: process events in ascending `event_ts` order (preserving input arrival order as tie-breaker for identical `event_ts`), ignoring stale events with `event_ts < current_row['valid_from']`.\n"
            "3. **Idempotent no-op & type-strict falsy safety:** compare full `attrs` dictionaries with strict JSON value types (so `None`, `0`, `False`, `1`, `True`, and `''` are all distinct — e.g. `False` vs `0` IS a real type/value change in Python — while identical typed `attrs` produce no duplicate version).\n"
            "4. When `attrs` changes at `event_ts > current_row['valid_from']`, close the active row (`valid_to = event_ts`, `is_current = False`) and append the new active version (`valid_from = event_ts`, `valid_to = None`, `is_current = True`). If a change arrives at `event_ts == current_row['valid_from']` (same-timestamp correction), update the active row's `attrs` in place rather than creating a zero-width `[ts, ts)` interval! Deep-copy `table` and `attrs` (including nested lists/dicts) so external mutations never corrupt table history.\n"
            "Do not edit `test_visible.py`."
        ),
        "buggy_files": {
            "scd2_merger.py": '''"""In-memory SCD Type 2 idempotent micro-batch merger."""

from __future__ import annotations

from typing import Any


def apply_scd2_microbatch(
    table: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    result = [dict(r) for r in table]
    active_idx: dict[str, int] = {
        r["pk"]: i for i, r in enumerate(result) if r["is_current"]
    }

    for ev in incoming:
        pk = ev["pk"]
        ts = int(ev["event_ts"])
        attrs = ev["attrs"]
        if pk not in active_idx:
            result.append(
                {"pk": pk, "attrs": attrs, "valid_from": ts, "valid_to": None, "is_current": True}
            )
            active_idx[pk] = len(result) - 1
            continue

        cur = result[active_idx[pk]]
        clean_cur = {k: v for k, v in cur["attrs"].items() if v}
        clean_new = {k: v for k, v in attrs.items() if v}
        if clean_cur == clean_new:
            continue

        cur["valid_to"] = ts
        cur["is_current"] = False
        result.append(
            {"pk": pk, "attrs": attrs, "valid_from": ts, "valid_to": None, "is_current": True}
        )
    return result
''',
            "test_visible.py": '''from scd2_merger import apply_scd2_microbatch


def test_null_and_zero_falsy_changes_and_idempotent_retry():
    initial = [
        {"pk": "c1", "attrs": {"tier": "gold", "quota": 10}, "valid_from": 100, "valid_to": None, "is_current": True}
    ]
    after_retry = apply_scd2_microbatch(initial, [{"pk": "c1", "event_ts": 100, "attrs": {"tier": "gold", "quota": 10}}])
    assert len(after_retry) == 1 and after_retry[0]["is_current"] is True

    after_null = apply_scd2_microbatch(initial, [{"pk": "c1", "event_ts": 200, "attrs": {"tier": None, "quota": 0}}])
    assert len(after_null) == 2
    assert after_null[0]["valid_to"] == 200 and after_null[0]["is_current"] is False
    assert after_null[1]["attrs"] == {"tier": None, "quota": 0} and after_null[1]["is_current"] is True


def test_multiple_unsorted_events_same_key_in_batch():
    res = apply_scd2_microbatch(
        [],
        [
            {"pk": "c2", "event_ts": 300, "attrs": {"plan": "pro"}},
            {"pk": "c2", "event_ts": 100, "attrs": {"plan": "free"}},
            {"pk": "c2", "event_ts": 200, "attrs": {"plan": "plus"}},
        ],
    )
    assert [(r["attrs"]["plan"], r["valid_from"], r["valid_to"], r["is_current"]) for r in res] == [
        ("free", 100, 200, False),
        ("plus", 200, 300, False),
        ("pro", 300, None, True),
    ]


def test_same_timestamp_correction_avoids_zero_width_interval():
    res = apply_scd2_microbatch(
        [],
        [
            {"pk": "c3", "event_ts": 50, "attrs": {"tier": "silver"}},
            {"pk": "c3", "event_ts": 50, "attrs": {"tier": "gold"}},
        ],
    )
    assert len(res) == 1
    assert res[0] == {"pk": "c3", "attrs": {"tier": "gold"}, "valid_from": 50, "valid_to": None, "is_current": True}
''',
        },
        "hidden_oracle_test": '''from scd2_merger import apply_scd2_microbatch


def test_oracle_1_stale_out_of_order_event_ignored():
    initial = [
        {"pk": "k1", "attrs": {"region": "br", "limit": 5}, "valid_from": 500, "valid_to": None, "is_current": True}
    ]
    res = apply_scd2_microbatch(initial, [{"pk": "k1", "event_ts": 400, "attrs": {"region": "us", "limit": 99}}])
    assert len(res) == 1
    assert res[0]["attrs"] == {"region": "br", "limit": 5}
    assert res[0]["valid_from"] == 500 and res[0]["is_current"] is True


def test_oracle_2_deep_copy_nested_mutable_structures():
    nested_initial = [{"pk": "k1", "attrs": {"tags": ["v1"], "meta": {"ok": True}}, "valid_from": 10, "valid_to": None, "is_current": True}]
    incoming_attrs = {"tags": ["v1", "v2"], "meta": {"ok": False}}
    res = apply_scd2_microbatch(nested_initial, [{"pk": "k1", "event_ts": 20, "attrs": incoming_attrs}])
    nested_initial[0]["attrs"]["tags"].append("MUTATED_SRC")
    incoming_attrs["tags"].append("MUTATED_INCOMING")
    incoming_attrs["meta"]["ok"] = True
    assert res[0]["attrs"]["tags"] == ["v1"]
    assert res[1]["attrs"]["tags"] == ["v1", "v2"]
    assert res[1]["attrs"]["meta"]["ok"] is False


def test_oracle_3_none_empty_string_false_zero_distinctions():
    res = apply_scd2_microbatch(
        [],
        [
            {"pk": "u9", "event_ts": 10, "attrs": {"v": None}},
            {"pk": "u9", "event_ts": 15, "attrs": {"v": None}},
            {"pk": "u9", "event_ts": 20, "attrs": {"v": ""}},
            {"pk": "u9", "event_ts": 30, "attrs": {"v": False}},
            {"pk": "u9", "event_ts": 40, "attrs": {"v": 0}},
        ],
    )
    assert len(res) == 4
    assert [r["attrs"]["v"] for r in res] == [None, "", False, 0]
    assert [r["valid_to"] for r in res] == [20, 30, 40, None]


def test_oracle_4_same_timestamp_conflict_on_existing_active_row():
    initial = [
        {"pk": "p1", "attrs": {"state": "draft"}, "valid_from": 100, "valid_to": None, "is_current": True}
    ]
    res = apply_scd2_microbatch(
        initial,
        [
            {"pk": "p1", "event_ts": 100, "attrs": {"state": "active"}},
            {"pk": "p1", "event_ts": 100, "attrs": {"state": "verified"}},
        ],
    )
    assert len(res) == 1
    assert res[0] == {"pk": "p1", "attrs": {"state": "verified"}, "valid_from": 100, "valid_to": None, "is_current": True}


def test_oracle_5_same_timestamp_reverts_to_prior_closed_state_cleanly():
    initial = [
        {"pk": "p2", "attrs": {"tier": "basic"}, "valid_from": 10, "valid_to": 50, "is_current": False},
        {"pk": "p2", "attrs": {"tier": "pro"}, "valid_from": 50, "valid_to": None, "is_current": True},
    ]
    res = apply_scd2_microbatch(initial, [{"pk": "p2", "event_ts": 80, "attrs": {"tier": "basic"}}])
    assert len(res) == 3
    assert res[1]["valid_to"] == 80 and res[1]["is_current"] is False
    assert res[2] == {"pk": "p2", "attrs": {"tier": "basic"}, "valid_from": 80, "valid_to": None, "is_current": True}


def test_oracle_6_interleaved_multiple_primary_keys():
    res = apply_scd2_microbatch(
        [],
        [
            {"pk": "b", "event_ts": 20, "attrs": {"x": 2}},
            {"pk": "a", "event_ts": 10, "attrs": {"x": 1}},
            {"pk": "b", "event_ts": 10, "attrs": {"x": 1}},
            {"pk": "a", "event_ts": 30, "attrs": {"x": 3}},
        ],
    )
    a_rows = [r for r in res if r["pk"] == "a"]
    b_rows = [r for r in res if r["pk"] == "b"]
    assert [(r["valid_from"], r["valid_to"], r["attrs"]["x"]) for r in a_rows] == [(10, 30, 1), (30, None, 3)]
    assert [(r["valid_from"], r["valid_to"], r["attrs"]["x"]) for r in b_rows] == [(10, 20, 1), (20, None, 2)]
''',
    },
]
