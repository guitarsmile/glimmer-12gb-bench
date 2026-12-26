"""Provenance hashing, GGUF binary header inspection, sanitization, and fail-closed hardware isolation gates."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path
from typing import Any

from bench.config import (
    BENCH_DATA_ROOT,
    EXTERNAL_OLLAMA_PS_URL,
    HARDWARE_SPECS,
    ISOLATION_VM_NAME,
    PINNED_MODELS,
    PINNED_RUNTIMES,
    PROJECT_ROOT,
    REQUIRED_MOUNT_PATH,
    REQUIRED_MOUNT_UUID,
    RUNTIMES_DIR,
)

TRACKED_GLOBS: tuple[str, ...] = (
    "Makefile",
    "bench/*.py",
    "fixtures/*.json",
    "fixtures/*.py",
    "fixtures/agentic/**/*.py",
    "tests/*.py",
)

_GGUF_SCALAR_TYPES: dict[int, tuple[str, int]] = {
    0: ("B", 1),
    1: ("b", 1),
    2: ("H", 2),
    3: ("h", 2),
    4: ("I", 4),
    5: ("i", 4),
    6: ("f", 4),
    7: ("?", 1),
    10: ("Q", 8),
    11: ("q", 8),
    12: ("d", 8),
}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def list_tracked_files(root: Path) -> list[Path]:
    found: set[Path] = set()
    for pattern in TRACKED_GLOBS:
        for p in root.glob(pattern):
            if p.is_file() and "__pycache__" not in p.parts:
                found.add(p.resolve())
    return sorted(found, key=lambda p: p.relative_to(root.resolve()).as_posix())


def compute_code_fingerprint(root: Path) -> dict[str, Any]:
    root_resolved = root.resolve()
    files = list_tracked_files(root_resolved)
    manifest_entries: list[dict[str, str]] = []
    agg = hashlib.sha256()
    for f in files:
        rel = f.relative_to(root_resolved).as_posix()
        digest = sha256_file(f)
        manifest_entries.append({"path": rel, "sha256": digest})
        agg.update(f"{rel}:{digest}\n".encode("utf-8"))
    return {
        "code_sha256": agg.hexdigest(),
        "tracked_file_count": len(manifest_entries),
        "files": manifest_entries,
    }


def sanitize_public_string(raw: str) -> str:
    """Replaces host-local filesystem paths with canonical placeholders so JSON artifacts are public-safe."""
    out = str(raw)
    replacements = [
        (str(BENCH_DATA_ROOT.resolve()), "<BENCH_DATA_ROOT>"),
        (str(BENCH_DATA_ROOT), "<BENCH_DATA_ROOT>"),
        (str(PROJECT_ROOT.resolve()), "<PROJECT_ROOT>"),
        (str(PROJECT_ROOT), "<PROJECT_ROOT>"),
        (str(Path.home()), "<HOME>"),
    ]
    if REQUIRED_MOUNT_PATH:
        replacements.append((REQUIRED_MOUNT_PATH, "<DATA_MOUNT>"))
    if REQUIRED_MOUNT_UUID:
        replacements.append((REQUIRED_MOUNT_UUID, "<REDACTED_MOUNT_UUID>"))
    if ISOLATION_VM_NAME:
        replacements.append((ISOLATION_VM_NAME, "<ISOLATION_VM>"))
    for src, dst in replacements:
        if src:
            out = out.replace(src, dst)
    return out


def sanitize_cli_args(cmd: list[str], secret_values: list[str] | None = None) -> list[str]:
    secrets_set = {s for s in (secret_values or []) if s}
    cleaned: list[str] = []
    for token in cmd:
        if token in secrets_set:
            cleaned.append("<REDACTED>")
        else:
            cleaned.append(sanitize_public_string(token))
    return cleaned


def read_gguf_header_summary(path: Path) -> dict[str, Any]:
    """Parses GGUF v2/v3 binary headers directly to certify architecture metadata, tensor elements, and file BPW."""
    def _r_str(fh) -> str:
        (n,) = struct.unpack("<Q", fh.read(8))
        return fh.read(n).decode("utf-8", errors="replace")

    def _r_val(fh, vtype: int) -> Any:
        if vtype == 8:
            return _r_str(fh)
        if vtype == 9:
            atype, alen = struct.unpack("<IQ", fh.read(12))
            if alen > 128:
                if atype == 8:
                    for _ in range(alen):
                        _r_str(fh)
                else:
                    _, sz = _GGUF_SCALAR_TYPES[atype]
                    fh.seek(sz * alen, 1)
                return f"<array_len_{alen}>"
            return [_r_val(fh, atype) for _ in range(alen)]
        fmt, sz = _GGUF_SCALAR_TYPES[vtype]
        return struct.unpack("<" + fmt, fh.read(sz))[0]

    file_bytes = path.stat().st_size
    with path.open("rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path.name} is not a GGUF binary (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
        kv_meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _r_str(fh)
            (vtype,) = struct.unpack("<I", fh.read(4))
            val = _r_val(fh, vtype)
            if any(
                tag in key
                for tag in (
                    "general.architecture",
                    "block_count",
                    "embedding_length",
                    "context_length",
                    "attention.head_count",
                    "attention.key_length",
                    "attention.value_length",
                    "attention.sliding_window",
                    "attention.causal",
                    "expert_count",
                    "expert_used_count",
                )
            ):
                kv_meta[key] = val

        total_elements = 0
        ple_elements = 0
        for _ in range(n_tensors):
            tname = _r_str(fh)
            (ndims,) = struct.unpack("<I", fh.read(4))
            dims = struct.unpack("<" + "Q" * ndims, fh.read(8 * ndims))
            fh.seek(12, 1)  # ggml_type (uint32) + offset (uint64)
            elems = 1
            for d in dims:
                elems *= d
            total_elements += elems
            if "per_layer" in tname:
                ple_elements += elems

    arch = str(kv_meta.get("general.architecture", "unknown"))
    swa_pat = kv_meta.get(f"{arch}.attention.sliding_window_pattern")
    swa_layer_count = sum(1 for x in swa_pat if bool(x)) if isinstance(swa_pat, list) else None
    global_layer_count = sum(1 for x in swa_pat if not bool(x)) if isinstance(swa_pat, list) else None

    return {
        "filename": path.name,
        "file_size_bytes": file_bytes,
        "gguf_version": version,
        "tensor_count": n_tensors,
        "total_elements": total_elements,
        "backbone_elements": total_elements - ple_elements,
        "ple_elements": ple_elements,
        "effective_file_bpw": round((file_bytes * 8.0) / max(1, total_elements), 4),
        "architecture": arch,
        "block_count": kv_meta.get(f"{arch}.block_count"),
        "embedding_length": kv_meta.get(f"{arch}.embedding_length"),
        "context_length": kv_meta.get(f"{arch}.context_length"),
        "head_count": kv_meta.get(f"{arch}.attention.head_count"),
        "head_count_kv": kv_meta.get(f"{arch}.attention.head_count_kv"),
        "key_length": kv_meta.get(f"{arch}.attention.key_length"),
        "value_length": kv_meta.get(f"{arch}.attention.value_length"),
        "sliding_window": kv_meta.get(f"{arch}.attention.sliding_window"),
        "swa_layer_count": swa_layer_count,
        "global_layer_count": global_layer_count,
        "expert_count": kv_meta.get(f"{arch}.expert_count"),
        "expert_used_count": kv_meta.get(f"{arch}.expert_used_count"),
    }


def _run_cmd(cmd: list[str], timeout: float = 10.0) -> str:
    res = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout)
    return res.stdout.strip()


def read_meminfo_gib() -> dict[str, float]:
    info: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        parts = rest.strip().split()
        if parts and parts[0].isdigit():
            info[k.strip()] = int(parts[0])  # KiB
    kib_to_gib = 1.0 / (1024.0 * 1024.0)
    swap_total = info.get("SwapTotal", 0)
    swap_free = info.get("SwapFree", 0)
    return {
        "mem_total_gib": round(info.get("MemTotal", 0) * kib_to_gib, 3),
        "mem_available_gib": round(info.get("MemAvailable", 0) * kib_to_gib, 3),
        "swap_used_gib": round(max(0, swap_total - swap_free) * kib_to_gib, 4),
    }


def read_gpu_snapshot() -> dict[str, Any]:
    out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,compute_cap,memory.used,memory.free,memory.total,power.draw,temperature.gpu,clocks.current.sm,clocks.current.memory,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    first_line = out.splitlines()[0]
    cols = [c.strip() for c in first_line.split(",")]
    return {
        "name": cols[0],
        "driver_version": cols[1],
        "compute_cap": cols[2],
        "vram_used_mib": float(cols[3]),
        "vram_free_mib": float(cols[4]),
        "vram_total_mib": float(cols[5]),
        "power_w": float(cols[6]),
        "temp_c": float(cols[7]),
        "sm_clock_mhz": float(cols[8]),
        "mem_clock_mhz": float(cols[9]),
        "gpu_util_pct": float(cols[10]),
    }


def check_external_ollama_status(api_url: str | None = None) -> dict[str, Any]:
    """Fail-closed query for any external Ollama daemon configured in `.env.local`."""
    url = (api_url if api_url is not None else EXTERNAL_OLLAMA_PS_URL).strip()
    if not url or url.lower() in ("disabled", "none", "off"):
        return {"configured": False, "reachable": None, "idle": True, "loaded_models": []}
    try:
        out = _run_cmd(["curl", "-fsS", "--max-time", "2", "--noproxy", "*", url], timeout=4.0)
        payload = json.loads(out)
        models = [str(m.get("name", "unknown")) for m in payload.get("models", [])]
        return {
            "configured": True,
            "reachable": True,
            "idle": len(models) == 0,
            "loaded_models": models,
        }
    except Exception as exc:
        return {
            "configured": True,
            "reachable": False,
            "idle": False,
            "loaded_models": [],
            "error": sanitize_public_string(str(exc)),
        }


def check_isolation_vm_shut_off(vm_name: str) -> tuple[bool, str]:
    """Fail-closed check that `vm_name` exists as a configured libvirt domain and is completely `shut off`.

    Resistant to `qemu:///session` `libvirtd --timeout 120` idle daemon shutdown races while failing closed on:
    - typos / unknown VM names (neither user session XML nor system domain exists),
    - any live `qemu-system*` or `swtpm` process referencing `vm_name` in `/proc`,
    - any active runtime domain `.pid` / `.xml` file under `/run/user/<uid>/libvirt/qemu/run`,
    - any non-`shut off` state reported by `virsh` whenever `libvirt-sock` is active.
    """
    uid = os.getuid()
    session_xml = Path.home() / ".config" / "libvirt" / "qemu" / f"{vm_name}.xml"
    run_root = Path(f"/run/user/{uid}/libvirt")
    qemu_run_dir = run_root / "qemu" / "run"
    session_sock = run_root / "libvirt-sock"

    # 1. Verify `/proc` is readable and zero QEMU / swtpm processes exist for `vm_name`
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return False, "/proc unavailable (fail-closed)"
    needle = vm_name.encode("utf-8")
    for cmd_file in proc_root.glob("[0-9]*/cmdline"):
        try:
            raw = cmd_file.read_bytes()
        except OSError:
            continue
        if needle in raw and (b"qemu-system" in raw or b"swtpm" in raw):
            return False, "running (active qemu/swtpm process in /proc)"

    # 2. Verify zero active domain pid/state files in `/run/user/<uid>/libvirt/qemu/run`
    if qemu_run_dir.is_dir():
        for entry in qemu_run_dir.iterdir():
            if vm_name in entry.name and entry.suffix in (".pid", ".xml"):
                return False, f"active runtime state file present ({entry.suffix})"

    # 3. Verify domain definition actually exists (fail-closed against `.env.local` VM name typos!)
    system_state: str | None = None
    if not session_xml.is_file():
        try:
            system_state = _run_cmd(
                ["virsh", "--readonly", "--connect", "qemu:///system", "domstate", vm_name],
                timeout=5.0,
            ).splitlines()[0].strip()
        except Exception:
            return False, "configured isolation VM definition not found in user session or system libvirt (fail-closed)"
        if system_state != "shut off":
            return False, system_state
        return True, "shut off"

    # 4. If user-session `libvirt-sock` is active, cross-check `virsh --readonly`
    if session_sock.exists():
        try:
            v_state = _run_cmd(
                ["virsh", "--readonly", "--connect", "qemu:///session", "domstate", vm_name],
                timeout=5.0,
            ).splitlines()[0].strip()
            if v_state != "shut off":
                return False, v_state
        except subprocess.CalledProcessError as exc:
            stderr_txt = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            # Only tolerate socket-gone race if libvirtd exited its 120s idle timer during the call
            if session_sock.exists() and "libvirt-sock" not in stderr_txt:
                return False, f"virsh query failed while socket present: rc={exc.returncode}"
        except Exception as exc:
            if session_sock.exists():
                return False, f"virsh query error: {sanitize_public_string(str(exc))}"

    return True, "shut off"


def run_preflight_checks(*, require_clean_gpu: bool = True) -> dict[str, Any]:
    """Fail-closed isolation, mount verification, zero-swap, RAM headroom, and GPU thermal/VRAM gates.

    Returns a public-safe dictionary (zero corporate VM names, partition UUIDs, or private IPs).
    """
    failures: list[str] = []

    # 1. Optional corporate/isolation VM gate (always enforced when configured!)
    vm_configured = bool(ISOLATION_VM_NAME)
    vm_shut_off = True
    if vm_configured:
        vm_shut_off, vm_obs = check_isolation_vm_shut_off(ISOLATION_VM_NAME)
        if not vm_shut_off:
            failures.append(f"Configured isolation VM must be 'shut off', observed '{sanitize_public_string(vm_obs)}'")

    # 2. Optional storage mount & UUID verification
    mount_configured = bool(REQUIRED_MOUNT_PATH and REQUIRED_MOUNT_UUID)
    mount_verified = True
    if mount_configured:
        try:
            uuid = _run_cmd(["findmnt", "-rn", "-M", REQUIRED_MOUNT_PATH, "-t", "ext4", "-o", "UUID"])
            mount_verified = uuid == REQUIRED_MOUNT_UUID
            if not mount_verified:
                failures.append("Configured data mount EXT4 UUID mismatch")
        except Exception as exc:
            mount_verified = False
            failures.append(f"Failed to verify data mount UUID (fail-closed): {sanitize_public_string(str(exc))}")

    # 3. System RAM & strict zero pre-existing swap gate
    mem = read_meminfo_gib()
    if require_clean_gpu:
        if mem["mem_available_gib"] < HARDWARE_SPECS["min_available_ram_gib"]:
            failures.append(
                f"Insufficient available RAM: {mem['mem_available_gib']} GiB < {HARDWARE_SPECS['min_available_ram_gib']} GiB"
            )
        if mem["swap_used_gib"] > HARDWARE_SPECS["max_initial_swap_used_gib"]:
            failures.append(
                f"Pre-existing swap occupied: {mem['swap_used_gib']} GiB > {HARDWARE_SPECS['max_initial_swap_used_gib']} GiB"
            )

    # 4. External inference service fail-closed idle check
    ext_ollama = check_external_ollama_status()
    if require_clean_gpu and ext_ollama["configured"]:
        if not ext_ollama["reachable"]:
            failures.append(f"External inference service unreachable (fail-closed): {ext_ollama.get('error', 'unknown')}")
        elif not ext_ollama["idle"]:
            failures.append(f"External inference service has loaded models: {ext_ollama['loaded_models']}")

    # 5. GPU thermal & idle VRAM baseline
    gpu = read_gpu_snapshot()
    if require_clean_gpu:
        if gpu["temp_c"] > HARDWARE_SPECS["max_initial_gpu_temp_c"]:
            failures.append(
                f"GPU temperature {gpu['temp_c']} C exceeds cold-start ceiling {HARDWARE_SPECS['max_initial_gpu_temp_c']} C"
            )
        if gpu["vram_used_mib"] > HARDWARE_SPECS["max_initial_vram_used_mib"]:
            failures.append(
                f"GPU idle VRAM {gpu['vram_used_mib']} MiB exceeds ceiling {HARDWARE_SPECS['max_initial_vram_used_mib']} MiB"
            )

    kernel = _run_cmd(["uname", "-r"])
    return {
        "ok": len(failures) == 0,
        "failures": failures,
        "isolation_vm_configured": vm_configured,
        "isolation_vm_shut_off": vm_shut_off,
        "storage_mount_configured": mount_configured,
        "storage_mount_uuid_verified": mount_verified,
        "external_ollama": ext_ollama,
        "kernel": kernel,
        "page_size_bytes": int(os.sysconf("SC_PAGE_SIZE")),
        "memory": mem,
        "gpu": gpu,
    }


def verify_model_inventory(*, verify_hashes: bool = False, include_optional: bool = False) -> dict[str, Any]:
    """Verifies presence, exact byte size, and optionally full 64-hex SHA-256 of pinned checkpoints & runtimes."""
    records: dict[str, Any] = {}
    missing: list[str] = []
    for key, spec in PINNED_MODELS.items():
        path: Path = spec["local_path"]
        req = bool(spec.get("required", True)) or include_optional
        exists = path.is_file()
        actual_size = path.stat().st_size if exists else 0
        size_ok = exists and (actual_size == spec["size_bytes"])
        digest = None
        hash_ok = True
        if exists and size_ok and verify_hashes:
            digest = sha256_file(path)
            hash_ok = digest == spec["sha256"]
        ok = size_ok and hash_ok
        if req and not ok:
            missing.append(key)
        records[key] = {
            "filename": spec["filename"],
            "required": req,
            "exists": exists,
            "expected_bytes": spec["size_bytes"],
            "actual_bytes": actual_size,
            "expected_sha256": spec["sha256"],
            "verified_sha256": digest,
            "ok": ok,
        }

    runtime_records: dict[str, Any] = {}
    for rkey, rspec in PINNED_RUNTIMES.items():
        archive_path = BENCH_DATA_ROOT / "downloads" / rspec["archive_name"]
        exists = archive_path.is_file()
        digest = sha256_file(archive_path) if (exists and verify_hashes) else None
        ok = (not verify_hashes) or (exists and digest == rspec["sha256"])
        runtime_records[rkey] = {
            "archive_name": rspec["archive_name"],
            "archive_exists": exists,
            "expected_sha256": rspec["sha256"],
            "verified_sha256": digest,
            "ok": ok,
        }
    return {
        "ok": len(missing) == 0,
        "missing_or_invalid": missing,
        "runtimes_root_present": RUNTIMES_DIR.is_dir(),
        "models": records,
        "runtime_archives": runtime_records,
    }
