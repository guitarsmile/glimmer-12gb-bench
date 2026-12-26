"""Isolated process managers and instrumented SSE client for llama.cpp b13636 and Basalt v0.10.0 (Contract v1.1)."""

from __future__ import annotations

import json
import os
import re
import secrets
import signal
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bench.config import (
    EVALUATED_TARGETS,
    FALLBACK_CUDA_DIR,
    PINNED_MODELS,
    RUNTIMES_DIR,
    SEED,
    TargetSpec,
)
from bench.provenance import read_gpu_snapshot, sanitize_cli_args
from bench.telemetry import _percentile


def find_llama_runtime_paths() -> tuple[Path, str]:
    llama_dir = RUNTIMES_DIR / "llama-b13636" / "llama-b13636"
    if not (llama_dir / "llama-server").is_file():
        llama_dir = RUNTIMES_DIR / "llama-b13636"
    llama_bin = llama_dir / "llama-server"
    if not llama_bin.is_file():
        raise FileNotFoundError("llama-server binary not found under configured RUNTIMES_DIR")

    ld_parts = [str(llama_dir)]
    cudart_root = RUNTIMES_DIR / "cudart-13.5"
    if cudart_root.is_dir():
        found_dirs = {str(p.parent) for p in cudart_root.rglob("libcudart.so.13*")}
        ld_parts.extend(sorted(found_dirs))
    if FALLBACK_CUDA_DIR is not None and FALLBACK_CUDA_DIR.is_dir():
        ld_parts.append(str(FALLBACK_CUDA_DIR))
    return llama_bin, ":".join(ld_parts)


def find_basalt_runtime_paths() -> tuple[Path, str]:
    basalt_dir = RUNTIMES_DIR / "basalt-v0.10.0"
    basalt_bin = basalt_dir / "bin" / "basalt"
    if not basalt_bin.is_file():
        raise FileNotFoundError("basalt v0.10.0 binary not found under configured RUNTIMES_DIR")
    ld_parts: list[str] = []
    cudart_root = RUNTIMES_DIR / "cudart-13.5"
    if cudart_root.is_dir():
        found_dirs = {str(p.parent) for p in cudart_root.rglob("libcudart.so.13*")}
        ld_parts.extend(sorted(found_dirs))
    if FALLBACK_CUDA_DIR is not None and FALLBACK_CUDA_DIR.is_dir():
        ld_parts.append(str(FALLBACK_CUDA_DIR))
    return basalt_bin, ":".join(ld_parts)


def assert_cuda_device_visible() -> str:
    """Fail-closed check requiring BOTH `CUDA0` and `RTX` in `llama-server --list-devices`."""
    llama_bin, ld_path = find_llama_runtime_paths()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ld_path
    res = subprocess.run(
        [str(llama_bin), "--list-devices"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    combined = (res.stdout + "\n" + res.stderr).strip()
    if "CUDA0" not in combined or "RTX" not in combined:
        raise RuntimeError(
            f"FAIL-CLOSED: llama-server --list-devices did not report both CUDA0 and RTX GPU!\nOutput:\n{combined}"
        )
    return combined


def pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_vram_release(max_used_mib: float = 2200.0, timeout_s: float = 30.0) -> dict[str, Any]:
    """Fail-closed VRAM release barrier: raises RuntimeError if VRAM stays above max_used_mib."""
    deadline = time.monotonic() + timeout_s
    snap = read_gpu_snapshot()
    while time.monotonic() < deadline:
        snap = read_gpu_snapshot()
        if snap["vram_used_mib"] <= max_used_mib:
            return snap
        time.sleep(0.5)
    raise RuntimeError(
        f"FAIL-CLOSED: GPU VRAM did not release below {max_used_mib} MiB within {timeout_s}s "
        f"(observed {snap['vram_used_mib']} MiB)"
    )


def _advise_dontneed_page_cache(path: Path) -> bool:
    """Requests advisory kernel page-cache release via POSIX_FADV_DONTNEED on server teardown."""
    if not path.is_file():
        return False
    try:
        with path.open("rb") as fh:
            os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return True
    except Exception:
        return False


@dataclass
class RunningServer:
    target: TargetSpec
    port: int
    api_key: str
    proc: subprocess.Popen[str]
    log_path: Path
    model_paths_to_evict: list[Path] = field(default_factory=list)
    extra_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc.poll() is None else None

    def stop(self) -> None:
        if self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=5.0)
        for mp in self.model_paths_to_evict:
            _advise_dontneed_page_cache(mp)
        wait_for_vram_release()


def _wait_http_ready(
    base_url: str,
    api_key: str,
    proc: subprocess.Popen[str],
    log_path: Path,
    timeout_s: float = 240.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3500:]
            raise RuntimeError(f"Server exited prematurely with code {proc.returncode}:\n{tail}")
        try:
            req = urllib.request.Request(f"{base_url}/v1/models", headers=headers)
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                if resp.getcode() == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("data"):
                        return
        except Exception:
            pass
        time.sleep(0.5)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3500:]
    raise TimeoutError(f"Server at {base_url} did not become ready within {timeout_s}s:\n{tail}")


def _prewarm_file_page_cache(path: Path) -> None:
    """Sequentially populates OS page cache for mmap without duplicating heap + page-cache memory."""
    if not path.is_file():
        return
    buf = bytearray(16 * 1024 * 1024)
    with path.open("rb") as fh:
        try:
            os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
        except Exception:
            pass
        while fh.readinto(buf):
            pass


def parse_llamacpp_layer_offload(log_text: str) -> dict[str, Any]:
    """Extracts main + drafter GPU offload layer counts, model buffer sizes, and KV buffer sizes from llama-server logs."""
    info: dict[str, Any] = {}
    offloads = re.findall(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU", log_text)
    if offloads:
        info["offloaded_layers"] = int(offloads[0][0])
        info["total_layers_incl_output"] = int(offloads[0][1])
        info["all_transformer_layers_on_gpu"] = info["offloaded_layers"] == info["total_layers_incl_output"]
        if len(offloads) >= 2:
            info["drafter_offloaded_layers"] = int(offloads[1][0])
            info["drafter_total_layers"] = int(offloads[1][1])

    cuda_bufs = [float(x) for x in re.findall(r"CUDA0\s+model\s+buffer\s+size\s*=\s*([0-9.]+)\s*MiB", log_text)]
    cpu_bufs = [float(x) for x in re.findall(r"CPU_Mapped\s+model\s+buffer\s+size\s*=\s*([0-9.]+)\s*MiB", log_text)]
    kv_bufs = [float(x) for x in re.findall(r"CUDA0\s+KV\s+buffer\s+size\s*=\s*([0-9.]+)\s*MiB", log_text)]

    if cuda_bufs:
        info["cuda0_main_model_mib"] = round(cuda_bufs[0], 2)
        if len(cuda_bufs) >= 2:
            info["cuda0_drafter_model_mib"] = round(sum(cuda_bufs[1:]), 2)
        info["cuda0_model_mib"] = round(sum(cuda_bufs), 2)
    if cpu_bufs:
        info["cpu_mapped_model_mib"] = round(sum(cpu_bufs), 2)
    if kv_bufs:
        info["cuda0_kv_buffer_mib"] = round(sum(kv_bufs), 2)
    return info


def parse_basalt_startup_log(log_text: str) -> dict[str, Any]:
    """Extracts Basalt v0.10.0 logged CUDA/RAM/n-gram allocations and worker settings when present."""
    info: dict[str, Any] = {}
    m_cuda = re.search(r"([0-9.]+)\s*GiB\s+CUDA", log_text, flags=re.IGNORECASE)
    m_ram = re.search(r"([0-9.]+)\s*GiB\s+RAM", log_text, flags=re.IGNORECASE)
    if m_cuda:
        info["basalt_logged_cuda_gib"] = float(m_cuda.group(1))
    if m_ram:
        info["basalt_logged_ram_gib"] = float(m_ram.group(1))
    return info


def start_target_server(
    target_id: str,
    log_dir: Path,
    *,
    ctx_size: int = 32768,
    reasoning_effort: str = "low",
    enable_vision: bool = False,
    ngl_override: int | None = None,
    ncmoe_override: int | None = None,
    log_tag: str = "run",
) -> RunningServer:
    """Starts an isolated loopback server for target_id with verified 12 GiB VRAM placement."""
    target = EVALUATED_TARGETS[target_id]
    log_dir.mkdir(parents=True, exist_ok=True)
    wait_for_vram_release()

    model_path: Path = PINNED_MODELS[target.model_artifact]["local_path"]
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing model file for {target_id}: {model_path.name}")

    port = pick_free_loopback_port()
    api_key = secrets.token_hex(16)
    t_start = time.monotonic()

    if target.engine == "basalt":
        basalt_bin, ld_path = find_basalt_runtime_paths()
        log_path = log_dir / f"{log_tag}_{target_id}_ctx{ctx_size}_{reasoning_effort}.log"
        eff = "none" if reasoning_effort in ("none", "off") else reasoning_effort
        cmd = [
            str(basalt_bin),
            "serve",
            str(model_path),
            "--alias",
            target_id,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--api-key",
            api_key,
            "--max-running",
            "1",
            "--max-context",
            str(ctx_size),
            "--kv",
            "int8",
            "--vram-reserve-mib",
            "900",
            "--resident-budget-gib",
            "24",
            "--ple-io",
            "ram",
            "--reasoning-effort",
            eff,
            "--vision",
            "dynamic" if enable_vision else "off",
            "--totals-file",
            "none",
        ]
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = ld_path
        with log_path.open("w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
                text=True,
                start_new_session=True,
            )
        try:
            _wait_http_ready(f"http://127.0.0.1:{port}", api_key, proc, log_path, timeout_s=240.0)
            deadline = time.monotonic() + 300.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                    raise RuntimeError(f"Basalt exited during load ({proc.returncode}):\n{tail}")
                try:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/health",
                        headers={"Authorization": f"Bearer {api_key}"},
                    )
                    with urllib.request.urlopen(req, timeout=5.0) as r:
                        h = json.loads(r.read().decode("utf-8"))
                        if h.get("status") in ("ok", "ready") or h.get("loaded") is True:
                            break
                except urllib.error.HTTPError as exc:
                    if exc.code != 503:
                        raise
                except Exception:
                    pass
                time.sleep(0.5)
            warm_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": target_id,
                        "messages": [{"role": "user", "content": "OK"}],
                        "max_tokens": 2,
                        "temperature": 0.0,
                        "seed": SEED,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                method="POST",
            )
            with urllib.request.urlopen(warm_req, timeout=300.0) as wr:
                if wr.getcode() != 200:
                    raise RuntimeError(f"Basalt warmup probe failed with HTTP {wr.getcode()}")
        except Exception:
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            _advise_dontneed_page_cache(model_path)
            raise
        load_s = round(time.monotonic() - t_start, 3)
        gpu_after = read_gpu_snapshot()
        basalt_info = parse_basalt_startup_log(log_path.read_text(encoding="utf-8", errors="replace"))
        return RunningServer(
            target=target,
            port=port,
            api_key=api_key,
            proc=proc,
            log_path=log_path,
            model_paths_to_evict=[model_path],
            extra_meta={
                "engine": "basalt_v0.10.0",
                "cmd": sanitize_cli_args(cmd, [api_key]),
                "ctx_size": ctx_size,
                "kv_type": "int8",
                "startup_wall_s": load_s,
                "post_load_vram_used_mib": gpu_after["vram_used_mib"],
                "post_load_vram_free_mib": gpu_after["vram_free_mib"],
                "placement_label": "hot_experts_vram_ple_ram",
                **basalt_info,
            },
        )

    assert_cuda_device_visible()
    _prewarm_file_page_cache(model_path)
    if target.drafter_artifact:
        _prewarm_file_page_cache(PINNED_MODELS[target.drafter_artifact]["local_path"])
    if enable_vision and target.mmproj_artifact:
        _prewarm_file_page_cache(PINNED_MODELS[target.mmproj_artifact]["local_path"])
    llama_bin, ld_path = find_llama_runtime_paths()

    always_cpu_token_embd = False
    if target.placement_policy == "prefer_all_gpu_layers":
        # Always keep token_embd.weight (551 MiB lookup table) on CPU so 53/53 transformer+output layers maximize VRAM headroom
        ngl_candidates = [ngl_override] if ngl_override is not None else [99, 51, 50, 48]
        always_cpu_token_embd = True
    elif target.architecture == "moe":
        ncmoe_candidates = [ncmoe_override] if ncmoe_override is not None else [24, 28, 32, 36]
        ngl_candidates = [99]
    elif target.drafter_artifact is not None:
        ngl_candidates = [ngl_override] if ngl_override is not None else [24, 22, 20, 18]
    else:
        ngl_candidates = [ngl_override] if ngl_override is not None else [34, 32, 30, 28]

    spec_types_to_try = ["draft-dflash2"] if target.drafter_artifact else ["none"]
    attempts_iter: list[tuple[int, int | None, str]] = []
    if target.architecture == "moe":
        for nc in ncmoe_candidates:
            attempts_iter.append((99, nc, "none"))
    else:
        for st in spec_types_to_try:
            for ngl in ngl_candidates:
                attempts_iter.append((ngl, None, st))

    last_err: Exception | None = None
    for idx, (ngl, ncmoe, spec_type) in enumerate(attempts_iter):
        port = pick_free_loopback_port()
        log_path = log_dir / f"{log_tag}_{target_id}_ctx{ctx_size}_{reasoning_effort}_try{idx}.log"
        t_try = time.monotonic()
        cmd = [
            str(llama_bin),
            "-m",
            str(model_path),
            "--alias",
            target_id,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--api-key",
            api_key,
            "-c",
            str(ctx_size),
            "-np",
            "1",
            "-ngl",
            str(ngl),
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "-t",
            "8",
            "-tb",
            "12",
            "--seed",
            str(SEED),
            "--jinja",
            "-lv",
            "4",
            "--metrics",
        ]
        if reasoning_effort in ("none", "off"):
            cmd.extend(["--reasoning", "off", "--reasoning-budget", "0"])
        else:
            cmd.extend(["--reasoning", "on", "--reasoning-format", "deepseek", "--reasoning-effort", reasoning_effort])

        if ncmoe is not None:
            cmd.extend(["-ncmoe", str(ncmoe)])
        if always_cpu_token_embd:
            cmd.extend(["-ot", "token_embd.weight=CPU"])

        if enable_vision and target.mmproj_artifact:
            mmproj_path = PINNED_MODELS[target.mmproj_artifact]["local_path"]
            if not mmproj_path.is_file():
                raise FileNotFoundError(f"Missing mmproj file: {mmproj_path.name}")
            cmd.extend(["--mmproj", str(mmproj_path), "--no-mmproj-offload"])

        if target.drafter_artifact and spec_type != "none":
            drafter_path = PINNED_MODELS[target.drafter_artifact]["local_path"]
            if not drafter_path.is_file():
                raise FileNotFoundError(f"Missing drafter file: {drafter_path.name}")
            cmd.extend(
                [
                    "--model-draft",
                    str(drafter_path),
                    "--spec-type",
                    spec_type,
                    "--spec-draft-n-max",
                    "15",
                    "-ngld",
                    "99",
                    "-ctkd",
                    "q8_0",
                    "-ctvd",
                    "q8_0",
                ]
            )

        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = ld_path
        with log_path.open("w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
                text=True,
                start_new_session=True,
            )
        try:
            _wait_http_ready(f"http://127.0.0.1:{port}", api_key, proc, log_path, timeout_s=210.0)
            # Exercise full 512-token physical ubatch prefill + decode so cuBLAS & CUDA graphs allocate upfront
            ubatch_probe_text = " ".join(f"p{k}" for k in range(320))
            probe_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": target_id,
                        "messages": [{"role": "user", "content": ubatch_probe_text}],
                        "max_tokens": 4,
                        "temperature": 0.0,
                        "seed": SEED,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                method="POST",
            )
            with urllib.request.urlopen(probe_req, timeout=90.0) as pr:
                if pr.getcode() != 200:
                    raise RuntimeError(f"cuBLAS startup probe returned HTTP {pr.getcode()}")
            load_s = round(time.monotonic() - t_try, 3)
            log_txt = log_path.read_text(encoding="utf-8", errors="replace")
            layer_info = parse_llamacpp_layer_offload(log_txt)
            offloaded = int(layer_info.get("offloaded_layers", 0))
            total_l = int(layer_info.get("total_layers_incl_output", 0))
            if offloaded <= 0 or total_l <= 0:
                raise RuntimeError("Failed to verify positive offloaded GPU layer count from llama-server log")
            if target.placement_policy == "prefer_all_gpu_layers" and idx == 0 and offloaded < total_l:
                raise RuntimeError(f"Primary all-GPU attempt offloaded only {offloaded}/{total_l} layers")

            gpu_after = read_gpu_snapshot()
            min_free_guard_mib = 220.0 if ctx_size >= 32768 else 60.0
            if gpu_after["vram_free_mib"] < min_free_guard_mib and idx + 1 < len(attempts_iter):
                raise RuntimeError(
                    f"Post-probe free VRAM {gpu_after['vram_free_mib']} MiB < {min_free_guard_mib} MiB headroom guard for ctx={ctx_size}"
                )
            evict_list = [model_path]
            if target.drafter_artifact:
                evict_list.append(PINNED_MODELS[target.drafter_artifact]["local_path"])
            if enable_vision and target.mmproj_artifact:
                evict_list.append(PINNED_MODELS[target.mmproj_artifact]["local_path"])
            placement_lbl = (
                f"{offloaded}/{total_l}_gpu_ncmoe_{ncmoe}"
                if ncmoe is not None
                else f"{offloaded}/{total_l}_gpu"
            )
            return RunningServer(
                target=target,
                port=port,
                api_key=api_key,
                proc=proc,
                log_path=log_path,
                model_paths_to_evict=evict_list,
                extra_meta={
                    "engine": "llamacpp_b13636",
                    "cmd": sanitize_cli_args(cmd, [api_key]),
                    "ctx_size": ctx_size,
                    "kv_type": "q8_0",
                    "ngl_requested": ngl,
                    "ncmoe_requested": ncmoe,
                    "cpu_token_embd_override": always_cpu_token_embd,
                    "attempt_index": idx,
                    "spec_type": spec_type,
                    "startup_wall_s": load_s,
                    "post_load_vram_used_mib": gpu_after["vram_used_mib"],
                    "post_load_vram_free_mib": gpu_after["vram_free_mib"],
                    "placement_label": placement_lbl,
                    **layer_info,
                },
            )
        except Exception as exc:
            last_err = exc
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5.0)
            wait_for_vram_release()
            continue

    raise RuntimeError(f"All placement candidates failed for {target_id}. Last error: {last_err}")


def probe_basalt_admission(model_path: Path, log_path: Path, max_context: int = 8192) -> dict[str, Any]:
    """Tests Basalt v0.10.0 startup admission on RTX 5070 12 GiB and captures exact engine diagnostic."""
    basalt_bin, ld_path = find_basalt_runtime_paths()
    wait_for_vram_release()
    port = pick_free_loopback_port()
    api_key = secrets.token_hex(12)
    cmd = [
        str(basalt_bin),
        "serve",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--api-key",
        api_key,
        "--max-running",
        "1",
        "--max-context",
        str(max_context),
        "--kv",
        "nvfp4",
        "--totals-file",
        "none",
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ld_path
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, text=True, start_new_session=True
        )
        admitted = False
        exit_code = None
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            exit_code = proc.poll()
            if exit_code is not None:
                break
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/health",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                with urllib.request.urlopen(req, timeout=2.0) as r:
                    h = json.loads(r.read().decode("utf-8"))
                    if h.get("loaded") is True or h.get("status") == "ready":
                        admitted = True
                        break
            except Exception:
                pass
            time.sleep(0.5)
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=10.0)
            except Exception:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    wait_for_vram_release()
    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    return {
        "admitted": admitted,
        "exit_code": exit_code,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "log_excerpt": log_txt[-2500:],
    }


def chat_completion_instrumented(
    server: RunningServer,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    tools: list[dict[str, Any]] | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Streams /v1/chat/completions over SSE recording first-event TTFT, inter-chunk ITL, token origins, and full outputs."""
    payload: dict[str, Any] = {
        "model": server.target.target_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": SEED,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        payload["tools"] = tools

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{server.base_url}/v1/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {server.api_key}",
        },
        method="POST",
    )

    t0 = time.perf_counter()
    first_event_ts: float | None = None
    first_answer_ts: float | None = None
    chunk_timestamps: list[float] = []
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    server_timings: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if evt.get("usage"):
                usage = evt["usage"]
            if evt.get("timings"):
                server_timings = evt["timings"]

            choices = evt.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0]
            if ch0.get("finish_reason"):
                finish_reason = ch0["finish_reason"]
            delta = ch0.get("delta") or {}

            r_chunk = delta.get("reasoning_content") or delta.get("reasoning") or ""
            c_chunk = delta.get("content") or ""
            tc_chunks = delta.get("tool_calls") or []

            has_token = bool(r_chunk or c_chunk or tc_chunks)
            if has_token:
                now = time.perf_counter()
                if first_event_ts is None:
                    first_event_ts = now
                if (c_chunk or tc_chunks) and first_answer_ts is None:
                    first_answer_ts = now
                chunk_timestamps.append(now)

            if r_chunk:
                reasoning_parts.append(r_chunk)
            if c_chunk:
                content_parts.append(c_chunk)
            for tc in tc_chunks:
                idx = int(tc.get("index", 0))
                slot = tool_calls_acc.setdefault(
                    idx, {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]

    t_end = time.perf_counter()
    total_wall_s = t_end - t0
    ttft_s = (first_event_ts - t0) if first_event_ts is not None else total_wall_s
    ttfa_s = (first_answer_ts - t0) if first_answer_ts is not None else total_wall_s
    decode_wall_s = max(1e-6, t_end - (first_event_ts if first_event_ts is not None else t0))

    itls_ms: list[float] = []
    for i in range(1, len(chunk_timestamps)):
        dt_ms = (chunk_timestamps[i] - chunk_timestamps[i - 1]) * 1000.0
        if dt_ms > 0.05:
            itls_ms.append(round(dt_ms, 3))
    itls_sorted = sorted(itls_ms)

    reasoning_text = "".join(reasoning_parts)
    content_text = "".join(content_parts)
    if not reasoning_text and "<think>" in content_text and "</think>" in content_text:
        m = re.match(r"^\s*<think>(.*?)</think>\s*(.*)$", content_text, flags=re.DOTALL)
        if m:
            reasoning_text = m.group(1)
            content_text = m.group(2)

    tool_calls_list = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]

    prompt_tokens = int(usage.get("prompt_tokens") or server_timings.get("prompt_n") or 0)
    completion_tokens = int(usage.get("completion_tokens") or server_timings.get("predicted_n") or 0)
    details = usage.get("completion_tokens_details") or {}
    if details.get("reasoning_tokens") is not None:
        reasoning_tokens = int(details["reasoning_tokens"])
        reasoning_token_source = "server_usage_details"
    elif reasoning_text and completion_tokens > 0:
        total_chars = max(1, len(reasoning_text) + len(content_text) + sum(len(json.dumps(t)) for t in tool_calls_list))
        reasoning_tokens = int(round(completion_tokens * (len(reasoning_text) / total_chars)))
        reasoning_token_source = "parsed_think_char_ratio"
    else:
        reasoning_tokens = 0
        reasoning_token_source = "none"
    answer_tokens = max(0, completion_tokens - reasoning_tokens)

    effective_decode_tok_s = (
        (completion_tokens - 1) / decode_wall_s
        if completion_tokens > 1 and decode_wall_s > 0.005
        else (completion_tokens / max(0.001, total_wall_s))
    )
    prefill_tok_s = prompt_tokens / max(0.001, ttft_s) if prompt_tokens > 0 else 0.0
    n_chunks = len(chunk_timestamps)

    return {
        "content": content_text,
        "reasoning_content": reasoning_text,
        "tool_calls": tool_calls_list,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "reasoning_token_source": reasoning_token_source,
        "answer_tokens": answer_tokens,
        "ttft_s": round(ttft_s, 4),
        "time_to_first_answer_s": round(ttfa_s, 4),
        "decode_wall_s": round(decode_wall_s, 4),
        "total_wall_s": round(total_wall_s, 4),
        "prefill_tok_s": round(prefill_tok_s, 2),
        "decode_tok_s": round(effective_decode_tok_s, 2),
        "itl_p50_ms": round(statistics.median(itls_sorted), 2) if itls_sorted else 0.0,
        "itl_p95_ms": round(_percentile(itls_sorted, 95.0), 2) if itls_sorted else 0.0,
        "chunk_count": n_chunks,
        "tokens_per_chunk_mean": round(completion_tokens / max(1, n_chunks), 3),
        "inter_chunk_ms": itls_ms,
        "server_timings": server_timings,
        "raw_usage": usage,
    }
