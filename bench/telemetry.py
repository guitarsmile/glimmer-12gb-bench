"""Continuous background hardware & process telemetry sampler (250 ms GPU, host RAM/Swap, and server RSS)."""

from __future__ import annotations

import os
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (sorted_vals - 1) if isinstance(sorted_vals, int) else (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _read_vmstat_swap_pages() -> tuple[int, int]:
    pswpin, pswpout = 0, 0
    for ln in Path("/proc/vmstat").read_text(encoding="utf-8").splitlines():
        if ln.startswith("pswpin "):
            pswpin = int(ln.split()[1])
        elif ln.startswith("pswpout "):
            pswpout = int(ln.split()[1])
    return pswpin, pswpout


def _read_proc_rss_gib(pid: int | None) -> tuple[float, float, float]:
    """Returns `(vm_rss_gib, rss_anon_gib, rss_file_gib)` for `pid` from `/proc/<pid>/status`."""
    if not pid or pid <= 0:
        return 0.0, 0.0, 0.0
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.is_file():
        return 0.0, 0.0, 0.0
    vm_rss = 0
    rss_anon = 0
    rss_file = 0
    try:
        for ln in status_path.read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmRSS:"):
                vm_rss = int(ln.split()[1])
            elif ln.startswith("RssAnon:"):
                rss_anon = int(ln.split()[1])
            elif ln.startswith("RssFile:"):
                rss_file = int(ln.split()[1])
    except Exception:
        return 0.0, 0.0, 0.0
    scale = 1.0 / (1024.0 * 1024.0)
    return vm_rss * scale, rss_anon * scale, rss_file * scale


class TelemetrySampler:
    """Polls nvidia-smi, /proc/meminfo, /proc/vmstat swap-in & swap-out, and server RSS every interval_s."""

    def __init__(self, interval_s: float = 0.25, server_pid: int | None = None) -> None:
        self.interval_s = interval_s
        self.server_pid = server_pid
        self._page_bytes = int(os.sysconf("SC_PAGE_SIZE"))
        self._samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_swpin = 0
        self._start_swpout = 0
        self._end_swpin = 0
        self._end_swpout = 0

    def _read_once(self) -> dict[str, float] | None:
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.free,power.draw,temperature.gpu,utilization.gpu,utilization.memory,pcie.link.gen.current,clocks.current.sm",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            cols = [c.strip() for c in res.stdout.strip().splitlines()[0].split(",")]
            mem_avail_kib = 0
            swap_total = 0
            swap_free = 0
            for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if ln.startswith("MemAvailable:"):
                    mem_avail_kib = int(ln.split()[1])
                elif ln.startswith("SwapTotal:"):
                    swap_total = int(ln.split()[1])
                elif ln.startswith("SwapFree:"):
                    swap_free = int(ln.split()[1])
            swap_used_kib = max(0, swap_total - swap_free)
            rss_tot, rss_anon, rss_file = _read_proc_rss_gib(self.server_pid)
            return {
                "ts": time.monotonic(),
                "vram_used_mib": float(cols[0]),
                "vram_free_mib": float(cols[1]),
                "power_w": float(cols[2]),
                "temp_c": float(cols[3]),
                "gpu_util_pct": float(cols[4]),
                "mem_ctrl_util_pct": float(cols[5]),
                "pcie_gen": float(cols[6]),
                "sm_clock_mhz": float(cols[7]),
                "host_mem_avail_gib": mem_avail_kib / (1024.0 * 1024.0),
                "swap_used_gib": swap_used_kib / (1024.0 * 1024.0),
                "proc_rss_gib": rss_tot,
                "proc_rss_anon_gib": rss_anon,
                "proc_rss_file_gib": rss_file,
            }
        except Exception:
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            sample = self._read_once()
            if sample is not None:
                self._samples.append(sample)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._samples.clear()
        self._stop.clear()
        self._start_swpin, self._start_swpout = _read_vmstat_swap_pages()
        initial = self._read_once()
        if initial is not None:
            self._samples.append(initial)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        final = self._read_once()
        if final is not None:
            self._samples.append(final)
        self._end_swpin, self._end_swpout = _read_vmstat_swap_pages()
        return self.summarize()

    def summarize(self) -> dict[str, Any]:
        if not self._samples:
            return {"sample_count": 0}

        def stats_for(key: str, digits: int = 2) -> dict[str, float]:
            vals = sorted(s[key] for s in self._samples)
            return {
                "min": round(vals[0], digits),
                "median": round(statistics.median(vals), digits),
                "p95": round(_percentile(vals, 95.0), digits),
                "max": round(vals[-1], digits),
            }

        swpin_delta = max(0, self._end_swpin - self._start_swpin)
        swpout_delta = max(0, self._end_swpout - self._start_swpout)
        mib = 1024.0 * 1024.0
        return {
            "sample_count": len(self._samples),
            "page_size_bytes": self._page_bytes,
            "vram_used_mib": stats_for("vram_used_mib", 1),
            "vram_free_mib": stats_for("vram_free_mib", 1),
            "power_w": stats_for("power_w", 2),
            "temp_c": stats_for("temp_c", 1),
            "sm_clock_mhz": stats_for("sm_clock_mhz", 0),
            "gpu_util_pct": stats_for("gpu_util_pct", 1),
            "mem_ctrl_util_pct": stats_for("mem_ctrl_util_pct", 1),
            "host_mem_avail_gib": stats_for("host_mem_avail_gib", 3),
            "proc_rss_gib": stats_for("proc_rss_gib", 3),
            "proc_rss_anon_gib": stats_for("proc_rss_anon_gib", 3),
            "proc_rss_file_gib": stats_for("proc_rss_file_gib", 3),
            "swap_used_gib_max": round(max(s["swap_used_gib"] for s in self._samples), 4),
            "pswpin_delta_pages": swpin_delta,
            "pswpout_delta_pages": swpout_delta,
            "active_swap_in_mib": round((swpin_delta * self._page_bytes) / mib, 3),
            "active_swap_out_mib": round((swpout_delta * self._page_bytes) / mib, 3),
        }
