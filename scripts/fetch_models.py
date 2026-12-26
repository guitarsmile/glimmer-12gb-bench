#!/usr/bin/env python3
"""Parallel HTTP Range downloader and strict 64-hex SHA-256 verifier for glimmer-12gb-bench (Contract v1.1).

Lives in `scripts/` (outside `TRACKED_GLOBS`). Verifies both `PINNED_RUNTIMES` archives and
`PINNED_MODELS` checkpoints under `GLIMMER_BENCH_DATA_ROOT` without emitting private host paths.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.config import BENCH_DATA_ROOT, DOWNLOADS_DIR, MODELS_DIR, PINNED_MODELS, PINNED_RUNTIMES, RUNTIMES_DIR
from bench.provenance import sanitize_public_string, sha256_file

USER_AGENT = "glimmer-12gb-bench/1.1"


def _probe_remote(url: str) -> tuple[str, int, bool]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        code = resp.getcode()
        content_range = resp.headers.get("Content-Range", "")
        if code == 206 and "/" in content_range:
            total = int(content_range.split("/")[-1])
            return final_url, total, True
        total = int(resp.headers.get("Content-Length", "0"))
        return final_url, total, False


def _download_segment(url: str, dest_fd: int, start: int, end: int, progress: list[int], lock: threading.Lock) -> None:
    pos = start
    retries = 0
    while pos <= end:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT, "Range": f"bytes={pos}-{end}"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.getcode() != 206:
                    raise RuntimeError(f"Expected HTTP 206 for range {pos}-{end}, got {resp.getcode()}")
                while pos <= end:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    written = os.pwrite(dest_fd, chunk, pos)
                    pos += written
                    with lock:
                        progress[0] += written
            if pos <= end:
                raise RuntimeError(f"Premature EOF at {pos}/{end}")
            return
        except Exception as exc:
            retries += 1
            if retries > 6:
                raise RuntimeError(f"Segment {start}-{end} failed after 6 retries: {exc}") from exc
            time.sleep(min(2.0 * retries, 10.0))


def download_file_parallel(url: str, dest: Path, expected_size: int, expected_sha256: str, workers: int = 8) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (not expected_size or dest.stat().st_size == expected_size):
        print(f"[verify] {dest.name} present; checking SHA-256...", flush=True)
        if sha256_file(dest) == expected_sha256:
            print(f"[ok] {dest.name} verified ({expected_sha256[:16]}...)", flush=True)
            return
        print(f"[warn] SHA-256 mismatch on existing {dest.name}, re-downloading.", flush=True)

    final_url, remote_size, supports_range = _probe_remote(url)
    if expected_size and remote_size != expected_size:
        raise RuntimeError(f"Remote size mismatch for {dest.name}: expected {expected_size}, got {remote_size}")

    part_path = dest.with_suffix(dest.suffix + ".part")
    t0 = time.monotonic()
    lock = threading.Lock()
    progress = [0]

    fd = os.open(str(part_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    try:
        os.ftruncate(fd, remote_size)
        if supports_range and workers > 1 and remote_size > 16 * 1024 * 1024:
            seg_size = max(32 * 1024 * 1024, (remote_size + workers - 1) // workers)
            segments: list[tuple[int, int]] = []
            cur = 0
            while cur < remote_size:
                end = min(cur + seg_size - 1, remote_size - 1)
                segments.append((cur, end))
                cur = end + 1
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_download_segment, final_url, fd, s, e, progress, lock) for (s, e) in segments]
                for f in concurrent.futures.as_completed(futs):
                    f.result()
        else:
            req = urllib.request.Request(final_url, headers={"User-Agent": USER_AGENT})
            pos = 0
            with urllib.request.urlopen(req, timeout=120) as resp:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    pos += os.pwrite(fd, chunk, pos)
        os.fsync(fd)
    finally:
        os.close(fd)

    dt = max(0.001, time.monotonic() - t0)
    print(f"[hash] computing SHA-256 for {dest.name} ({dt:.1f}s)...", flush=True)
    actual_sha = sha256_file(part_path)
    if actual_sha != expected_sha256:
        part_path.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 verification FAILED for {dest.name}: expected {expected_sha256}, got {actual_sha}")
    part_path.replace(dest)
    print(f"[ok] {dest.name} SHA-256 verified: {actual_sha[:16]}...", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch and SHA-256 verify pinned runtimes and model checkpoints.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--include-basalt-pack", action="store_true")
    ap.add_argument("--probe-only", action="store_true")
    args = ap.parse_args()

    for d in (BENCH_DATA_ROOT, RUNTIMES_DIR, MODELS_DIR, DOWNLOADS_DIR):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)

    for rkey, rspec in PINNED_RUNTIMES.items():
        archive_dest = DOWNLOADS_DIR / rspec["archive_name"]
        if args.probe_only:
            if archive_dest.is_file():
                print(f"[runtime-local-ok] {rkey}: {archive_dest.name}")
            else:
                _, rsize, rng = _probe_remote(rspec["url"])
                print(f"[runtime-remote-ok] {rkey}: {rsize:,} bytes (range={rng})")
        else:
            download_file_parallel(rspec["url"], archive_dest, 0, rspec["sha256"], workers=args.workers)

    for key, spec in PINNED_MODELS.items():
        req = bool(spec.get("required", True)) or (args.include_basalt_pack and key == "glimmer15_basalt_nvfp4")
        if not req:
            print(f"[skip-optional] {key} ({spec['filename']})")
            continue
        path: Path = spec["local_path"]
        url = spec["url"]
        if url is None or not str(url).endswith((".gguf", ".basalt")):
            if not path.is_file() or path.stat().st_size != spec["size_bytes"]:
                raise SystemExit(
                    f"ERROR: required local checkpoint missing or wrong size at {sanitize_public_string(str(path))} "
                    f"(place or symlink {spec['filename']} into <BENCH_DATA_ROOT>/models/)"
                )
            if args.probe_only:
                print(f"[local-ok] {key}: {spec['filename']} ({spec['size_bytes']:,} bytes)")
            else:
                actual = sha256_file(path)
                if actual != spec["sha256"]:
                    raise SystemExit(f"ERROR: SHA-256 mismatch on {spec['filename']}: {actual} != {spec['sha256']}")
                print(f"[local-verified] {key}: {actual[:16]}...")
            continue

        if args.probe_only:
            _, rsize, rng = _probe_remote(url)
            if rsize != spec["size_bytes"]:
                raise SystemExit(f"ERROR: remote size mismatch for {key}: {rsize} != {spec['size_bytes']}")
            print(f"[remote-ok] {key}: {rsize:,} bytes (range={rng})")
        else:
            download_file_parallel(url, path, spec["size_bytes"], spec["sha256"], workers=args.workers)

    print("All requested runtime and model artifacts verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
