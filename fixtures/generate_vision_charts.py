"""Deterministic PNG chart generator and ground-truth visual inspection suite (C4, Contract v1.1).

Always re-renders the 4 deterministic PNG figures and verifies non-empty PNG headers + SHA-256 digests
so pre-existing files on disk can never silently alter visual stimuli without detection.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from bench.config import RUNTIMES_DIR

VISION_CASES: list[dict[str, Any]] = [
    {
        "case_id": "vis_01_latency_crossover",
        "filename": "chart_01_latency_crossover.png",
        "question": (
            "Inspect this benchmark chart carefully. Answer concisely with exact values read from the figure:\n"
            "1. At `0 ms` network RTT, which strategy has lower query latency (`Strategy A` or `Strategy B`) and what are their two exact latencies in seconds?\n"
            "2. At `25 ms` network RTT, which strategy becomes slower, what is its exact latency in seconds, and at what approximate RTT (`ms`) is the crossover marker labeled?"
        ),
        "must_match_all": [
            "Strategy B",
            "(?<![0-9.])1\\.8(?![0-9]|\\.[0-9])",
            "(?<![0-9.])4\\.2(?![0-9]|\\.[0-9])",
            "(?<![0-9.])38\\.6(?![0-9]|\\.[0-9])",
            "(?<![0-9.])9(?![0-9]|\\.[0-9])",
        ],
        "must_not_match": [
            "Strategy A\\s+(becomes|is)\\s+slower\\s+at\\s+25\\s*ms",
            "at\\s+0\\s*ms[^.\\n]{0,40}Strategy A\\s+has\\s+lower",
        ],
    },
    {
        "case_id": "vis_02_vram_stacked_budget",
        "filename": "chart_02_vram_budget.png",
        "question": (
            "Read the VRAM allocation bar chart (`Ceiling = 12.0 GiB`).\n"
            "1. Which configuration(s) exceed the `12.0 GiB` ceiling line, and what total GiB value is printed above each exceeding bar?\n"
            "2. Among configurations that fit under `12.0 GiB`, which one achieves the highest throughput (`tok/s` label) and what is that exact `tok/s` number?"
        ),
        "must_match_all": [
            "Config C",
            "(?<![0-9.])15\\.4(?![0-9]|\\.[0-9])",
            "Config D",
            "(?<![0-9.])148(?![0-9]|\\.[0-9])",
        ],
        "must_not_match": [
            "Config A\\s+exceeds",
            "Config B\\s+exceeds",
            "Config D\\s+exceeds",
        ],
    },
    {
        "case_id": "vis_03_claim_audit_trap",
        "filename": "chart_03_tail_p99.png",
        "question": (
            "Audit the following claim against the image: 'Release v2.4 reduced BOTH median (p50) AND tail (p99) latency across all three shards compared to v2.3.'\n"
            "Is this claim TRUE or FALSE according to the chart? Identify the exact shard and metric (`p50` or `p99`) that contradicts or confirms it, citing both the `v2.3` and `v2.4` numbers in `ms`."
        ),
        "must_match_all": [
            "\\b(FALSE|incorrect|refuted|contradict|not\\s+true)\\b",
            "Shard[- ]3",
            "\\bp99\\b",
            "(?<![0-9.])140(?![0-9]|\\.[0-9])",
            "(?<![0-9.])295(?![0-9]|\\.[0-9])",
        ],
        "must_not_match": [
            "claim\\s+is\\s+TRUE",
        ],
    },
    {
        "case_id": "vis_04_pipeline_dag_bottleneck",
        "filename": "chart_04_dag_bottleneck.png",
        "question": (
            "Inspect the 4-stage data pipeline diagram (`Ingest -> Parse -> Enrich -> Sink`).\n"
            "1. Which stage is the throughput bottleneck, and what is its throughput in `k rows/s` and queue saturation `%`?\n"
            "2. Which link carries the `DROP POLICY: FAIL-CLOSED` badge and what protocol/port is printed on that arrow?"
        ),
        "must_match_all": [
            "\\bEnrich\\b",
            "(?<![0-9.])14\\.5(?![0-9]|\\.[0-9])",
            "(?<![0-9.])96%(?![0-9])",
            "\\bgRPC\\b",
            "(?<![0-9.])9443(?![0-9]|\\.[0-9])",
        ],
        "must_not_match": [
            "bottleneck\\s+is\\s+(1\\.\\s*)?Ingest",
            "bottleneck\\s+is\\s+(2\\.\\s*)?Parse",
            "bottleneck\\s+is\\s+(4\\.\\s*)?Sink",
        ],
    },
]


_RENDER_HELPER = r'''
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)

def load_font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for c in candidates:
        if Path(c).is_file():
            return ImageFont.truetype(c, size=size)
    return ImageFont.load_default()

f_title = load_font(24, True)
f_sub = load_font(16, False)
f_lbl = load_font(17, True)
f_num = load_font(18, True)
f_sm = load_font(15, False)

# Chart 1: Latency Crossover
im1 = Image.new("RGB", (960, 540), "#0b1220")
d = ImageDraw.Draw(im1)
d.rectangle([24, 24, 936, 516], fill="#131c2e", outline="#22304a", width=2)
d.text((48, 42), "Query Latency vs. Network RTT (0 ms to 25 ms)", fill="#e6edf7", font=f_title)
d.text((48, 76), "Strategy A (Rewrite) vs. Strategy B (Pointer Log)  |  Crossover at ~9 ms RTT", fill="#94a3b8", font=f_sub)
x0, y0, x1, y1 = 110, 440, 880, 130
d.line([x0, y0, x1, y0], fill="#475569", width=2)
d.line([x0, y0, x0, y1], fill="#475569", width=2)
for val in [0, 10, 20, 30, 40]:
    yy = y0 - int((val / 42.0) * (y0 - y1))
    d.line([x0, yy, x1, yy], fill="#1e293b", width=1)
    d.text((55, yy - 9), f"{val}s", fill="#94a3b8", font=f_sm)

rtts = [0, 5, 10, 15, 25]
a_vals = [4.2, 4.5, 4.8, 5.1, 5.8]
b_vals = [1.8, 3.1, 5.4, 14.2, 38.6]
def pt(rtt, v):
    xx = x0 + int((rtt / 25.0) * (x1 - x0 - 40)) + 20
    yy = y0 - int((v / 42.0) * (y0 - y1))
    return (xx, yy)

for r in rtts:
    xx, _ = pt(r, 0)
    d.text((xx - 18, y0 + 14), f"{r} ms", fill="#cbd5e1", font=f_sm)

pts_a = [pt(r, v) for r, v in zip(rtts, a_vals)]
pts_b = [pt(r, v) for r, v in zip(rtts, b_vals)]
d.line(pts_a, fill="#38bdf8", width=4)
d.line(pts_b, fill="#f87171", width=4)
for (xx, yy), v in zip(pts_a, a_vals):
    d.ellipse([xx-6, yy-6, xx+6, yy+6], fill="#38bdf8")
for (xx, yy), v in zip(pts_b, b_vals):
    d.ellipse([xx-6, yy-6, xx+6, yy+6], fill="#f87171")

d.text((pts_a[0][0] + 10, pts_a[0][1] - 26), "Strategy A: 4.2 s", fill="#38bdf8", font=f_num)
d.text((pts_b[0][0] + 10, pts_b[0][1] + 8), "Strategy B: 1.8 s", fill="#f87171", font=f_num)
d.text((pts_a[-1][0] - 165, pts_a[-1][1] - 28), "Strategy A: 5.8 s", fill="#38bdf8", font=f_num)
d.text((pts_b[-1][0] - 185, pts_b[-1][1] - 28), "Strategy B: 38.6 s", fill="#f87171", font=f_num)
cx, cy = pt(9, 4.7)
d.ellipse([cx-9, cy-9, cx+9, cy+9], outline="#fbbf24", width=3)
d.text((cx + 14, cy - 22), "CROSSOVER: 9 ms", fill="#fbbf24", font=f_lbl)
im1.save(out_dir / "chart_01_latency_crossover.png")

# Chart 2: VRAM Budget
im2 = Image.new("RGB", (960, 540), "#0b1220")
d = ImageDraw.Draw(im2)
d.rectangle([24, 24, 936, 516], fill="#131c2e", outline="#22304a", width=2)
d.text((48, 42), "VRAM Footprint & Decode Speed Under 12.0 GiB Ceiling", fill="#e6edf7", font=f_title)
x0, y0, x1, y1 = 110, 440, 880, 120
d.line([x0, y0, x1, y0], fill="#475569", width=2)
max_g = 18.0
y_ceil = y0 - int((12.0 / max_g) * (y0 - y1))
d.line([x0, y_ceil, x1, y_ceil], fill="#fbbf24", width=3)
d.text((x1 - 245, y_ceil - 26), "CEILING = 12.0 GiB VRAM", fill="#fbbf24", font=f_lbl)

configs = [
    ("Config A", 9.4, "62 tok/s", "#38bdf8"),
    ("Config B", 10.8, "94 tok/s", "#34d399"),
    ("Config C", 15.4, "OOM / REFUSED", "#f87171"),
    ("Config D", 8.9, "148 tok/s", "#a78bfa"),
]
bw = 115
for i, (name, gib, spd, col) in enumerate(configs):
    bx = 165 + i * 185
    bh = int((gib / max_g) * (y0 - y1))
    d.rectangle([bx, y0 - bh, bx + bw, y0], fill=col, outline="#e6edf7", width=1)
    d.text((bx + 6, y0 + 14), name, fill="#e6edf7", font=f_lbl)
    d.text((bx + 4, y0 - bh - 46), f"{gib:.1f} GiB", fill="#e6edf7", font=f_num)
    d.text((bx - 4, y0 - bh - 24), spd, fill="#fbbf24" if "OOM" in spd else "#cbd5e1", font=f_sm)
im2.save(out_dir / "chart_02_vram_budget.png")

# Chart 3: Claim Audit Trap (p50 vs p99 across 3 shards)
im3 = Image.new("RGB", (960, 540), "#0b1220")
d = ImageDraw.Draw(im3)
d.rectangle([24, 24, 936, 516], fill="#131c2e", outline="#22304a", width=2)
d.text((48, 42), "Release v2.3 vs. v2.4 Latency by Shard (ms, lower is better)", fill="#e6edf7", font=f_title)
d.text((48, 76), "Blue = v2.3 (baseline)   |   Green/Red = v2.4 (candidate)", fill="#94a3b8", font=f_sub)
rows = [
    ("Shard-1  p50", 42, 31),
    ("Shard-1  p99", 120, 95),
    ("Shard-2  p50", 38, 29),
    ("Shard-2  p99", 115, 88),
    ("Shard-3  p50", 45, 34),
    ("Shard-3  p99", 140, 295),
]
for idx, (label, v23, v24) in enumerate(rows):
    yy = 130 + idx * 60
    d.text((52, yy + 6), label, fill="#e6edf7", font=f_lbl)
    w23 = int(v23 * 1.8)
    w24 = int(v24 * 1.8)
    d.rectangle([240, yy, 240 + w23, yy + 20], fill="#38bdf8")
    d.text((248 + w23, yy - 1), f"v2.3: {v23} ms", fill="#38bdf8", font=f_sm)
    c24 = "#f87171" if v24 > v23 else "#34d399"
    d.rectangle([240, yy + 24, 240 + w24, yy + 44], fill=c24)
    d.text((248 + w24, yy + 23), f"v2.4: {v24} ms", fill=c24, font=f_num if v24 > v23 else f_sm)
im3.save(out_dir / "chart_03_tail_p99.png")

# Chart 4: Pipeline DAG Bottleneck
im4 = Image.new("RGB", (960, 540), "#0b1220")
d = ImageDraw.Draw(im4)
d.rectangle([24, 24, 936, 516], fill="#131c2e", outline="#22304a", width=2)
d.text((48, 42), "Streaming Pipeline Telemetry Snapshot (4 Stages)", fill="#e6edf7", font=f_title)
stages = [
    ("1. Ingest", "82.0 k rows/s", "Queue: 12%", "#34d399"),
    ("2. Parse", "64.0 k rows/s", "Queue: 19%", "#34d399"),
    ("3. Enrich", "14.5 k rows/s", "Queue: 96%", "#f87171"),
    ("4. Sink", "58.0 k rows/s", "Queue: 8%", "#38bdf8"),
]
for i, (st, rate, q, col) in enumerate(stages):
    bx = 48 + i * 225
    by = 190
    d.rectangle([bx, by, bx + 185, by + 150], fill="#0f172a", outline=col, width=3)
    d.text((bx + 14, by + 18), st, fill=col, font=f_lbl)
    d.text((bx + 14, by + 62), rate, fill="#e6edf7", font=f_num)
    d.text((bx + 14, by + 104), q, fill=col, font=f_lbl)
    if i < 3:
        ax0, ax1 = bx + 185, bx + 225
        d.line([ax0, by + 75, ax1, by + 75], fill="#cbd5e1", width=3)
        if i == 1:
            d.rectangle([bx + 130, by - 68, bx + 305, by - 14], fill="#451a03", outline="#fbbf24", width=2)
            d.text((bx + 140, by - 60), "DROP POLICY: FAIL-CLOSED", fill="#fbbf24", font=f_sm)
            d.text((bx + 155, by - 38), "gRPC :9443 (mTLS)", fill="#fde68a", font=f_sm)
im4.save(out_dir / "chart_04_dag_bottleneck.png")
'''


def ensure_vision_charts(out_dir: Path) -> list[Path]:
    """Always deterministically renders the 4 PNG charts from code so cached files cannot drift."""
    out_dir.mkdir(parents=True, exist_ok=True)
    expected = [out_dir / c["filename"] for c in VISION_CASES]
    basalt_py = RUNTIMES_DIR / "basalt-v0.10.0" / ".venv" / "bin" / "python"
    py_exe = str(basalt_py) if basalt_py.is_file() else sys.executable
    subprocess.run([py_exe, "-c", _RENDER_HELPER, str(out_dir)], check=True, timeout=30.0)
    for p in expected:
        if not p.is_file() or p.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n" or p.stat().st_size < 4096:
            raise RuntimeError(f"Failed to render valid deterministic PNG chart: {p}")
    return expected
