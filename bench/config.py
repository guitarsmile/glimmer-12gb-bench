"""Experimental Contract v1.1 configuration, pinned SHA-256 digests, and analytical KV/Roofline models."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONTRACT_VERSION = "v1.1"
SEED = 20261222

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_local_env(env_path: Path | None = None) -> dict[str, str]:
    """Loads optional untracked `.env.local` key=value settings merged with process environment."""
    target = env_path or (PROJECT_ROOT / ".env.local")
    merged: dict[str, str] = {}
    if target.is_file():
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            val = v.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                val = val[1:-1]
            merged[k.strip()] = val
    for k, v in os.environ.items():
        if k.startswith("GLIMMER_"):
            merged[k] = v
    return merged


LOCAL_ENV = load_local_env()

BENCH_DATA_ROOT = Path(LOCAL_ENV.get("GLIMMER_BENCH_DATA_ROOT") or (PROJECT_ROOT / ".bench_data"))
RUNTIMES_DIR = BENCH_DATA_ROOT / "runtimes"
MODELS_DIR = BENCH_DATA_ROOT / "models"
DOWNLOADS_DIR = BENCH_DATA_ROOT / "downloads"

REQUIRED_MOUNT_PATH = LOCAL_ENV.get("GLIMMER_REQUIRED_MOUNT", "").strip()
REQUIRED_MOUNT_UUID = LOCAL_ENV.get("GLIMMER_REQUIRED_MOUNT_UUID", "").strip()
ISOLATION_VM_NAME = LOCAL_ENV.get("GLIMMER_ISOLATION_VM_NAME", "").strip()
EXTERNAL_OLLAMA_PS_URL = LOCAL_ENV.get("GLIMMER_EXTERNAL_OLLAMA_PS_URL", "disabled").strip()
FALLBACK_CUDA_DIR_STR = LOCAL_ENV.get("GLIMMER_FALLBACK_CUDA_DIR", "").strip()
FALLBACK_CUDA_DIR = Path(FALLBACK_CUDA_DIR_STR) if FALLBACK_CUDA_DIR_STR else None

# Hardware constants for analytical Roofline sensitivity model (GB/s = 10^9 bytes/s)
HARDWARE_SPECS: dict[str, Any] = {
    "gpu_name": "NVIDIA GeForce RTX 5070",
    "gpu_arch": "Blackwell (sm_120)",
    "gpu_vram_total_mib": 12227,
    "gpu_bandwidth_gb_s": 672.0,  # 28 Gbps GDDR7 over 192-bit bus = 672.0 GB/s
    "pcie_gen_lanes": "PCIe 5.0 x16",
    "cpu_name": "AMD Ryzen 7 9800X3D",
    "ddr5_channels": 2,
    "ddr5_effective_read_gb_s": 72.0,  # Sustained dual-channel AM5 read bandwidth (GB/s)
    "max_initial_gpu_temp_c": 55,
    "max_initial_vram_used_mib": 2200.0,
    "max_initial_swap_used_gib": 0.05,
    "min_available_ram_gib": 38.0,
}

# Pinned Runtimes
PINNED_RUNTIMES: dict[str, dict[str, Any]] = {
    "llamacpp_b13636": {
        "version": "b13636",
        "url": "https://github.com/ggml-org/llama.cpp/releases/download/b13636/llama-b13636-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "sha256": "9818befa2553907af5c5408e0b045101b771e809bfaf3e272086b9d365ad3796",
        "archive_name": "llama-b13636-bin-ubuntu-cuda-13.5-x64.tar.gz",
    },
    "llamacpp_cudart_13_5": {
        "version": "b13636-cudart-13.5",
        "url": "https://github.com/ggml-org/llama.cpp/releases/download/b13636/cudart-llama-b13636-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "sha256": "009690c124c192cc8ea29e388ea80999f4b2329433ac26a4953b76053a85a188",
        "archive_name": "cudart-llama-b13636-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "optional": False,
    },
    "basalt_v0_10_0": {
        "version": "v0.10.0",
        "url": "https://github.com/jesdga95/basalt/releases/download/v0.10.0/basalt-v0.10.0-linux-x64.tar.gz",
        "sha256": "9770620da927d1cb6e6d3e0a5235f04f3cd12d49457ae837060ded0833251392",
        "archive_name": "basalt-v0.10.0-linux-x64.tar.gz",
    },
}

# Pinned Model Checkpoints (exact byte sizes + 64-hex SHA-256, all resolved uniformly under MODELS_DIR)
PINNED_MODELS: dict[str, dict[str, Any]] = {
    "glimmer15_int4_q4k": {
        "repo": "meta-models/Muse-Glimmer-1.5-30B-GGUF",
        "revision": "916bf4e6737f6e99751310a7d4c569f21da516aa",
        "filename": "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "url": "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "size_bytes": 15686273440,
        "sha256": "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
        "local_path": MODELS_DIR / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "required": True,
    },
    "glimmer15_dflash_int4": {
        "repo": "meta-models/Muse-Glimmer-1.5-30B-GGUF",
        "revision": "916bf4e6737f6e99751310a7d4c569f21da516aa",
        "filename": "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "url": "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "size_bytes": 1883980192,
        "sha256": "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2",
        "local_path": MODELS_DIR / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        "required": True,
    },
    "glimmer15_mmproj_int4": {
        "repo": "meta-models/Muse-Glimmer-1.5-30B-GGUF",
        "revision": "916bf4e6737f6e99751310a7d4c569f21da516aa",
        "filename": "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
        "url": "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
        "size_bytes": 1664293760,
        "sha256": "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827",
        "local_path": MODELS_DIR / "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
        "required": True,
    },
    "glimmer15_ud_iq2_xxs": {
        "repo": "unsloth/Muse-Glimmer-1.5-30B-GGUF",
        "revision": "3fd47b689ebdc2e160b537717cae869a85e1811a",
        "filename": "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
        "url": "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/3fd47b689ebdc2e160b537717cae869a85e1811a/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
        "size_bytes": 10740580128,
        "sha256": "e47bd96abd79f277b86a73869b8cdcd29236b8a3a292940aff608cf5ea921339",
        "local_path": MODELS_DIR / "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf",
        "required": True,
    },
    "glimmer15_basalt_nvfp4": {
        "repo": "jesdga/Muse-Glimmer-1.5-Basalt",
        "revision": "cc9927ff66a17699b784c3840ca2537e61a841d3",
        "filename": "Muse-Glimmer-1.5-30B-NVFP4.basalt",
        "url": "https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt/resolve/cc9927ff66a17699b784c3840ca2537e61a841d3/Muse-Glimmer-1.5-30B-NVFP4.basalt",
        "size_bytes": 19307681408,
        "sha256": "81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e",
        "local_path": MODELS_DIR / "Muse-Glimmer-1.5-30B-NVFP4.basalt",
        "required": False,
    },
    "qwen4_35b_a3b_q4km": {
        "repo": "ollama/qwen4:35b-a3b",
        "revision": "2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd",
        "filename": "qwen4-35b-a3b-q4_K_M.gguf",
        "url": None,
        "size_bytes": 36078191648,
        "sha256": "daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5",
        "local_path": MODELS_DIR / "qwen4-35b-a3b-q4_K_M.gguf",
        "required": True,
    },
    "qwen4_35b_a3b_mmproj": {
        "repo": "ollama/qwen4:35b-a3b",
        "revision": "2590105c1e3ff8b0af8a47323af2ad954b1d4d547ff93b56ec765f9967d397cd",
        "filename": "mmproj-qwen4-35b-a3b-bf16.gguf",
        "url": None,
        "size_bytes": 902822112,
        "sha256": "fa3362663e3f003bf4b5af85b263beab3f9ca2deb1375b4237445cba3e159b2e",
        "local_path": MODELS_DIR / "mmproj-qwen4-35b-a3b-bf16.gguf",
        "required": True,
    },
    "qwen4_35b_a3b_basalt": {
        "repo": "jesdga/Qwen4-35B-A3B-Basalt",
        "revision": "v0.10-nvfp4-bundle",
        "filename": "Qwen4-35B-A3B-NVFP4.basalt",
        "url": "https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt",
        "size_bytes": 34384266513,
        "sha256": "82d6bdee6ec49ecf56ba38c55265d698d0954070ca8089c368820c14bfdd9371",
        "local_path": MODELS_DIR / "Qwen4-35B-A3B-NVFP4.basalt",
        "required": True,
    },
}


@dataclass(frozen=True)
class TargetSpec:
    target_id: str
    label: str
    family: str  # "glimmer15_dense" | "qwen4_moe"
    architecture: str  # "dense" | "moe"
    engine: str  # "llamacpp" | "basalt"
    model_artifact: str
    drafter_artifact: str | None
    mmproj_artifact: str | None
    text_backbone_params_b: float
    ple_params_b: float
    vision_params_b: float
    active_text_params_b: float
    file_bpw: float
    quant_label: str
    placement_policy: str  # "vram_ddr5_split" | "prefer_all_gpu_layers" | "moe_ple_ram"


EVALUATED_TARGETS: dict[str, TargetSpec] = {
    "glimmer15_int4_nodraft": TargetSpec(
        target_id="glimmer15_int4_nodraft",
        label="Muse Glimmer 1.5 (INT4-Q4_K Split, no draft)",
        family="glimmer15_dense",
        architecture="dense",
        engine="llamacpp",
        model_artifact="glimmer15_int4_q4k",
        drafter_artifact=None,
        mmproj_artifact="glimmer15_mmproj_int4",
        text_backbone_params_b=27.85,
        ple_params_b=0.0,
        vision_params_b=1.75,
        active_text_params_b=27.85,
        file_bpw=4.51,
        quant_label="INT4-Q4_K (QAD, 4.51 BPW)",
        placement_policy="vram_ddr5_split",
    ),
    "glimmer15_int4_dflash": TargetSpec(
        target_id="glimmer15_int4_dflash",
        label="Muse Glimmer 1.5 (INT4-Q4_K Split + DFlash-2)",
        family="glimmer15_dense",
        architecture="dense",
        engine="llamacpp",
        model_artifact="glimmer15_int4_q4k",
        drafter_artifact="glimmer15_dflash_int4",
        mmproj_artifact="glimmer15_mmproj_int4",
        text_backbone_params_b=27.85,
        ple_params_b=0.0,
        vision_params_b=1.75,
        active_text_params_b=27.85,
        file_bpw=4.51,
        quant_label="INT4-Q4_K + DFlash-2 (2.77B, 5.44 BPW)",
        placement_policy="vram_ddr5_split",
    ),
    "glimmer15_iq2xxs_vram": TargetSpec(
        target_id="glimmer15_iq2xxs_vram",
        label="Muse Glimmer 1.5 (UD-IQ2_XXS, 3.08 BPW)",
        family="glimmer15_dense",
        architecture="dense",
        engine="llamacpp",
        model_artifact="glimmer15_ud_iq2_xxs",
        drafter_artifact=None,
        mmproj_artifact=None,
        text_backbone_params_b=27.85,
        ple_params_b=0.0,
        vision_params_b=1.75,
        active_text_params_b=27.85,
        file_bpw=3.08,
        quant_label="UD-IQ2_XXS (mixed dynamic, 3.08 BPW)",
        placement_policy="prefer_all_gpu_layers",
    ),
    "qwen4_q4km_moe": TargetSpec(
        target_id="qwen4_q4km_moe",
        label="Qwen4-35B-A3B (Q4_K_M MoE, llama.cpp)",
        family="qwen4_moe",
        architecture="moe",
        engine="llamacpp",
        model_artifact="qwen4_35b_a3b_q4km",
        drafter_artifact=None,
        mmproj_artifact="qwen4_35b_a3b_mmproj",
        text_backbone_params_b=35.88,
        ple_params_b=20.50,
        vision_params_b=0.90,
        active_text_params_b=3.80,
        file_bpw=5.12,
        quant_label="Q4_K_M (MoE + PLE, 5.12 BPW)",
        placement_policy="vram_ddr5_split",
    ),
    "qwen4_basalt_nvfp4": TargetSpec(
        target_id="qwen4_basalt_nvfp4",
        label="Qwen4-35B-A3B (NVFP4 + DFlash-2, Basalt v0.10)",
        family="qwen4_moe",
        architecture="moe",
        engine="basalt",
        model_artifact="qwen4_35b_a3b_basalt",
        drafter_artifact=None,
        mmproj_artifact=None,
        text_backbone_params_b=35.88,
        ple_params_b=20.50,
        vision_params_b=0.90,
        active_text_params_b=3.80,
        file_bpw=4.88,
        quant_label="NVFP4 + DFlash-2",
        placement_policy="moe_ple_ram",
    ),
}

ACTIVE_BENCH_TARGETS = [
    "glimmer15_int4_nodraft",
    "glimmer15_int4_dflash",
    "glimmer15_iq2xxs_vram",
    "qwen4_q4km_moe",
    "qwen4_basalt_nvfp4",
]


def analytical_decode_roofline_tok_s(
    vram_active_bytes: float,
    ram_active_bytes: float,
    *,
    vram_bw_gb_s: float = 672.0,
    ram_bw_gb_s: float = 72.0,
    speculative_tokens_per_step: float = 1.0,
    drafter_vram_bytes: float = 0.0,
    drafter_ram_bytes: float = 0.0,
) -> float:
    """First-order memory-bandwidth sensitivity bound for autoregressive or speculative batch decode.

    In sequential layer-split execution (GPU layers followed by CPU layers), step transfer time is
    approximated by `t_vram + t_ram` (`GB/s = 10^9 B/s`). Under speculative verification accepting
    `k` tokens per batched pass in the memory-bound small-batch regime, target weight transfers are
    amortized across `k` tokens (ignoring kernel-launch, KV-cache scan, and CPU cache effects).
    """
    if vram_active_bytes < 0 or ram_active_bytes < 0 or speculative_tokens_per_step <= 0:
        raise ValueError("Byte counts must be non-negative and speculative_tokens_per_step > 0")
    total_vram_step = vram_active_bytes + drafter_vram_bytes
    total_ram_step = ram_active_bytes + drafter_ram_bytes
    t_vram_s = total_vram_step / (vram_bw_gb_s * 1e9)
    t_ram_s = total_ram_step / (ram_bw_gb_s * 1e9)
    step_s = t_vram_s + t_ram_s
    if step_s <= 0:
        return float("inf")
    return speculative_tokens_per_step / step_s


def glimmer15_kv_cache_bytes(
    context_tokens: int,
    *,
    global_bytes_per_pos: int = 13 * 1024,  # 13 global layers * 2 (K,V) * 2 KV heads * 128 dim * 2B (FP16) = 13,312 B
    swa_window: int = 2048,
    swa_layers: int = 39,
    swa_bytes_per_layer_pos: int = 1024,  # 2 (K,V) * 2 KV heads * 128 dim * 2B (FP16) = 1,024 B
) -> int:
    """Exact logical KV cache bytes for Muse Glimmer 1.5 (39 SWA-2048 layers + 13 global layers, 2 KV heads, d_h=128)."""
    if context_tokens < 0:
        raise ValueError("context_tokens must be >= 0")
    swa_pos = min(context_tokens, swa_window)
    swa_bytes = swa_layers * swa_pos * swa_bytes_per_layer_pos
    global_exact = int(context_tokens * global_bytes_per_pos)
    return swa_bytes + global_exact


def standard_dense_kv_cache_bytes(
    context_tokens: int,
    *,
    layers: int = 52,
    kv_heads: int = 8,
    head_dim: int = 128,
    bytes_per_elem: int = 2,
) -> int:
    """Reference logical KV cache bytes for a conventional 52-layer GQA-8 (d_h=128, FP16 = 212,992 B/tok) dense 30B model."""
    if context_tokens < 0:
        raise ValueError("context_tokens must be >= 0")
    return context_tokens * layers * 2 * kv_heads * head_dim * bytes_per_elem


def position_balanced_latin_square(items: list[str], replicate_idx: int) -> list[str]:
    """Cyclic Latin square `L[r][c] = items[(r + c) % N]`.

    Across `R = N` replicates (`5` replicates for `5` targets), every treatment appears
    exactly once in every execution position (`1st` through `N-th`).
    """
    n = len(items)
    if n == 0:
        return []
    shift = replicate_idx % n
    return items[shift:] + items[:shift]
