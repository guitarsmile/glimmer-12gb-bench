# glimmer-12gb-bench (`Contract v1.1`)

Reproducible empirical benchmark investigating how **Dense vs. Sparse MoE memory hierarchy physics**, **block speculative batch verification (`DFlash-2`)**, **mixed dynamic `3.08 BPW` quantization (`UD-IQ2_XXS`)**, and **hybrid `3:1` sliding-window KV caching (`SWA-2048` + `GQA 16:1`)** govern local LLM performance under a strict **12 GiB VRAM ceiling** (`NVIDIA GeForce RTX 5070` Blackwell + `AMD Ryzen 7 9800X3D` + `64 GB DDR5`).

---

## Evaluated Targets (`Contract v1.1`)

All targets run on an isolated Linux workstation (loopback-only servers, fail-closed pre-flight gates for `SwapUsed <= 0.05 GiB`, `pswpin == 0`, `pswpout == 0`, and agentic coding isolated inside a minimal-root `bwrap --unshare-all --clearenv` sandbox hiding `/home` and `/mnt`):

| Target ID | Model & Binary-Verified Tensor Architecture | Engine | Quantization & Effective File BPW | 12 GiB VRAM Placement Policy |
|---|---|---|---|---|
| `glimmer15_int4_nodraft` | **Muse Glimmer 1.5** (`27.85B` text + `1.75B` ViT, `52L` Dense) | `llama.cpp b13636` | Meta QAD `INT4-Q4_K` (`14.61 GiB`, `4.51 BPW`) | **Hybrid Split** (`34/53` GPU + `19/53` DDR5) |
| `glimmer15_int4_dflash` | **Muse Glimmer 1.5** (`27.85B` text) + **`DFlash-2` (`2.77B`, `5L`)** | `llama.cpp b13636` | Meta `INT4-Q4_K` + `DFlash-2` (`1.75 GiB`, `5.44 BPW`) | **Speculative Split** (`24/53` GPU + `6/6` Drafter GPU) |
| `glimmer15_iq2xxs_vram` | **Muse Glimmer 1.5** (`27.85B` text, `52L` Dense) | `llama.cpp b13636` | Unsloth Dynamic `UD-IQ2_XXS` (`10.00 GiB`, `3.08 BPW`) | **All-Layer GPU** (`53/53` GPU across `16k`–`36k`, `token_embd` CPU) |
| `qwen4_q4km_moe` | **Qwen4-35B-A3B** (`35.88B` MoE + `20.50B` PLE, `~3.8B` active) | `llama.cpp b13636` | `Q4_K_M` (`33.60 GiB`, `5.12 BPW`) *(iso-engine control)* | **Attention-GPU / Experts+PLE-DDR5** (`42/42` GPU, `-ncmoe 24`) |
| `qwen4_basalt_nvfp4` | **Qwen4-35B-A3B** (`35.88B` MoE + `20.50B` PLE, `~3.8B` active) | `Basalt v0.10.0` | Blackwell `NVFP4` + `DFlash-2` (`32.02 GiB`) | **Hot-Expert VRAM Cache + PLE RAM** (`--kv int8 --ple-io ram`) |

*(Cell `C0` also evaluates single-GPU `12 GiB` VRAM budget feasibility for dense `Muse-Glimmer-1.5-30B-NVFP4.basalt`, whose documented `14.6 GiB` main-GPU dense weight budget + `1.74 GiB` drafter exceeds `11.94 GiB` physical VRAM).*

---

## Experimental Cells (`C0`–`C4`)

- **Cell `C0` (`c0_admission_roofline.json`):** Binary GGUF header inspection (`tensor_count`, `total_elements`, `effective_file_bpw`, `d_k = d_v = 128`), logical vs. runtime-allocated `3:1` SWA-`2048` + `GQA 16:1` KV cache scaling (`2k` to `1,048,576` tokens), first-order GDDR7 (`672 GB/s`) + DDR5 (`72 GB/s`) Roofline sensitivity bounds, and `Basalt v0.10.0` single-card budget analysis.
- **Cell `C1` (`c1_sustained_speed_and_context.json`):** `5 × 5` position-balanced cyclic Latin-square replicates across fixed-budget (`768`-token) structured Python (`W1`) and systems analysis (`W2`) with `250 ms` GPU, host `MemAvailable`, process `VmRSS`/`RssAnon`/`RssFile`, and `/proc/vmstat` `pswpin` + `pswpout` telemetry, plus a 4-depth **Two-Needle Retrieval** sweep (`2k`, `8k`, `16k`, `32k`) with distinct 16-hex digests per depth and anti-contradiction grading.
- **Cell `C2` (`c2_agentic_coding.json`):** 4 unhinted multi-bug Python systems/data tasks (`t1_ledger_reconciler`, `t2_wal_frame_parser`, `t3_sliding_rate_limiter`, `t4_scd2_batch_merger`) solved via tool calls inside a minimal-root `bwrap --unshare-all --clearenv` sandbox, evaluated afterward in a fresh uncontaminated directory against `12` visible tests and `24` independent hidden oracle tests (`agent_loop_wall_s` + `verification_wall_s` recorded separately alongside full candidate source + SHA-256).
- **Cell `C3` (`c3_rag_grounding.json`):** 12 full-context **Document-Grounded QA & Anti-Hallucination** cases (no retrieval stage) evaluated across both constrained (`max_tokens = 640`) and unconstrained (`max_tokens = 1536`) output budgets using boundary-aware semantic validators (verified against 12 adversarial counter-proofs) with 100% full response preservation.
- **Cell `C4` (`c4_multimodal_vision.json`):** 4 deterministically rendered, SHA-256-verified engineering PNG charts (`latency crossover`, `VRAM ceiling`, `p99 regression claim-audit trap`, and `DAG bottleneck`) evaluated across all 3 vision-enabled pipelines (`glimmer15_int4_dflash`, `qwen4_q4km_moe`, `qwen4_basalt_nvfp4`).

---

## Results

Full tables are in [docs/04-official-results.md](docs/04-official-results.md), including the per-task breakdown and an energy estimate. Method and threats to validity are in [docs/02-methodology-and-contract.md](docs/02-methodology-and-contract.md).

`C1` speed has five replicates. `C2`, `C3`, and `C4` ran once per target, so small differences there should be treated as leads, not rankings.

---

## Local Setup & Reproduction

1. Copy `.env.local.example` to `.env.local` and set `GLIMMER_BENCH_DATA_ROOT` (plus optional mount UUID, VM isolation, and external daemon checks for your host).
2. Place or symlink any non-public local Qwen4 artifacts (`qwen4-35b-a3b-q4_K_M.gguf`, `mmproj-qwen4-35b-a3b-bf16.gguf`, `Qwen4-35B-A3B-NVFP4.basalt`) into `<GLIMMER_BENCH_DATA_ROOT>/models/` matching the exact byte sizes and 64-hex SHA-256 digests in `bench/config.py`.

```bash
# 1. Run adversarial unit, bwrap-isolation, KV-formula, and counter-proof tests (CPU-only, ~2.5s)
make test

# 2. Download / verify all pinned runtimes and 64-hex SHA-256 model checkpoints
make fetch

# 3. Execute clean Contract v1.1 campaigns (enforces fail-closed GPU/RAM/zero-swap/VM isolation)
make run-all

# 4. Independently audit certified JSON artifacts and generate data-driven bilingual SVGs & linear OGs
make audit
make figures
```

## License

MIT — see [LICENSE](LICENSE).
