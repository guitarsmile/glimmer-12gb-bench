# 02 — Experimental Methodology & Contract (`v1.1`)

## 1. Controlled Variables, Pairing & Experimental Design

1. **Iso-Engine Quartet (`llama.cpp b13636`, CUDA `13.5`):** `glimmer15_int4_nodraft`, `glimmer15_int4_dflash`, `glimmer15_iq2xxs_vram`, and `qwen4_q4km_moe` run inside the **exact same `llama-server` binary** (`-fa on`, `-ctk q8_0 -ctv q8_0`, `-t 8 -tb 12`, `--seed 20261222`, `temperature = 0.0`, `-np 1`, `reasoning_effort = low`, sequential OS page-cache pre-read on both main and drafter GGUFs, and advisory `POSIX_FADV_DONTNEED` on teardown).
2. **Blackwell `NVFP4` Platform Configuration (`Basalt v0.10.0`):** `qwen4_basalt_nvfp4` (`--kv int8 --ple-io ram --resident-budget-gib 24 --vram-reserve-mib 900 --reasoning-effort low`) measures the fastest complete MoE configuration available on the same RTX 5070 hardware, documented explicitly with its distinct memory manager, automatic 7-worker CPU pool, and 8-token `DFlash-2` verification window.
3. **`5 × 5` Position-Balanced Cyclic Latin Square (`C1`):** Across `5` targets and `5` replicates (`50` fixed-budget `768`-token runs), `L[r][c] = targets[(r + c) % 5]` guarantees every treatment executes **exactly once** in 1st, 2nd, 3rd, 4th, and 5th slot.
4. **Per-Run Provenance & Anti-Dirty-Resume:** Every individual run record stores `run_id`, `started_at_utc`, `completed_at_utc`, `code_sha256`, `window_preflight_ok`, and exact `server_placement` (`offloaded_layers`, buffer MiBs, unique per-replicate log filename). `--resume` fails closed on any mismatch in `contract_version`, `code_sha256`, `seed`, `targets`, or `replicates`.

## 2. Fail-Closed Pre-Flight & Telemetry Gates

`bench/provenance.py:run_preflight_checks()` executes **before every server launch** and fails closed if:
- Configured host isolation VM (`GLIMMER_ISOLATION_VM_NAME` in `.env.local`) is not `shut off` or `virsh` fails.
- Configured EXT4 data mount (`GLIMMER_REQUIRED_MOUNT` / `GLIMMER_REQUIRED_MOUNT_UUID`) mismatches or fails.
- Configured external inference endpoint (`GLIMMER_EXTERNAL_OLLAMA_PS_URL`) is unreachable (fail-closed!) or has models loaded.
- Host `SwapUsed > 0.05 GiB` or `MemAvailable < 38.0 GiB`.
- GPU temperature `> 55 °C`, idle VRAM `> 2,200 MiB` (`wait_for_vram_release()` raises `RuntimeError` on timeout), or `llama-server --list-devices` lacks either `CUDA0` or `RTX`.

`TelemetrySampler` (`250 ms`) records GPU VRAM/Power/Temp/SM-clock, host `MemAvailable`, process `VmRSS`/`RssAnon`/`RssFile`, and **both** `/proc/vmstat` `pswpin` (`active_swap_in_mib`) and `pswpout` (`active_swap_out_mib`).

## 3. Hermetic `bwrap` Sandbox & Semantic Validators

- **Hermetic `bwrap --unshare-all --clearenv` (`C2`):** Mounts only read-only system directories (`/usr`, `/bin`, `/lib`, `/lib64`, `/etc/alternatives`, `/etc/ld.so.cache`), `--tmpfs /tmp`, and `--bind <ws> /workspace`, completely hiding `/home`, `/mnt`, `/root`, and `/var` (including benchmark source and hidden oracles). `write_file` is allowlisted strictly to each task's single implementation file. Post-run grading copies only that candidate source file into a fresh temporary workspace and runs `3` visible tests + `6` independent hidden oracle tests (`24` hidden tests total across `4` unhinted tasks).
- **Boundary-Aware Full-Context Document-Grounded QA (`C3`):** Provides all 6 reference documents in context (no retrieval/embedding stage) across both `max_tokens = 640` (strict cap) and `max_tokens = 1536` (unconstrained control), preserving 100% full `answer_content`, `reasoning_content`, `finish_reason`, and `raw_usage`, and rejecting all 12 adversarial numeric/negation/inversion counter-proofs.
- **Qualified Client SSE Metrics:** `ttft_s` measures first SSE event (reasoning, content, or tool call), `time_to_first_answer_s` measures first non-reasoning event, `prefill_tok_s = prompt_tokens / ttft_s` measures effective end-to-end prefill, and `itl_p95_ms` measures client inter-chunk SSE arrival intervals (`chunk_count` and `tokens_per_chunk_mean` stored alongside).

## 4. Threats to Validity

1. **Single-Host Scope & Sample Structure:** Reflects one Linux desktop (`RTX 5070 12 GiB` + `Ryzen 7 9800X3D` + dual-channel DDR5) with `5` replicates on `C1` fixed-budget generation and a single run (`temperature = 0.0`) per depth/task/case on needles, `C2`, `C3`, and `C4`, in a fixed target order. `temperature = 0.0` did not make answers repeatable: see [04, section 6.4](04-official-results.md).
2. **Sub-4-Bit Mixed Quantization Generalization:** Passing `4` systems coding tasks and `12` English technical QA cases at `3.08 BPW` (`UD-IQ2_XXS`) does not imply zero degradation on open-ended multilingual prose, creative generation, or unassisted multi-digit math.
3. **Tokenizer & Reasoning-Effort Coupling:** Prompt lengths in tokens and `<think>` token budgets vary naturally between Muse Glimmer and Qwen4 tokenizers/templates under `reasoning_effort = low`.
4. **Automatic Thinking Cap in `Basalt`:** Basalt reserves room for the answer by capping thinking on its own (`368` of `768` tokens in `C1`, `304` of `640` and `1,008` of `1,536` in `C3`, `3,056` of `4,096` per turn in `C2`). The `llama.cpp` targets ran without a thinking cap. The server logs show the cap reached in `7` of `10` `C1` speed runs and on `1` `C4` chart, and never in `C2` or `C3`.
5. **Settings Differ From Vendor Recommendations:** Meta recommends `temperature = 1.0` and `high`/`xhigh` effort for coding and agentic work. This benchmark uses `0.0` and `low` for both models.
6. **Thinking-Token Counts Are Estimates on `llama.cpp`:** The split between thinking and answer tokens comes from the character ratio (`parsed_think_char_ratio`). `Basalt` reports it from the server. Total completion tokens are exact on both.
