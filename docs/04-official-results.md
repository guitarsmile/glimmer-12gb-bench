# 04 — Certified Official Results (`Contract v1.1`)

- **Certified Provenance (`Contract v1.1`):** Single continuous non-resumed session (`resumed = false` across all 5 cells) under frozen `code_sha256 = 909373fd17469497632d93daa470aa374a8ef8b9a09d6e1ee8eba67422c3e2a8` (`14` tracked files; `18/18` contract tests `PASSED`; `audit_artifacts.py --require-full-pack --fail-on-warn` → **`34 OK | 0 WARN | 0 FAIL`**).
- **Certified Artifact SHA-256 Digests (`results/`):**
  - `c0_admission_roofline.json`: `5d73f7ff9f99f087ccd3c0a52a5953c3700cd2ec19033adf0a80a613ee61d6ce`
  - `c1_sustained_speed_and_context.json`: `d98dc581658cbe7ec66a918857f6cb5627358c83b4721b3c361bc20cb1b0b454`
  - `c2_agentic_coding.json`: `4952bf093b2b794f854ef2a3d71aeb3d5f83033f119c0a2a5f99076bbff1546c`
  - `c3_rag_grounding.json`: `872d38dfcf1869f69d7133b632baac8684f109c7a597f9bfcd3bfe9fcc8e09f0`
  - `c4_multimodal_vision.json`: `3c3b8cc73e5e3261739f7b798a7fcd128e565d9e02bd6c2fc7f1d0154e6ed547`
- **Host Isolation & Swap Verification:** Isolation VM `shut off`, external inference daemon verified idle (`loaded_models = []`), initial `MemAvailable = 54.16 GiB`, initial idle VRAM `862 MiB` (`46 °C`), **`SwapUsed = 0.0000 GiB` (`0 B`)**, **`pswpin_delta_pages = 0` (`0.00 MiB`)**, and **`pswpout_delta_pages = 0` (`0.00 MiB`)** across **all `222` experimental runs** (`C1`–`C4`).

---

## 1. `C0` — Binary-Verified Architecture, Logical vs. Physical KV Cache & Single-GPU Budget

### 1.1 Binary GGUF Tensor Metadata & Single-Card `12 GiB` Budget

- **`Muse-Glimmer-1.5-30B-NVFP4.basalt` (`17.98 GiB` bundle):** **Infeasible on a single `12 GiB` GPU by documented `Basalt v0.10.0` budget** (`14.6 GiB` primary-GPU dense weights + `1.74 GiB` `DFlash-2` drafter > `11.94 GiB` physical VRAM; `live_probe_executed = false`).
- **GGUF v3 Checkpoint Ground Truth (`read_gguf_header_summary()`):**
  - `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`: `27,854,794,240` text elements (`27.85B`, `52` blocks, `32` Q heads, `2` KV heads, `d_k = d_v = 128`, `39` SWA-`2048` + `13` Global), **`4.51 BPW`** (`14.61 GiB`).
  - `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`: `2,772,159,744` elements (`2.77B`, `5` non-causal blocks), **`5.44 BPW`** (`1.75 GiB`).
  - `Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf`: `27,854,794,240` text elements, mixed dynamic quantization averaging **`3.08 BPW`** (`10.00 GiB`).
  - `qwen4-35b-a3b-q4_K_M.gguf`: `56,376,690,560` total elements = `35.88B` MoE/attention backbone + `20.50B` `PLE` elements (`~3.8B` active/token), **`5.12 BPW`** (`33.60 GiB`).

### 1.2 Uniform Observed Layer Placement Across All Campaigns (`C1`–`C4`)

| Target ID | `C1` (`16k`) & `C3` (`16k`) | `C1` Needles (`36k`) & `C2` (`32k`) | `C4` Vision (`16k`) | GPU / CPU Model Buffers (`MiB`) | Post-Load VRAM (`MiB`) | `C1` Peak VRAM (`MiB`) |
|---|---:|---:|---:|---:|---:|---:|
| `glimmer15_int4_nodraft` | `34 / 53` GPU | `34 / 53` GPU | — | `9,291.43` / `5,655.65` | `10,663` | `10,843` |
| `glimmer15_int4_dflash` | `24 / 53` (`+6/6` draft) | `24 / 53` (`+6/6` draft) | `24 / 53` (`+6/6` draft) | `6,694.46 + 1,784.23` / `8,252.61` | `10,431` | `10,744` |
| `glimmer15_iq2xxs_vram` | **`53 / 53` GPU** | **`53 / 53` GPU** | — | `9,679.40` / `551.09` (`embd`) | `11,212` | `11,239` |
| `qwen4_q4km_moe` | `42 / 42` (`-ncmoe 24`) | `42 / 42` (`-ncmoe 24`) | `42 / 42` (`-ncmoe 24`) | `9,070.24` / `24,794.85` *(incl. `13.43G` PLE)* | `11,099` | `11,139` |
| `qwen4_basalt_nvfp4` | Hot cache + `DFlash-2` | Hot cache + `DFlash-2` | Hot cache + `--vision dynamic` | `8.3–8.4 GiB` CUDA / `14.1–14.2G` RAM (`16k`; up to `16.7G` at `36k`) + `10.7G` n-gram | `10,741` | `10,804` |

### 1.3 Logical Hybrid `3:1` `SWA-2048` + `GQA 16:1` (`d_h = 128`) KV Cache Scaling (`C0`)

| Context Depth | Conv. `30B` `GQA-8` `FP16` | Glimmer `FP16` | Glimmer `Q8_0` | Glimmer `NVFP4` Hybrid | Compression (`NVFP4` vs Conv. `FP16`) |
|---:|---:|---:|---:|---:|---:|
| `8,192` (`8k`) | `1,664.00 MiB` (`1.63 GiB`) | `182.00 MiB` (`0.18 GiB`) | `96.69 MiB` | `107.25 MiB` (`0.10 GiB`) | **`15.5×`** |
| `32,768` (`32k`) | `6,656.00 MiB` (`6.50 GiB`) | `494.00 MiB` (`0.48 GiB`) | `262.44 MiB` | `195.00 MiB` (`0.19 GiB`) | **`34.1×`** |
| `131,072` (`128k`) | `26,624.00 MiB` (`26.00 GiB`) | `1,742.00 MiB` (`1.70 GiB`) | `925.44 MiB` | `546.00 MiB` (`0.53 GiB`) | **`48.8×`** (`15.3×` in `FP16`) |
| `1,048,576` (`1M`) | `212,992.00 MiB` (`208.00 GiB`) | `13,390.00 MiB` (`13.08 GiB`) | `7,113.44 MiB` | `3,822.00 MiB` (**`3.73 GiB`**) | **`55.7×`** |

*(Physical runtime ring allocation: `Basalt v0.10.0` allocates `4,096`-slot local `BF16` rings = `156.0 MiB` local → `3,900.0 MiB` [`3.81 GiB`] at `1M`; `llama.cpp b13636` allocates `2,560` SWA cells + `36,864` global cells = `300.42 MiB` in `Q8_0` at `36,864` context).*

---

## 2. `C1` — `5 × 5` Position-Balanced Latin-Square Generation (`50` Runs, `768` Tokens) & Two-Needle Sweep

| Target ID | `W1` Code Median (`min–max` `tok/s`) | `W2` Fixed-Budget (`min–max` `tok/s`) | `W1` Speedup | `W1` Inter-Chunk `p95` (`ms`) | Peak VRAM (`GiB`) | Median GPU Power (`W`) | Min Host `MemAvailable` (`GiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `glimmer15_int4_nodraft` | **`9.48`** (`9.23–9.49`) | **`9.48`** (`9.22–9.49`) | `1.00×` | `106.81` | `10.59` | `61.5` | `52.92` |
| `glimmer15_int4_dflash` | **`18.23`** (`17.20–18.37`) | **`14.16`** (`13.81–14.27`) | **`1.92×`** | `218.44` | `10.49` | `48.5` | `51.60` |
| `glimmer15_iq2xxs_vram` | **`49.01`** (`47.75–49.38`) | **`48.81`** (`47.57–49.17`) | **`5.17×`** | **`20.80`** | `10.98` | **`250.0`** | `52.78` |
| `qwen4_q4km_moe` | **`79.94`** (`75.68–80.31`) | **`79.90`** (`75.37–80.31`)* | **`8.43×`** | **`12.80`** | `10.88` | `88.6` | `51.74` |
| `qwen4_basalt_nvfp4` | **`265.87`** (`256.16–314.31`) | **`253.61`** (`248.01–268.03`) | **`28.0×`** | `17.61` | `10.55` | `146.3` | `25.27` |

*\*Qualifications (`C1`):* (1) All `50` runs hit the `768`-token budget (`finish_reason = length`); on `qwen4_q4km_moe` `W2`, all `5/5` replicates spent `768/768` tokens inside `<think>` (`answer_tokens = 0`), measuring raw decode throughput rather than delivered visible prose. (2) Swap accounting: **`0.00 MiB` `pswpin` and `0.00 MiB` `pswpout` across all `50` speed runs and `20` needle runs**. (3) Per-process peak RSS (`RssAnon`): `7.12 GiB` (`0.54 GiB`) INT4, `10.12 GiB` (`0.93 GiB`) DFlash-2, `1.40 GiB` (`0.50 GiB`) IQ2, and `18.29 GiB` (`1.62 GiB`) Qwen4 GGUF. (4) In `C1` two-needle retrieval (`ctx = 36,864`, distinct 16-hex `GATE-REF-` digest + TCP port per depth `2k`, `8k`, `16k`, `32k` → `28,278` Glimmer tokens / `34,692` Qwen4 tokens at `32k`), all 5 targets scored **`40 / 40` exact non-contradictory hits (`8/8` each)**; at `~32k`, `glimmer15_iq2xxs_vram` (`53/53` GPU) achieved `1,550.8 tok/s` effective prefill (`18.23 s` TTFT, `11,305 MiB` peak VRAM) vs. `969.3 tok/s` (`35.79 s`) on `qwen4_q4km_moe` and `13,081.8 tok/s` (`2.65 s`) on `qwen4_basalt_nvfp4`.

---

## 3. `C2` — Hermetic Agentic Coding (`4` Unhinted Multi-Bug Python Tasks, `12` Visible + `24` Hidden Oracle Tests)

| Target ID | `C2` GPU Layers | Visible (`3`/task) | Hidden Oracle (`6`/task) | Warm Agent Cycle (`s`) | Verification (`s`) | Speedup vs Split INT4 | Output Tokens (`Think`) | Tool Calls |
|---|---:|:---:|:---:|---:|---:|---:|---:|---:|
| `glimmer15_int4_nodraft` | `34 / 53` | `4 / 4` | **`4 / 4` (`100%`)** | `543.3` (`543.347`) | `0.925` | `1.00×` | `4,908` (`1,491`) | `16` |
| `glimmer15_int4_dflash` | `24 / 53` (+draft) | `4 / 4` | **`4 / 4` (`100%`)** | **`182.0`** (`181.980`) | `0.932` | **`2.99×`** | `4,822` (`1,328`) | `16` |
| `glimmer15_iq2xxs_vram` | **`53 / 53`** | `4 / 4` | **`4 / 4` (`100%`)** | **`117.1`** (`117.116`) | `0.919` | **`4.64×`** | `5,196` (`1,631`) | `16` |
| `qwen4_q4km_moe` | `42 / 42` (`-ncmoe 24`) | `3 / 4` | `3 / 4` (`75%`) | `186.9` (`186.920`) | `0.932` | `2.91×` | `13,452` (`9,318`) | `19` |
| `qwen4_basalt_nvfp4` | Hot cache + draft | `4 / 4` | **`4 / 4` (`100%`)** | **`36.2`** (`36.172`) | `0.925` | **`15.0×`** (`3.24×` vs IQ2) | `9,713` (`4,271`) | `18` |

*(Per-task warm agent cycle sums: Glimmer `IQ2` = `30.808 + 31.838 + 31.576 + 22.894 = 117.116 s`; `Basalt` = `8.157 + 9.770 + 4.364 + 13.881 = 36.172 s`; `qwen4_q4km_moe` solved `T1`–`T3` in `22.521 + 34.523 + 16.252 = 73.296 s`, then spent `113.624 s` and `7,537` thinking tokens on `t4_scd2_batch_merger` without solving it; see section 6.1).*

---

## 4. `C3` — 12-Case Full-Context Document-Grounded QA (`max_tokens = 640` Primary & `1,536` Unconstrained Control)

### 4.1 Primary Constrained Budget (`max_tokens = 640`)

| Target ID | `C3` GPU Layers | QA Score (`640`) | Suite Wall-Clock (`s`) | Speedup vs Split INT4 | Emitted Tokens (`Think`) | Mean Tokens / Case | `1,536`-Token Control (`Score` · `Wall`) |
|---|---:|:---:|---:|---:|---:|---:|---:|
| `glimmer15_int4_nodraft` | `34 / 53` | `11 / 12`* | `332.8` (`332.8421`) | `1.00×` | `3,041` (`1,333`) | `253.4` | **`12 / 12`** · `327.8 s` (`3,007` tok) |
| `glimmer15_int4_dflash` | `24 / 53` (+draft) | `11 / 12`* | **`113.8`** (`113.7555`) | **`2.93×`** | `3,191` (`1,437`) | `265.9` | **`12 / 12`** · `101.8 s` (`3,074` tok) |
| `glimmer15_iq2xxs_vram` | **`53 / 53`** | **`12 / 12`** | **`68.0`** (`68.0076`) | **`4.89×`** | **`3,063`** (`1,486`) | **`255.2`** | **`12 / 12`** · **`68.5 s`** (`3,103` tok) |
| `qwen4_q4km_moe` | `42 / 42` (`-ncmoe 24`) | **`12 / 12`** | `79.1` (`79.0857`) | **`4.21×`** | `5,564` (`882`) | `463.7` (**`1.82×`** IQ2) | `11 / 12`* · `78.2 s` (`5,615` tok) |
| `qwen4_basalt_nvfp4` | Hot cache + draft | **`12 / 12`** | **`20.7`** (`20.7315`) | **`16.1×`** | `5,605` (`973`) | `467.1` (**`1.83×`** IQ2) | **`12 / 12`** · **`21.3 s`** (`5,867` tok) |

- **Equal Accuracy (`12/12` vs. `12/12`), Shorter Wall-Clock:** Within `llama.cpp b13636`, **both** `glimmer15_iq2xxs_vram` (`53/53` GPU) and `qwen4_q4km_moe` (`42/42` `-ncmoe 24`) achieved **`12 / 12` (`100%`)** at `max_tokens = 640`. Even though Qwen4 GGUF achieved **`63.1%` higher raw `W1` decode speed (`79.94` vs. `49.01 tok/s`)**, Glimmer `UD-IQ2_XXS` finished all 12 cases in **`14.0%` less wall-clock time (`68.01 s` vs. `79.09 s`)**, with **`44.9%` fewer tokens** and faster prompt reading (`3,063` vs. `5,564`; Qwen4 emitted `1.82×` as many tokens). At the unconstrained `max_tokens = 1,536` control budget (zero `finish_reason = length` across all 60 runs), Glimmer `IQ2` maintained **`12 / 12` in `68.50 s` (`3,103` tokens) vs. Qwen4 GGUF's `78.22 s` (`5,615` tokens, `12.4%` less time, `44.7%` fewer tokens)**.
- *\*Full-response audit note (`rag_04_vram_budget_arithmetic`):* Across all `120` `C3` runs, `117/120` satisfied every regex contract; in the `3` `rag_04` misses (`INT4` & `INT4+DFlash` at `640`, `qwen4_q4km_moe` at `1,536`), preserved full `answer_content` confirms each model computed `11,177 - 620 = 10,557 MiB` (`243 MiB` shortfall) and answered `**No**`, missing only the unbolded literal `would not fit` (`would **not** fit` / standalone `**No.**`).

---

## 5. `C4` — 4-Chart Multimodal Technical Inspection (`3` Vision Targets × `4` SHA-256 PNG Charts)

| Target ID | `C4` GPU Placement & Projector | Chart Score | Suite Wall-Clock (`s`) | Speedup vs Split INT4+DFlash | Emitted Tokens (`Think`) | Peak VRAM (`MiB`) |
|---|---|---:|---:|---:|---:|---:|
| `glimmer15_int4_dflash` | `24 / 53` (`+6/6` draft) + `mmproj` INT4 | **`4 / 4` (`100%`)** | `106.0` (`105.999`) | `1.00×` | `1,323` (`831`) | `10,534.0` |
| `qwen4_q4km_moe` | `42 / 42` (`-ncmoe 24`) + `mmproj` BF16 | **`4 / 4` (`100%`)** | **`28.2`** (`28.198`) | **`3.76×`** | `1,556` (`1,035`) | `11,044.0` |
| `qwen4_basalt_nvfp4` | Hot cache + `--vision dynamic` | **`4 / 4` (`100%`)** | **`9.7`** (`9.719`) | **`10.9×`** | `2,625` (`2,024`) | `10,786.0` |

---

## 6. Reading the Totals: Per-Task Breakdown, Energy & Repeatability

These figures are derived from the same certified JSON files, except where the server logs are named as the source. The logs are not included in the repository.

### 6.1 `C2` total depends on one task

| Agent time (`s`) | `T1` | `T2` | `T3` | `T1`–`T3` | `T4` |
|---|---:|---:|---:|---:|---:|
| `glimmer15_iq2xxs_vram` | `30.8` | `31.8` | `31.6` | `94.2` | `22.9` |
| `qwen4_q4km_moe` | `22.5` | `34.5` | `16.3` | **`73.3`** | `113.6` (failed) |
| `qwen4_basalt_nvfp4` | `8.2` | `9.8` | `4.4` | `22.3` | `13.9` |

On the three tasks both `llama.cpp` targets solved, Qwen4 GGUF used `22.2%` less time than Glimmer `IQ2`. Its `T4` code already separated `False` from `0`; the bug was that the active-row index was not updated after appending a new version. After the visible test failed, the model spent two turns reasoning (`1,711` and `1,470` tokens) without rewriting the file, and turn 7 hit the `4,096`-token cap inside `<think>`. The harness ends a task when a turn has no tool call. Each task ran once.

### 6.2 `C3` gap: generation and prompt reading

At `640` tokens, Glimmer `IQ2` led Qwen4 GGUF by `11.1 s`: `7.7 s` in generation and `3.4 s` in time to first token. It finished first on `9` of `12` cases, and on `8` of `12` at `1,536` tokens.

### 6.3 GPU energy estimate (`C3`, `640` tokens)

Median board power multiplied by wall-clock time: about `17.0 kJ` for Glimmer `IQ2` (`250.0 W`), `7.0 kJ` for Qwen4 GGUF (`88.2 W`), and `3.0 kJ` for Qwen4 on `Basalt` (`142.4 W`). CPU energy was not measured.

### 6.4 Repeatability at `temperature = 0.0`

Identical answers between the two `C3` budgets, counting only cases not truncated at `640` tokens: `glimmer15_int4_nodraft` `7/12`, `glimmer15_int4_dflash` `8/12`, `glimmer15_iq2xxs_vram` `6/12`, `qwen4_q4km_moe` `3/9`, `qwen4_basalt_nvfp4` `1/9`. The cause was not isolated.

### 6.5 `DFlash-2` tokens per verification pass

Computed as `1 + accepted / drafts`: `W2` `3.1`, `W1` `3.9`, `C2` `6.6` (server logs), `C3` `6.9` at `640` tokens and `7.3` at `1,536`, `C4` `7.8`.
