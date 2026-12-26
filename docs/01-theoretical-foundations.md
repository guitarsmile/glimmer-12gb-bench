# 01 — Theoretical Foundations: Dense vs. MoE Memory Physics Under a 12 GiB VRAM Ceiling (`Contract v1.1`)

## 1. First-Order Memory-Bandwidth Sensitivity of Autoregressive Decoding

At batch size $B = 1$, single-stream autoregressive token generation operates at low arithmetic intensity ($\approx 1\text{–}2\text{ FLOP/byte}$, well below the compute ridge point of NVIDIA Blackwell `sm_120` Tensor Cores, Williams, Waterman & Patterson, 2009). Let $B_{\text{VRAM}}$ and $B_{\text{RAM}}$ denote the active parameter bytes streamed per forward step from GPU GDDR7 memory ($\text{BW}_{\text{VRAM}} \approx 672.0\text{ GB/s} = 6.72 \times 10^{11}\text{ B/s}$ on RTX 5070) and dual-channel host DDR5 memory ($\text{BW}_{\text{RAM}} \approx 72.0\text{ GB/s}$ sustained read on AM5), respectively.

In sequential layer-split execution (`-ngl` offloading $L_{\text{GPU}}$ layers to GDDR7 and $L_{\text{CPU}}$ layers to DDR5), first-order transfer time per step is bounded below by:

$$T_{\text{step}} \gtrsim \frac{B_{\text{VRAM}}}{\text{BW}_{\text{VRAM}}} + \frac{B_{\text{RAM}}}{\text{BW}_{\text{RAM}}}$$

*(Note: mapped buffer size provides an illustrative proxy for $B_{\text{VRAM}}$ and $B_{\text{RAM}}$ in dense layers; real execution also incurs kernel-launch latency, CPU L3 cache reuse—such as Ryzen 7 9800X3D's `96 MiB` 3D V-Cache—KV-cache scans, and PCIe synchronization).*

### Binary-Verified Parameter Counts & Effective Bits-Per-Weight (`GGUF v3` Headers)

Direct inspection of the GGUF v3 binary tensor descriptors establishes the exact physical parameter counts evaluated in text campaigns (excluding standalone vision projectors when `--vision off`):

- **`Muse Glimmer 1.5` (`meta-models/Muse-Glimmer-1.5-30B-GGUF` & `unsloth/Muse-Glimmer-1.5-30B-GGUF`):**
  - Multimodal release total: `~29.6B` (`27.85B` text transformer across `731` tensors + `~1.75B` `ViT-G/14` visual projector).
  - Active text parameters per token: **`27,854,794,240` (`27.85B`, `100%` dense activation)**.
  - Meta `INT4-Q4_K` (`15,686,273,440` B = `14.61 GiB`): **`4.5052` effective bits/parameter (`4.51 BPW`)**. Observed `34/53` GPU split maps `9,291.43 MiB` in GDDR7 (`~14.50 ms`) and `5,655.65 MiB` in DDR5 (`~82.37 ms`), giving an illustrative first-order sensitivity ceiling of **`~10.32 tok/s`** (observed `W1` median: `9.48 tok/s`).
  - Unsloth `UD-IQ2_XXS` (`10,740,580,128` B = `10.00 GiB`): mixed dynamic importance-matrix quantization averaging **`3.0847` effective bits/parameter (`3.08 BPW`)** across the full file (`9,679.40 MiB` on GPU across `53/53` transformer+output layers at `16k` context, plus `551.09 MiB` `token_embd.weight` lookup on CPU → illustrative GDDR7 ceiling `~65.9 tok/s`; observed `W1` median: `49.01 tok/s`).
- **`DFlash-2` Drafter (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`):**
  - `5` non-causal block-diffusion layers (`dflash.attention.causal = False`, `81` tensors), **`2,772,159,744` (`2.77B`) elements** in `1,883,980,192` B (`1.75 GiB`, **`5.4369 BPW`**).
- **`Qwen4-35B-A3B` (`qwen4exp` Hybrid MoE + Per-Layer Embeddings):**
  - Total GGUF elements (`912` tensors, `36,078,191,648` B = `33.60 GiB`, **`5.1196 BPW`**): **`56,376,690,560` (`56.38B`)**, comprising **`35.88B` (`35,875,202,944`)** main MoE/attention parameters (`41` blocks, `256` experts with `8` routed + shared) plus **`20.50B` (`20,501,487,616`)** Per-Layer Embedding (`PLE`) lookup table elements (`13,428.04 MiB` of the `24,794.85 MiB` CPU-mapped buffer in `llama.cpp`), activating **`~3.8B` parameters per token** (only token-indexed PLE rows are fetched rather than scanned densely).

---

## 2. Speculative Batch Verification (`DFlash-2`) Over DDR5 Split

Under block speculative decoding (Leviathan et al., ICML 2023; Chen et al., 2023), the `1.75 GiB` `DFlash-2` drafter resides `100%` in GDDR7 (`-ngld 99`) and proposes up to $\gamma = 15$ candidate tokens per pass. The `29` DDR5-resident target layers then verify all $\gamma + 1 = 16$ positions in **one batched `GEMM` pass** instead of `16` serial `GEMV` passes, amortizing DDR5 weight reads by the mean accepted tokens per verification step $k$. While exact real-valued floating-point / quantized reduction order in batched `GEMM` vs. `GEMV` does not guarantee bit-identical greedy trajectories across implementations, speculative verification preserves target task accuracy while multiplying effective wall-clock throughput.

---

## 3. Exact Binary-Verified `3:1` SWA-`2048` + `GQA 16:1` KV Cache Equations

Binary GGUF header metadata for `Muse Glimmer 1.5` certifies:
- `block_count = 52` (`39` local sliding-window layers with $W = 2,048$ + `13` global full-attention layers in `[Local, Local, Local, Global]` `3:1` pattern)
- `head_count = 32` query heads, `head_count_kv = 2` KV heads (`GQA 16:1`, Ainslie et al., 2023)
- **`key_length = 128`, `value_length = 128`** ($d_k = d_v = 128$ across all layers)

Defining $M = \min(N, 2048)$ for sequence length $N$, **logical KV cache occupancy in bytes** is:

$$\text{KV}_{\text{conv, FP16}}(N) = 52 \times 2 \times 8 \times 128 \times 2 \times N = 212{,}992 \, N$$

$$\text{KV}_{\text{Glimmer, FP16}}(N) = 1{,}024 \times (39 M + 13 N)$$

$$\text{KV}_{\text{Glimmer, Q8\_0}}(N) = 544 \times (39 M + 13 N)$$

$$\text{KV}_{\text{Glimmer, NVFP4-hybrid}}(N) = 1{,}024 \times 39 M + 288 \times 13 N$$

where `Q8_0` stores `34` bytes per `32`-element block (`512 / 32 * 34 = 544 B/layer/pos`), and `Basalt` `NVFP4` hybrid keeps the `39` local SWA layers in `16-bit` (`1,024 B/layer/pos`) while quantizing the `13` global layers to `NVFP4` (`9` bytes per `16` elements = `288 B/layer/pos`):

| Context $N$ | Conv. `30B` `GQA-8` `FP16` | Glimmer `FP16` | Glimmer `Q8_0` | Glimmer `NVFP4` Hybrid | Logical Compression (`NVFP4` vs Conv.) |
|---:|---:|---:|---:|---:|---:|
| `2,048` | `416.00 MiB` (`0.41 GiB`) | `104.00 MiB` | `55.25 MiB` | `85.31 MiB` | `4.88×` |
| `8,192` | `1,664.00 MiB` (`1.63 GiB`) | `182.00 MiB` | `96.69 MiB` | `107.25 MiB` | `15.52×` |
| `32,768` | `6,656.00 MiB` (`6.50 GiB`) | `494.00 MiB` (`0.48 GiB`) | `262.44 MiB` | `195.00 MiB` (`0.19 GiB`) | `34.13×` |
| `131,072` | `26,624.00 MiB` (`26.00 GiB`) | `1,742.00 MiB` (`1.70 GiB`) | `925.44 MiB` | `546.00 MiB` (`0.53 GiB`) | **`48.76×`** (`15.28×` in `FP16`) |
| `1,048,576` | `212,992.00 MiB` (`208.00 GiB`) | `13,390.00 MiB` (`13.08 GiB`) | `7,113.44 MiB` | `3,822.00 MiB` (**`3.73 GiB`**) | **`55.73×`** |

### Logical KV Occupancy vs. Physical Runtime Ring Allocation

Real inference engines pad local sliding-window rings for block processing:
- **`Basalt v0.10.0`:** allocates `4,096`-position `BF16` circular buffers across the `39` local layers (`156.00 MiB` fixed vs. `78.00 MiB` logical), yielding **`3,900.00 MiB` (`3.81 GiB`)** physical KV allocation at `1,048,576` tokens (`NVFP4` global) before auxiliary scratch buffers.
- **`llama.cpp b13636`:** allocates `2,560` SWA cells (`51.80 MiB` in `Q8_0`) plus full-context cells on the `13` global layers (`248.62 MiB` at `36,864` context = `300.42 MiB` total `Q8_0` KV buffer).
