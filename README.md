# `wxray` — Inference-Viable Lossless Weight Analysis, High-Compression Quantization Advisor & Kernel Synthesis Engine

`wxray` profiles neural network checkpoints (`.safetensors`, MLX quantized directories, and `.gguf`) for **GPU- and SIMD-viable lossless weight compression**, diagnoses **per-layer high-compression quantization physics (`STQ`, `GSQ`, `AWQ`/`GPTQ`, `SVDQuant`)**, solves **data-free `RCO` mixed-precision bit allocations for target hardware RAM budgets (`wxray advise`)**, benchmarks multi-chunk pre-filters and codecs against real SSD/DRAM bandwidth, and verifies custom **ARM64 NEON** and **Apple Metal** unpack kernels.

Most compression reports quote ratios on isolated tensor slices without answering what actually matters for local and server inference:
1. **Whole-Model Required RAM (`BEFORE -> AFTER`):** How many gigabytes of total model RAM/VRAM or SSD footprint are saved across the *entire* checkpoint—first with **zero precision loss**, and then across target device RAM tiers (`48 GB`, `32 GB`, `24 GB`, `16 GB`, `12 GB`) including KV-cache headroom?
2. **Inference Viability (`GB/s` & `SIMD/GPU` Branchlessness):** Can lossless representations unpack faster than NVMe SSD streaming (`7–14 GB/s`) or fuse into CPU/GPU memory movement (`20–150+ GB/s`), and where can lossy layers skip runtime Walsh-Hadamard transforms (`GSQ` scalar) vs. requiring `STQ` Hadamard+Trellis, `AWQ` channel scaling, or `SVDQuant` low-rank branches?

`wxray scan` and `advise` estimate whole-model RAM. P7 verifies its sampled codec round trips byte for byte. Use `wxray sim --full --verify-sha256` to verify a concrete pipeline over all matching tensors.

---

## Real-World Checkpoint Benchmarks (Apple M1 Ultra)

All reductions below are **100% lossless (bit-for-bit identical weights, verified via SHA-256)**:

| Model | Precision & Format | Raw Size (`BEFORE`) | In-RAM SIMD Lossless (`AFTER`) | Fast CPU/SSD Codec (`AFTER`) | Practical RAM Impact |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw`** | `2.7 bpw` `U16` STQ MoE/MLA (`195 GB`) + `FP8/E8M0` `Engram` (`203 GB`, 89 shards) | **400.07 GB** | **376.70 GB** (`-23.37 GB` / **`-5.8%`**) | **360.07 GB** (`-40.00 GB` / **`-10.0%`**) | STQ trellis is 100% saturated; per-row lossless `Engram` frees **37.6–40.0 GB** on a **512 GB** Mac at **`< 0.08%`** latency hit |
| **`Qwen/Qwen3.8-27B`** | Full-Res `BF16` (18 shards, 64L hybrid attn) | **55.56 GB** | **38.72 GB** (`-16.84 GB` / **`-30.3%`**) | **36.90 GB** (`-18.67 GB` / **`-33.6%`**) | Fits full-precision `BF16` 27B inside a **48 GB** Mac/GPU with **zero precision loss** |
| **`Qwen3.8-27B-MLX-Serve-4bit`** | `4-bit` MLX (`U32` `group_size=64` + `BF16` scales/embeds) | **18.20 GB** | **16.62 GB** (`-1.57 GB` / **`-8.7%`**) | **15.45 GB** (`-2.74 GB` / **`-15.1%`**) | Lossy 4-bit already cut `55.6 -> 18.2 GB`; lossless cuts another **2.74 GB** to fit under **16 GB** |
| **`thinkingmachines/Inkling-2-Mini`** | Mixed `NVFP4` (L0–19) + `MXFP8` (L20–23) + `BF16` (26.4B, 128-expert looped MoE) | **19.53 GB** | **17.26 GB** (`-2.26 GB` / **`-11.6%`**) | **16.66 GB** (`-2.87 GB` / **`-14.7%`**) | Saves **2.26–2.87 GB** losslessly on top of `NVFP4`/`MXFP8` via scales + `BF16` embed/unembed/attn |
| **`mlx-community/gemma-4-e4b-it-bf16`** | Full-Res `BF16` (4 shards, 42L + per-layer embeds) | **15.99 GB** | **11.16 GB** (`-4.83 GB` / **`-30.2%`**) | **10.39 GB** (`-5.61 GB` / **`-35.0%`**) | Drops a 16 GB full-res `BF16` checkpoint to **10.4–11.2 GB**, freeing 5+ GB for KV cache |

### Hardware-Verified ARM64 NEON Unpack Throughput (`wxray verify-kernel`)

Verified through all 4 hardware gates (Clang ASM X-Ray, fork-isolated `PROT_NONE` guard-page bounds check, warm L2 & cold 256 MB DRAM ring benchmark exceeding M1 Ultra's 128 MB SLC, and full SHA-256 round-trip):

* **Full-Resolution `BF16` Planar 3-bit Exponent LUT ([bf16_exp_lut3_neon.cpp](.agents/skills/wxray/examples/bf16_exp_lut3_neon.cpp)):**
  * `Qwen3.8-27B` `layers.0.mlp.up_proj.weight` (`178.26 MB -> 125.71 MB`, **`11.28 bpw`** vs `16.0 bpw`): **`20.00 GB/s` warm / `19.82 GB/s` cold on 1 CPU core** (`~150+ GB/s` across 8 P-cores), bit-exact SHA-256.
  * `Gemma-4-E4B-IT` all 42 `q_proj.weight` tensors (`513.80 MB -> 368.96 MB`, **`11.49 bpw`**): **`22.31 GB/s` warm / `21.51 GB/s` cold on 1 CPU core**, bit-exact SHA-256.
* **`MXFP4` `E8M0` Block Scales (`ColMode + 1-bit/2-bit OOB LUT`):**
  * **`8.00 bpw -> 1.08–2.01 bpw` (`4.0x–7.4x`)** at **`33.2–44.7 GB/s` single-core NEON**.

---

## Full-Resolution (`BF16` / `FP32`) vs. Quantized (`4-bit` / `NVFP4` / `MXFP8`) Physics

`wxray` separates floating-point and block-quantized tensors into bitplanes and coupled streams to expose why full-resolution and quantized models compress differently:

1. **Full-Resolution `BF16` (`~30–35%` Whole-Model Lossless RAM Savings):**
   * In pretrained `BF16` weights (`Qwen3.8-27B`, `Gemma-4`), ~60,000 of the 65,536 16-bit codepoints are completely unused.
   * The 1 sign + 7 mantissa bits behave like near-uniform noise (`~7.97 bits`), so raw byte-oriented LZ4/Zstd on interleaved `BF16` bytes achieves `1.00x` (`0%` savings).
   * However, the **8-bit `BF16` exponent (`bits[14:7]`)** spans two byte boundaries in little-endian memory and carries only **`2.55–2.67 bits` of Shannon entropy**. Bit-shifting out the 8-bit exponent (`field_split` + per-plane `huf0` and `fse` or `bf16_exponent_split` + planar 3-bit NEON/Metal LUT) shrinks full-resolution `BF16` models by **30–35% losslessly**.
2. **Already-Quantized & 2-Bit Ternary Checkpoints (`~9–25%+` Additional Whole-Model Lossless RAM Savings):**
   * **2-Bit Ternary (`uint2` in MLX/BitNet `.safetensors` & `TQ2_0` in `.gguf`):** Ternary `{-1, 0, +1}` models packed 4-per-byte in 2-bit crumbs leave 1 of 4 codepoints completely dead (`25%` wasted state space). `wxray` automatically detects `<= 3` active 2-bit codepoints per tensor and packs 5 trits into 1 base-243 byte (`3^5 = 243 <= 256` via `trit_pack5`), shrinking ternary weights by **`20.0%` losslessly (`2.00 -> 1.60 bpw`)** with a branchless 256-entry `uint16_t` LUT unpack—and **`25%+`** with `trit_huf0` on sparse ternary (`~60%` zeros).
   * **4-Bit (`MXFP4` / `NVFP4` / Affine `U32`):** Standard affine `4-bit` quantized weights (`uint4`, `group_size=64`) carry `~3.71 / 4.00 bpw` of entropy (`< 7%` lossless headroom on the 4-bit nibbles themselves), whereas `MXFP4` power-of-two `E8M0` scales often crush 32-element `FP4 E2M1` blocks into inner magnitude bins (`bimodal_fp4_block32` saves `15–22%` on crushed 4-bit blocks).
   * Even when 4-bit weights are near-uniform, `wxray` uncovers gigabytes of lossless savings in the **20–30% of "quantized" checkpoints still stored in `BF16` or `FP8`** (`embed_tokens`, `lm_head`, linear-attention projections, `BF16` scales/biases with `0.82–0.95b` exponent entropy, and `FP8`/`E8M0` block scales with 212/256 dead codes).

---

## High-Compression Quantization Physics & RCO Target-RAM Advisor (`wxray advise`)

Why does full-resolution `BF16` lossless compression stop near `~10.6 bpw` (`-33.6%`)? Even after stripping the sign bit, subtracting per-column modes, permuting columns, and evaluating 2-tuple joint entropies, Gaussian weight zero-crossings carry `~2.54 bits` of intrinsic dyadic exponent entropy plus `8.00 bits` of sign+mantissa noise (`~10.52 bpw` Shannon floor). Going from `37 GB` down to a `24 GB`, `16 GB`, or `12 GB` device requires lossy quantization—but **different tensor groups inside the same model obey radically different quantization physics**.

Probe **`P8`** (`wxray inspect --probes P1,P8`) and **`wxray advise`** run a fast, data-free battery inspired by **STQ** (Hadamard incoherence + trellis coding), **RCO + GSQ** (ISTA DASLab Riemannian/Lagrangian global bit allocation + non-uniform scalar grids), **AWQ / GPTQ** (input-channel norm asymmetry), and **SVDQuant** (Marchenko-Pastur debiased randomized rank-32 subspace sketch):

* **`Qwen/Qwen3.8-27B` (`55.56 GB` `BF16` $\rightarrow$ `16.00 GB` Device RAM w/ `2.50 GB` KV Reserve = `13.50 GB` Weights, `3.89 bpw`, `~15.7 dB` SQNR):**
  * **Interior MLPs (`59.7%` of model, `33.16 GB`):** Already incoherent/Gaussian (`kurtosis = 3.30`, `2b GSQ = 9.3 dB` vs. `STQ = 9.4 dB`). Assigned **`GSQ-3b` (`6.73 GB`, `3.25 bpw`)**—skipping runtime Walsh-Hadamard transforms across 60% of the model with `< 0.15 dB` difference.
  * **Heavy-Tailed Outliers (`embed_tokens` `kurtosis = 35.6 -> 3.6` post-WHT, `linear_attn.out_proj` `kurtosis = 5.72`, `visual fc2` `kurtosis = 5.40`):** Plain 2-bit RTN collapses to `0.5 dB` on `embed_tokens` while `STQ` recovers `9.5 dB` (`+9.0 dB` gain). Assigned **`STQ-3b` (`508.6 MB`)** and **`SpinQuant/EXL3-4b` (`768.7 MB`)**.
  * **Channel-Asymmetric & Boundary Layers (`lm_head` `col_max/med = 3.21x`, `q_proj` `2.31x`, `linear_attn.in_proj_qkv` + `L0/L62/L63`):** Assigned **`AWQ / GPTQ-actorder 4-bit`** and **`6-bit Q6_K`** protection.
* **`thinkingmachines/Inkling-2-Mini` (`19.53 GB` Mixed `NVFP4`/`MXFP8`/`BF16` $\rightarrow$ `16.00 GB` Target, `4.85 bpw`, `~44.5 dB` SQNR):**
  * `100% Lossless` already reaches **`16.70 GB`** (`-14.5%`). To fit strictly inside **`16.00 GB`**, `wxray advise` keeps 100% of `NVFP4` and `MXFP8` MoE experts + `huf0` scales **bit-exact lossless**, protects the **3x-looped recurrent Layers `6–17`** `BF16` attention projections (`sens = 6.6x–8.3x`) and `unembed` (`kurtosis = 7.16`) at **`8-bit`**, and places `embed` (`kurtosis = 3.25`) at **`6-bit`**.

### Case Study: Auditing a 400 GB `2.7 bpw` Sushi STQ Checkpoint & Sparse `Engram` Lookup Latency

Auditing **`beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw`** (`400.07 GB` across `89` `.safetensors` shards, `3,437` tensors) with `wxray` took **`24.1 seconds`** under **`< 1.5 GB` RSS**:

1. **STQ Neural Backbone (`195.2 GB`, `48.8%` of checkpoint) — Verified Near-Optimal (`0.00%` Wasted Bits):**
   * Usage-stratified variable-bit STQ across `384` routed MoE experts/layer (`g0` hot experts at `3.50 bpw`, `g1` warm at `3.00 bpw`, `g2` cold at `2.50 bpw`; MLA attention & shared experts at `5.00 bpw`; rank-1 fused Hadamard sign+scale vectors `suh`/`svh` costing only `712 MB` = `< 0.01 bpw`).
   * All `194.48 GB` of `U16` trellis words are **100% entropy-saturated**: $H_0 = 15.994\text{–}15.997 / 16.000\text{ bits}$, `65,536 / 65,536` active `U16` codes, every 32-bit bitplane sits in $P(b_k=1) \in [0.4964, 0.5048]$, every lossless codec returns `1.0000x`, and `16 KB` VM page slack is only `22.72 MB` (`0.0057%`).
2. **Untouched `Engram` N-Gram Memory Tables (`202.75 GB`, `50.7%` of checkpoint) — `40 GB` Lossless / `98–123 GB` Scalar LUT Headroom:**
   * Two `[~384M, 256]` N-gram lookup tables (`layers.{1,14}.engram.embed`) were left in raw `F8_E4M3` (`196.61 GB`) + `F8_E8M0` scales (`6.14 GB`).
   * **`engram.embed.scale` (`6.14 GB -> 687.6 MB`, saves `5.46 GB`):** Only `7 / 256` `E8M0` codes appear across 768M rows ($H_0 = 0.885\text{ bpw}$, `8.94x` `huf0`).
   * **`engram.embed.weight` (`196.61 GB -> 160.37–162.49 GB`, saves `34.1–36.2 GB`):** Block-32 `E8M0` normalization leaves `FP8` exponent `bit 6 == 1` on **`98.81%`** of bytes ($H_0 = 6.525 / 8.00\text{ bpw}$). Probe `P8` also confirms Gaussian rows ($\kappa = 3.21$) where zero-WHT `4-bit` (`~104.5 GB`) or `3-bit` (`~79.9 GB`) scalar `GSQ` LUTs save **`98–123 GB`**.
3. **Cold-DRAM Random-Access Unpack Latency (`48` Scattered Row Lookups / Token, [engram_fp8_per_row_latency_bench.cpp](.agents/skills/wxray/examples/engram_fp8_per_row_latency_bench.cpp)):**
   * Each token performs `24` hash lookups at Layer 1 + `24` at Layer 14 = **`48` scattered `264 B` gathers (`12.67 KB/token`)**, against a `~15 ms/token` (`~65 tok/s`) neural decode step. Benchmarked across a `264 MB` cold-DRAM pool (`> 128 MB` M1 Ultra SLC):

| Lossless `Engram` Scheme | Whole-Model RAM (`BEFORE -> AFTER`) | RAM Saved | Cold-DRAM Latency (`48` rows/tok) | Decode Hit (`~15 ms/tok`) | `4K`-Token Prefill Hit (`~120K` unique rows) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Raw Uncompressed (`FP8 + E8M0`)** | `400.07 -> 400.07 GB` | `0 GB` | **`1.13 µs`** (`23.5 ns/row`, 1T) | `0.00%` | `0.00%` |
| **Per-Row `7b` Bit-Strip + `bit6=0` Patch + `3b` Scale** *(GPU/NEON-native)* | `400.07 -> ~375.1 GB` | **`~25.0 GB`** | **`11.91 µs` (1T)** / `~1.5 µs` (GPU/8T) | **`+0.07%` (1T)** / **`< 0.01%` (GPU)** | **`+3.4 ms` (8T)** / `< 0.5 ms` (GPU) |
| **Per-Row (`256 B`) Shared-Table `4-way rANS` / `HUF0` + `3b` Scale** | `400.07 -> ~362.5 GB` | **`~37.6 GB`** | **`75.14 µs` (1T)** / `~13 µs` (8T) | **`+0.49%` (1T)** / **`+0.08%` (8T)** | **`+23 ms` (8T)** / `< 4 ms` (GPU) |
| **Naive `16 KB` (`64`-row) Chunked `Zstd-3`** *(64x read amplification)* | `400.07 -> 360.07 GB` | **`40.00 GB`** | **`766.7 µs` (1T)** / `93.3 µs` (8T) | `+5.1%` (1T) / `+0.62%` (8T) | **`+235–470 ms` (prefill stall!)** |

   * **Design Rule:** Sparse lookup tables (`Engram`, `embed_tokens`, per-layer embeddings) must be coded **per-row** (`1x` read amplification, `< 0.08%` decode hit), never in multi-row `16 KB+` LZ/Zstd blocks (`64x` prefill decompression amplification).

---

## Installation

### Prerequisites
* **Python:** `>= 3.11` (runtime dependency: `typer>=0.12` only)
* **C++20 Compiler & CMake:** Clang or GCC (`CMake >= 3.24`), `scikit-build-core`, `nanobind`
* **Native Codec Libraries:** `zstd` (`libzstd`, headers + shared/static library) and `lz4` (`liblz4`)
* **macOS Apple Silicon Extras (automatically enabled on `arm64-apple-darwin`):**
  * Apple `libcompression` (`COMPRESSION_LZBITMAP`, `COMPRESSION_LZFSE`)
  * `Metal.framework` & Xcode Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`) for Stage-1 AIR static analysis and Stage-3/4 GPU compute verification

On macOS (Homebrew + `uv`):

```bash
brew install cmake zstd lz4
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev,proposals]"
```

On Ubuntu / Debian Linux:

```bash
sudo apt-get update && sudo apt-get install -y clang cmake ninja-build pkg-config libzstd-dev liblz4-dev
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev,proposals]"
```

### Tests and continuous integration

[GitHub Actions](https://github.com/jasontitus/wxray/actions/workflows/ci.yml) builds the native extension across macOS Apple Silicon (`arm64`), Ubuntu Linux (`x86_64`), and Ubuntu Linux (`arm64`) with Python 3.12, verifies minimal runtime installation (`pip install .`), runs Ruff (`src`, `tests`, `docs`), and executes the full test suite. The [workflow](.github/workflows/ci.yml) runs on pushes to `main`, pull requests, and manual dispatches. After installing the development dependencies above, run the same checks locally:

```bash
source .venv/bin/activate
python -m ruff check src tests docs
python -m pytest -q
```

---

## 5-Step CLI Workflow

### 1. Global Lossless Checkpoint Triage (`wxray scan`)
`scan` ranks tensor groups by estimated savings. Read the coverage line alongside the RAM estimates. JSON includes the evaluated bytes and layer IDs for each group and each reported codec result.

* In sample mode, P1–P3 gather up to 8 MiB per selected tensor from across its rows (4 MiB for de-interleaved GGUF blocks). P7 spreads a 4 MiB budget across the selected tensors and offsets in each group. `--full` selects every tensor, scans full de-interleaved GGUF streams, and raises the P7 budget to 16 MiB. Slow Zstd levels target 2 MiB of whole chunks.
* For BF16, FP32, and FP64, the RAM estimate counts per-tensor exponent escapes, LUT headers, sidecars, and 128-byte padding. P1 reports multi-byte plane entropies from low to high; the ceiling combines the upper 16-bit histogram with the lower byte-plane entropies (`2` planes for 32-bit, `6` planes for 64-bit). P2 flags constant low bytes in 16/32/64-bit tensors. Verify a sampled narrowing candidate with `inspect --probes P1,P2 --full` before converting.
* `checkpoint.duplicate_tensors` lists byte-identical payloads with matching shape and dtype. The scan checks all bytes of each candidate pair and counts the copies separately in RAM totals.

```bash
# Token-budgeted X-Ray digest (<= 2,500 tokens, ideal for humans & LLMs):
wxray scan /path/to/model --sample -f xray -o scan.xray.md

# Single-pass X-Ray digest + JSON artifact together:
wxray scan /path/to/model --sample -f xray -o scan.xray.md --json-output scan.json

# Select every tensor. P7 still benchmarks a bounded 16 MiB sample per group.
wxray scan /path/to/model --full -f json -o scan.json
```

#### Reading the JSON estimates

Start with `checkpoint.required_ram_before_after.coverage` for the checkpoint totals. Use `equivalence_groups[].coverage` to check how much of a particular group contributed to an estimate. The same bytes can appear in several probes, so adding their counts would overstate coverage.

| Field | How to interpret it |
| --- | --- |
| `statistics_bytes` | Bytes examined by the combined P1–P3 pass. Compare with the group's `group_bytes` before relying on a constant-byte finding. |
| `p7_bytes`, `p7_layers` | Bytes and layer IDs used by the best fast codec. A sampled scan can skip P7 for small groups. |
| `p7_best_bytes`, `p7_best_layers` | Coverage of the highest compression ratio across all tested codecs, including slower archival options. |
| `p8_elements`, `p8_layers` | Quantization sample size and layer IDs. Request P8 with `inspect --probes P8` to collect these measurements. |

For FP32, `p3_lut_curves.global_h0_bpw` describes the high 16 bits. Use `estimated_h0_bpw` for the whole value. It adds the two low-byte entropies and can overestimate entropy when the bytes are correlated. Requesting P3 alone gives the same estimate as requesting P1–P3 together.

### 2. Quantization Suitability & RCO Target-RAM Budget Planner (`wxray advise`)
Profiles every equivalence group (splitting boundary `L0`/`L_max`, recurrent/looped layers, and interior bands) with lossless codecs + Probe `P8` (`STQ` Hadamard incoherence, `GSQ` Lloyd-Max grids, `AWQ` column scaling, `SVDQuant` Marchenko-Pastur debiased rank-32 sketch) and solves the global Pareto-optimal mixed-precision `BEFORE -> AFTER` RAM plan:

```bash
# Plan mixed lossless + STQ/GSQ/AWQ/Q6 allocation for a 16 GB device reserving 2.5 GB for KV cache:
wxray advise /path/to/model --target-ram-gb 16 --kv-reserve-gb 2.5

# Emit full machine-readable RCO ladder & per-group P8 physics JSON:
wxray advise /path/to/model --target-ram-gb 24 -f json -o advise.json

# Include variable-length quantized weights when the runtime supports decoding them
wxray advise /path/to/model --target-ram-gb 16 --allow-entropy-coding
```

P8 samples rows throughout each tensor and preserves contiguous 64-column groups. Its budget is at most 1,572,864 elements per tensor even in `--full` mode. The JSON maps `rtn_sqnr_db`, `rtn_index_h0_bpw` and `rtn_fse_index_bpw` give measured round-to-nearest quality, index entropy and encoded index cost for 2, 3, 4, 5, 6 and 8 bits. FSE costs include a local table when used and a length field per 16,384 indices. The planner adds one 16-bit scale per group, including short tails. Variable-length options require an explicit flag because dense inference throughput has not been measured.

SQNR measures weight reconstruction. A negative value means the error power exceeds the signal power. The advisor keeps a group lossless if P8 detects NaN, infinity or a nonzero signal too small for reliable measurement. An all-zero sample still needs verification across the tensor before using zero encoding.

Channel scaling uses weight norms. The sensitivity multipliers and trellis adjustments remain heuristics. Validate model quality separately on representative inputs. The benchmark examples above predate these sampling and pricing changes.

### 3. Deep Statistical Probes & 4D Codec Tomography (`wxray inspect` & `wxray codecs`)
* **Probes `P1–P6` & `P8` (`wxray inspect`):**
  * `P1`: Bitplane bias $P(b_k=1)$, mutual information $I(b_i; b_j)$, run lengths, and IEEE `sign` / `exponent` / `mantissa` field entropies.
  * `P2`: Active codebook support (`p50`/`p99`/`max`), dead codepoints, unused `-0.0` (`0x8` in `FP4 E2M1`, 4th state in `uint2`), and `128B` / `16KB` VM page alignment slack.
  * `P3`: Fixed-stride $k$-bit LUT (`1b..4b`) out-of-band vs. in-band sentinel escape curves and `SIMD32` warp divergence rates.
  * `P4`: 2D spatial/channel conditioning (`-RowMode`, `-ColMode`, rank-1 residual, zigzag deltas) and tiled Patched Frame-of-Reference (`FoR` / `PFOR`).
  * `P5`: Scale-coupled `FP4 E2M1` / `UINT4` / `UINT2` block analysis ($H(W|S)$, scale-crushed blocks, bimodal 3b/4b coding, 2-bit ternary detection, `--allow-permutations` scale column sorting).
  * `P6`: Cross-expert MoE consensus (`LayerColMode`, 2D median expert, sibling `gate`/`up` coupling, and depth `ANOMALY_LAYERS`).
  * `P8`: Floating-point quantization suitability ($\mu_{\text{raw}} \to \mu_{\text{WHT64}}$, kurtosis $\kappa_{\text{raw}} \to \kappa_{\text{WHT64}}$, channel norm asymmetry, Marchenko-Pastur debiased stable rank & top-32 singular energy, and empirical 2b/3b/4b `RTN` / `AWQ` / `GSQ` / `STQ` / `SVD32` SQNRs).
* **Probe `P7` (`wxray codecs`):** 4D `ChunkSize` (`4k`, `16k`, `expert`, `layer`) $\times$ `SIMD Pre-Filter` (`raw`, `field_split`, `byte_shuffle`, `bitshuffle`, `col_xor`, `col_delta`) $\times$ `Codec` (`lz4`, `lzbitmap`, `lzfse`, per-plane `huf0` and `fse`, `trit_pack5`, `trit_huf0`, clean-room NEON `turbopfor`, `zstd1..19`) $\times$ `Shared Context` (`none`, `layer_zdict`, `consensus_prefix`, `layer_shared_table`), reporting 1-thread and 4-thread `NetIO GB/s` against SSD bandwidth:

```bash
wxray inspect /path/to/model -m "layers.*.mlp.*" --probes P1,P2,P3,P4,P5,P6,P8 --allow-permutations
wxray codecs /path/to/model -m "layers.*.mlp.*" \
  --chunks 16k,expert \
  --filters raw,field_split,bitshuffle,col_xor \
  --codecs lz4,lzbitmap,huf0,fse,turbopfor,zstd3,zstd19 \
  --disk-bw-gbps 7.5
```

### 4. Bit-Exact Framing & Static Sidecar Simulation (`wxray sim`)
Simulates declarative JSON compression pipelines (see [.agents/skills/wxray/examples/](.agents/skills/wxray/examples/)) across every tensor to verify alignment padding, worst-expert static escape buffer high-water marks, whole-model `BEFORE -> AFTER` RAM, and full SHA-256 round-trip parity before writing kernel code:

```bash
wxray sim /path/to/bf16_model .agents/skills/wxray/examples/bf16_full_res_exponent_lut3.json --full --verify-sha256
wxray sim /path/to/ternary_model .agents/skills/wxray/examples/ternary_2bit_trit_pack5.json --full --verify-sha256
```

### 5. 4-Stage Hardware Kernel Verifier & Synthesis (`wxray verify-kernel` & `wxray optimize-engine`)
Compiles and verifies custom C++20/ARM64 NEON (`.cpp`) and Apple Metal (`.metal`) unpack kernels through four strict hardware gates:
1. **Stage 1 (Static ASM / Metal AIR X-Ray):** Compiles with `clang++ -O3 -mcpu=native` / `xcrun metal` and inspects vector instructions (`tbl`, `ld1`, `bsl`), stack spills, and loop branches.
2. **Stage 2 (Adversarial `PROT_NONE` Guard-Page Parity):** Fork-isolates execution and places both `packed_in` (read-only) and `raw_out` flush against `PROT_NONE` VM guard pages on worst-case outlier tensors to catch 1-byte SIMD tail overruns immediately.
3. **Stage 3 (Warm L2 & Cold 256 MB DRAM Ring Microbenchmark):** Measures P-core pinned warm cache and cold DRAM unpack throughput (`GB/s` and `us/tensor`).
4. **Stage 4 (Full-Group Hardware SHA-256 Gate):** Streams every tensor in the target group through pack $\rightarrow$ unpack and verifies bit-exact SHA-256 equality.

```bash
wxray verify-kernel /path/to/bf16_model \
  -m "layers.*.self_attn.q_proj.weight" \
  --cpp .agents/skills/wxray/examples/bf16_exp_lut3_neon.cpp \
  --no-shared-col-mode \
  --target-max-bpw 12.0 --min-gbps 15.0 \
  -o eval_bf16_neon
```

---

## Checking estimate accuracy

Run `.venv/bin/python -m pytest -q tests/test_estimate_accuracy.py` for small regression fixtures. The [December review follow-up](docs/review-2026-12.md#implementation-and-verification) records the fixes, adversarial cases and remaining validation gaps. The larger synthetic fixtures produced these results.

| Fixture | Updated result | Reference |
| --- | --- | --- |
| Twelve BF16 layers with an unusual first layer | Sampled fast codec size was 62.8% of raw | 62.7% with the larger P7 budget and the same codecs |
| Same layers, 3-bit exponent LUT | 25,165,824 → 17,702,400 bytes | Full simulation gave 17,702,400 bytes with SHA-256 parity |
| BF16 values in FP32 | In-RAM estimate was 35.2% of raw and Huffman used 33.4% | 32.7% entropy bound |
| Gaussian FP32 | Field split and Huffman used 83.4% of raw | 83.0% from exponent entropy plus 24 raw bits |
| Embedding with decaying row norms | Sampled kurtosis was 167.41 | 161.78 across all rows |

The [experiment script](docs/review_experiments.py) defines the fixtures and codec settings. Entropy bounds exclude framing costs. These checks cover weight storage and reconstruction, with no model inference or calibration data.

## Repository Layout

* [`csrc/`](csrc/) — Native C++20 / ARM64 NEON / Objective-C++ Metal core (`_wxray_core`):
  * [`csrc/core/`](csrc/core/) — Zero-copy `MmapArena` with `POSIX_MADV_DONTNEED`, P-core `QoS` thread pool, streaming SHA-256.
  * [`csrc/probes/`](csrc/probes/) — Vectorized probes `P1–P6`, `P7` multi-chunk pre-filter/codec engine (including per-plane `huf0` and `fse`, `trit_pack5`/`trit_huf0`, and clean-room BSD/MIT `p4_neon`), and `P8` quantization suitability engine (`STQ`, `GSQ`, `AWQ`, `SVDQuant`).
  * [`csrc/sim/`](csrc/sim/) — Bit-exact framing, `bf16_exponent_split` / `fp32_exponent_split`, `lut_oob`, `bimodal_fp4_block32`, `trit_pack5`, and `pfor_tiled` simulator.
  * [`csrc/harness/`](csrc/harness/) — Fork-isolated `PROT_NONE` ARM64 NEON and Apple Metal compute verification & benchmarking runners.
* [`src/weight_xray/`](src/weight_xray/) — Multi-format catalog reader (`.safetensors`, MLX, `.gguf`), RCO target-RAM mixed-precision advisor (`advisor.py`), diagnostics heuristics, token-budgeted X-Ray & JSON renderers (with optional exact pack `proposer.tokenizer_path` `Tokenizer`/`CompiledTokenizer` budgeting & token-level truncation), CLI, and multi-turn `optimize-engine`.
* [`.agents/skills/wxray/`](.agents/skills/wxray/) — Turnkey agent skill (`SKILL.md`, DSL/ABI reference, triage script, and ready-to-run JSON + NEON C++ examples).
* [`weight_xray_specification.md`](weight_xray_specification.md) — Complete mathematical and systems architecture specification.
* [`tests/`](tests/) — End-to-end automated test suite across `.safetensors`, MLX `U32` quantized checkpoints, `.gguf` blocks, simulator pipelines, and NEON/Metal hardware verification.

## License

Released under the [MIT License](LICENSE). All bundled native pre-filters and clean-room `p4_neon` Patched Frame-of-Reference codecs are MIT/BSD-compatible (no GPL dependencies).
