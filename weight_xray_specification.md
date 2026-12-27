# `weight-xray` (`wxray`) Technical Specification
**Inference-Viable Lossless Weight Analysis, Codec Tomography & Kernel Synthesis Engine**

---

## 1. Purpose & Design Philosophy

`weight-xray` (`wxray`) is a statistical profiler, empirical codec benchmark suite, and closed-loop kernel synthesis harness for neural network checkpoints (`.safetensors`, `.gguf`, MLX quantized directories).

Unlike archival file analysis tools that optimize purely for static Shannon entropy or `zstd -19` disk size, `weight-xray` measures **structural redundancy constrained by GPU (Metal) and SIMD (ARM64 NEON / x86 AVX-512) decode geometry**:

1. **Fast-Path Branchless Primitives First:** Variable-length bitstreams without fixed random-access boundaries stall `batch=1` GPU decode due to warp/simdgroup prefix sums and shared-memory synchronization. `weight-xray` explicitly searches for distributions where **99%+ of reads hit a fixed-stride branchless fast path** (e.g., 2-bit LUT, Frame-of-Reference, directional/consensus delta, bimodal block split, dead-codepoint sentinel) while a tiny sidecar handles outliers.
2. **Worst-Case Tail Bounds (`max`, not just `mean`):** GPU threadgroup SRAM and pre-allocated slot buffers require static sizing. Every statistical probe tracks `p50`, `p95`, `p99`, and exact `max` outlier counts across all tensors/experts—identifying the exact worst-case tensor ID.
3. **Differential Codec Tomography:** By sweeping chunks across SIMD pre-filters (`bitshuffle`, `byte_shuffle`, `field_split`, `col_xor`) and off-the-shelf high-speed codecs (`lz4`, `lzbitmap`, `lzfse`, `huf0`, `TurboPFor`, `zstd` + `ZDICT`/prefix dictionaries), `weight-xray` simultaneously establishes immediate zero-kernel baselines for SSD streaming (`stream_experts`) and diagnoses *what kind* of redundancy remains on the table for custom Metal/NEON kernels.
4. **`*-xray` Closed-Loop Engine Parity:** Modeled directly after `metal-xray` and `cpu-xray`, `weight-xray` pairs token-budgeted X-Ray text digests (`<= 3,500 tokens`) with an `optimize-engine` loop that queries a proposer (`mlx-serve` or API), compiles candidate pack/unpack kernels, checks compiler IR diagnostics (Metal AIR / ARM64 assembly), verifies bit-exact SHA-256 round-trip parity, and benchmarks real `GB/s` and net effective I/O throughput.

---

## 2. The 7 Statistical Probe Families (`P1`–`P7`)

### P1. Canonical Stream & Bit-Plane Decomposition
Raw checkpoint bytes interleave low-entropy fields with high-entropy noise (e.g., `BF16` mixes 1 exponent bit with 7 mantissa bits in its low byte; `MXFP4` packs two 4-bit `E2M1` nibbles per byte). Before statistical analysis, `weight-xray` binds coupled quantization tensors (`weight`, `scales`, `biases/zeros`, `super_scales`) into a logical **QuantGroup** and splits tensors into canonical sub-streams:

* **Format-Aware Field Streams:**
  * Floating-point (`BF16`, `FP16`, `FP8 E4M3/E5M2`, `FP4 E2M1`, `E8M0`): `sign` ($1\text{b}$), `exponent` ($E\text{b}$), `mantissa` ($M\text{b}$), `unsigned_magnitude` ($(E+M)\text{b}$), and `full_symbol` ($W\text{b}$).
  * Integer / Quantized (`INT8`, `UINT8`, `INT4`, `UINT4`): `sign`, `abs_magnitude`, `zigzag_code`, `low_nibble`, `high_nibble`.
* **Bit-Plane Decomposition ($b_0 \dots b_{W-1}$):**
  * Per-plane marginal bias $P(b_i = 1)$ and binary Shannon entropy $H(b_i)$.
  * Per-plane homogeneous run-length distributions (`0`-runs and `1`-runs).
  * Pairwise cross-plane mutual information matrix $I(b_i; b_j)$ to detect coupled bit-planes (e.g., `mantissa == 0` conditioned on `exponent == 0`).
* **Byte-Plane Transposition:** Groups byte $k$ of every $N$-byte element into contiguous planes to measure SIMD `tbl`/`uzp`/`zip` shuffle compressibility.

---

### P2. Support, Dead Codepoints & Alignment Waste
Finds zero-cost bit patterns and physical layout slack before applying arithmetic transforms:

* **Dead Codepoints (Free In-Band Sentinels):**
  * Exact population count of active symbols out of $2^W$ globally, per layer, per tensor, and per expert.
  * **Floating-Point Trap Audit:** Explicitly tests presence of `-0.0` (`0x8` in `E2M1`, `0x80` in `FP8`, `0x8000` in `BF16`/`FP16`), `NaN` bit patterns (`0xFF` in `E8M0`), and subnormals. An unused `-0.0` (`0x8`) in 4-bit `E2M1` provides a free in-band escape code inside every nibble without widening the container.
  * **Active Exponent Span:** Exact `[min_exp, max_exp]` and active cardinality (e.g., `E8M0` tensors typically populate `< 12` of 255 possible values per expert).
* **Affine Lattice / GCD Step Detection:**
  * Computes $\gcd(\{|x_i - x_j|\})$ and base offset $\min(x)$ to detect strided values or upcast weights stored in wider containers.
* **Hardware Alignment & Page Slack:**
  * Computes wasted tail bytes per tensor and per MoE expert bundle against **128-byte cachelines** (Apple Silicon L2 / GPU memory coalescing) and **16 KB virtual memory pages** (`mmap` / `pread` granularity on Apple Silicon).

---

### P3. 0th-Order Entropy & Exact LUT + Escape Curves
Evaluates dictionary compression across four scopes—**Global**, **Per-Layer**, **Per-Tensor**, and **Per-Tile / Per-Expert** ($T \in \{32, 64, 128, 256, 1024\}$, `per_row`, `per_col`):

| Metric | Mathematical Definition / Layout | Target Hardware Primitive |
| :--- | :--- | :--- |
| **Shannon Floor ($H_0$)** | $-\sum_i p_i \log_2 p_i$ vs. physical bit-width $W$ | Theoretical memoryless symbol bound |
| **In-Band LUT Curve** | Escape rate $\epsilon_K$ for $K \in \{1, 3, 7, 15, 31, 63, 127\}$ (reserving `2^k - 1` as inline escape sentinel) | Fixed $k$-bit packed stream + inline $W$-bit literal on sentinel ($\text{bpw} = k + \epsilon_K W$) |
| **Out-of-Band (OOB) LUT Curve** | Escape rate $\epsilon_K$ for $K \in \{2, 4, 8, 16, 32, 64, 128\}$ (all $2^k$ codes map to top-$K$ symbols) | Dense $k$-bit index array + sparse `(offset, literal)` sidecar (`E8M0` 2-bit LUT + `0.03%` escape archetype) |
| **SIMD-Bitmask LUT Cost** | $P(\text{any escape in 32 lanes})$ + mean escapes per 32-lane warp/simdgroup | 1-bit header flag per 32 elements + sparse `uint32` lane bitmask + packed literals |
| **Worst-Case Tail Bounds** | `p50`, `p95`, `p99`, and exact `max` escapes in any single tile/expert + offending tensor name | Static threadgroup SRAM and fixed-capacity sidecar buffer sizing |

---

### P4. Spatial Topology: 1D/2D Frame-of-Reference (FoR) & Directional Deltas
Activation outliers follow **input/output channels**, creating structured stripes along rows or columns that flat 1D array scans miss:

* **Axis-Aware Baseline Subtraction:**
  * Residual entropy after subtracting 1D `row_mode[r]`, 1D `col_mode[c]`, or rank-1 integer outer sum `row_mode[r] + col_residual_mode[c]`. Adding a 1D `col_mode[c]` vector inside a GEMM/GEMV K-loop requires negligible bandwidth and near-zero ALU.
* **Tiled Frame-of-Reference (FoR) & Patched FoR (PFOR):**
  * Evaluates 1D tiles (`16, 32, 64, 128`) along rows, along columns, and 2D micro-tiles (`8x8`, `16x16`, `32x32`).
  * Computes span $\Delta = \max - \min$, required bit-width $b = \lceil \log_2(\Delta + 1) \rceil$, and **PFOR bit-width** when the top $m \in \{1, 2\}$ outlier elements per tile are patched via sidecar exceptions.
* **Directional Deltas & Bitwise XOR:**
  * Row-wise delta (`x[r, c] - x[r, c-1]`) vs. column-wise delta (`x[r, c] - x[r-1, c]`).
  * ZigZag-mapped delta entropy, exact zero-delta rate $P(\Delta = 0)$, and XOR Hamming weight distributions.

---

### P5. Intra-Block & Scale-Conditioned Weight Coupling
Global histograms make 4-bit quantized weights (`MXFP4`, `NVFP4`, `Q4_0`) appear nearly uniform (`~3.85–3.98 bpw`). Global aggregation hides **scale-quantization crushing** inside blocks:

* **Scale Headroom & Outlier-Crushed Blocks:**
  * In `MXFP4`, `E8M0` scales step by powers of $2\times$. When 1 or 2 large weights in a 32-element block force the shared block exponent up by $+1$, the remaining 30–31 weights are crushed into the inner magnitude bins (`{0, ±0.5, ±1.0, ±1.5}`), leaving the upper half of the `E2M1` codebook unused across most of the block.
  * **Metrics Computed:**
    * Distribution of distinct active symbols per 32-element quantization block.
    * Distribution of **top-half bin occupancy** (`count(|w_i| >= 2.0)` per 32-element block).
    * Exact bit savings of **Bimodal Block Coding**: 1-bit block tag choosing between Mode 0 (*raw 4-bit stream*) and Mode 1 (*3-bit narrowed stream + 0/1/2 sparse 5-bit lane indices for top-bin outliers*).
    * Conditional entropies $H(\text{Weight} \mid \text{Scale})$ and $H(\text{Weight} \mid \text{Scale} - \text{ColMedianScale})$.
* **Vector Tuple / $N$-Gram Joint Entropy:**
  * Exact 16-bit joint histograms over 2-byte pairs (2 × `FP8` or 4 × `FP4` nibbles) and 1st-order Markov entropy $H(X_t \mid X_{t-1})$ to quantify gains from 2-symbol joint LUTs, Tunstall coding, or rANS.
* **Sparsity & SIMD Zero-Masks:**
  * Exact zero density, zero/mode run-length histograms, `2:4` and `4:8` semi-structured sparsity compliance, and all-zero 16/32-lane SIMD vector frequency.
* **Algebraic Permutation Probe (Opt-In `--allow-permutations`):**
  * Simulates synchronized index sorting along permutation-invariant inner dimensions (e.g., sorting MLP `d_ff` channels across `gate_proj`, `up_proj`, and `down_proj` by scale profile). Flagged separately because reordering K-reductions alters non-associative FP accumulation unless inverted during unpack.

---

### P6. Cross-Tensor, Cross-Expert & Cross-Layer Redundancy
Captures structural weight correlations across MoE routed experts and multi-projection blocks:

* **MoE Cross-Expert Consensus (`experts[0..E-1]` within Layer $L$):**
  * Because every expert in Layer $L$ reads the same normalized residual stream, activation-driven scale spikes align at identical input column indices `c`.
  * Computes 2D `consensus[L, r, c] = mode_e(scale[L, e, r, c])` and 1D `col_consensus[L, c]`, reporting residual entropy $H(\text{scale}[L, e] - \text{consensus}[L])$ and 1-bit/2-bit LUT escape rates on the residual.
* **Co-Input Sibling Projection Coupling:**
  * Mutual information, exact match rate $P(A = B)$, and difference entropy $H(A - B)$ across projections sharing an input tensor (`gate_proj` vs. `up_proj`; `q_proj` vs. `k_proj` vs. `v_proj`).
* **Layer Depth Trajectory & Anomaly Isolation:**
  * Tracks entropy, active support, and escape rates across Layers $0 \dots L-1$, flagging outlier layers (commonly Layer 0, Layer 1, and final head/norm layers) that require separate codec parameters or raw passthrough.

---

### P7. Multi-Chunk Off-the-Shelf Filter × Codec Tomography
Evaluates production high-speed compressors across a 4D matrix of **Chunk Size × SIMD Pre-Filter × Codec × Shared Dictionary**:

#### 7.1 Chunk Granularity Sweep
1. **Micro-Tile (`256 B – 1 KB`):** GPU simdgroup / threadgroup tile.
2. **VM / GPU Page (`4 KB`, `16 KB`):** OS page-fault / `mmap` unit (`16 KB` native on Apple Silicon; `4 KB` segment size for `DietGPU`).
3. **Cache Block (`64 KB – 256 KB`):** L2-resident inner block (`Blosc2` / `ZipNN` framing).
4. **Single Tensor (`~400 KB – 16 MB`):** Individual weight or scale matrix.
5. **Expert Bundle (`~1 MB – 20 MB`):** Concatenated `gate + up + down` payload for a single MoE expert miss (`stream_experts`).
6. **Layer Slab (`64 MB – 512 MB`):** All experts in Layer $L$ (`zstd --long=27`).

#### 7.2 Reversible SIMD Pre-Conditioning Filters
* `raw`: Unmodified tensor bytes.
* `field_split`: `ZipNN`-style separation of exponent bytes from sign/mantissa bytes (or nibble/sign split for `FP4`).
* `byte_shuffle`: `Blosc2` byte-plane transpose (byte $k$ of each $N$-byte element grouped contiguously).
* `bitshuffle`: Bit-plane transpose across blocks of 8–64 elements so identical MSBs collapse into `0x00` / `0xFF` byte runs.
* `col_delta` / `col_xor`: Row-over-row subtraction or XOR (or subtraction of per-layer `col_consensus`).

#### 7.3 Codec Suite
* **Pure Byte LZ77:** `lz4`, `lz4_hc` (`10–25+ GB/s` decode, isolates spatial runs and prefix matches).
* **Apple Silicon Native SIMD Codecs:** macOS `libcompression` `COMPRESSION_LZBITMAP` and `COMPRESSION_LZFSE` (zero external dependencies, optimized for 16 KB pages on M-series chips).
* **Pure 0th-Order Entropy:** `huf0` (4-stream Huffman from `zstd`/`ZipNN`) and `fse` / segmented `rANS` (`DietGPU` 4 KB framing).
* **SIMD Integer Bit-Packing / PFOR:** `TurboPFor` (`p4ndec` / ZigZag + PFOR).
* **Hybrid LZ77 + FSE/Huffman:** `zstd` levels `1`, `3`, `12`, `19`, and `--long=27`.

#### 7.4 Shared & Prefix Dictionaries (Small-Chunk Remedy)
* **Trained Per-Layer `ZDICT`:** 32–112 KB dictionary trained over sampled experts in Layer $L$, pre-digested into a single in-RAM `ZSTD_DDict` to eliminate per-16KB/per-expert cold-start penalties.
* **Consensus Raw-Prefix Buffer:** Passes Layer $L$'s `consensus_scales` (or sibling `gate_proj.scales`) directly to `LZ4_decompress_safe_usingDict` / `ZSTD_decompress_usingDict` for zero-overhead back-references.

#### 7.5 Hardware-Calibrated Net Effective I/O Metric
Benchmarks live warm-cache decompression (`1` thread and `N` threads) on the host CPU and computes **Net Effective I/O Bandwidth** against a configurable storage read speed $\text{BW}_{\text{disk}}$ (e.g., `7.5 GB/s` internal NVMe):

$$\text{BW}_{\text{eff}} = \frac{S_{\text{raw}}}{\frac{S_{\text{comp}}}{\text{BW}_{\text{disk}}} + t_{\text{decomp}}}$$

Codecs are flagged as **I/O-Accelerating** ($\text{BW}_{\text{eff}} > \text{BW}_{\text{disk}}$) vs. **Capacity-Only** ($\text{BW}_{\text{eff}} \le \text{BW}_{\text{disk}}$, useful for RAM/SSD footprint reduction when CPU slack exists).

---

## 3. Diagnostic Heuristics for Codec Synthesis

`weight-xray` distills probe differentials into structured signals for the LLM proposer:

| Observed Signal | Structural Diagnosis | Recommended Codec Architecture |
| :--- | :--- | :--- |
| `huf0` high ratio (`> 3x`), `raw lz4` near `1.0x` | Skewed symbol frequencies without spatial runs | **GPU:** Fixed $k$-bit OOB LUT + sparse `(u16, u8)` escapes.<br>**CPU/SSD:** `huf0` with shared per-layer table. |
| `raw lz4` near `1.0x`, `bitshuffle + lz4` or `col_xor + lz4` jumps `> 1.5x` | Strong channel or bit-plane correlation masked by byte interleaving | Subtract 1D `col_mode[c]` or transpose bit-planes at pack time before fixed-width packing or `lz4`/`lzbitmap`. |
| `16 KB zstd` poor, `Layer Slab zstd --long` strong, `16 KB zstd + ZDICT` recovers `> 90%` | Cross-expert motif repetition across small random-access units | Pin one shared per-layer template/dictionary in L2/SRAM while preserving independent 16 KB / per-expert random access. |
| `TurboPFor` within `3%` of `zstd -19` | Tight local dynamic range with rare outlier spikes | Branchless SIMD FoR / PFOR or bimodal block bit-packing (avoids variable-length entropy tables altogether). |
| `best_simd_primitive_bpw - zstd19_bpw < 0.12 bpw` | Simple fixed-stride primitive already captures ~95%+ of empirical redundancy | **Stop adding complexity:** ship the branchless fixed-stride Metal/NEON primitive. |

---

## 4. System Architecture & CLI Specification

### 4.1 Core Systems Requirements
* **Zero-Copy `mmap` Reader:** Native multi-shard `.safetensors` (`model.safetensors.index.json`), `.gguf`, and MLX directory support. Sequential `madvise(MADV_SEQUENTIAL)` streaming with page eviction so 300+ GB checkpoints run effortlessly on a 32 GB MacBook Pro.
* **Two-Tier Execution:**
  * `--sample` (Default, `< 3s` on 300 GB): Deterministic stratified sampling (`--seed 1017`) covering Layer 0, Layer 1, depth quartiles, final layer, every projection role, and 32 experts per sampled layer.
  * `--full`: Full-checkpoint parallel sweep for exact byte totals, true global `max` tail bounds, and SHA-256 verification.
* **Equivalence-Class Grouping:** Automatically collapses tens of thousands of MoE tensors into structural equivalence groups (e.g., `layers.[0-59].mlp.experts.[0-255].{gate,up,down}_proj.scales`) so output stays compact.
* **Dual Output Renderers:**
  * `--format xray` (Default for LLM prompts): Dense, token-budgeted Markdown/ASCII digest (`<= 2,500 tokens`) modeled on `metal-xray` / `cpu-xray`.
  * `--format json`: Complete machine-readable artifact for programmatic analysis and regression tracking.
* **Packaging Parity:** Installable via `pip install -e .` and `pip install -e '.[proposals]'` (wrapping a compiled Rust/C++/C SIMD core + Metal runtime harness via Python CLI entrypoints matching `metal-xray` and `cpu-xray`).

### 4.2 CLI Subcommands

```bash
# 1. Global checkpoint byte-budget & ranked compression opportunity digest
wxray scan <checkpoint_path> [--sample | --full] [--format xray|json] [--json-output report.json]

# 2. High-compression quantization suitability (P8) & RCO target-RAM mixed-precision planner
wxray advise <checkpoint_path> [--target-ram-gb 16] [--kv-reserve-gb 2.5] [--allow-entropy-coding] [--full]

# 3. Deep statistical probe suite (P1-P8) on specific tensor equivalence groups
wxray inspect <checkpoint_path> \
  --match "layers.*.experts.*.scales" \
  --probes P1,P2,P3,P4,P5,P6,P8 \
  [--couple-weights "layers.*.experts.*.weight"] [--allow-permutations]

# 4. Multi-chunk filter x codec empirical matrix & live CPU I/O benchmark (P7)
wxray codecs <checkpoint_path> \
  --match "layers.*.experts.*.scales" \
  --chunks 4k,16k,256k,expert,layer \
  --filters raw,field_split,byte_shuffle,bitshuffle,col_xor \
  --codecs lz4,huf0,fse,turbopfor,zstd1,zstd3,zstd19 \
  --with-dict none,layer_zdict,consensus_prefix,layer_shared_table \
  --disk-bw-gbps 7.5 \
  --threads 1,4

# 5. Fast composable DSL simulator for exact byte counts, alignment slack & tail bounds
wxray sim <checkpoint_path> [candidate_pipeline.json | --spec candidate_pipeline.json] [--full] [--verify-sha256]

# 6. Direct 4-stage hardware kernel verifier for locally authored C++/NEON or Metal files
wxray verify-kernel <checkpoint_path> --match "layers.*.scales" --cpp kernel.cpp [--metal kernel.metal]

# 7. Closed-loop LLM codec + Metal/NEON unpack kernel synthesis engine (*-xray parity)
wxray optimize-engine optimizer.json --output runs/e8m0_codec_r1 [--dry-run-reference]
```

---

## 5. Fast Pipeline Simulator DSL (`weight-xray sim`)

Before compiling custom C/NEON or Metal shaders, the proposer or user can validate exact lossless byte counts and buffer bounds across all shards using composable pipeline stages:

```json
{
  "name": "e8m0_col_consensus_lut2_oob",
  "target_match": "layers.*.mlp.experts.*.{gate,up,down}_proj.scales",
  "scope": "per_expert",
  "shared_scope_context": {
    "type": "per_layer_role_col_mode",
    "max_bytes_per_layer": 768
  },
  "pipeline": [
    { "op": "sub_shared_col_mode", "wrap": "uint8" },
    {
      "op": "lut_oob",
      "index_bits": 2,
      "table_entries": 4,
      "escape_record": { "index_type": "uint16", "value_type": "uint8", "packing": "soa_aligned_16b" },
      "subtile_elements": 65536
    },
    { "op": "align_pad", "boundary_bytes": 128 }
  ],
  "constraints": {
    "max_escape_rate_p99": 0.005,
    "max_static_escape_buffer_bytes_per_expert": 8192,
    "require_bit_exact_sha256": true
  }
}
```

**Simulator Output:** Exact compressed size, effective `bpw`, metadata + alignment overhead breakdown, worst-case per-expert escape buffer high-water mark, and full-checkpoint round-trip SHA-256 parity status.

---

## 6. Token-Budgeted X-Ray Digest Format (`--format xray`)

Designed to fit cleanly inside a `max_prompt_tokens: 3500` proposer budget alongside baseline kernel code and compiler diagnostics:

```markdown
=== WEIGHT-XRAY DIGEST: Flash-1017 (48 shards, 308.70 GB, safetensors_mxfp4) ===
GROUP: layers.[0-59].mlp.experts.[0-255].{gate,up,down}_proj.scales
COUNT: 46,080 tensors | SHAPE: [7168, 64]..[2048, 224] (458,752 B each) | TOTAL: 18.12 GB (5.87%)
DTYPE: uint8 (E8M0) | PAGE_16K_SLACK: 0 B | CACHELINE_128B_SLACK: 0 B

[P1/P2 SUPPORT & BITPLANES]
Active codes/expert: p50=6, p99=9, max=11 (global span: 116..131, dead=240/256, 0xFF_NaN=0)
Plane bias P(b=1): b7=0.998 b6=0.994 b5=0.994 b4=0.994 b3=0.991 b2=0.612 b1=0.487 b0=0.504
Top plane correlation: I(b7;b6)=0.96, bits[7:3] constant across 99.1% of elements

[P3/P4/P6 ENTROPY, SPATIAL & CONSENSUS (bpw)]
Raw H0: 1.48 | -RowMode: 1.41 | -ColMode: 0.94 | -LayerConsensus2D: 0.81 | Gate==Up match: 68.1%
LUT per-expert (raw):
  k=4 (2b OOB + u16/u8 esc): eps_mean=0.028% eps_p99=0.14% max_esc=1,184 (L0.E14.gate) -> 2.007 bpw
  k=3 (2b inband sentinel):  eps_mean=1.92%  eps_p99=4.80%                             -> 2.154 bpw
LUT per-expert (after -LayerColMode):
  k=4 (2b OOB + u16/u8 esc): eps_mean=0.004% eps_p99=0.03% max_esc=219   (L0.E14.gate) -> 2.001 bpw
  k=2 (1b OOB + u16/u8 esc): eps_mean=0.410% eps_p99=1.62% max_esc=7,431 (L0.E02.down) -> 1.098 bpw

[P7 OFF-THE-SHELF BASELINES (Disk=7.5 GB/s, ExpertBundle=1.38 MB)]
1. raw + lz4 (expert):                  1.08x (7.41 bpw) | 24.1 GB/s 1T | NetIO:  7.83 GB/s
2. col_xor + lz4 + consensus_prefix:    2.41x (3.32 bpw) | 21.4 GB/s 1T | NetIO:  9.74 GB/s [FAST SSD]
3. bitshuffle + lzbitmap (16KB page):   3.12x (2.56 bpw) | 16.8 GB/s 1T | NetIO:  9.81 GB/s [MMAP WIN]
4. col_xor + huf0 + layer_table:        4.88x (1.64 bpw) |  8.9 GB/s 1T | NetIO:  7.16 GB/s
5. zstd -19 --long (layer slab):        5.76x (1.39 bpw) |  1.9 GB/s 1T | [EMPIRICAL CEILING]

[DIAGNOSIS]
* Pure symbol skew + column-channel alignment. Bits[7:3] nearly constant per expert.
* 2-bit OOB LUT hits 2.007 bpw (saves 13.57 GB) with <=1,184 escapes/expert (3.6 KB max sidecar).
* Subtracting 64-224 B/layer ColMode enables 1-bit OOB LUT at 1.098 bpw (saves 15.63 GB) if sparse fixup <= 44 GB/s.
```

---

## 7. `optimize-engine` Closed-Loop Kernel Synthesis (`*-xray` Parity)

`weight-xray optimize-engine` follows the version-2 manifest architecture established by `metal-xray` and `cpu-xray` to synthesize, verify, and benchmark production pack/unpack kernels (either **Target A: CPU ARM64 NEON sidecar unpack** or **Target B: In-RAM fused Metal decode**).

### 7.1 `optimizer.json` Manifest Schema

```json
{
  "version": 2,
  "target_backend": "metal_or_neon",
  "checkpoint": "/models/Flash-1017-MXFP4",
  "tensor_group": "layers.*.mlp.experts.*.{gate,up,down}_proj.scales",
  "baseline_kernel": "kernels/dec_moe_fp4_header.metal",
  "proposer": {
    "provider": "mlx-serve",
    "model": "Inkling-2-Mini",
    "concurrency": 8,
    "max_prompt_tokens": 3500,
    "max_tokens": 4096,
    "reasoning_effort": "low",
    "truncation_rescue_prefill": true
  },
  "objectives": {
    "must_be_bit_exact": true,
    "target_max_bpw": 2.05,
    "min_neon_unpack_gbps": 35.0,
    "max_metal_tok_s_regression_pct": 0.0
  },
  "verification_stages": [
    "compile_and_ir_xray",
    "roundtrip_parity_sampled_plus_worst_outliers",
    "try1_microbench",
    "full_shard_sha256_and_final_bench"
  ]
}
```

### 7.2 4-Stage Verification & Repair Feedback Loop
Each candidate proposed by the LLM passes through four gated stages, feeding exact diagnostics back into multi-turn repair prompts:

1. **Stage 1 — Compile & Compiler IR X-Ray:**
   * Compiles the host packer + unpacker (`clang -O3 -mcpu=native` for NEON or `xcrun metal` for `.metal`).
   * Extracts compiler diagnostics:
     * **Metal AIR X-Ray:** VGPR / SGPR occupancy, threadgroup memory bytes, stack spills, divergent branches inside the inner K-loop.
     * **CPU Assembly X-Ray:** NEON vectorization width (`tbl`, `ld1`, `ushr`, `and`), loop unroll factor, branch-miss hazards, register spills.
2. **Stage 2 — Adversarial & Sampled Bit-Exact Round-Trip:**
   * Automatically runs pack $\rightarrow$ unpack against sampled tensors **plus the exact worst-case outlier tensors identified during `scan`/`inspect`** (e.g., `layers.0.mlp.experts.14.gate_proj.scales` with max escape density, odd tail shapes, and 0-escape tensors).
   * Enforces 100% byte-for-byte / SHA-256 identity. On mismatch, reports the first differing index, expected byte, actual byte, and lane offset.
3. **Stage 3 — `Try-1 Fast` Microbenchmark:**
   * Measures warm-cache and cold-cache unpack throughput (`GB/s`, `µs/expert`) and/or fused Metal kernel bandwidth utilization against baseline.
4. **Stage 4 — `Final Fast` & Full-Checkpoint SHA-256 Gate:**
   * Verifies lossless SHA-256 parity across all shards (`15,360+` experts) and records final Pareto metrics (`effective_bpw`, `GB_saved`, `unpack_GBps`, `net_IO_GBps`, `kernel_latency_us`), saving full multi-turn trajectories for SFT/RL loop training.

---

## 8. JSON Schema Reference (`scan` + `inspect` + `codecs`)

```json
{
  "schema_version": "1.0.0",
  "checkpoint": {
    "path": "/models/Flash-1017-MXFP4",
    "container": "safetensors",
    "shards": 48,
    "total_bytes": 308700774400,
    "alignment_waste": {
      "cacheline_128b_bytes": 1474560,
      "page_16k_bytes": 193273528
    }
  },
  "equivalence_groups": [
    {
      "pattern": "layers.[0-59].mlp.experts.[0-255].{gate,up,down}_proj.scales",
      "role": "quant_scale",
      "coupled_weight_pattern": "layers.[0-59].mlp.experts.[0-255].{gate,up,down}_proj.weight",
      "dtype": "e8m0_u8",
      "tensor_count": 46080,
      "total_bytes": 18119393280,
      "pct_checkpoint_bytes": 5.87,
      "probes": {
        "p1_bitplanes": {
          "plane_one_prob": [0.504, 0.487, 0.612, 0.991, 0.994, 0.994, 0.994, 0.998],
          "constant_msb_prefix_bits": 5,
          "constant_msb_coverage": 0.991
        },
        "p2_support": {
          "global_min": 116,
          "global_max": 131,
          "dead_codepoints_global": 240,
          "nan_0xff_count": 0,
          "active_per_tensor_p50": 6,
          "active_per_tensor_p99": 9,
          "active_per_tensor_max": 11
        },
        "p3_lut_curves": {
          "scope": "per_tensor",
          "oob_2bit_k4": {
            "escape_rate_mean": 0.00028,
            "escape_rate_p99": 0.0014,
            "max_escapes_elements": 1184,
            "worst_tensor": "layers.0.mlp.experts.14.gate_proj.scales",
            "effective_bpw": 2.007
          }
        },
        "p4_p6_spatial_consensus": {
          "raw_h0_bpw": 1.48,
          "sub_row_mode_h0_bpw": 1.41,
          "sub_col_mode_h0_bpw": 0.94,
          "sub_layer_consensus_2d_h0_bpw": 0.81,
          "sibling_exact_match_rate": 0.681
        },
        "p5_coupled_weights": {
          "weight_dtype": "fp4_e2m1",
          "dead_weight_codes": ["0x8"],
          "blocks_max_bin_le_3_pct": 34.2,
          "bimodal_block_est_savings_bpw": 0.31
        },
        "p7_codec_pareto": [
          {
            "chunk": "16384",
            "filter": "bitshuffle",
            "codec": "lzbitmap",
            "dict": "none",
            "ratio": 3.12,
            "effective_bpw": 2.56,
            "decomp_1t_gbps": 16.8,
            "net_io_at_7p5_gbps": 9.81
          },
          {
            "chunk": "expert_bundle",
            "filter": "col_xor",
            "codec": "huf0",
            "dict": "layer_shared_table",
            "ratio": 4.88,
            "effective_bpw": 1.64,
            "decomp_1t_gbps": 8.9,
            "net_io_at_7p5_gbps": 7.16
          }
        ]
      }
    }
  ]
}
```

---

## 9. Recommended Implementation Roadmap

1. **Phase 1 — Core `mmap` + Probes `P1`–`P4` & `P7` (`scan`, `inspect`, `codecs`):**
   * Zero-copy `.safetensors` shard reader + equivalence-class grouper.
   * SIMD histograms, LUT escape curves with worst-case outlier tracking, axis-mode residuals, and bindings for `lz4`, `zstd` (with `ZDICT` + prefix), `bitshuffle`, and macOS `libcompression` (`LZBITMAP` / `LZFSE`).
   * Emit both `--format xray` (`<= 3,500` token digest) and `--format json`.
2. **Phase 2 — Cross-Expert & Weight-Given-Scale Coupling (`P5`–`P6`) + `sim` DSL:**
   * Coupled `(weight, scale)` QuantGroup analysis for bimodal 4-bit block opportunities and MoE layer consensus templates.
   * Deterministic `sim` pipeline executor for sub-minute iteration on framing, alignment padding, and static escape buffer bounds.
3. **Phase 3 — `optimize-engine` Integration (`*-xray` Loop):**
   * Port the `optimizer.json` runner, `mlx-serve` proposer client, truncation-rescue prefill, ARM64 assembly / Metal AIR X-Ray extractors, and 4-stage verification harness.