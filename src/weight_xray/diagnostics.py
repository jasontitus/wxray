"""Section 3 Diagnostic Heuristics Engine for Codec & Kernel Architecture Synthesis."""

from __future__ import annotations

from typing import Any

from weight_xray.catalog import dtype_physical_bits


def synthesize_group_diagnosis(
    group_total_bytes: int,
    logical_dtype: str,
    probes: dict[str, Any],
) -> list[str]:
    """Distills P1-P7 differentials into concise, actionable architecture bullets."""
    bullets: list[str] = []

    p1 = probes.get("p1_bitplanes") or {}
    p2 = probes.get("p2_support") or {}
    p3 = probes.get("p3_lut_curves") or {}
    p4 = probes.get("p4_spatial") or {}
    p5 = probes.get("p5_coupled_weights") or {}
    p6 = probes.get("p6_consensus") or {}
    p7 = probes.get("p7_codec_all") or probes.get("p7_codec_pareto") or []

    bit_w = int(p1.get("physical_bit_width") or p3.get("physical_bit_width") or round(dtype_physical_bits(logical_dtype)))
    raw_h0 = float(p3.get("estimated_h0_bpw", p3.get("global_h0_bpw", bit_w)))
    p4_raw_h0 = float(p4.get("raw_h0_bpw", raw_h0))
    sub_col_h0 = float(p4.get("sub_col_mode_h0_bpw", p4_raw_h0))
    p4_col_gain = max(0.0, p4_raw_h0 - sub_col_h0)

    p6_col_gain = 0.0
    best_post_col_h0 = sub_col_h0
    if p6.get("has_moe_consensus"):
        p6_raw_h0 = float(p6.get("raw_h0_bpw", p4_raw_h0))
        cons_col_h0 = float(p6.get("sub_layer_col_mode_h0_bpw", p6_raw_h0))
        p6_col_gain = max(0.0, p6_raw_h0 - cons_col_h0)
        best_post_col_h0 = min(sub_col_h0, cons_col_h0)

    # 1. Bit-plane prefix & channel structure bullet
    const_bits = int(p1.get("constant_msb_prefix_bits", 0) or 0)
    const_cov = float(p1.get("constant_msb_coverage", 0.0) or 0.0)
    col_gain = max(p4_col_gain, p6_col_gain)
    if const_bits >= 2 and col_gain > 0.15:
        bullets.append(
            f"Symbol skew + column-channel alignment: top {const_bits} MSBs constant across "
            f"{const_cov * 100.0:.1f}% of elements; subtracting ColMode drops H0 from {raw_h0:.2f} -> {best_post_col_h0:.2f} bpw."
        )
    elif const_bits >= 2:
        bullets.append(
            f"Concentrated active support ({p2.get('active_per_tensor_p99', '?')}/{p2.get('symbol_space', 256)} codes p99): "
            f"top {const_bits} MSBs constant across {const_cov * 100.0:.1f}% of elements."
        )
    elif col_gain > 0.20:
        bullets.append(
            f"Strong column-channel stripe correlation: subtracting 1D ColMode reduces H0 by {col_gain:.2f} bpw "
            f"({p4_raw_h0:.2f} -> {best_post_col_h0:.2f} bpw)."
        )

    # 2. Best fixed-stride LUT + escape sidecar bullet (for <= 8-bit streams where (u16, u8) OOB LUT applies directly)
    oob_curves = p3.get("oob_curves") or []
    best_oob_2b = next((c for c in oob_curves if c.get("k_entries") == 4), None)
    best_simd_bpw = float(bit_w)
    if bit_w <= 8 and best_oob_2b and float(best_oob_2b.get("effective_bpw", bit_w)) < bit_w * 0.75:
        bpw = float(best_oob_2b["effective_bpw"])
        best_simd_bpw = min(best_simd_bpw, bpw)
        saved_gb = (group_total_bytes * (1.0 - bpw / bit_w)) / 1e9
        max_esc = int(best_oob_2b.get("max_escapes_elements", 0))
        sidecar_kb = (max_esc * 3) / 1024.0
        bullets.append(
            f"2-bit OOB LUT hits {bpw:.3f} bpw (saves {saved_gb:.2f} GB) with <={max_esc:,} escapes/tensor "
            f"({sidecar_kb:.1f} KB max static sidecar on {best_oob_2b.get('worst_tensor', 'n/a')})."
        )

    if p6.get("has_moe_consensus"):
        post_k2 = p6.get("after_col_mode_oob_k2") or {}
        if post_k2 and float(post_k2.get("effective_bpw", bit_w)) < best_simd_bpw - 0.25:
            bpw1 = float(post_k2["effective_bpw"])
            best_simd_bpw = min(best_simd_bpw, bpw1)
            saved_gb1 = (group_total_bytes * (1.0 - bpw1 / bit_w)) / 1e9
            max_esc1 = int(post_k2.get("max_escapes_elements", 0))
            bullets.append(
                f"Subtracting per-layer ColMode enables 1-bit OOB LUT at {bpw1:.3f} bpw "
                f"(saves {saved_gb1:.2f} GB, max_esc={max_esc1:,})."
            )

    # 3. P5 Coupled FP4 bimodal, 2-bit ternary trit_pack5 & dead-codepoint diagnosis
    max_act_2b = int(p2.get("active_per_tensor_max") or p2.get("active_codepoints_global", 4)) if p2 else 4
    if logical_dtype in ("uint2", "gguf_tq2_0") and p2 and max_act_2b <= 3:
        w_share = (64.0 / 66.0) if logical_dtype == "gguf_tq2_0" else 1.0
        saved_trit_gb = (group_total_bytes * w_share * 0.20) / 1e9
        best_simd_bpw = min(best_simd_bpw, 1.60)
        bullets.append(
            f"Ternary-in-2bit container detected ({max_act_2b}/4 active codes/tensor): "
            f"5-trits-per-byte base-243 packing (trit_pack5) cuts 2.00 -> 1.60 bpw (-{w_share * 20.0:.1f}%, saves {saved_trit_gb:.2f} GB losslessly)."
        )
    elif p5 and bit_w == 4:
        dead_w = p5.get("dead_weight_codes") or []
        bimodal_sav = float(p5.get("bimodal_est_savings_bpw", 0.0) or 0.0)
        crushed_pct = float(p5.get("blocks_max_bin_le_3_pct", 0.0) or 0.0)
        if bimodal_sav > 0.08 or "0x8" in dead_w:
            dead_note = "Free in-band -0.0 (0x8) nibble sentinel unused. " if "0x8" in dead_w else ""
            saved_w_gb = (group_total_bytes * (bimodal_sav / 4.0)) / 1e9
            best_simd_bpw = min(best_simd_bpw, float(p5.get("bimodal_effective_bpw", 4.0)))
            bullets.append(
                f"{dead_note}{crushed_pct:.1f}% of 32-elem blocks have 0 top-half weights; "
                f"bimodal 3b/4b block coding saves {bimodal_sav:.2f} bpw ({saved_w_gb:.2f} GB)."
            )
    if p5 and p5.get("permutation_evaluated") and float(p5.get("permuted_col_delta_savings_bpw", 0.0)) >= 0.08:
        bullets.append(
            f"Algebraic channel permutation gain: sorting scale columns drops row-delta H0 by "
            f"{float(p5['permuted_col_delta_savings_bpw']):.2f} bpw at zero runtime cost."
        )

    p8 = probes.get("p8_quant_advisor") or {}
    if p8.get("non_finite_count"):
        bullets.append(f"Found {p8['non_finite_count']:,} non-finite sampled weights. Use lossless storage only.")
    elif p8.get("is_floating_point") and not p8.get("rtn_sqnr_db"):
        bullets.append(p8["rationale"])
    elif p8 and p8.get("is_floating_point"):
        bullets.append(
            f"Quant Advisor [{p8.get('recommended_method')}]: mu={p8.get('mu_raw_mean', 0.0):.1f}->{p8.get('mu_wht64_mean', 0.0):.1f} (WHT64), "
            f"kurt={p8.get('kurtosis_raw_mean', 0.0):.2f}->{p8.get('kurtosis_wht64_mean', 0.0):.2f}, "
            f"stable_rank={p8.get('stable_rank', 0.0):.1f} (top32={p8.get('svd_top32_energy_pct', 0.0):.1f}%), "
            f"2b-SQNR RTN/AWQ/GSQ/STQ={p8.get('sqnr2_rtn_db', 0.0):.1f}/{p8.get('sqnr2_awq_db', 0.0):.1f}/"
            f"{p8.get('sqnr2_gsq_db', 0.0):.1f}/{p8.get('sqnr2_stq_db', 0.0):.1f} dB."
        )

    low = p2.get("constant_low_bytes", p1.get("constant_low_bytes", []))
    if low:
        complete = probes.get("coverage", {}).get("statistics_bytes") == group_total_bytes
        scope = "All values" if complete else "Sampled values"
        remaining_bits = max(8, bit_w - 8 * len(low))
        method = "BF16" if (logical_dtype == "fp32" and low == [0, 0]) else f"{remaining_bits}-bit storage plus the constant"
        note = "" if complete else " Verify the entire group before narrowing."
        bullets.append(f"{scope} have constant low bytes {low} and can use {method} losslessly.{note}")
    rates = p1.get("exponent_lut_bpw", [])
    if rates and min(rates) < p1["physical_bit_width"] - 8 * len(low):
        bits = 3 + rates.index(min(rates))
        bullets.append(
            f"{logical_dtype.upper()} exponent split with a {bits}-bit OOB LUT estimates "
            f"{min(rates):.2f} bpw including aligned escapes."
        )

    # 4. Section 3 P7 Codec Tomography Differential Heuristics
    if p7:
        raw_lz4 = next((r for r in p7 if r["filter"] == "raw" and r["codec"] == "lz4" and r["dict"] == "none"), None)
        best_filt_lz4 = max(
            (r for r in p7 if r["filter"] != "raw" and r["codec"] in ("lz4", "lzbitmap")),
            key=lambda r: float(r["ratio"]),
            default=None,
        )
        best_huf = max((r for r in p7 if r["codec"] == "huf0"), key=lambda r: float(r["ratio"]), default=None)
        best_pfor = max((r for r in p7 if r["codec"] == "turbopfor"), key=lambda r: float(r["ratio"]), default=None)
        best_zstd19 = max(
            (r for r in p7 if str(r["codec"]).startswith("zstd19") or str(r["codec"]) == "zstd_long27"),
            key=lambda r: float(r["ratio"]),
            default=None,
        )
        zstd_16k_nodict = next(
            (r for r in p7 if r["chunk"] in ("16k", "16384") and r["codec"] == "zstd3" and r["dict"] == "none"),
            None,
        )
        zstd_16k_zdict = next(
            (r for r in p7 if r["chunk"] in ("16k", "16384") and r["codec"] == "zstd3" and r["dict"] == "layer_zdict"),
            None,
        )

        raw_lz4_r = float(raw_lz4["ratio"]) if raw_lz4 else 1.0
        if best_huf and float(best_huf["ratio"]) > 3.0 and raw_lz4_r < 1.2:
            bullets.append(
                f"Heuristic [HUF0>>LZ4]: huf0 ({best_huf['ratio']:.2f}x) >> raw lz4 ({raw_lz4_r:.2f}x) -> "
                f"skewed 0th-order frequencies without spatial runs; prefer fixed k-bit OOB LUT (GPU) or shared-table huf0 (CPU)."
            )
        if best_filt_lz4 and raw_lz4_r < 1.2 and float(best_filt_lz4["ratio"]) > 1.5 * raw_lz4_r:
            bullets.append(
                f"Heuristic [FILTER+LZ]: {best_filt_lz4['filter']}+{best_filt_lz4['codec']} jumps to "
                f"{best_filt_lz4['ratio']:.2f}x ({best_filt_lz4['net_io_1t_gbps']:.2f} GB/s NetIO) -> "
                f"pre-transpose bit/byte planes or XOR column modes at pack time."
            )
        if zstd_16k_nodict and zstd_16k_zdict and best_zstd19:
            ceil_gain = max(1e-6, float(best_zstd19["ratio"]) - float(zstd_16k_nodict["ratio"]))
            rec = (float(zstd_16k_zdict["ratio"]) - float(zstd_16k_nodict["ratio"])) / ceil_gain
            if rec >= 0.85 and float(zstd_16k_zdict["ratio"]) > float(zstd_16k_nodict["ratio"]) * 1.15:
                bullets.append(
                    f"Heuristic [ZDICT RECOVERY]: 16KB zstd+layer_zdict recovers {rec * 100.0:.0f}% of layer-slab ceiling "
                    f"while preserving independent 16KB random access."
                )
        if best_pfor and best_zstd19:
            if abs(float(best_pfor["ratio"]) - float(best_zstd19["ratio"])) / max(1e-6, float(best_zstd19["ratio"])) <= 0.03:
                bullets.append(
                    "Heuristic [PFOR~=ZSTD19]: SIMD PFOR is within 3% of zstd-19 -> "
                    "use branchless FoR/PFOR bit-packing and skip entropy tables."
                )
        if best_zstd19:
            z19_bpw = float(best_zstd19["effective_bpw"])
            if best_simd_bpw < bit_w and (best_simd_bpw - z19_bpw) < 0.12:
                bullets.append(
                    f"Stop Rule [SIMD WITHIN 0.12 BPW OF CEILING]: branchless primitive ({best_simd_bpw:.3f} bpw) "
                    f"is within {max(0.0, best_simd_bpw - z19_bpw):.3f} bpw of zstd-19 ({z19_bpw:.3f} bpw) -> "
                    f"ship fixed-stride Metal/NEON primitive without extra complexity."
                )

    anomalies = p6.get("anomaly_layers") or []
    if anomalies:
        shown = ", ".join(str(x) for x in anomalies[:6])
        bullets.append(f"Outlier depth warning: layers [{shown}] deviate from median trajectory; guard with raw fallback bit.")

    if not bullets and p3:
        bullets.append(f"Estimated H0 is {raw_h0:.2f}/{bit_w} bpw for {logical_dtype}.")
    if not bullets:
        bullets.append("The selected probes did not identify a specific compression strategy.")
    return bullets
