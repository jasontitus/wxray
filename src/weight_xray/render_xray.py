"""Token-budgeted X-Ray Digest Formatter (--format xray, <= 2,500 tokens)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from weight_xray.catalog import CheckpointCatalog, EquivalenceGroup
from weight_xray.runner import compute_checkpoint_ram_rollup, compute_group_footprint_estimates

_KNOWN_SHORT_ROLES = {"w1", "w2", "w3", "fc1", "fc2", "qkv", "wq", "wk", "wv", "wo"}
_TOKENIZER_CACHE: dict[str, Any] = {}


def _load_fast_tokenizer(tokenizer_path: str | Path) -> Any:
    p = Path(tokenizer_path).expanduser()
    tok_file = (p / "tokenizer.json") if p.is_dir() else p
    key = str(tok_file.resolve())
    cached = _TOKENIZER_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ValueError(
            "Fast tokenizer loading requires 'tokenizers'. Install optional extras with: pip install 'wxray[proposals]'"
        ) from exc

    tk = Tokenizer.from_file(key)
    if callable(getattr(tk, "no_truncation", None)):
        tk.no_truncation()
    elif getattr(tk, "truncation", None) is not None:
        try:
            tk.truncation = None
        except AttributeError:
            pass
    if callable(getattr(tk, "no_padding", None)):
        tk.no_padding()
    elif getattr(tk, "padding", None) is not None:
        try:
            tk.padding = None
        except AttributeError:
            pass
    runner = tk.compile() if callable(getattr(tk, "compile", None)) else tk
    _TOKENIZER_CACHE[key] = runner
    return runner


def estimate_token_count(text: str, tokenizer_path: str | Path | None = None) -> int:
    """Exact token count when non-empty `tokenizer_path` (`tokenizer.json` or model pack) is given,
    else conservative offline estimator for dense numeric/symbol ASCII digests."""
    if not text:
        return 1
    if tokenizer_path is not None and str(tokenizer_path).strip():
        runner = _load_fast_tokenizer(tokenizer_path)
        return max(1, len(runner.encode(text, add_special_tokens=False).ids))
    return max(1, int(len(text) / 3.2))


def truncate_text_to_tokens(
    text: str,
    max_tokens: int,
    tokenizer_path: str | Path | None = None,
) -> str:
    """Truncate `text` to at most `max_tokens` using the exact pack tokenizer when provided."""
    if max_tokens <= 0 or not text:
        return ""
    if tokenizer_path is not None and str(tokenizer_path).strip():
        runner = _load_fast_tokenizer(tokenizer_path)
        ids = runner.encode(text, add_special_tokens=False).ids
        if len(ids) <= max_tokens:
            return text
        if hasattr(runner, "decode"):
            return str(runner.decode(list(ids[:max_tokens]), skip_special_tokens=False))
    # Conservative 2.2 chars/token bound for dense C++/Metal symbols when offline
    return text[: int(max_tokens * 2.2)]


def _fmt_bytes(num_bytes: int) -> str:
    if num_bytes >= 1_000_000_000:
        return f"{num_bytes / 1e9:.2f} GB"
    if num_bytes >= 1_000_000:
        return f"{num_bytes / 1e6:.2f} MB"
    if num_bytes >= 1_000:
        return f"{num_bytes / 1e3:.1f} KB"
    return f"{num_bytes} B"


def _short_tensor_id(name: str) -> str:
    """Abbreviates tensor names while ALWAYS preserving layer, expert, and projection role IDs."""
    if not name:
        return "n/a"
    parts = name.split(".")
    layer_s = ""
    exp_s = ""
    role_s = ""
    for i, p in enumerate(parts):
        if p in ("layers", "blk", "h", "blocks") and i + 1 < len(parts) and parts[i + 1].isdigit():
            layer_s = f"L{parts[i + 1]}"
        elif p == "experts" and i + 1 < len(parts) and parts[i + 1].isdigit():
            exp_s = f"E{parts[i + 1]}"
        elif p.endswith("_proj"):
            role_s = p[: -len("_proj")]
        elif p in _KNOWN_SHORT_ROLES:
            role_s = p
    if not role_s and len(parts) >= 2:
        role_s = parts[-2]
    tags = [x for x in (layer_s, exp_s, role_s) if x]
    if tags:
        return ".".join(tags)
    return name if len(name) <= 32 else (name[:14] + ".." + name[-16:])


def _select_canonical_p7_rows(rows: list[dict[str, Any]], max_rows: int = 5) -> list[dict[str, Any]]:
    if not rows:
        return []
    chosen: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str, str]] = set()

    def add_row(r: dict[str, Any] | None) -> None:
        if not r:
            return
        k = (r["chunk"], r["filter"], r["codec"], r["dict"])
        if k not in seen_keys:
            seen_keys.add(k)
            chosen.append(r)

    # 1. Raw + lz4 anchor
    raw_lz4 = next((r for r in rows if r["filter"] == "raw" and r["codec"] == "lz4" and r["dict"] == "none"), None)
    add_row(raw_lz4)

    # 2. Best 1T Net I/O accelerator
    add_row(max(rows, key=lambda r: float(r["net_io_1t_gbps"]), default=None))

    # 3. Best nT Net I/O or 16KB mmap page candidate
    page_rows = [r for r in rows if r["chunk"] in ("16k", "16384", "4k")]
    if page_rows:
        add_row(max(page_rows, key=lambda r: float(r.get("net_io_nt_gbps", r["net_io_1t_gbps"]))))

    # 4. Best pure entropy / PFOR candidate (huf0 / turbopfor / fse)
    ent_rows = [r for r in rows if r["codec"] in ("huf0", "turbopfor", "fse")]
    if ent_rows:
        add_row(max(ent_rows, key=lambda r: float(r["ratio"])))

    # 5. Highest empirical compression ceiling (zstd19 / zstd_long27 / max ratio)
    add_row(max(rows, key=lambda r: float(r["ratio"])))

    for r in rows:
        if len(chosen) >= max_rows:
            break
        if r.get("is_pareto"):
            add_row(r)

    return chosen[:max_rows]


def format_coverage(coverage: dict[str, Any], total: int) -> str:
    parts = []
    for key, label, layer_key in (
        ("statistics_bytes", "P1–3", "sampled_layers"),
        ("p7_bytes", "P7 fast", "p7_layers"),
        ("p7_best_bytes", "P7 best ratio", "p7_best_layers"),
        ("p8_bytes", "P8", "p8_layers"),
    ):
        if not coverage.get(key):
            continue
        layers = coverage.get(layer_key, [])
        if key == "p7_best_bytes" and coverage[key] == coverage.get("p7_bytes") and layers == coverage.get("p7_layers"):
            continue
        scope = ""
        if layers:
            contiguous = len(layers) == layers[-1] - layers[0] + 1
            scope = f" layers {layers[0]}–{layers[-1]}" if contiguous and len(layers) > 2 else f" layers {layers}"
        parts.append(f"{label} {coverage[key]:,}/{total:,} B{scope}")
        if key == "p8_bytes":
            parts[-1] += f" ({coverage['p8_elements']:,} elements)"
    return "COVERAGE: " + " | ".join(parts) if parts else ""


def render_group_xray_block(
    grp: EquivalenceGroup,
    total_ckpt_bytes: int,
    probes: dict[str, Any],
    diagnosis: list[str],
    disk_bw_gbps: float = 7.5,
    compact: bool = False,
) -> str:
    lines: list[str] = []
    pct = 100.0 * grp.total_bytes / max(1, total_ckpt_bytes)
    each_b = grp.tensors[0].byte_length if grp.tensors else 0
    fp = probes.get("_footprint") or compute_group_footprint_estimates(grp, probes)
    probes["_footprint"] = fp

    grp_before = int(fp["before_bytes"])
    grp_after = min(int(fp["simd_after_bytes"]), int(fp["fast_codec_after_bytes"]))
    grp_saved = max(0, grp_before - grp_after)
    grp_ratio = grp_before / max(1, grp_after)
    ckpt_after_this = max(0, total_ckpt_bytes - grp_saved)
    ckpt_drop_pct = 100.0 * grp_saved / max(1, total_ckpt_bytes)
    best_mech = (
        fp["simd_mechanism"]
        if int(fp["simd_after_bytes"]) <= int(fp["fast_codec_after_bytes"])
        else fp["fast_codec_mechanism"]
    )

    lines.append(f"GROUP: {grp.pattern}")
    coverage = format_coverage(probes.get("coverage", {}), grp.total_bytes)
    if coverage:
        lines.append(coverage)
    lines.append(
        f"COUNT: {grp.tensor_count:,} tensors | SHAPE: {grp.shape_summary} ({each_b:,} B each) | "
        f"SHARE: {_fmt_bytes(grp.total_bytes)} ({pct:.2f}% of model)"
    )
    lines.append(
        f"SIZE (BEFORE -> AFTER): {_fmt_bytes(grp_before)} -> {_fmt_bytes(grp_after)} "
        f"(saves {_fmt_bytes(grp_saved)}, {grp_ratio:.2f}x via {best_mech}) | "
        f"WHOLE-MODEL RAM: {_fmt_bytes(total_ckpt_bytes)} -> {_fmt_bytes(ckpt_after_this)} (-{ckpt_drop_pct:.2f}%)"
    )
    lines.append(
        f"DTYPE: {grp.logical_dtype} | PAGE_16K_SLACK: {_fmt_bytes(grp.page_16k_slack_bytes)} | "
        f"CACHELINE_128B_SLACK: {_fmt_bytes(grp.cacheline_slack_bytes)}"
    )

    p1 = probes.get("p1_bitplanes")
    p2 = probes.get("p2_support")
    if p1 and p2:
        lines.append("")
        lines.append("[P1/P2 SUPPORT & BITPLANES]")
        lines.append(
            f"Active codes/tensor: p50={p2['active_per_tensor_p50']}, p99={p2['active_per_tensor_p99']}, "
            f"max={p2['active_per_tensor_max']} (global span: {p2['global_min']}..{p2['global_max']}, "
            f"dead={p2['dead_codepoints_global']}/{p2['symbol_space']}, "
            f"neg0={p2['neg_zero_count']}, NaN={p2['nan_count']})"
        )
        probs = p1["plane_one_prob"]
        bw = len(probs)
        step = 2 if bw > 8 and compact else 1
        p_tokens = [f"b{b}={probs[b]:.3f}" for b in range(bw - 1, -1, -step)]
        lines.append("Plane bias P(b=1): " + " ".join(p_tokens[:10]))
        const_b = int(p1["constant_msb_prefix_bits"])
        const_cov = float(p1["constant_msb_coverage"]) * 100.0
        mi_str = f"I(b{p1['top_mi_bit_a']};b{p1['top_mi_bit_b']})={p1['top_mi_bits']:.2f}"
        if const_b > 0:
            lines.append(
                f"Top plane correlation: {mi_str}, top {const_b} MSBs constant across {const_cov:.1f}% of elements"
            )
        else:
            lines.append(
                f"Top plane correlation: {mi_str} | Field H0: sign={p1['sign_entropy_bits']:.2f}b "
                f"exp={p1['exponent_entropy_bits']:.2f}b mant={p1['mantissa_entropy_bits']:.2f}b"
            )

    p3 = probes.get("p3_lut_curves")
    p4 = probes.get("p4_spatial")
    p6 = probes.get("p6_consensus")
    if p3 or p4 or p6:
        lines.append("")
        lines.append("[P3/P4/P6 ENTROPY, SPATIAL & CONSENSUS (bpw)]")
        h_parts: list[str] = []
        if p3:
            if p3["physical_bit_width"] > p3["histogram_bit_width"]:
                h_parts.append(f"Estimated H0 (high half + low planes) {p3['estimated_h0_bpw']:.2f}")
            else:
                h_parts.append(f"Raw H0: {p3['global_h0_bpw']:.2f}")
        if p4:
            h_parts.append(f"-RowMode: {p4['sub_row_mode_h0_bpw']:.2f}")
            h_parts.append(f"-ColMode: {p4['sub_col_mode_h0_bpw']:.2f}")
        if p6 and p6.get("has_moe_consensus"):
            h_parts.append(f"-LayerColMode: {p6['sub_layer_col_mode_h0_bpw']:.2f}")
            h_parts.append(f"-LayerConsensus2D: {p6['sub_layer_consensus_2d_h0_bpw']:.2f}")
        if p6 and p6.get("has_sibling_coupling"):
            h_parts.append(f"SiblingMatch: {p6['sibling_exact_match_rate'] * 100.0:.1f}%")
        if p6 and p6.get("anomaly_layers"):
            anom_s = ",".join(str(x) for x in p6["anomaly_layers"][:6])
            h_parts.append(f"ANOMALY_LAYERS: [{anom_s}]")
        lines.append(" | ".join(h_parts))

        if p3 and not compact:
            oob_k4 = next((c for c in p3.get("oob_curves", []) if c["k_entries"] == 4), None)
            inb_k3 = next((c for c in p3.get("inband_curves", []) if c["k_entries"] == 3), None)
            if oob_k4 or inb_k3:
                lines.append("LUT per-tensor (raw):")
                if oob_k4:
                    lines.append(
                        f"  k=4 (2b OOB + u16/u8 esc): eps_mean={oob_k4['escape_rate_mean'] * 100.0:.3f}% "
                        f"eps_p99={oob_k4['escape_rate_p99'] * 100.0:.2f}% "
                        f"max_esc={oob_k4['max_escapes_elements']:,} ({_short_tensor_id(oob_k4['worst_tensor'])}) "
                        f"-> {oob_k4['effective_bpw']:.3f} bpw"
                    )
                if inb_k3:
                    lines.append(
                        f"  k=3 (2b inband sentinel):  eps_mean={inb_k3['escape_rate_mean'] * 100.0:.2f}% "
                        f"eps_p99={inb_k3['escape_rate_p99'] * 100.0:.2f}% -> {inb_k3['effective_bpw']:.3f} bpw"
                    )

        if p6 and p6.get("has_moe_consensus") and not compact:
            ck4 = p6.get("after_col_mode_oob_k4")
            ck2 = p6.get("after_col_mode_oob_k2")
            if ck4 and ck2:
                lines.append("LUT per-expert (after -LayerColMode):")
                lines.append(
                    f"  k=4 (2b OOB + u16/u8 esc): eps_mean={ck4['escape_rate_mean'] * 100.0:.3f}% "
                    f"eps_p99={ck4['escape_rate_p99'] * 100.0:.2f}% "
                    f"max_esc={ck4['max_escapes_elements']:,} ({_short_tensor_id(ck4['worst_tensor'])}) "
                    f"-> {ck4['effective_bpw']:.3f} bpw"
                )
                lines.append(
                    f"  k=2 (1b OOB + u16/u8 esc): eps_mean={ck2['escape_rate_mean'] * 100.0:.3f}% "
                    f"eps_p99={ck2['escape_rate_p99'] * 100.0:.2f}% "
                    f"max_esc={ck2['max_escapes_elements']:,} ({_short_tensor_id(ck2['worst_tensor'])}) "
                    f"-> {ck2['effective_bpw']:.3f} bpw"
                )

    p5 = probes.get("p5_coupled_weights")
    if p5:
        lines.append("")
        lines.append("[P5 INTRA-BLOCK & SCALE-COUPLED WEIGHTS]")
        dead_s = ",".join(p5["dead_weight_codes"][:4]) if p5["dead_weight_codes"] else "none"
        lines.append(
            f"Block{p5['block_size']} active codes: mean={p5['active_symbols_per_block_mean']:.1f} "
            f"p95={p5['active_symbols_per_block_p95']} | Dead codes: {dead_s} | "
            f"Crushed(0 top-bin): {p5['blocks_max_bin_le_3_pct']:.1f}% | <=2 top-outliers: {p5['blocks_top_outliers_le_2_pct']:.1f}%"
        )
        lines.append(
            f"Bimodal 3b/4b coding: {p5['bimodal_effective_bpw']:.3f} bpw (saves {p5['bimodal_est_savings_bpw']:.3f} bpw) | "
            f"H(W|S)={p5['h_weight_given_scale_bpw']:.2f} | 2B-Tuple H={p5['joint_2byte_h_bpw']:.2f} | "
            f"Zero={p5['zero_density'] * 100.0:.1f}% (2:4={p5['sparsity_2_4_rate'] * 100.0:.1f}%)"
        )

    p7_all = probes.get("p7_codec_all") or probes.get("p7_codec_pareto") or []
    if p7_all:
        lines.append("")
        nt_val = int(p7_all[0].get("multi_threads", 4) or 4)
        lines.append(f"[P7 OFF-THE-SHELF BASELINES (Disk={disk_bw_gbps:.1f} GB/s, 1T/{nt_val}T)]")
        picked = _select_canonical_p7_rows(p7_all, max_rows=3 if compact else 5)
        max_ratio_row = max(p7_all, key=lambda r: float(r["ratio"]))
        max_netio_row = max(p7_all, key=lambda r: float(r["net_io_1t_gbps"]))
        for idx, r in enumerate(picked, start=1):
            dict_sfx = "" if r["dict"] == "none" else f" + {r['dict']}"
            label = f"{r['filter']} + {r['codec']}{dict_sfx} ({r['chunk']})"
            net_1t = float(r["net_io_1t_gbps"])
            net_nt = float(r.get("net_io_nt_gbps", net_1t))
            dec_1t = float(r["decomp_1t_gbps"])
            dec_nt = float(r.get("decomp_nt_gbps", dec_1t))

            tag = ""
            if r is max_netio_row and r["io_accelerating"]:
                tag = " [MMAP WIN]" if r["chunk"] in ("16k", "16384", "4k") else " [FAST SSD]"
            elif r is max_ratio_row:
                tag = " [EMPIRICAL CEILING]"
            elif r["io_accelerating"]:
                tag = " [IO+ 1T]"
            elif r.get("io_accelerating_nt", net_nt > disk_bw_gbps and float(r["ratio"]) > 1.05):
                tag = f" [IO+ {nt_val}T]"

            lines.append(
                f"{idx}. {label:<38} {r['ratio']:5.2f}x ({r['effective_bpw']:4.2f} bpw) | "
                f"{dec_1t:4.1f}/{dec_nt:4.1f} GB/s | NetIO: {net_1t:4.2f}/{net_nt:4.2f} GB/s{tag}"
            )

    p8 = probes.get("p8_quant_advisor")
    if p8 and p8.get("is_floating_point") and not p8.get("rtn_sqnr_db"):
        lines.append(f"\n[P8] {p8['recommended_method']}. {p8['rationale']}")
    elif p8 and p8.get("is_floating_point"):
        lines.append("")
        lines.append("[P8 QUANTIZATION SUITABILITY & RCO SENSITIVITY]")
        lines.append(
            f"Incoherence mu: raw={p8['mu_raw_mean']:.2f} (max={p8['mu_raw_max']:.2f}) -> WHT64={p8['mu_wht64_mean']:.2f} "
            f"({p8['hadamard_incoherence_gain']:.2f}x) | Kurtosis: raw={p8['kurtosis_raw_mean']:.2f} -> WHT64={p8['kurtosis_wht64_mean']:.2f}"
        )
        lines.append(
            f"Channel spread: col_CV={p8['col_norm_cv']:.3f} (max/med={p8['col_max_over_median']:.2f}x) "
            f"row_CV={p8['row_norm_cv']:.3f} | SVD: stable_rank={p8['stable_rank']:.1f}, top32={p8['svd_top32_energy_pct']:.1f}%"
        )
        lines.append(
            f"2-bit SQNR (dB): RTN={p8['sqnr2_rtn_db']:.2f} | AWQ={p8['sqnr2_awq_db']:.2f} | "
            f"GSQ={p8['sqnr2_gsq_db']:.2f} | STQ(WHT)={p8['sqnr2_stq_db']:.2f} | SVD32+GSQ={p8['sqnr2_svd32_db']:.2f} "
            f"-> REC: {p8['recommended_method']}"
        )

        if p8.get("rtn_fse_index_bpw") and not compact:
            rates = [
                f"{k}b {p8['rtn_sqnr_db'][k]:.1f} dB / {p8['rtn_fse_index_bpw'][k]:.2f} bpw"
                for k in p8["rtn_sqnr_db"]
            ]
            lines.append("RTN SQNR / FSE index cost before scales: " + " | ".join(rates))

    if diagnosis:
        lines.append("")
        lines.append("[DIAGNOSIS]")
        max_b = 2 if compact else 5
        shown = list(diagnosis[:max_b])
        # Never drop outlier depth safety warnings even in compact mode
        for b in diagnosis[max_b:]:
            if "Outlier depth warning" in b:
                shown.append(b)
        for b in shown:
            lines.append(f"* {b}")

    return "\n".join(lines)


def render_xray_digest(
    catalog: CheckpointCatalog,
    group_results: list[tuple[EquivalenceGroup, dict[str, Any], list[str]]],
    disk_bw_gbps: float = 7.5,
    max_tokens: int = 2500,
    tokenizer_path: str | Path | None = None,
    duplicates: list[dict[str, Any]] | None = None,
) -> str:
    rollup = compute_checkpoint_ram_rollup(catalog.total_bytes, group_results)
    raw_b = int(rollup["before_bytes"])
    simd_b = int(rollup["in_ram_simd_after_bytes"])
    fast_b = int(rollup["fast_codec_after_bytes"])
    ceil_b = int(rollup["lossless_ceiling_after_bytes"])

    scope_note = (
        ""
        if rollup["unmatched_raw_bytes"] == 0
        else f" (unmatched {_fmt_bytes(int(rollup['unmatched_raw_bytes']))} kept at raw size)"
    )
    summary_lines = [
        f"=== WEIGHT-XRAY DIGEST: {catalog.path.name} "
        f"({len(catalog.shards)} shards, {_fmt_bytes(raw_b)}, {catalog.container}) ===",
        f"[WHOLE-MODEL REQUIRED RAM SUMMARY (BEFORE -> AFTER){scope_note}]",
        f"* Raw Uncompressed (BEFORE):         {_fmt_bytes(raw_b)}",
        f"* In-RAM GPU/SIMD Lossless (AFTER):  {_fmt_bytes(raw_b)} -> {_fmt_bytes(simd_b)} "
        f"(saves {_fmt_bytes(int(rollup['in_ram_simd_saved_bytes']))} | -{rollup['in_ram_simd_saved_pct']:.1f}% RAM | {rollup['in_ram_simd_ratio']:.2f}x)",
        f"* Fast CPU/SSD Codec (AFTER):        {_fmt_bytes(raw_b)} -> {_fmt_bytes(fast_b)} "
        f"(saves {_fmt_bytes(int(rollup['fast_codec_saved_bytes']))} | -{rollup['fast_codec_saved_pct']:.1f}% RAM/SSD | {rollup['fast_codec_ratio']:.2f}x)",
        f"* Max Lossless Ceiling (zstd-19/H0): {_fmt_bytes(raw_b)} -> {_fmt_bytes(ceil_b)} "
        f"(saves {_fmt_bytes(int(rollup['lossless_ceiling_saved_bytes']))} | -{rollup['lossless_ceiling_saved_pct']:.1f}% max | {rollup['lossless_ceiling_ratio']:.2f}x)",
        format_coverage(rollup["coverage"], raw_b),
        "=" * 78,
    ]
    if duplicates:
        summary_lines.append(
            f"DUPLICATES: {len(duplicates)} identical payloads ({_fmt_bytes(sum(d['bytes'] for d in duplicates))}, "
            "counted separately in the estimates)"
        )
        summary_lines.extend(f"  {d['name']} = {d['identical_to']}" for d in duplicates[:3])
    header = "\n".join(summary_lines)

    blocks = [
        render_group_xray_block(grp, catalog.total_bytes, probes, diag, disk_bw_gbps=disk_bw_gbps, compact=False)
        for grp, probes, diag in group_results
    ]
    full_text = header + "\n" + ("\n" + ("-" * 78) + "\n").join(blocks)
    if estimate_token_count(full_text, tokenizer_path) <= max_tokens:
        return full_text

    compact_blocks = [
        render_group_xray_block(grp, catalog.total_bytes, probes, diag, disk_bw_gbps=disk_bw_gbps, compact=True)
        for grp, probes, diag in group_results
    ]
    kept: list[str] = []
    running = header
    for blk in compact_blocks:
        candidate = running + ("\n" if not kept else "\n" + ("-" * 78) + "\n") + blk
        if estimate_token_count(candidate, tokenizer_path) > max_tokens - 40 and kept:
            omitted = len(compact_blocks) - len(kept)
            running += f"\n... [{omitted} lower-byte equivalence groups omitted to stay <= {max_tokens} tokens]"
            break
        kept.append(blk)
        running = candidate
    if estimate_token_count(running, tokenizer_path) > max_tokens:
        running = truncate_text_to_tokens(running, max_tokens, tokenizer_path)
    return running
