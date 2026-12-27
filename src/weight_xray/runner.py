"""High-level probe execution orchestrator across equivalence groups (including GGUF block de-interleaving)."""

from __future__ import annotations

import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from weight_xray import _wxray_core
from weight_xray.catalog import CheckpointCatalog, EquivalenceGroup, TensorMeta, dtype_physical_bits
from weight_xray.diagnostics import synthesize_group_diagnosis
from weight_xray.sim_dsl import tensor_meta_to_native_dict

_DEINTERLEAVED_SIMD_SHARES: dict[str, tuple[float, float]] = {
    "gguf_tq2_0": (64.0 / 66.0, 2.0 / 66.0),
    "gguf_q4_0": (16.0 / 18.0, 2.0 / 18.0),
    "gguf_mxfp4": (16.0 / 17.0, 1.0 / 17.0),
    "gguf_q8_0": (32.0 / 34.0, 2.0 / 34.0),
}


def find_duplicate_tensors(catalog: CheckpointCatalog) -> list[dict[str, Any]]:
    """Compare compatible payloads byte-for-byte. Do not assume they can share runtime storage."""
    buckets: dict[tuple, list[TensorMeta]] = {}
    for t in catalog.tensors:
        key = (t.raw_dtype, t.logical_dtype, t.shape, t.byte_length)
        buckets.setdefault(key, []).append(t)
    duplicates = []
    for tensors in buckets.values():
        if len(tensors) < 2:
            continue
        matches = _wxray_core.duplicate_payloads([tensor_meta_to_native_dict(t) for t in tensors])
        for name, original in matches.items():
            duplicates.append({"name": name, "identical_to": original, "bytes": tensors[0].byte_length})
    return duplicates


def _prepare_native_descriptors(
    tensors: list[TensorMeta],
    scratch_dir: Path | None = None,
    full: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Converts TensorMeta objects to native C++ descriptors.
    For GGUF interleaved block tensors (Q4_0, Q8_0, MXFP4, TQ2_0), extracts virtual weight & scale sub-streams
    into a temporary scratch file so P1-P6 operate on pure canonical sub-streams.
    """
    if not tensors:
        return [], []

    first_dt = tensors[0].logical_dtype
    max_sample_slab = 8 * 1024 * 1024
    if not first_dt.startswith("gguf_"):
        out_descs: list[dict[str, Any]] = []
        for t in tensors:
            d = tensor_meta_to_native_dict(t)
            if not full:
                d["sample_cap"] = max_sample_slab
            out_descs.append(d)
        return out_descs, []

    if first_dt not in _DEINTERLEAVED_SIMD_SHARES:
        # Non-deinterleaved GGUF block formats (Q4_K, Q6_K, IQ*, etc.): analyze raw bytes directly without scratch files
        out_descs = []
        for t in tensors:
            d = tensor_meta_to_native_dict(t)
            d["logical_dtype"] = "uint8"
            d["cols"] = max(1, t.byte_length // max(1, t.rows))
            if not full:
                d["sample_cap"] = max_sample_slab
            out_descs.append(d)
        return out_descs, []

    if scratch_dir is None:
        scratch_dir = Path(tempfile.mkdtemp(prefix="wxray_gguf_"))

    weight_descs: list[dict[str, Any]] = []
    scale_descs: list[dict[str, Any]] = []

    for idx, t in enumerate(tensors):
        with open(t.shard_path, "rb") as f:
            # Gather complete GGUF blocks so the weight and scale streams stay paired.
            block = {"gguf_q4_0": 18, "gguf_mxfp4": 17, "gguf_q8_0": 34, "gguf_tq2_0": 66}.get(t.logical_dtype, 1)
            cap = t.byte_length if full else (4 * 1024 * 1024)
            if t.byte_length <= cap:
                f.seek(t.byte_offset)
                raw = f.read(t.byte_length)
            else:
                span = max(block, (cap // 256 // block) * block)
                runs = max(1, t.byte_length // span)
                n_slabs = min(256, runs)
                raw = bytearray()
                for i in range(n_slabs):
                    blk_idx = min(runs - 1, ((2 * i + 1) * runs) // (2 * n_slabs))
                    f.seek(t.byte_offset + blk_idx * span)
                    raw.extend(f.read(span))

        if t.logical_dtype == "gguf_q4_0":
            # 18-byte block: 2B fp16 scale + 16B packed 4-bit quants (32 weights)
            blk_sz = 18
            n_blk = len(raw) // blk_sz
            s_bytes = bytearray(n_blk * 2)
            w_bytes = bytearray(n_blk * 16)
            for b in range(n_blk):
                base = b * blk_sz
                s_bytes[b * 2 : b * 2 + 2] = raw[base : base + 2]
                w_bytes[b * 16 : b * 16 + 16] = raw[base + 2 : base + 18]
            w_dt, s_dt = "uint4", "fp16"
        elif t.logical_dtype == "gguf_mxfp4":
            # 17-byte block: 1B E8M0 scale + 16B packed FP4 E2M1 weights
            blk_sz = 17
            n_blk = len(raw) // blk_sz
            s_bytes = bytearray(n_blk)
            w_bytes = bytearray(n_blk * 16)
            for b in range(n_blk):
                base = b * blk_sz
                s_bytes[b] = raw[base]
                w_bytes[b * 16 : b * 16 + 16] = raw[base + 1 : base + 17]
            w_dt, s_dt = "fp4_e2m1", "e8m0_u8"
        elif t.logical_dtype == "gguf_q8_0":
            # 34-byte block: 2B fp16 scale + 32B int8 quants
            blk_sz = 34
            n_blk = len(raw) // blk_sz
            s_bytes = bytearray(n_blk * 2)
            w_bytes = bytearray(n_blk * 32)
            for b in range(n_blk):
                base = b * blk_sz
                s_bytes[b * 2 : b * 2 + 2] = raw[base : base + 2]
                w_bytes[b * 32 : b * 32 + 32] = raw[base + 2 : base + 34]
            w_dt, s_dt = "int8", "fp16"
        else:  # gguf_tq2_0
            # 66-byte block: 64B packed 2-bit trits (256 weights) + 2B fp16 scale
            blk_sz = 66
            n_blk = len(raw) // blk_sz
            w_bytes = bytearray(n_blk * 64)
            s_bytes = bytearray(n_blk * 2)
            for b in range(n_blk):
                base = b * blk_sz
                w_bytes[b * 64 : b * 64 + 64] = raw[base : base + 64]
                s_bytes[b * 2 : b * 2 + 2] = raw[base + 64 : base + 66]
            w_dt, s_dt = "uint2", "fp16"

        wf = scratch_dir / f"w_{idx}.bin"
        sf = scratch_dir / f"s_{idx}.bin"
        wf.write_bytes(w_bytes)
        sf.write_bytes(s_bytes)

        w_cols = max(256 if t.logical_dtype == "gguf_tq2_0" else 32, t.cols)
        if w_dt == "uint2":
            w_elems = len(w_bytes) * 4
        elif w_dt in ("uint4", "fp4_e2m1"):
            w_elems = len(w_bytes) * 2
        else:
            w_elems = len(w_bytes)
        w_rows = max(1, w_elems // w_cols)

        s_cols = max(1, w_cols // (256 if t.logical_dtype == "gguf_tq2_0" else 32))
        s_elems = len(s_bytes) // (2 if s_dt == "fp16" else 1)
        s_rows = max(1, s_elems // s_cols)

        weight_descs.append(
            {
                "name": t.name,
                "shard_path": str(wf),
                "byte_offset": 0,
                "byte_length": len(w_bytes),
                "rows": w_rows,
                "cols": w_cols,
                "logical_dtype": w_dt,
                "layer_idx": t.layer_idx,
                "expert_idx": t.expert_idx,
                "proj_role": t.proj_role,
            }
        )
        scale_descs.append(
            {
                "name": t.name + ".scales",
                "shard_path": str(sf),
                "byte_offset": 0,
                "byte_length": len(s_bytes),
                "rows": s_rows,
                "cols": s_cols,
                "logical_dtype": s_dt,
                "layer_idx": t.layer_idx,
                "expert_idx": t.expert_idx,
                "proj_role": t.proj_role,
            }
        )

    return weight_descs, scale_descs


def analyze_equivalence_group(
    catalog: CheckpointCatalog,
    grp: EquivalenceGroup,
    enabled_probes: set[str],
    full: bool = False,
    seed: int = 1017,
    couple_weights_pattern: str | None = None,
    allow_permutations: bool = False,
    p7_chunks: list[str] | None = None,
    p7_filters: list[str] | None = None,
    p7_codecs: list[str] | None = None,
    p7_dicts: list[str] | None = None,
    disk_bw_gbps: float = 7.5,
    multi_threads: int = 4,
    num_threads: int = 0,
) -> tuple[dict[str, Any], list[str]]:
    sampled = catalog.sample_tensors(grp.tensors, full=full, seed=seed)
    probes_out: dict[str, Any] = {}
    if not sampled:
        return probes_out, ["Empty equivalence group."]

    with ExitStack() as stack:
        scratch_dir: Path | None = None
        if sampled[0].logical_dtype in _DEINTERLEAVED_SIMD_SHARES:
            tmp_str = stack.enter_context(tempfile.TemporaryDirectory(prefix="wxray_gguf_"))
            scratch_dir = Path(tmp_str)
            stack.callback(_wxray_core.evict_mmap_prefix, tmp_str)

        primary_descs, gguf_scale_descs = _prepare_native_descriptors(sampled, scratch_dir=scratch_dir, full=full)
        if not primary_descs:
            return probes_out, ["Empty equivalence group."]

        need_p123 = bool(enabled_probes & {"P1", "P2", "P3"})
        r123: dict[str, Any] = {}
        if need_p123:
            r123 = dict(_wxray_core.run_p1_p2_p3(primary_descs, num_threads, True))
            # The native pass computes all three together. Preserve the inputs used
            # to price a LUT or estimate entropy even for a single-probe request.
            p1_full = dict(r123["p1_bitplanes"], constant_low_bytes=r123["p2_support"]["constant_low_bytes"])
            p2_full = dict(r123["p2_support"])
            p3_full = dict(r123["p3_lut_curves"])
            p3_full["histogram_bit_width"] = p1_full["bit_width"]
            p3_full["physical_bit_width"] = p1_full["physical_bit_width"]
            # A 32-bit/64-bit value uses a joint high-16b histogram plus lower byte planes.
            h0 = p3_full["global_h0_bpw"]
            if p1_full["physical_bit_width"] == 32:
                h0 += sum(p1_full["byte_plane_h0_bits"][:2])
            elif p1_full["physical_bit_width"] == 64:
                h0 += sum(p1_full["byte_plane_h0_bits"][:6])
            p3_full["estimated_h0_bpw"] = min(p1_full["physical_bit_width"], h0)
            probes_out["_p123_summary"] = {"p1": p1_full, "p2": p2_full, "p3": p3_full}

            if "P1" in enabled_probes:
                probes_out["p1_bitplanes"] = p1_full
            if "P2" in enabled_probes:
                probes_out["p2_support"] = p2_full
            if "P3" in enabled_probes:
                probes_out["p3_lut_curves"] = p3_full

        if "P4" in enabled_probes:
            probes_out["p4_spatial"] = dict(_wxray_core.run_p4(primary_descs, num_threads, True))

        if "P5" in enabled_probes:
            w_descs: list[dict[str, Any]] = []
            s_descs: list[dict[str, Any]] = []
            max_sample_slab = 8 * 1024 * 1024

            def _to_coupled_desc(tm: TensorMeta) -> dict[str, Any]:
                d = tensor_meta_to_native_dict(tm)
                if not full:
                    d["sample_cap"] = max_sample_slab
                return d

            if gguf_scale_descs:
                w_descs = primary_descs
                s_descs = gguf_scale_descs
            elif grp.role == "quant_scale":
                s_descs = primary_descs
                w_pat = couple_weights_pattern or grp.coupled_weight_pattern
                if w_pat:
                    w_groups = catalog.match_groups(w_pat)
                    for wg in w_groups:
                        ws = catalog.sample_tensors(wg.tensors, full=full, seed=seed)
                        w_descs.extend(_to_coupled_desc(t) for t in ws)
                else:
                    for t in sampled:
                        if t.coupled_weight_name and t.coupled_weight_name in catalog.tensor_by_name:
                            w_descs.append(_to_coupled_desc(catalog.tensor_by_name[t.coupled_weight_name]))
            elif grp.role == "quant_weight" or grp.logical_dtype in (
                "uint2",
                "fp4_e2m1",
                "uint4",
                "int4",
                "fp8_e4m3",
            ):
                w_descs = primary_descs
                # Automatically find matching scale tensors if present
                for t in sampled:
                    stem = t.name.rsplit(".", 1)[0]
                    st = (
                        catalog.tensor_by_name.get(t.name + "_scale")
                        or catalog.tensor_by_name.get(t.name + "_scales")
                        or catalog.tensor_by_name.get(stem + ".scales")
                        or catalog.tensor_by_name.get(stem + ".weight_scale")
                        or catalog.tensor_by_name.get(stem + ".scale")
                    )
                    if st is not None:
                        s_descs.append(_to_coupled_desc(st))

            if w_descs:
                probes_out["p5_coupled_weights"] = dict(
                    _wxray_core.run_p5(
                        w_descs,
                        s_descs,
                        grp.quant_block_size,
                        allow_permutations,
                        num_threads,
                        True,
                    )
                )

        if "P6" in enabled_probes:
            probes_out["p6_consensus"] = dict(_wxray_core.run_p6(primary_descs, num_threads, True))

        p7_res: list[dict[str, Any]] = []
        if "P7" in enabled_probes:
            # For P7 on GGUF, benchmark actual physical on-disk interleaved bytes (except TQ2_0 where de-interleaved 2-bit trits take trit_pack5/trit_huf0)
            p7_descs = (
                [tensor_meta_to_native_dict(t) for t in sampled]
                if (grp.logical_dtype.startswith("gguf_") and grp.logical_dtype != "gguf_tq2_0")
                else primary_descs
            )
            chunks = p7_chunks or ["16k", "expert"]
            filters = p7_filters or ["raw", "field_split", "byte_shuffle", "bitshuffle", "col_xor"]
            default_codecs = (
                ["lz4", "lzbitmap", "lzfse", "huf0", "fse", "turbopfor", "zstd1", "zstd3", "zstd19"]
                if sys.platform == "darwin"
                else ["lz4", "huf0", "fse", "turbopfor", "zstd1", "zstd3", "zstd19"]
            )
            codecs = list(p7_codecs) if p7_codecs else default_codecs
            if grp.logical_dtype in ("uint2", "gguf_tq2_0"):
                for tc in ("trit_pack5", "trit_huf0"):
                    if tc not in codecs:
                        codecs.append(tc)
            dicts = p7_dicts or ["none", "layer_zdict", "consensus_prefix", "layer_shared_table"]
            max_eval = (16 if full else 4) * 1024 * 1024
            p7_res = [
                dict(r)
                for r in _wxray_core.run_p7(
                    p7_descs, chunks, filters, codecs, dicts, disk_bw_gbps, multi_threads, max_eval
                )
            ]
            probes_out["p7_codec_all"] = p7_res
            pareto = [r for r in p7_res if r.get("is_pareto")]
            if p7_res:
                for best in (max(p7_res, key=lambda r: float(r["ratio"])), _best_fast_codec(p7_res)):
                    if best and best not in pareto:
                        pareto.append(best)
            probes_out["p7_codec_pareto"] = pareto if pareto else p7_res[:8]

        if "P8" in enabled_probes:
            probes_out["p8_quant_advisor"] = dict(_wxray_core.run_p8(primary_descs, seed, num_threads, True))

    p8_elements = probes_out.get("p8_quant_advisor", {}).get("evaluated_elements", 0)
    layers = sorted({t.layer_idx for t in sampled if t.layer_idx >= 0})
    coverage = {
        "sampled_tensors": len(sampled),
        "sampled_layers": layers,
        "group_bytes": grp.total_bytes,
        "statistics_bytes": int(r123["p1_bitplanes"]["evaluated_bytes"]) if need_p123 else 0,
        "p8_elements": p8_elements,
        "p8_bytes": int(p8_elements * _dtype_physical_bits(grp.logical_dtype) / 8),
        "p8_layers": layers if p8_elements else [],
    }
    if "P7" in enabled_probes:
        fast = _best_fast_codec(p7_res)
        if p7_res:
            best = max(p7_res, key=lambda r: r["ratio"])
            coverage.update(p7_best_bytes=best["raw_bytes"], p7_best_layers=best["sampled_layers"])
        if fast:
            coverage.update(p7_bytes=fast["raw_bytes"], p7_layers=fast["sampled_layers"])
    probes_out["coverage"] = coverage
    diagnosis = synthesize_group_diagnosis(grp.total_bytes, grp.logical_dtype, probes_out)
    return probes_out, diagnosis


_dtype_physical_bits = dtype_physical_bits


def _best_fast_codec(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    archival = {"zstd12", "zstd19", "zstd_long27", "zstd19_long"}
    return max((row for row in rows if row["codec"] not in archival), key=lambda row: row["ratio"], default=None)


def compute_group_footprint_estimates(grp: EquivalenceGroup, probes: dict[str, Any]) -> dict[str, Any]:
    """Computes concrete Before -> After byte sizes for a single equivalence group across
    (1) branchless in-RAM GPU/SIMD primitives, (2) fast off-the-shelf P7 codecs, and (3) empirical/H0 floor.
    """
    raw_bytes = grp.total_bytes
    p123 = probes.get("_p123_summary") or {}
    p1 = probes.get("p1_bitplanes") or p123.get("p1") or {}
    p2 = probes.get("p2_support") or p123.get("p2") or {}
    p3 = probes.get("p3_lut_curves") or p123.get("p3") or {}
    p4 = probes.get("p4_spatial") or {}
    p5 = probes.get("p5_coupled_weights") or {}
    p6 = probes.get("p6_consensus") or {}
    p7 = probes.get("p7_codec_all") or probes.get("p7_codec_pareto") or []

    logical_phys_bw = float(_dtype_physical_bits(grp.logical_dtype))
    # Bit-width of the stream analyzed by P1-P6 (e.g., 8.0 when non-deinterleaved GGUF blocks or MLX 3/6b are scanned as bytes)
    stream_bw = float(p1.get("physical_bit_width") or p3.get("physical_bit_width") or logical_phys_bw)
    total_elems = sum(t.num_logical_elements for t in grp.tensors)
    report_phys_bw = (
        round((raw_bytes * 8.0) / total_elems, 4) if (raw_bytes > 0 and total_elems > 0) else logical_phys_bw
    )
    best_simd_bpw = stream_bw
    simd_mech = "raw passthrough"

    # 1. Direct OOB LUT (8-bit / 4-bit streams)
    if stream_bw <= 8.0:
        for c in p3.get("oob_curves") or []:
            bpw = float(c.get("effective_bpw", stream_bw))
            if bpw < best_simd_bpw:
                best_simd_bpw = bpw
                simd_mech = f"{c['index_bits']}b OOB LUT"

        if p6.get("has_moe_consensus"):
            for key, lbl in (
                ("after_col_mode_oob_k4", "2b OOB LUT + ColMode"),
                ("after_col_mode_oob_k2", "1b OOB LUT + ColMode"),
            ):
                sub = p6.get(key) or {}
                bpw = float(sub.get("effective_bpw", stream_bw))
                if 0.0 < bpw < best_simd_bpw:
                    best_simd_bpw = bpw
                    simd_mech = lbl

        for tf in p4.get("tiled_pfor") or []:
            for mk, mlbl in (("for_bpw", "FoR"), ("pfor_m1_bpw", "PFOR(m=1)"), ("pfor_m2_bpw", "PFOR(m=2)")):
                bpw = float(tf.get(mk, stream_bw))
                if 0.0 < bpw < best_simd_bpw:
                    best_simd_bpw = bpw
                    simd_mech = f"{tf.get('tile', 'tiled')} {mlbl}"

    # 1b. 2-bit ternary packing (5 trits/byte = 1.60 bpw, -20.0% RAM when <= 3 of 4 2-bit codes are active per tensor)
    max_act_2b = int(p2.get("active_per_tensor_max") or p2.get("active_codepoints_global", 4)) if p2 else 4
    if stream_bw == 2.0 and p2 and max_act_2b <= 3:
        if 1.6005 < best_simd_bpw:
            best_simd_bpw = 1.6005
            simd_mech = "trit_pack5 (5 trits/byte LUT)"

    # 2. Bimodal 3b/4b block32 coding (strictly on 4-bit weight groups, never on 8-bit FP8 or scale groups)
    if stream_bw == 4.0 and p5:
        bm_bpw = float(p5.get("bimodal_effective_bpw", stream_bw))
        if 0.0 < bm_bpw < best_simd_bpw:
            best_simd_bpw = bm_bpw
            simd_mech = "bimodal 3b/4b block32"

    # P1 measures the same per-tensor exponent LUT and aligned sidecar as sim.
    low = p2.get("constant_low_bytes", p1.get("constant_low_bytes", []))
    label = grp.logical_dtype.upper()
    if low:
        label = (
            "FP32 to BF16"
            if (grp.logical_dtype == "fp32" and low == [0, 0])
            else f"{label} strip {len(low)} constant byte(s)"
        )
        best_simd_bpw = min(best_simd_bpw, max(8.0, stream_bw - 8 * len(low)))
        simd_mech = label
    for bits, bpw in enumerate(p1.get("exponent_lut_bpw", []), start=3):
        if 0 < bpw < best_simd_bpw:
            best_simd_bpw = bpw
            simd_mech = f"{label} exp-split + {bits}b OOB LUT"

    if best_simd_bpw >= stream_bw * 0.99:
        best_simd_bpw = stream_bw
        simd_mech = "raw passthrough"

    simd_w_share, simd_s_share = _DEINTERLEAVED_SIMD_SHARES.get(grp.logical_dtype, (1.0, 0.0))
    p7_w_share, p7_s_share = (64.0 / 66.0, 2.0 / 66.0) if grp.logical_dtype == "gguf_tq2_0" else (1.0, 0.0)

    simd_after_bytes = min(
        raw_bytes,
        int(round(raw_bytes * (simd_s_share + simd_w_share * (best_simd_bpw / max(1.0, stream_bw))))),
    )

    # Fast off-the-shelf P7 codecs (excluding slow archival zstd12/19)
    best_fast = _best_fast_codec(p7)
    if best_fast:
        fast_ratio = max(1.0, float(best_fast["ratio"]))
        fast_after_bytes = int(round(raw_bytes * (p7_s_share + p7_w_share / fast_ratio)))
        dict_s = "" if best_fast["dict"] == "none" else f"+{best_fast['dict']}"
        fast_mech = f"{best_fast['filter']}+{best_fast['codec']}{dict_s}" if fast_ratio > 1.01 else "raw passthrough"
    else:
        fast_after_bytes = simd_after_bytes
        fast_mech = simd_mech

    # Empirical / Shannon lossless ceiling
    ceil_bytes = min(simd_after_bytes, fast_after_bytes)
    if p7:
        max_r = max(1.0, max(float(r["ratio"]) for r in p7))
        ceil_bytes = min(ceil_bytes, int(round(raw_bytes * (p7_s_share + p7_w_share / max_r))))
    if p3:
        h0 = float(p3.get("estimated_h0_bpw", p3.get("global_h0_bpw", stream_bw)))
        if 0.0 < h0 < stream_bw:
            ceil_bytes = min(ceil_bytes, int(round(raw_bytes * (simd_s_share + simd_w_share * (h0 / stream_bw)))))

    return {
        "physical_bpw": report_phys_bw,
        "before_bytes": raw_bytes,
        "simd_after_bytes": simd_after_bytes,
        "simd_saved_bytes": max(0, raw_bytes - simd_after_bytes),
        "simd_effective_bpw": round((simd_after_bytes / max(1, raw_bytes)) * report_phys_bw, 4),
        "simd_mechanism": simd_mech,
        "fast_codec_after_bytes": fast_after_bytes,
        "fast_codec_saved_bytes": max(0, raw_bytes - fast_after_bytes),
        "fast_codec_mechanism": fast_mech,
        "ceiling_after_bytes": ceil_bytes,
        "ceiling_saved_bytes": max(0, raw_bytes - ceil_bytes),
    }


def summarize_coverage(groups: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in ("statistics_bytes", "p7_bytes", "p7_best_bytes", "p8_bytes", "p8_elements"):
        summary[key] = sum(group.get(key, 0) for group in groups)
    for key in ("sampled_layers", "p7_layers", "p7_best_layers", "p8_layers"):
        summary[key] = sorted({layer for group in groups for layer in group.get(key, [])})
    return summary


def compute_checkpoint_ram_rollup(
    total_ckpt_bytes: int,
    group_results: list[tuple[EquivalenceGroup, dict[str, Any], list[str]]],
) -> dict[str, Any]:
    """Aggregates whole-checkpoint Before -> After RAM footprint, keeping any non-analyzed tensors at raw size."""
    analyzed_raw = sum(g.total_bytes for g, _, _ in group_results)
    unmatched_raw = max(0, total_ckpt_bytes - analyzed_raw)

    simd_sum = unmatched_raw
    fast_sum = unmatched_raw
    ceil_sum = unmatched_raw
    for grp, probes, _ in group_results:
        est = probes.get("_footprint") or compute_group_footprint_estimates(grp, probes)
        probes["_footprint"] = est
        simd_sum += int(est["simd_after_bytes"])
        fast_sum += int(est["fast_codec_after_bytes"])
        ceil_sum += int(est["ceiling_after_bytes"])

    coverage = [p.get("coverage", {}) for _, p, _ in group_results]
    base = max(1, total_ckpt_bytes)
    return {
        "before_bytes": total_ckpt_bytes,
        "coverage": summarize_coverage(coverage),
        "unmatched_raw_bytes": unmatched_raw,
        "in_ram_simd_after_bytes": simd_sum,
        "in_ram_simd_saved_bytes": max(0, total_ckpt_bytes - simd_sum),
        "in_ram_simd_saved_pct": round(100.0 * max(0, total_ckpt_bytes - simd_sum) / base, 2),
        "in_ram_simd_ratio": round(total_ckpt_bytes / max(1, simd_sum), 3),
        "fast_codec_after_bytes": fast_sum,
        "fast_codec_saved_bytes": max(0, total_ckpt_bytes - fast_sum),
        "fast_codec_saved_pct": round(100.0 * max(0, total_ckpt_bytes - fast_sum) / base, 2),
        "fast_codec_ratio": round(total_ckpt_bytes / max(1, fast_sum), 3),
        "lossless_ceiling_after_bytes": ceil_sum,
        "lossless_ceiling_saved_bytes": max(0, total_ckpt_bytes - ceil_sum),
        "lossless_ceiling_saved_pct": round(100.0 * max(0, total_ckpt_bytes - ceil_sum) / base, 2),
        "lossless_ceiling_ratio": round(total_ckpt_bytes / max(1, ceil_sum), 3),
    }


def estimate_opportunity_bytes(grp: EquivalenceGroup, probes: dict[str, Any]) -> float:
    """Estimates lossless byte savings potential to rank groups in `wxray scan`."""
    est = compute_group_footprint_estimates(grp, probes)
    probes["_footprint"] = est
    return float(max(est["simd_saved_bytes"], est["fast_codec_saved_bytes"]))
