"""Schema v1.0.0 JSON renderer for scan, inspect, and codecs subcommands."""

from __future__ import annotations

import json
from typing import Any

from weight_xray.catalog import CheckpointCatalog, EquivalenceGroup
from weight_xray.runner import compute_checkpoint_ram_rollup, compute_group_footprint_estimates


def build_json_document(
    catalog: CheckpointCatalog,
    group_results: list[tuple[EquivalenceGroup, dict[str, Any], list[str]]],
    mode: str = "sample",
) -> dict[str, Any]:
    total_ckpt_bytes = max(1, catalog.total_bytes)
    rollup = compute_checkpoint_ram_rollup(catalog.total_bytes, group_results)
    eq_list: list[dict[str, Any]] = []

    for grp, probes, diagnosis in group_results:
        fp = probes.get("_footprint") or compute_group_footprint_estimates(grp, probes)
        probes["_footprint"] = fp
        p1 = probes.get("p1_bitplanes")
        p2 = probes.get("p2_support")
        p3 = probes.get("p3_lut_curves")
        p4 = probes.get("p4_spatial")
        p5 = probes.get("p5_coupled_weights")
        p6 = probes.get("p6_consensus")
        p7 = probes.get("p7_codec_pareto")
        p8 = probes.get("p8_quant_advisor")

        formatted_probes: dict[str, Any] = {}
        if p1 is not None:
            formatted_probes["p1_bitplanes"] = {
                "physical_bit_width": p1["physical_bit_width"],
                "exponent_lut_bpw": p1["exponent_lut_bpw"],
                "constant_low_bytes": p1["constant_low_bytes"],
                "bit_width": p1["bit_width"],
                "plane_one_prob": [round(float(x), 4) for x in p1["plane_one_prob"]],
                "plane_entropy": [round(float(x), 4) for x in p1["plane_entropy"]],
                "top_mi_pair": [p1["top_mi_bit_a"], p1["top_mi_bit_b"]],
                "top_mi_bits": round(float(p1["top_mi_bits"]), 4),
                "constant_msb_prefix_bits": p1["constant_msb_prefix_bits"],
                "constant_msb_coverage": round(float(p1["constant_msb_coverage"]), 4),
                "sign_entropy_bits": round(float(p1["sign_entropy_bits"]), 4),
                "exponent_entropy_bits": round(float(p1["exponent_entropy_bits"]), 4),
                "mantissa_entropy_bits": round(float(p1["mantissa_entropy_bits"]), 4),
                "byte_plane_h0_bits": [round(float(x), 4) for x in p1.get("byte_plane_h0_bits", [])],
            }
        if p2 is not None:
            formatted_probes["p2_support"] = {
                "constant_low_bytes": p2["constant_low_bytes"],
                "global_min": p2["global_min"],
                "global_max": p2["global_max"],
                "active_codepoints_global": p2["active_codepoints_global"],
                "dead_codepoints_global": p2["dead_codepoints_global"],
                "dead_code_examples": p2["dead_code_examples"],
                "neg_zero_count": p2["neg_zero_count"],
                "nan_0xff_count": p2["nan_count"],
                "subnormal_count": p2["subnormal_count"],
                "gcd_step": p2["gcd_step"],
                "active_per_tensor_p50": p2["active_per_tensor_p50"],
                "active_per_tensor_p95": p2["active_per_tensor_p95"],
                "active_per_tensor_p99": p2["active_per_tensor_p99"],
                "active_per_tensor_max": p2["active_per_tensor_max"],
                "max_active_tensor": p2["max_active_tensor"],
                "unaligned_16k_offset_tensors": p2["unaligned_16k_offset_tensors"],
            }
        if p3 is not None:
            oob_k4 = next((c for c in p3.get("oob_curves", []) if c["k_entries"] == 4), None)
            formatted_probes["p3_lut_curves"] = {
                "scope": "per_tensor",
                "histogram_bit_width": p3["histogram_bit_width"],
                "physical_bit_width": p3["physical_bit_width"],
                "estimated_h0_bpw": round(float(p3["estimated_h0_bpw"]), 4),
                "global_h0_bpw": round(float(p3["global_h0_bpw"]), 4),
                "per_tensor_h0_mean_bpw": round(float(p3["per_tensor_h0_mean_bpw"]), 4),
                "oob_2bit_k4": oob_k4,
                "oob_curves": p3.get("oob_curves", []),
                "inband_curves": p3.get("inband_curves", []),
            }
        if p4 is not None or p6 is not None:
            sp: dict[str, Any] = {}
            if p4 is not None:
                sp["raw_h0_bpw"] = round(float(p4["raw_h0_bpw"]), 4)
                sp["sub_row_mode_h0_bpw"] = round(float(p4["sub_row_mode_h0_bpw"]), 4)
                sp["sub_col_mode_h0_bpw"] = round(float(p4["sub_col_mode_h0_bpw"]), 4)
                sp["sub_rank1_mode_h0_bpw"] = round(float(p4["sub_rank1_mode_h0_bpw"]), 4)
                sp["row_delta_zigzag_h0_bpw"] = round(float(p4["row_delta_zigzag_h0_bpw"]), 4)
                sp["col_delta_zigzag_h0_bpw"] = round(float(p4["col_delta_zigzag_h0_bpw"]), 4)
                sp["tiled_pfor"] = p4.get("tiled_pfor", [])
            if p6 is not None:
                if p6.get("has_moe_consensus"):
                    sp["sub_layer_col_mode_h0_bpw"] = round(float(p6["sub_layer_col_mode_h0_bpw"]), 4)
                    sp["sub_layer_consensus_2d_h0_bpw"] = round(float(p6["sub_layer_consensus_2d_h0_bpw"]), 4)
                    sp["after_col_mode_oob_k4"] = p6.get("after_col_mode_oob_k4")
                    sp["after_col_mode_oob_k2"] = p6.get("after_col_mode_oob_k2")
                if p6.get("has_sibling_coupling"):
                    sp["sibling_exact_match_rate"] = round(float(p6["sibling_exact_match_rate"]), 4)
                    sp["sibling_diff_h0_bpw"] = round(float(p6["sibling_diff_h0_bpw"]), 4)
                    sp["sibling_mutual_info_bits"] = round(float(p6["sibling_mutual_info_bits"]), 4)
                sp["anomaly_layers"] = p6.get("anomaly_layers", [])
            formatted_probes["p4_p6_spatial_consensus"] = sp
        if p5 is not None:
            formatted_probes["p5_coupled_weights"] = {
                "weight_dtype": p5["weight_dtype"],
                "block_size": p5["block_size"],
                "dead_weight_codes": p5["dead_weight_codes"],
                "active_symbols_per_block_mean": round(float(p5["active_symbols_per_block_mean"]), 3),
                "blocks_max_bin_le_3_pct": round(float(p5["blocks_max_bin_le_3_pct"]), 2),
                "bimodal_effective_bpw": round(float(p5["bimodal_effective_bpw"]), 4),
                "bimodal_block_est_savings_bpw": round(float(p5["bimodal_est_savings_bpw"]), 4),
                "h_weight_given_scale_bpw": round(float(p5["h_weight_given_scale_bpw"]), 4),
                "joint_2byte_h_bpw": round(float(p5["joint_2byte_h_bpw"]), 4),
                "markov_h1_bpw": round(float(p5["markov_h1_bpw"]), 4),
                "zero_density": round(float(p5["zero_density"]), 4),
                "sparsity_2_4_rate": round(float(p5["sparsity_2_4_rate"]), 4),
                "simd_32b_all_zero_rate": round(float(p5["simd_32b_all_zero_rate"]), 4),
                "permutation_evaluated": bool(p5.get("permutation_evaluated", False)),
                "permuted_col_delta_savings_bpw": round(float(p5.get("permuted_col_delta_savings_bpw", 0.0)), 4),
            }
        if p7 is not None:
            formatted_probes["p7_codec_pareto"] = [
                {
                    "raw_bytes": r["raw_bytes"],
                    "compressed_bytes": r["compressed_bytes"],
                    "shared_dict_bytes": r["shared_dict_bytes"],
                    "sampled_layers": r["sampled_layers"],
                    "chunk": r["chunk"],
                    "filter": r["filter"],
                    "codec": r["codec"],
                    "dict": r["dict"],
                    "ratio": round(float(r["ratio"]), 3),
                    "effective_bpw": round(float(r["effective_bpw"]), 3),
                    "decomp_1t_gbps": round(float(r["decomp_1t_gbps"]), 2),
                    "decomp_nt_gbps": round(float(r["decomp_nt_gbps"]), 2),
                    "multi_threads": int(r.get("multi_threads", 4)),
                    "net_io_gbps": round(float(r["net_io_1t_gbps"]), 2),
                    "net_io_nt_gbps": round(float(r.get("net_io_nt_gbps", r["net_io_1t_gbps"])), 2),
                    "io_accelerating": bool(r["io_accelerating"]),
                    "io_accelerating_nt": bool(float(r.get("net_io_nt_gbps", 0.0)) > 7.5 and float(r["ratio"]) > 1.01),
                    "bit_exact_verified": bool(r["bit_exact_verified"]),
                }
                for r in p7
            ]
        if p8 is not None:
            formatted_probes["p8_quant_advisor"] = p8

        grp_saved = max(int(fp["simd_saved_bytes"]), int(fp["fast_codec_saved_bytes"]))
        eq_list.append(
            {
                "pattern": grp.pattern,
                "role": grp.role,
                "coupled_weight_pattern": grp.coupled_weight_pattern,
                "dtype": grp.logical_dtype,
                "tensor_count": grp.tensor_count,
                "total_bytes": grp.total_bytes,
                "pct_checkpoint_bytes": round(100.0 * grp.total_bytes / total_ckpt_bytes, 2),
                "coverage": probes.get("coverage", {}),
                "size_before_after": {
                    "simd_mechanism": fp["simd_mechanism"],
                    "fast_codec_mechanism": fp["fast_codec_mechanism"],
                    "group_before_bytes": fp["before_bytes"],
                    "group_in_ram_simd_after_bytes": fp["simd_after_bytes"],
                    "group_fast_codec_after_bytes": fp["fast_codec_after_bytes"],
                    "group_ceiling_after_bytes": fp["ceiling_after_bytes"],
                    "whole_model_before_bytes": catalog.total_bytes,
                    "whole_model_after_this_group_bytes": max(0, catalog.total_bytes - grp_saved),
                    "whole_model_ram_reduction_pct": round(100.0 * grp_saved / total_ckpt_bytes, 2),
                },
                "probes": formatted_probes,
                "diagnosis": diagnosis,
            }
        )

    return {
        "schema_version": "1.0.0",
        "execution_mode": mode,
        "checkpoint": {
            "path": str(catalog.path),
            "container": catalog.container,
            "shards": len(catalog.shards),
            "total_bytes": catalog.total_bytes,
            "required_ram_before_after": rollup,
            "alignment_waste": {
                "cacheline_128b_bytes": catalog.cacheline_128b_waste,
                "page_16k_bytes": catalog.page_16k_waste,
            },
        },
        "equivalence_groups": eq_list,
    }


def render_json_string(doc: dict[str, Any]) -> str:
    return json.dumps(doc, indent=2)
