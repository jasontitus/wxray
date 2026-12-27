"""Probe P8 High-Compression Quantization Suitability (STQ, GSQ, AWQ/GPTQ, SVDQuant)
and Data-Free RCO (Riemannian/Lagrangian) Target-RAM Mixed-Precision Budget Solver.
"""

from __future__ import annotations

import heapq
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from weight_xray.catalog import CheckpointCatalog, EquivalenceGroup, TensorMeta, _format_index_range
from weight_xray.render_xray import _fmt_bytes, format_coverage
from weight_xray.runner import analyze_equivalence_group, compute_group_footprint_estimates, summarize_coverage


@dataclass
class QuantOption:
    option_id: str
    label: str
    family: str  # lossless | Q8 | Q6 | Q4_GSQ | AWQ_4B | SVD32_Q4 | GSQ_3B | STQ_3B | GSQ_2B | SVD32_2B | STQ_2B | STQ_1_75B
    effective_bpw: float
    after_bytes: int
    sqnr_db: float  # 99.0 for lossless
    nmse: float  # 0.0 for lossless
    weighted_cost: float
    is_lossless: bool


@dataclass
class AllocationUnit:
    unit_name: str
    base_pattern: str
    role: str
    logical_dtype: str
    tensors: list[TensorMeta]
    raw_bytes: int
    num_params: int
    weight_params: int  # 0 for quantization metadata (.scales/.biases/.super_scales)
    sensitivity_mult: float
    band_tag: str  # boundary | looped | interior | global
    probes: dict[str, Any]
    footprint: dict[str, Any]
    options: list[QuantOption]


def _is_metadata_tensor(t: TensorMeta) -> bool:
    return t.component in ("scales", "biases", "super_scales")


def _detect_looped_layers(config: dict[str, Any], max_layer: int) -> set[int]:
    """Detects recurrent/looped transformer layers (e.g., Inkling-2 middle 12 layers executed 3x/token)."""
    mtype = str(config.get("model_type") or "").lower()
    tcfg = config.get("text_config") or {}
    tmtype = str(tcfg.get("model_type") or "").lower()
    if "loop" in mtype or "loop" in tmtype:
        n_layers = max_layer + 1
        if n_layers >= 8:
            start = n_layers // 4
            end = n_layers - start
            return set(range(start, end))
    return set()


def _is_router_or_sensitive_small(pattern: str, tensors: list[TensorMeta], total_ckpt_bytes: int) -> bool:
    p_low = pattern.lower()
    if any(
        k in p_low
        for k in (
            "norm",
            "layernorm",
            "rmsnorm",
            "router",
            "mlp.gate.",
            "ffn_gate_inp",
            "l2_clip",
            "sconv",
            "conv1d",
            "queries",
        )
    ):
        return True
    if not tensors:
        return True
    t0 = tensors[0]
    if len(t0.shape) < 2:
        return True
    if _is_metadata_tensor(t0):
        return True
    group_bytes = sum(t.byte_length for t in tensors)
    if group_bytes < max(65536, total_ckpt_bytes // 1000):
        return True
    min_dim = min(int(t0.shape[-2]), int(t0.shape[-1]))
    return min_dim < 64


def _compute_sensitivity_multiplier(
    pattern: str,
    role: str,
    band_tag: str,
) -> float:
    p = pattern.lower()
    mult = 1.0
    if "linear_attn" in p:
        mult = 3.2
    elif any(k in p for k in ("o_proj", "wo_", "out_proj", "v_proj", "wv_", "{q,k,v,o}_proj", "attn_output", "attn_v")):
        mult = 3.0
    elif any(
        k in p
        for k in ("q_proj", "k_proj", "wq_", "wk_", "{q,k,v}_proj", "qkv", "self_attn", ".attn.", "attn_q", "attn_k")
    ):
        mult = 2.4
    elif (
        any(k in p for k in ("embed", "token_embd", "lm_head", "unembed"))
        or p == "output.weight"
        or p.endswith(".output.weight")
    ):
        mult = 2.2
    elif "visual" in p or "vision" in p:
        mult = 2.0
    elif role in ("dense_weight", "quant_weight"):
        mult = 1.0

    if band_tag == "boundary":
        mult *= 1.85
    elif band_tag == "looped":
        mult *= 2.75
    return mult


def _partition_groups_into_rco_units(catalog: CheckpointCatalog) -> list[tuple[str, EquivalenceGroup, str]]:
    """Splits multi-layer groups (>= 8 layers, >= 64 MB) into boundary (L0, L_max), looped, and interior bands
    so RCO bit allocation can protect Layer 0 / Final Layer / Looped Layers without over-allocating interior FFNs.
    """
    all_layers = [t.layer_idx for t in catalog.tensors if t.layer_idx >= 0]
    max_layer = max(all_layers) if all_layers else -1
    looped_set = _detect_looped_layers(catalog.config, max_layer)

    units_raw: list[tuple[str, EquivalenceGroup, str]] = []
    split_min_bytes = min(64 * 1024 * 1024, max(65536, catalog.total_bytes // 10))
    for grp in catalog.groups:
        layers = sorted({t.layer_idx for t in grp.tensors if t.layer_idx >= 0})
        if len(layers) >= 8 and grp.total_bytes >= split_min_bytes and grp.tensors[0].component == "weight":
            boundary_ids = {layers[0], layers[-1]}
            b_tensors = [t for t in grp.tensors if t.layer_idx in boundary_ids]
            l_tensors = [t for t in grp.tensors if (t.layer_idx not in boundary_ids and t.layer_idx in looped_set)]
            i_tensors = [t for t in grp.tensors if (t.layer_idx not in boundary_ids and t.layer_idx not in looped_set)]
            orig_l_tok = f"layers.{_format_index_range(layers)}"

            for band_tag, sub_t in (("boundary", b_tensors), ("looped", l_tensors), ("interior", i_tensors)):
                if not sub_t:
                    continue
                sub_layers = sorted({t.layer_idx for t in sub_t if t.layer_idx >= 0})
                l_str = _format_index_range(sub_layers) if len(sub_layers) > 2 else "{" + ",".join(str(x) for x in sub_layers) + "}"
                if orig_l_tok in grp.pattern:
                    # Replace the exact layer range token generated for this group
                    pat = grp.pattern.replace(orig_l_tok, f"layers.{l_str}", 1)
                else:
                    pat = re.sub(
                        r"(^|\.)layers\.(\[[^\]]+\]|\{[^}]+\}|\d+|\*)(?=\.|$)",
                        rf"\1layers.{l_str}",
                        grp.pattern,
                        count=1,
                    )
                sub_grp = EquivalenceGroup(
                    pattern=pat,
                    role=grp.role,
                    logical_dtype=grp.logical_dtype,
                    tensors=sub_t,
                    coupled_weight_pattern=grp.coupled_weight_pattern,
                    quant_block_size=grp.quant_block_size,
                )
                units_raw.append((pat, sub_grp, band_tag))
        else:
            band = "looped" if (layers and all(l_i in looped_set for l_i in layers)) else "global"
            units_raw.append((grp.pattern, grp, band))

    # Disambiguate any duplicate unit names (e.g., identical pattern across distinct logical dtypes)
    counts = Counter(u_name for u_name, _, _ in units_raw)
    seen: Counter[str] = Counter()
    deduped: list[tuple[str, EquivalenceGroup, str]] = []
    for u_name, sub_grp, band_tag in units_raw:
        if counts[u_name] > 1:
            cand = f"{u_name} [{sub_grp.logical_dtype}]"
            seen[cand] += 1
            if seen[cand] > 1:
                cand = f"{cand}#{seen[cand]}"
            u_name = cand
        deduped.append((u_name, sub_grp, band_tag))
    return deduped


def _build_unit_options(
    unit_name: str,
    grp: EquivalenceGroup,
    band_tag: str,
    probes: dict[str, Any],
    footprint: dict[str, Any],
    total_ckpt_bytes: int,
    total_ckpt_params: int,
    is_metadata: bool,
    allow_entropy_coding: bool = False,
) -> tuple[list[QuantOption], float]:
    raw_bytes = grp.total_bytes
    num_params = max(1, sum(t.num_logical_elements for t in grp.tensors))
    param_share = 0.0 if is_metadata else (num_params / max(1, total_ckpt_params))
    sens_mult = _compute_sensitivity_multiplier(unit_name, grp.role, band_tag)
    phys_bw = float(footprint["physical_bpw"])

    # Best lossless option (either raw passthrough, in-RAM SIMD LUT/trit_pack5/exp-split, or fast field_split+huf0)
    best_lossless_bytes = min(raw_bytes, int(footprint["simd_after_bytes"]), int(footprint["fast_codec_after_bytes"]))
    if best_lossless_bytes < raw_bytes * 0.985:
        if int(footprint["fast_codec_after_bytes"]) <= int(footprint["simd_after_bytes"]):
            ll_mech = f"Lossless ({footprint['fast_codec_mechanism']})"
        else:
            ll_mech = f"Lossless ({footprint['simd_mechanism']})"
    else:
        best_lossless_bytes = raw_bytes
        ll_mech = f"Raw {grp.logical_dtype.upper()} (passthrough)"

    ll_bpw = (best_lossless_bytes * 8.0) / num_params
    options: list[QuantOption] = [
        QuantOption(
            option_id="lossless",
            label=ll_mech,
            family="lossless",
            effective_bpw=round(ll_bpw, 3),
            after_bytes=best_lossless_bytes,
            sqnr_db=99.0,
            nmse=0.0,
            weighted_cost=0.0,
            is_lossless=True,
        )
    ]

    p8 = probes.get("p8_quant_advisor") or {}
    if (
        is_metadata
        or grp.role == "quant_weight"
        or not p8.get("is_floating_point")
        or p8.get("non_finite_count", 0)
        or not p8.get("rtn_sqnr_db")
        or phys_bw < 8.0
        or _is_router_or_sensitive_small(unit_name, grp.tensors, total_ckpt_bytes)
    ):
        return options, sens_mult

    # Empirical SQNRs from C++ P8 probe
    s4_gsq = float(p8.get("sqnr4_gsq_db", 21.0))
    s4_rtn = float(p8.get("sqnr4_rtn_db", 19.0))
    s4_rot = float(p8.get("sqnr4_rotated_db", s4_gsq))
    s3_gsq = float(p8.get("sqnr3_gsq_db", 14.6))
    s3_stq = float(p8.get("sqnr3_stq_db", 14.8))
    s2_gsq = float(p8.get("sqnr2_gsq_db", 9.2))
    s2_stq = float(p8.get("sqnr2_stq_db", 9.4))
    s2_svd = float(p8.get("sqnr2_svd32_db", 9.3))

    wht_gain_3b = s3_stq - s3_gsq
    svd_top32 = float(p8.get("svd_top32_energy_pct", 0.0))

    # Exact Rank-32 BF16 low-rank adapter overhead across all tensors in the group: 32 * (R + C) * 16 bits
    min_matrix_dim = min((min(max(1, int(t.rows)), max(1, int(t.cols))) for t in grp.tensors), default=0)
    svd32_overhead_bpw = (
        sum(32.0 * (max(1, int(t.rows)) + max(1, int(t.cols))) * 16.0 for t in grp.tensors) / float(num_params)
    )

    def add_cand(oid: str, lbl: str, fam: str, bpw: float, sqnr_db: float) -> None:
        if not math.isfinite(sqnr_db) or not math.isfinite(bpw):
            return
        b_bytes = math.ceil(num_params * bpw / 8.0)
        if b_bytes >= best_lossless_bytes * 0.98:
            return
        # Negative SQNR is meaningful when quantization error exceeds signal power.
        nmse = math.pow(10.0, -sqnr_db / 10.0)
        w_cost = param_share * sens_mult * nmse
        options.append(
            QuantOption(
                option_id=oid,
                label=lbl,
                family=fam,
                effective_bpw=round(bpw, 3),
                after_bytes=b_bytes,
                sqnr_db=round(sqnr_db, 2),
                nmse=nmse,
                weighted_cost=w_cost,
                is_lossless=False,
            )
        )

    # One 16-bit scale per row-aligned group, including short tails.
    scale_bpw = 16 * sum(t.rows * ((t.cols + 63) // 64) for t in grp.tensors) / num_params
    for key, sqnr in p8["rtn_sqnr_db"].items():
        bits = int(key)
        if bits >= 5:
            add_cand(f"q{bits}", f"{bits}-bit RTN group-64", f"Q{bits}", bits + scale_bpw, sqnr)
        index_bpw = p8["rtn_fse_index_bpw"][key]
        if allow_entropy_coding and index_bpw < bits:
            add_cand(
                f"fse{bits}",
                f"{bits}-bit RTN group-64 + FSE (variable-length)",
                "RTN_FSE",
                index_bpw + scale_bpw,
                sqnr,
            )

    # Compare the 4-bit candidates on the same rows; only pick Hadamard STQ_4B when it beats scalar GSQ by >= 0.25 dB.
    q4: list[tuple[float, str, str]] = [
        (s4_gsq, "4-bit Non-Uniform Scalar (GSQ-4b)", "Q4_GSQ"),
        (s4_rtn, "4-bit RTN group-64", "Q4_RTN"),
    ]
    if s4_rot >= max(s4_gsq, s4_rtn) + 0.25:
        q4.append((s4_rot, "4-bit Hadamard + GSQ", "STQ_4B"))
    sqnr, label, family = max(q4, key=lambda item: item[0])
    add_cand("q4", label, family, 4 + scale_bpw, sqnr)

    channel_bpw = 16 * sum(t.cols for t in grp.tensors) / num_params
    for key, sqnr in p8["channel_scaled_sqnr_db"].items():
        bits = int(key)
        if sqnr > p8["rtn_sqnr_db"][key]:
            add_cand(
                f"scaled{bits}",
                f"{bits}-bit RTN with weight-based channel scaling",
                f"SCALED_RTN_{bits}B",
                bits + scale_bpw + channel_bpw,
                sqnr,
            )

    # 3-bit tier: GSQ-3b (fast scalar, no WHT) vs STQ-3b (Hadamard + Trellis)
    if wht_gain_3b >= 0.30 or float(p8.get("kurtosis_raw_max", 3.0)) >= 4.5:
        add_cand("q3", "3-bit Hadamard+Trellis (estimated)", "STQ_3B", max(3.20, 3.0 + scale_bpw * 0.8), s3_stq + 0.45)
    else:
        add_cand("q3", "3-bit Non-Uniform Scalar (GSQ-3b, no WHT cost)", "GSQ_3B", 3 + scale_bpw, s3_gsq)

    # ~2.3-2.5 bpw tier: SVDQuant rank-32 + 2b GSQ (when low-rank and rank-32 < min_dim) vs GSQ-2b scalar
    if min_matrix_dim > 32 and svd_top32 >= 32.0 and s2_svd > s2_gsq + 0.55:
        add_cand(
            "svd2",
            f"SVDQuant (rank-32 BF16 + 2b GSQ, +{svd32_overhead_bpw:.2f}b)",
            "SVD32_2B",
            2 + scale_bpw + svd32_overhead_bpw,
            s2_svd,
        )
    add_cand("gsq2", "2-bit Non-Uniform Scalar (GSQ-2b)", "GSQ_2B", 2 + scale_bpw, s2_gsq)

    # Sub-2.2 bpw Hadamard + Trellis tiers (STQ 2.0 & STQ 1.75) without artificial positive SQNR floor
    add_cand(
        "stq2",
        "2.0-bpw Hadamard+Trellis (STQ-2.0, estimated)",
        "STQ_2B",
        max(2.10, 2.0 + scale_bpw * 0.4),
        s2_stq + 0.55,
    )
    add_cand(
        "stq175",
        "1.75-bpw Hadamard+Trellis (STQ-1.75, estimated)",
        "STQ_1_75B",
        max(1.85, 1.75 + scale_bpw * 0.4),
        s2_stq - 0.85,
    )

    return options, sens_mult


def _convex_pareto_envelope(options: list[QuantOption]) -> list[QuantOption]:
    """Prunes dominated and non-convex options, returning options ordered from largest (lossless) to smallest bytes."""
    # Sort ascending by bytes (smallest bytes first); as bytes increase, distortion cost must strictly decrease!
    by_size_asc = sorted(options, key=lambda o: (o.after_bytes, o.weighted_cost))
    pareto_asc: list[QuantOption] = []
    min_cost = float("inf")
    for opt in by_size_asc:
        if pareto_asc and opt.after_bytes == pareto_asc[-1].after_bytes:
            continue
        if not pareto_asc or opt.weighted_cost < min_cost * (1.0 - 1e-12):
            pareto_asc.append(opt)
            min_cost = opt.weighted_cost

    pareto = list(reversed(pareto_asc))

    # Scale-invariant lower convex hull in (bytes_desc -> cost_asc): marginal slope d_cost / d_bytes_saved must strictly increase
    hull: list[QuantOption] = []
    for opt in pareto:
        while len(hull) >= 2:
            a = hull[-2]
            b = hull[-1]
            dc_ab = b.weighted_cost - a.weighted_cost
            db_ab = max(1, a.after_bytes - b.after_bytes)
            dc_bc = opt.weighted_cost - b.weighted_cost
            db_bc = max(1, b.after_bytes - opt.after_bytes)
            if dc_bc * db_ab <= dc_ab * db_bc * (1.0 + 1e-12):
                hull.pop()
            else:
                break
        hull.append(opt)
    return hull


def solve_rco_budget(units: list[AllocationUnit], weight_budget_bytes: int) -> dict[str, Any]:
    """Solves global RCO mixed-precision bit allocation across all units subject to sum(after_bytes) <= weight_budget_bytes."""
    hulls = [_convex_pareto_envelope(u.options) for u in units]
    indices = [0] * len(units)  # Start every unit at its lossless representation (index 0)

    cur_bytes = sum(hulls[i][0].after_bytes for i in range(len(units)))
    min_possible_bytes = sum(hulls[i][-1].after_bytes for i in range(len(units)))
    raw_total_bytes = sum(u.raw_bytes for u in units)

    # Min-heap of (marginal_cost_per_byte_saved, unit_idx, next_hull_idx)
    heap: list[tuple[float, int, int]] = []
    for u_idx, h in enumerate(hulls):
        if len(h) > 1:
            dc = h[1].weighted_cost - h[0].weighted_cost
            db = max(1, h[0].after_bytes - h[1].after_bytes)
            heapq.heappush(heap, (dc / db, u_idx, 1))

    while cur_bytes > weight_budget_bytes and heap:
        _, u_idx, next_k = heapq.heappop(heap)
        if indices[u_idx] != next_k - 1:
            continue
        prev_opt = hulls[u_idx][indices[u_idx]]
        new_opt = hulls[u_idx][next_k]
        cur_bytes -= prev_opt.after_bytes - new_opt.after_bytes
        indices[u_idx] = next_k
        if next_k + 1 < len(hulls[u_idx]):
            nxt2 = hulls[u_idx][next_k + 1]
            dc = nxt2.weighted_cost - new_opt.weighted_cost
            db = max(1, new_opt.after_bytes - nxt2.after_bytes)
            heapq.heappush(heap, (dc / db, u_idx, next_k + 1))

    # Discrete knapsack polish: if a large jump left unused budget slack, upgrade smaller units with highest cost drop
    if cur_bytes < weight_budget_bytes:
        improved = True
        while improved:
            improved = False
            slack = weight_budget_bytes - cur_bytes
            best_u = -1
            best_gain_ratio = 0.0
            for u_idx, cur_k in enumerate(indices):
                if cur_k > 0:
                    cur_o = hulls[u_idx][cur_k]
                    up_o = hulls[u_idx][cur_k - 1]
                    extra_b = up_o.after_bytes - cur_o.after_bytes
                    if 0 < extra_b <= slack:
                        cost_drop = cur_o.weighted_cost - up_o.weighted_cost
                        ratio = cost_drop / extra_b
                        if ratio > best_gain_ratio:
                            best_gain_ratio = ratio
                            best_u = u_idx
            if best_u >= 0:
                cur_o = hulls[best_u][indices[best_u]]
                up_o = hulls[best_u][indices[best_u] - 1]
                cur_bytes += up_o.after_bytes - cur_o.after_bytes
                indices[best_u] -= 1
                improved = True

    denom_weight_params = sum(u.weight_params for u in units) or max(1, sum(u.num_params for u in units))
    unweighted_nmse = 0.0
    quant_nmse_num = 0.0
    quant_params_den = 0
    total_weighted_cost = 0.0
    all_lossless = True
    allocations: list[dict[str, Any]] = []

    for u_idx, u in enumerate(units):
        chosen = hulls[u_idx][indices[u_idx]]
        if not chosen.is_lossless:
            all_lossless = False
            if u.weight_params > 0:
                quant_nmse_num += u.weight_params * chosen.nmse
                quant_params_den += u.weight_params
        if u.weight_params > 0:
            unweighted_nmse += (u.weight_params / denom_weight_params) * chosen.nmse
        total_weighted_cost += chosen.weighted_cost
        allocations.append(
            {
                "unit_name": u.unit_name,
                "role": u.role,
                "band": u.band_tag,
                "sensitivity_mult": round(u.sensitivity_mult, 2),
                "before_bytes": u.raw_bytes,
                "after_bytes": chosen.after_bytes,
                "saved_bytes": max(0, u.raw_bytes - chosen.after_bytes),
                "effective_bpw": chosen.effective_bpw,
                "assigned_option": chosen.label,
                "family": chosen.family,
                "is_lossless": chosen.is_lossless,
                "expected_sqnr_db": chosen.sqnr_db,
            }
        )

    eff_sqnr_db = 99.0 if (all_lossless or unweighted_nmse <= 1e-15) else round(-10.0 * math.log10(unweighted_nmse), 2)
    quant_subset_nmse = (quant_nmse_num / quant_params_den) if quant_params_den > 0 else 0.0
    quant_subset_sqnr_db = (
        99.0 if (all_lossless or quant_subset_nmse <= 1e-15) else round(-10.0 * math.log10(quant_subset_nmse), 2)
    )
    avg_bpw = round((cur_bytes * 8.0) / denom_weight_params, 3)

    return {
        "weight_budget_bytes": weight_budget_bytes,
        "budget_feasible": cur_bytes <= weight_budget_bytes,
        "min_achievable_bytes": min_possible_bytes,
        "before_bytes": raw_total_bytes,
        "after_bytes": cur_bytes,
        "saved_bytes": max(0, raw_total_bytes - cur_bytes),
        "saved_pct": round((max(0, raw_total_bytes - cur_bytes) / max(1, raw_total_bytes)) * 100.0, 2),
        "average_effective_bpw": avg_bpw,
        "all_lossless": all_lossless,
        "expected_model_sqnr_db": eff_sqnr_db,
        "quantized_subset_sqnr_db": quant_subset_sqnr_db,
        "weighted_rco_distortion": total_weighted_cost,
        "allocations": allocations,
    }


def run_checkpoint_advisor(
    catalog: CheckpointCatalog,
    target_ram_gb: float | None = None,
    kv_reserve_gb: float = 0.0,
    full: bool = False,
    seed: int = 1017,
    num_threads: int = 0,
    allow_entropy_coding: bool = False,
) -> dict[str, Any]:
    """Profiles checkpoint equivalence groups with P1-P3, P7(fast), and P8, then solves RCO RAM budgets."""
    if target_ram_gb is not None and (not math.isfinite(target_ram_gb) or target_ram_gb <= 0.0):
        raise ValueError(f"target_ram_gb must be finite and > 0, got {target_ram_gb!r}")
    if not math.isfinite(kv_reserve_gb) or kv_reserve_gb < 0.0:
        raise ValueError(f"kv_reserve_gb must be finite and >= 0, got {kv_reserve_gb!r}")
    if target_ram_gb is not None and kv_reserve_gb >= target_ram_gb:
        raise ValueError(
            f"kv_reserve_gb ({kv_reserve_gb!r}) must be strictly less than target_ram_gb ({target_ram_gb!r})"
        )

    raw_total_bytes = catalog.total_bytes
    weight_param_tensors = [t for t in catalog.tensors if not _is_metadata_tensor(t)]
    total_params = max(1, sum(t.num_logical_elements for t in (weight_param_tensors or catalog.tensors)))
    partitioned = _partition_groups_into_rco_units(catalog)

    minor_cutoff = max(65536, raw_total_bytes // 1000)
    units: list[AllocationUnit] = []
    for unit_name, sub_grp, band_tag in partitioned:
        is_minor = (not full) and (sub_grp.total_bytes < minor_cutoff)
        is_scale_or_bias = sub_grp.role in ("quant_scale", "quant_bias") or all(
            _is_metadata_tensor(t) for t in sub_grp.tensors
        )
        if is_minor:
            probes_set = {"P1", "P2", "P3"}
        elif is_scale_or_bias:
            probes_set = {"P1", "P2", "P3", "P7"}
        else:
            probes_set = {"P1", "P2", "P3", "P5", "P7", "P8"}
        probes, _ = analyze_equivalence_group(
            catalog,
            sub_grp,
            enabled_probes=probes_set,
            full=full,
            seed=seed,
            p7_chunks=["16k", "expert"],
            p7_filters=["raw", "field_split"],
            p7_codecs=["lz4", "huf0", "fse"],
            p7_dicts=["none"],
            multi_threads=2,
            num_threads=num_threads,
        )
        fp = compute_group_footprint_estimates(sub_grp, probes)
        u_num_params = max(1, sum(t.num_logical_elements for t in sub_grp.tensors))
        opts, sens = _build_unit_options(
            unit_name, sub_grp, band_tag, probes, fp, raw_total_bytes, total_params, is_scale_or_bias, allow_entropy_coding
        )
        units.append(
            AllocationUnit(
                unit_name=unit_name,
                base_pattern=sub_grp.pattern,
                role=sub_grp.role,
                logical_dtype=sub_grp.logical_dtype,
                tensors=sub_grp.tensors,
                raw_bytes=sub_grp.total_bytes,
                num_params=u_num_params,
                weight_params=0 if is_scale_or_bias else u_num_params,
                sensitivity_mult=sens,
                band_tag=band_tag,
                probes=probes,
                footprint=fp,
                options=opts,
            )
        )

    units.sort(key=lambda u: (-u.raw_bytes, u.unit_name))

    lossless_plan = solve_rco_budget(units, raw_total_bytes * 2)
    lossless_bytes = int(lossless_plan["after_bytes"])
    min_bytes = int(lossless_plan["min_achievable_bytes"])

    # Build standard hardware RAM ladder (in GB = 1e9 bytes to match _fmt_bytes)
    kv_bytes = max(0, int(round(kv_reserve_gb * 1e9)))
    ladder_tiers_gb = [128.0, 96.0, 64.0, 48.0, 36.0, 32.0, 24.0, 16.0, 12.0, 8.0, 6.0, 4.0]
    ladder: list[dict[str, Any]] = [
        {
            "tier_label": "100% Lossless (wxray)",
            "device_ram_bytes": lossless_bytes + kv_bytes,
            "weight_budget_bytes": lossless_bytes,
            **lossless_plan,
        }
    ]
    for t_gb in ladder_tiers_gb:
        dev_b = int(round(t_gb * 1e9))
        wb = dev_b - kv_bytes
        if wb <= 0:
            continue
        if wb >= lossless_bytes:
            continue
        if wb < min_bytes * 0.88:
            continue
        plan = solve_rco_budget(units, wb)
        ladder.append(
            {
                "tier_label": f"{t_gb:g} GB Target" + (f" ({kv_reserve_gb:g} GB KV)" if kv_reserve_gb > 0 else ""),
                "device_ram_bytes": dev_b,
                "weight_budget_bytes": wb,
                **plan,
            }
        )

    if target_ram_gb is not None:
        req_dev_bytes = int(round(target_ram_gb * 1e9))
        req_weight_budget = max(1, req_dev_bytes - kv_bytes)
        active_plan = solve_rco_budget(units, req_weight_budget)
        active_label = f"{target_ram_gb:g} GB Target" + (f" (reserving {kv_reserve_gb:g} GB KV)" if kv_reserve_gb > 0 else "")
    else:
        # Default detailed prescription: scale only quantizable floating-point bytes (~34%), keeping pinned quantized groups lossless
        pinned_lossless_bytes = sum(u.options[0].after_bytes for u in units if len(u.options) <= 1)
        quantizable_raw_bytes = sum(u.raw_bytes for u in units if len(u.options) > 1)
        if quantizable_raw_bytes < raw_total_bytes * 0.15 or min_bytes >= lossless_bytes:
            active_plan = lossless_plan
            active_label = "100% Lossless (wxray)"
        else:
            default_wb = pinned_lossless_bytes + int(round(quantizable_raw_bytes * 0.34))
            if default_wb >= lossless_bytes:
                active_plan = lossless_plan
                active_label = "100% Lossless (wxray)"
            else:
                active_plan = solve_rco_budget(units, max(min_bytes, default_wb))
                active_label = f"Default RCO (~{_fmt_bytes(int(active_plan['after_bytes']))} weights)"

    group_profiles = []
    for u in units:
        p8 = u.probes.get("p8_quant_advisor") or {}
        group_profiles.append(
            {
                "unit_name": u.unit_name,
                "band": u.band_tag,
                "dtype": u.logical_dtype,
                "tensor_count": len(u.tensors),
                "before_bytes": u.raw_bytes,
                "share_pct": round((u.raw_bytes / max(1, raw_total_bytes)) * 100.0, 2),
                "sensitivity_mult": round(u.sensitivity_mult, 2),
                "lossless_after_bytes": u.options[0].after_bytes,
                "lossless_mechanism": u.options[0].label,
                "coverage": u.probes["coverage"],
                "sub8_lossless_only": u.footprint["physical_bpw"] < 8 or u.role == "quant_weight",
                "p8": p8 if p8.get("is_floating_point") else None,
            }
        )

    return {
        "schema_version": "1.0.0",
        "checkpoint": {
            "name": catalog.path.name,
            "path": str(catalog.path),
            "container": catalog.container,
            "raw_bytes": raw_total_bytes,
            "total_logical_params": total_params,
            "coverage": summarize_coverage([u.probes["coverage"] for u in units]),
            "lossless_after_bytes": lossless_bytes,
            "min_achievable_bytes": min_bytes,
            "kv_reserve_bytes": kv_bytes,
        },
        "ram_ladder": ladder,
        "active_prescription_label": active_label,
        "active_prescription": active_plan,
        "unit_profiles": group_profiles,
        "allow_entropy_coding": allow_entropy_coding,
    }


def render_advisor_xray(report: dict[str, Any], max_units: int = 16) -> str:
    ckpt = report["checkpoint"]
    raw_b = int(ckpt["raw_bytes"])
    kv_b = int(ckpt["kv_reserve_bytes"])
    act = report["active_prescription"]

    lines = [
        f"=== WXRAY QUANTIZATION & RCO RAM ADVISOR: {ckpt['name']} ({_fmt_bytes(raw_b)}, {ckpt['container']}) ===",
        "[TARGET-RAM LADDER (BEFORE -> AFTER WEIGHTS" + (f" + {_fmt_bytes(kv_b)} KV RESERVE)]" if kv_b > 0 else ")]"),
        f"* Raw Uncompressed (BEFORE):       {_fmt_bytes(raw_b)} (100.0%)",
    ]

    lines.append(format_coverage(ckpt["coverage"], raw_b))
    for row in report["ram_ladder"]:
        aft = int(row["after_bytes"])
        tot_ram = aft + kv_b
        sav_pct = float(row["saved_pct"])
        sqnr_s = "EXACT (0 loss)" if row["all_lossless"] else f"~{row['expected_model_sqnr_db']:.1f} dB SQNR"
        kv_note = f" [total w/ KV: {_fmt_bytes(tot_ram)}]" if kv_b > 0 else ""
        lines.append(
            f"* {row['tier_label']:<28} {_fmt_bytes(raw_b)} -> {_fmt_bytes(aft):>9} "
            f"(-{sav_pct:4.1f}% | {row['average_effective_bpw']:5.2f} bpw | {sqnr_s}){kv_note}"
        )

    lines.append("=" * 86)
    lines.append(f"[ACTIVE RCO PRESCRIPTION: {report['active_prescription_label']}]")
    if not act["budget_feasible"]:
        lines.append(
            f"! WARNING: Requested weight budget ({_fmt_bytes(int(act['weight_budget_bytes']))}) is below "
            f"the minimum estimated size ({_fmt_bytes(int(act['min_achievable_bytes']))}); showing minimum-RAM floor plan."
        )
    act_sqnr = "100% BIT-EXACT LOSSLESS" if act["all_lossless"] else f"Estimated weight SQNR: ~{act['expected_model_sqnr_db']:.2f} dB"
    lines.append(
        f"WEIGHTS (BEFORE -> AFTER): {_fmt_bytes(raw_b)} -> {_fmt_bytes(int(act['after_bytes']))} "
        f"(saves {_fmt_bytes(int(act['saved_bytes']))} | -{act['saved_pct']:.1f}% | avg {act['average_effective_bpw']:.2f} bpw | {act_sqnr})"
    )
    if kv_b > 0:
        lines.append(
            f"TOTAL REQUIRED RAM (WEIGHTS + KV): {_fmt_bytes(raw_b + kv_b)} -> {_fmt_bytes(int(act['after_bytes']) + kv_b)}"
        )

    lines.append("")
    lines.append("[PER-GROUP RCO BIT-ALLOCATION & QUANTIZER SELECTION]")
    profiles = report["unit_profiles"]
    if any(p["sub8_lossless_only"] for p in profiles):
        lines.append("Already quantized sub-8-bit groups are restricted to lossless options.")
    if report["allow_entropy_coding"]:
        lines.append("Variable-length FSE options include framing. Dense inference speed is unmeasured.")
    allocs = act["allocations"]
    shown = 0
    for prof, al in zip(profiles, allocs, strict=True):
        if shown >= max_units:
            rem_allocs = allocs[shown:]
            rem = len(rem_allocs)
            if all(a["is_lossless"] for a in rem_allocs):
                lines.append(f"... [{rem} smaller groups pinned to lossless/passthrough omitted]")
            else:
                n_ll = sum(1 for a in rem_allocs if a["is_lossless"])
                n_q = rem - n_ll
                lines.append(
                    f"... [{rem} smaller groups ({n_q} quantized, {n_ll} lossless) omitted; pass --max-units {len(profiles)} to view all]"
                )
            break
        uname = prof["unit_name"]
        p8 = prof["p8"]
        lines.append(
            f"- {uname} [{prof['band']}, sens={prof['sensitivity_mult']:.2f}x, {prof['share_pct']:.1f}% of model]"
        )
        lines.append(
            f"  SIZE: {_fmt_bytes(int(al['before_bytes']))} -> {_fmt_bytes(int(al['after_bytes']))} "
            f"({al['effective_bpw']:.2f} bpw) | ASSIGNED: {al['assigned_option']}"
        )
        if p8:
            lines.append("  " + format_coverage(prof["coverage"], prof["before_bytes"]))
            lines.append(
                f"  PHYSICS: mu={p8['mu_raw_mean']:.1f}->{p8['mu_wht64_mean']:.1f}(WHT) | "
                f"kurt={p8['kurtosis_raw_mean']:.2f}->{p8['kurtosis_wht64_mean']:.2f} | "
                f"col_max/med={p8['col_max_over_median']:.2f}x | rank={p8['stable_rank']:.1f} (top32={p8['svd_top32_energy_pct']:.0f}%) | "
                f"2b RTN/AWQ/GSQ/STQ={p8['sqnr2_rtn_db']:.1f}/{p8['sqnr2_awq_db']:.1f}/{p8['sqnr2_gsq_db']:.1f}/{p8['sqnr2_stq_db']:.1f} dB"
            )
        shown += 1

    return "\n".join(lines)
