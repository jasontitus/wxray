"""Composable pipeline simulator DSL parser & runner (weight-xray sim)."""

from __future__ import annotations

import json
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from weight_xray import _wxray_core
from weight_xray.catalog import CheckpointCatalog, TensorMeta


def tensor_meta_to_native_dict(t: TensorMeta) -> dict[str, Any]:
    d: dict[str, Any] = {
        "name": t.name,
        "shard_path": t.shard_path,
        "byte_offset": t.byte_offset,
        "byte_length": t.byte_length,
        "rows": t.rows,
        "cols": t.cols,
        "logical_dtype": t.logical_dtype,
        "layer_idx": t.layer_idx,
        "expert_idx": t.expert_idx,
        "proj_role": t.proj_role,
    }
    if (t.logical_dtype.startswith("gguf_") or t.logical_elements_override > 0) and t.byte_length > 0:
        d["physical_bpw"] = (t.byte_length * 8.0) / max(1, t.num_logical_elements)
    return d


def _as_strict_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        try:
            if isinstance(val, bool) or isinstance(val, (dict, list, tuple)):
                raise TypeError
            return int(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid integer for {field_name!r}: {val!r}") from exc
    return val


def normalize_sim_spec(raw_spec: dict[str, Any], verify_sha256_override: bool | None = None) -> dict[str, Any]:
    if not isinstance(raw_spec, dict):
        raise ValueError("Pipeline simulation spec must be a JSON object")
    shared = raw_spec.get("shared_scope_context") or {}
    if not isinstance(shared, dict):
        raise ValueError("'shared_scope_context' must be a JSON object")
    constraints = raw_spec.get("constraints") or {}
    if not isinstance(constraints, dict):
        raise ValueError("'constraints' must be a JSON object")
    raw_pipeline = raw_spec.get("pipeline", [])
    if not isinstance(raw_pipeline, list):
        raise ValueError("'pipeline' must be a JSON array of stage objects")

    verify_sha = bool(constraints.get("require_bit_exact_sha256", True))
    if verify_sha256_override is not None:
        verify_sha = verify_sha256_override

    stages: list[dict[str, Any]] = []
    for idx, st in enumerate(raw_pipeline):
        if not isinstance(st, dict) or "op" not in st or not isinstance(st["op"], str) or not st["op"].strip():
            raise ValueError(f"Pipeline stage #{idx} must be an object with a non-empty string 'op'")
        esc = st.get("escape_record") or {}
        if not isinstance(esc, dict):
            raise ValueError(f"Pipeline stage #{idx} 'escape_record' must be an object")
        idx_bits = _as_strict_int(st.get("index_bits", 2), "index_bits")
        if idx_bits < 0 or idx_bits > 16:
            raise ValueError(f"Pipeline stage #{idx} 'index_bits' must be in [0, 16], got {idx_bits}")
        default_entries = max(1, (1 << idx_bits) - 1) if st["op"] == "lut_inband" else (1 << idx_bits)
        stages.append(
            {
                "op": st["op"],
                "wrap": str(st.get("wrap", "uint8")),
                "index_bits": idx_bits,
                "table_entries": _as_strict_int(st.get("table_entries", default_entries), "table_entries"),
                "subtile_elements": _as_strict_int(st.get("subtile_elements", 65536), "subtile_elements"),
                "escape_index_type": str(esc.get("index_type", "uint16")),
                "escape_value_type": str(esc.get("value_type", "uint8")),
                "escape_packing": str(esc.get("packing", "soa_aligned_16b")),
                "tile_elements": _as_strict_int(st.get("tile_elements", 128), "tile_elements"),
                "max_exceptions": _as_strict_int(st.get("max_exceptions", 2), "max_exceptions"),
                "max_top_outliers": _as_strict_int(st.get("max_top_outliers", 2), "max_top_outliers"),
                "boundary_bytes": _as_strict_int(st.get("boundary_bytes", 128), "boundary_bytes"),
            }
        )

    try:
        max_esc_p99 = float(constraints.get("max_escape_rate_p99", -1.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid float for 'max_escape_rate_p99'") from exc

    return {
        "name": str(raw_spec.get("name", "unnamed_pipeline")),
        "target_match": str(raw_spec.get("target_match", "*")),
        "scope": str(raw_spec.get("scope", "per_expert")),
        "shared_context_type": str(shared.get("type", "none")),
        "max_shared_bytes_per_layer": _as_strict_int(
            shared.get("max_bytes_per_layer", 0) or 0, "max_bytes_per_layer"
        ),
        "stages": stages,
        "max_escape_rate_p99": max_esc_p99,
        "max_static_escape_buffer_bytes": _as_strict_int(
            constraints.get(
                "max_static_escape_buffer_bytes_per_expert",
                constraints.get("max_static_escape_buffer_bytes", 0),
            )
            or 0,
            "max_static_escape_buffer_bytes",
        ),
        "verify_sha256": verify_sha,
    }


def execute_sim_pipeline(
    catalog: CheckpointCatalog,
    spec_or_path: dict[str, Any] | str | Path,
    full: bool = False,
    seed: int = 1017,
    verify_sha256: bool | None = None,
) -> dict[str, Any]:
    if isinstance(spec_or_path, (str, Path)):
        raw_spec = json.loads(Path(spec_or_path).read_text(encoding="utf-8"))
    else:
        raw_spec = spec_or_path

    norm = normalize_sim_spec(raw_spec, verify_sha256_override=verify_sha256)
    matched_groups = catalog.match_groups(norm["target_match"])
    if not matched_groups:
        raise ValueError(f"No tensors matched target_match pattern: {norm['target_match']!r}")

    target_tensors: list[TensorMeta] = []
    for g in matched_groups:
        target_tensors.extend(catalog.sample_tensors(g.tensors, full=full, seed=seed))

    with ExitStack() as stack:
        native_list: list[dict[str, Any]] = []
        extra_scale_bytes = 0
        scratch_dir: Path | None = None
        if any(t.logical_dtype == "gguf_tq2_0" for t in target_tensors):
            tmp_str = stack.enter_context(tempfile.TemporaryDirectory(prefix="wxray_sim_tq2_"))
            scratch_dir = Path(tmp_str)
            stack.callback(_wxray_core.evict_mmap_prefix, tmp_str)

        for idx, t in enumerate(target_tensors):
            if t.logical_dtype == "gguf_tq2_0" and scratch_dir is not None:
                with open(t.shard_path, "rb") as f:
                    f.seek(t.byte_offset)
                    raw = f.read(t.byte_length)
                n_blk = len(raw) // 66
                w_bytes = bytearray(n_blk * 64)
                for b in range(n_blk):
                    base = b * 66
                    w_bytes[b * 64 : b * 64 + 64] = raw[base : base + 64]
                wf = scratch_dir / f"tq2_w_{idx}.bin"
                wf.write_bytes(w_bytes)
                extra_scale_bytes += len(raw) - len(w_bytes)
                w_cols = max(256, t.cols)
                w_rows = max(1, (len(w_bytes) * 4) // w_cols)
                native_list.append(
                    {
                        "name": t.name,
                        "shard_path": str(wf),
                        "byte_offset": 0,
                        "byte_length": len(w_bytes),
                        "rows": w_rows,
                        "cols": w_cols,
                        "logical_dtype": "uint2",
                        "layer_idx": t.layer_idx,
                        "expert_idx": t.expert_idx,
                        "proj_role": t.proj_role,
                    }
                )
            else:
                native_list.append(tensor_meta_to_native_dict(t))

        rep = dict(_wxray_core.run_sim(native_list, norm, True))

    if extra_scale_bytes > 0:
        rep["raw_total_bytes"] = int(rep["raw_total_bytes"]) + extra_scale_bytes
        rep["compressed_total_bytes"] = int(rep["compressed_total_bytes"]) + extra_scale_bytes
        rep["metadata_header_bytes"] = int(rep["metadata_header_bytes"]) + extra_scale_bytes
        total_logical_elems = max(1, sum(t.num_logical_elements for t in target_tensors))
        rep["compression_ratio"] = rep["raw_total_bytes"] / max(1, rep["compressed_total_bytes"])
        rep["effective_bpw"] = (rep["compressed_total_bytes"] * 8.0) / total_logical_elems

    rep["target_match"] = norm["target_match"]
    rep["scope"] = norm["scope"]
    rep["mode"] = "full" if full else "sample"

    # Project full-checkpoint & whole-model Before -> After RAM savings
    full_group_bytes = sum(g.total_bytes for g in matched_groups)
    raw_eval_bytes = int(rep.get("raw_total_bytes", 0))
    comp_eval_bytes = int(rep.get("compressed_total_bytes", 0))
    if raw_eval_bytes == full_group_bytes:
        est_full_comp = comp_eval_bytes
    else:
        shared_eval = int(rep.get("shared_context_bytes", 0))
        payload_eval = max(0, comp_eval_bytes - shared_eval)
        payload_scale = full_group_bytes / max(1, raw_eval_bytes)
        eval_layers = {t.layer_idx for t in target_tensors if t.layer_idx >= 0}
        full_layers = {t.layer_idx for g in matched_groups for t in g.tensors if t.layer_idx >= 0}
        layer_scale = (len(full_layers) / len(eval_layers)) if (eval_layers and full_layers) else 1.0
        est_full_comp = int(round(payload_eval * payload_scale + shared_eval * layer_scale))

    saved_bytes = full_group_bytes - est_full_comp
    whole_before = catalog.total_bytes
    whole_after = max(0, whole_before - saved_bytes)

    rep["projected_full_group_raw_bytes"] = full_group_bytes
    rep["projected_full_group_compressed_bytes"] = est_full_comp
    rep["projected_full_group_saved_bytes"] = saved_bytes
    rep["whole_checkpoint_before_bytes"] = whole_before
    rep["whole_checkpoint_after_bytes"] = whole_after
    rep["whole_checkpoint_ram_saved_pct"] = round(100.0 * saved_bytes / max(1, whole_before), 2)
    return rep
