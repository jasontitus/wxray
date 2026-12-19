"""Measurements behind docs/review-2026-12.md, scaled down for regression tests."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from weight_xray.advisor import _build_unit_options
from weight_xray.catalog import load_checkpoint_catalog
from weight_xray.render_json import build_json_document
from weight_xray.render_xray import render_xray_digest
from weight_xray.runner import analyze_equivalence_group, compute_group_footprint_estimates, find_duplicate_tensors
from weight_xray.sim_dsl import execute_sim_pipeline


def test_anomalous_first_layer_vs_full_sim(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    header = {}
    payload = bytearray()
    for i in range(12):
        x = rng.normal(0, 0.02, (512, 512)).astype("f4")
        if i == 0:
            x = np.sign(x)
        start = len(payload)
        payload.extend((x.view("u4") >> 16).astype("u2").tobytes())
        header[f"model.layers.{i}.mlp.up_proj.weight"] = {
            "shape": list(x.shape),
            "dtype": "BF16",
            "data_offsets": [start, len(payload)],
        }
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
    cat = load_checkpoint_catalog(tmp_path)
    (grp,) = cat.groups
    probes, diag = analyze_equivalence_group(
        cat,
        grp,
        {"P1", "P2", "P3", "P7"},
        p7_chunks=["16k", "expert", "layer", "tensor"],
        p7_filters=["field_split"],
        p7_codecs=["huf0"],
        p7_dicts=["none"],
        multi_threads=1,
    )
    fp = compute_group_footprint_estimates(grp, probes)
    spec = {
        "name": "review_bf16",
        "scope": "per_tensor",
        "target_match": "*",
        "pipeline": [
            {"op": "bf16_exponent_split"},
            {"op": "lut_oob", "index_bits": 3, "table_entries": 8},
            {"op": "align_pad", "boundary_bytes": 128},
        ],
    }
    actual = execute_sim_pipeline(cat, spec, full=True)
    assert actual["sha256_parity_ok"]
    assert fp["simd_after_bytes"] == actual["compressed_total_bytes"]
    assert 0.59 < fp["fast_codec_after_bytes"] / grp.total_bytes < 0.67
    for point in probes["p7_codec_all"]:
        assert point["sampled_layers"] == list(range(12))
        assert 0 < point["raw_bytes"] <= 4 * 1024**2
        assert point["bit_exact_verified"]
    results = [(grp, probes, diag)]
    doc = build_json_document(cat, results)
    assert doc["checkpoint"]["required_ram_before_after"]["coverage"]["p7_layers"] == list(range(12))
    used = max(probes["p7_codec_all"], key=lambda p: p["ratio"])["raw_bytes"]
    assert doc["equivalence_groups"][0]["coverage"]["p7_bytes"] == used
    assert f"P7 fast {used:,}/6,291,456 B" in render_xray_digest(cat, results)


def test_fp32_planes_and_narrow_containers(tmp_path: Path) -> None:
    x = np.random.default_rng(8).normal(0, 0.02, (512, 256)).astype("f4")
    wide = (x.view("u4") & 0xFFFF0000).view("f4")
    half = ((x.astype("f2").view("u2") & 0xFF00) | 5).view("f2")
    save_file({"wide.weight": wide, "real.weight": x, "half.weight": half}, tmp_path / "model.safetensors")
    cat = load_checkpoint_catalog(tmp_path)
    for grp in cat.groups:
        probes, diag = analyze_equivalence_group(
            cat,
            grp,
            {"P1", "P2", "P3", "P7"},
            full=True,
            p7_chunks=["16k"],
            p7_filters=["field_split"],
            p7_codecs=["huf0", "fse"],
            p7_dicts=["none", "layer_shared_table"],
        )
        low = probes["p2_support"]["constant_low_bytes"]
        fp = compute_group_footprint_estimates(grp, probes)
        if grp.pattern == "half.weight":
            assert low == [5]
            assert fp["simd_effective_bpw"] == 8
            continue
        planes = probes["p1_bitplanes"]["byte_plane_h0_bits"]
        assert len(planes) == 4
        points = probes["p7_codec_all"]
        assert len(points) == 4
        assert all(p["bit_exact_verified"] for p in points)
        assert all(p["shared_dict_bytes"] > 0 for p in points if p["dict"] == "layer_shared_table")
        if grp.pattern == "wide.weight":
            assert low == [0, 0] and planes[:2] == [0, 0]
            assert 10.8 < fp["simd_effective_bpw"] < 11.6
            assert 0.31 < fp["ceiling_after_bytes"] / grp.total_bytes < 0.34
            assert any("BF16" in line for line in diag)
            assert all(1 / p["ratio"] < 0.36 for p in points)
        else:
            assert not low and min(planes[:2]) > 7.9
            assert 27 < fp["simd_effective_bpw"] < 28
            assert all(0.82 < 1 / p["ratio"] < 0.85 for p in points)


def test_stratified_slabs_and_frequency_ordered_rows(tmp_path: Path) -> None:
    rng = np.random.default_rng(33)
    rows = 24000
    scale = 0.01 + 0.2 * np.exp(-np.arange(rows) / 200)
    x = (rng.standard_normal((rows, 128)) * scale[:, None]).astype("f4")
    x[:18000].view("u4")[:] &= 0xFFFF0000
    save_file({"model.embed_tokens.weight": x}, tmp_path / "model.safetensors")
    cat = load_checkpoint_catalog(tmp_path)
    (grp,) = cat.groups
    expectation = np.mean(x**4) / np.mean(x**2) ** 2
    for full in (False, True):
        probes, _ = analyze_equivalence_group(cat, grp, {"P1", "P2", "P8"}, full=full)
        assert not probes["p2_support"]["constant_low_bytes"]
        assert probes["coverage"]["statistics_bytes"] == (x.nbytes if full else 8 * 1024**2)
        p8 = probes["p8_quant_advisor"]
        assert p8["kurtosis_raw_mean"] == pytest.approx(expectation, rel=0.12)
        assert 0 < p8["evaluated_elements"] < x.size


def test_index_rates_and_advisor_opt_in(tmp_path: Path) -> None:
    x = np.random.default_rng(9).laplace(size=(512, 256)).astype("f4")
    save_file({"model.embed_tokens.weight": x}, tmp_path / "model.safetensors")
    cat = load_checkpoint_catalog(tmp_path)
    (grp,) = cat.groups
    probes, _ = analyze_equivalence_group(cat, grp, {"P1", "P2", "P8"})
    p8 = probes["p8_quant_advisor"]
    fp = compute_group_footprint_estimates(grp, probes)
    args = (grp.pattern, grp, "global", probes, fp, x.nbytes, x.size, False)
    default, _ = _build_unit_options(*args)
    assert not any(o.family == "RTN_FSE" for o in default)
    options, _ = _build_unit_options(*args, allow_entropy_coding=True)
    by_id = {o.option_id: o for o in options}
    for bits in (5, 6, 8):
        groups = x.reshape(-1, 64)
        limit = 2 ** (bits - 1) - 0.5
        step = np.abs(groups).max(axis=1, keepdims=True) / limit
        levels = np.clip(np.round(groups / step - 0.5) + 0.5, -limit, limit)
        expected = 10 * np.log10((groups**2).sum() / ((groups - levels * step) ** 2).sum())
        assert by_id[f"q{bits}"].sqnr_db == pytest.approx(expected, abs=0.02)
        p = np.bincount((levels + limit).astype(int).ravel()) / x.size
        h0 = -np.sum(p[p > 0] * np.log2(p[p > 0]))
        assert p8["rtn_index_h0_bpw"][str(bits)] == pytest.approx(h0, abs=0.001)
        rate = p8["rtn_fse_index_bpw"][str(bits)]
        assert h0 < rate < bits
        assert by_id[f"fse{bits}"].effective_bpw == pytest.approx(rate + 0.25, abs=0.001)
        assert by_id[f"fse{bits}"].sqnr_db == by_id[f"q{bits}"].sqnr_db


def test_duplicate_payloads_require_full_equality(tmp_path: Path) -> None:
    x = np.ones((128, 128), dtype="f4")
    y = x.copy()
    y[16, 4] = 2
    save_file({"embed.weight": x, "lm_head.weight": x.copy(), "almost.weight": y}, tmp_path / "model.safetensors")
    duplicates = find_duplicate_tensors(load_checkpoint_catalog(tmp_path))
    (pair,) = duplicates
    assert {pair["name"], pair["identical_to"]} == {"embed.weight", "lm_head.weight"}
    assert pair["bytes"] == x.nbytes


def test_small_codec_budget_spans_layers_and_offsets(tmp_path: Path) -> None:
    from weight_xray import _wxray_core

    rng = np.random.default_rng(42)
    chunk = 4096
    path = tmp_path / "layers.bin"
    # Each tensor starts with 8 constant chunks, followed by 8 incompressible ones.
    layer = bytes(chunk * 8) + rng.bytes(chunk * 8)
    path.write_bytes(layer * 32)
    tensors = [
        {
            "name": f"layers.{i}.weight",
            "layer_idx": i,
            "shard_path": str(path),
            "byte_offset": i * len(layer),
            "byte_length": len(layer),
            "logical_dtype": "uint8",
            "cols": 256,
        }
        for i in range(32)
    ]

    def measure(selected):
        (point,) = _wxray_core.run_p7(selected, ["4k"], ["raw"], ["huf0"], ["none"], 7.5, 1, 4 * chunk)
        assert point["bit_exact_verified"] and point["raw_bytes"] == 4 * chunk
        return point

    layers = measure(tensors)["sampled_layers"]
    assert len(layers) == 4 and layers[0] < 8 and layers[-1] >= 24
    assert measure(tensors[:1])["ratio"] == pytest.approx(2.0, abs=0.01)


def test_fp32_special_values_with_nonzero_low_bits(tmp_path: Path) -> None:
    bits = np.array([0x80000000, 0x80000001, 0x00000002, 0x7F800010, 0x7F800000], dtype="u4")
    save_file({"special.weight": bits.view("f4")}, tmp_path / "model.safetensors")
    cat = load_checkpoint_catalog(tmp_path)
    probes, _ = analyze_equivalence_group(cat, cat.groups[0], {"P1", "P2"})
    support = probes["p2_support"]
    assert support["neg_zero_count"] == 1
    assert support["subnormal_count"] == 2
    assert support["nan_count"] == 1
    assert not support["constant_low_bytes"]


@pytest.mark.parametrize("shape", [(8192, 64), (64, 8192), (64, 4097)])
def test_p8_periodic_signal_and_short_last_group(tmp_path: Path, shape: tuple[int, int]) -> None:
    x = np.random.default_rng(42).normal(size=shape).astype("f4")
    if shape[1] == 64:
        x[1::2] = 0
    elif shape[1] == 8192:
        x.reshape(64, -1, 64)[:, 1::2] = 0
    else:
        x[:, :-1] = 0
    save_file({"model.embed_tokens.weight": x}, tmp_path / "model.safetensors")
    cat = load_checkpoint_catalog(tmp_path)
    probes, _ = analyze_equivalence_group(cat, cat.groups[0], {"P8"})
    p8 = probes["p8_quant_advisor"]
    assert p8["rms_mean"] == pytest.approx(np.sqrt(np.mean(x**2)), rel=0.05)
    assert p8["rtn_sqnr_db"]


def test_periodic_chunks_and_sub_element_codec_cap(tmp_path: Path) -> None:
    from weight_xray import _wxray_core
    from weight_xray.sim_dsl import tensor_meta_to_native_dict

    chunks = np.random.default_rng(42).integers(0, 256, (256, 4096), dtype="u1")
    chunks[1::2] = 0
    save_file({"chunks.weight": chunks, "float.weight": np.ones((32, 64), dtype="f4")}, tmp_path / "model.safetensors")
    cat = load_checkpoint_catalog(tmp_path)
    tensors = {g.pattern: tensor_meta_to_native_dict(g.tensors[0]) for g in cat.groups}

    def measure(name, kind, cap):
        return _wxray_core.run_p7([tensors[name]], [kind], ["raw"], ["huf0"], ["none"], 7.5, 1, cap)

    (sample,) = measure("chunks.weight", "4k", chunks.nbytes // 2)
    (full,) = measure("chunks.weight", "4k", chunks.nbytes)
    assert sample["raw_bytes"] == chunks.nbytes // 2
    assert 1 / sample["ratio"] == pytest.approx(1 / full["ratio"], abs=0.02)
    assert measure("float.weight", "tensor", 1) == []
    assert measure("float.weight", "tensor", 259)[0]["raw_bytes"] == 256


def test_partial_probes_keep_fp32_narrowing_and_entropy_context(tmp_path: Path) -> None:
    x = np.random.default_rng(42).normal(size=(256, 128)).astype("f4")
    x.view("u4")[:] &= 0xFFFF0000
    save_file({"model.embed_tokens.weight": x}, tmp_path / "model.safetensors")
    cat = load_checkpoint_catalog(tmp_path)
    (grp,) = cat.groups
    combined, _ = analyze_equivalence_group(cat, grp, {"P1", "P2", "P3"})
    expected = compute_group_footprint_estimates(grp, combined)
    p1, diag = analyze_equivalence_group(cat, grp, {"P1"})
    assert "BF16" in compute_group_footprint_estimates(grp, p1)["simd_mechanism"]
    assert any("BF16" in line for line in diag)
    p3, diag = analyze_equivalence_group(cat, grp, {"P3"})
    assert compute_group_footprint_estimates(grp, p3)["ceiling_after_bytes"] == expected["ceiling_after_bytes"]
    assert any("/32 bpw" in line for line in diag)
    doc = build_json_document(cat, [(grp, p3, diag)])
    reported = doc["equivalence_groups"][0]["probes"]
    assert set(reported) == {"p3_lut_curves"}
    assert reported["p3_lut_curves"]["histogram_bit_width"] == 16
    assert reported["p3_lut_curves"]["estimated_h0_bpw"] == reported["p3_lut_curves"]["global_h0_bpw"]


def test_advisor_keeps_negative_sqnr_and_charges_tail_scales(tmp_path: Path) -> None:
    x = np.random.default_rng(42).normal(0, 0.01, (257, 129)).astype("f4")
    x[:, ::64] = 100
    save_file({"model.embed_tokens.weight": x}, tmp_path / "model.safetensors")
    cat = load_checkpoint_catalog(tmp_path)
    (grp,) = cat.groups
    probes, _ = analyze_equivalence_group(cat, grp, {"P8"})
    fp = compute_group_footprint_estimates(grp, probes)
    options, _ = _build_unit_options(grp.pattern, grp, "global", probes, fp, x.nbytes, x.size, False, True)
    by_id = {o.option_id: o for o in options}
    measured = probes["p8_quant_advisor"]["rtn_sqnr_db"]["2"]
    assert measured < 0
    assert by_id["fse2"].sqnr_db == pytest.approx(measured, abs=0.01)
    assert by_id["fse2"].nmse > 1
    assert by_id["gsq2"].after_bytes == (2 * x.size + 7) // 8 + 2 * 257 * 3


def test_codec_tables_are_local_to_each_layer(tmp_path: Path) -> None:
    from weight_xray import _wxray_core
    from weight_xray.sim_dsl import tensor_meta_to_native_dict

    x = np.random.default_rng(42).integers(1, 8, (128, 512), dtype="u1")
    save_file({f"model.layers.{i}.mlp.up_proj.weight": x.copy() for i in range(2)}, tmp_path / "model.safetensors")
    (grp,) = load_checkpoint_catalog(tmp_path).groups
    tensors = [tensor_meta_to_native_dict(t) for t in grp.tensors]

    def measure(selected):
        results = _wxray_core.run_p7(
            selected, ["4k"], ["raw"], ["huf0", "fse", "zstd3"],
            ["layer_shared_table", "layer_zdict"], 7.5, 2, 1024**2,
        )
        return {point["codec"]: point for point in results}

    one, two = measure(tensors[:1]), measure(tensors)
    assert set(one) == set(two) == {"huf0", "fse", "zstd3"}
    for codec in one:
        assert two[codec]["bit_exact_verified"]
        assert two[codec]["shared_dict_bytes"] == 2 * one[codec]["shared_dict_bytes"] > 0
        assert two[codec]["compressed_bytes"] == 2 * one[codec]["compressed_bytes"]


@pytest.mark.parametrize("value", [np.nan, np.inf, 1e-30])
def test_advisor_rejects_unreliable_quantization_estimates(tmp_path: Path, value: float) -> None:
    x = np.full((256, 128), value, dtype="f4")
    if not np.isfinite(value):
        x[1:] = 1.0
    save_file({"model.embed_tokens.weight": x}, tmp_path / "model.safetensors")
    cat = load_checkpoint_catalog(tmp_path)
    (grp,) = cat.groups
    probes, diag = analyze_equivalence_group(cat, grp, {"P8"})
    p8 = probes["p8_quant_advisor"]
    assert p8["recommended_method"] == "Lossless only"
    assert not p8["rtn_sqnr_db"]
    assert "Lossless only" in render_xray_digest(cat, [(grp, probes, diag)])
    fp = compute_group_footprint_estimates(grp, probes)
    options, _ = _build_unit_options(grp.pattern, grp, "global", probes, fp, x.nbytes, x.size, False, True)
    assert [o.option_id for o in options] == ["lossless"]
