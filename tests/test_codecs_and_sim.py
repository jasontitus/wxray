"""Exhaustive round-trip verification for P7 SIMD filters x codecs x dicts and Section 5 `sim` DSL."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from weight_xray import _wxray_core
from weight_xray.catalog import load_checkpoint_catalog
from weight_xray.runner import analyze_equivalence_group
from weight_xray.sim_dsl import execute_sim_pipeline

ALL_FILTERS = ["raw", "field_split", "byte_shuffle", "bitshuffle", "col_xor", "col_delta"]
ALL_CODECS = [
    "lz4",
    "lz4_hc",
    pytest.param("lzbitmap", marks=pytest.mark.skipif(sys.platform != "darwin", reason="Apple libcompression only")),
    pytest.param("lzfse", marks=pytest.mark.skipif(sys.platform != "darwin", reason="Apple libcompression only")),
    "huf0",
    "fse",
    "turbopfor",
    "zstd1",
    "zstd3",
    "zstd19",
]


@pytest.mark.parametrize("filter_name", ALL_FILTERS)
@pytest.mark.parametrize("codec_name", ALL_CODECS)
def test_every_filter_x_codec_bit_exact_roundtrip(filter_name: str, codec_name: str) -> None:
    rng = np.random.default_rng(77)
    # Test both 16KB page-sized structured tensor and odd prime-sized 521-byte tail buffer
    col_base = rng.choice(np.array([120, 121, 122, 123], dtype=np.uint8), size=(1, 64))
    noise = rng.choice(np.array([0, 0, 0, 1, 255], dtype=np.uint8), size=(256, 64))
    structured_16k = ((col_base.astype(np.uint16) + noise.astype(np.uint16)) & 0xFF).astype(np.uint8).tobytes()

    dec_16k = _wxray_core.test_filter_codec_roundtrip(structured_16k, 64, 8, filter_name, codec_name)
    assert dec_16k == structured_16k

    odd_buf = rng.integers(0, 256, size=521, dtype=np.uint8).tobytes()
    dec_odd = _wxray_core.test_filter_codec_roundtrip(odd_buf, 17, 16, filter_name, codec_name)
    assert dec_odd == odd_buf


def test_p7_tomography_matrix_with_dictionaries(mxfp4_moe_checkpoint: Path) -> None:
    cat = load_checkpoint_catalog(mxfp4_moe_checkpoint)
    s_grp = cat.match_groups("layers.*.experts.*.scales")[0]

    probes, _ = analyze_equivalence_group(
        cat,
        s_grp,
        enabled_probes={"P1", "P3", "P7"},
        full=True,
        p7_chunks=["4k", "16k", "expert", "layer"],
        p7_filters=["raw", "bitshuffle", "col_xor", "field_split"],
        p7_codecs=["lz4", "lzbitmap", "lzfse", "huf0", "fse", "turbopfor", "zstd3", "zstd19"],
        p7_dicts=["none", "layer_zdict", "consensus_prefix", "layer_shared_table"],
        disk_bw_gbps=7.5,
        multi_threads=4,
    )
    rows = probes["p7_codec_all"]
    assert len(rows) > 30
    assert all(r["bit_exact_verified"] is True for r in rows)
    assert any(r["dict"] == "layer_zdict" for r in rows)
    assert any(r["dict"] == "consensus_prefix" for r in rows)
    assert any(r["dict"] == "layer_shared_table" and r["codec"] == "huf0" for r in rows)
    # A loaded machine may have no winners at 7.5 GB/s. Check the modeled
    # read + decode time and the acceleration decision for every result.
    for row in rows:
        read_seconds = row["compressed_bytes"] / (7.5 * 1e9)
        decode_seconds = row["raw_bytes"] / (row["decomp_1t_gbps"] * 1e9)
        expected = row["raw_bytes"] / (read_seconds + decode_seconds) / 1e9
        assert row["net_io_1t_gbps"] == pytest.approx(expected)
        assert row["io_accelerating"] is (expected > 7.5)


def test_p7_acceleration_depends_on_disk_bandwidth(mxfp4_moe_checkpoint: Path) -> None:
    cat = load_checkpoint_catalog(mxfp4_moe_checkpoint)
    grp = cat.match_groups("layers.*.experts.*.scales")[0]
    for disk_speed, accelerates in ((0.01, True), (1000.0, False)):
        probes, _ = analyze_equivalence_group(
            cat, grp, {"P7"}, p7_chunks=["16k"], p7_filters=["raw"], p7_codecs=["huf0"],
            p7_dicts=["none"], disk_bw_gbps=disk_speed, multi_threads=1,
        )
        (row,) = probes["p7_codec_all"]
        assert row["ratio"] > 1.5
        assert row["io_accelerating"] is accelerates


def test_section5_sim_dsl_golden_and_all_terminal_ops(mxfp4_moe_checkpoint: Path) -> None:
    cat = load_checkpoint_catalog(mxfp4_moe_checkpoint)

    # 1. Exact Section 5 specification JSON (`e8m0_col_consensus_lut2_oob`)
    sec5_spec = {
        "name": "e8m0_col_consensus_lut2_oob",
        "target_match": "layers.*.mlp.experts.*.{gate,up,down}_proj.scales",
        "scope": "per_expert",
        "shared_scope_context": {
            "type": "per_layer_role_col_mode",
            "max_bytes_per_layer": 768,
        },
        "pipeline": [
            {"op": "sub_shared_col_mode", "wrap": "uint8"},
            {
                "op": "lut_oob",
                "index_bits": 2,
                "table_entries": 4,
                "escape_record": {"index_type": "uint16", "value_type": "uint8", "packing": "soa_aligned_16b"},
                "subtile_elements": 65536,
            },
            {"op": "align_pad", "boundary_bytes": 128},
        ],
        "constraints": {
            "max_escape_rate_p99": 0.05,
            "max_static_escape_buffer_bytes_per_expert": 8192,
            "require_bit_exact_sha256": True,
        },
    }
    rep = execute_sim_pipeline(cat, sec5_spec, full=True)
    assert rep["sha256_checked"] is True
    assert rep["sha256_parity_ok"] is True
    assert rep["raw_sha256"] == rep["decoded_sha256"]
    assert rep["constraints_passed"] is True
    assert rep["effective_bpw"] < 2.25
    # 64 + 64 + 16 = 144 bytes/layer shared col_mode <= 768 B
    assert rep["max_actual_shared_bytes_per_layer"] == 144

    # 2. Verify constraint violation detection when escape buffer cap is impossibly small (4 bytes)
    tight_spec = dict(sec5_spec)
    tight_spec["constraints"] = {
        "max_escape_rate_p99": 0.00001,
        "max_static_escape_buffer_bytes_per_expert": 4,
        "require_bit_exact_sha256": True,
    }
    rep_fail = execute_sim_pipeline(cat, tight_spec, full=True)
    assert rep_fail["sha256_parity_ok"] is True
    assert rep_fail["constraints_passed"] is False
    assert len(rep_fail["constraint_failures"]) >= 2

    # 3. In-band sentinel LUT + row_delta pipeline
    inband_spec = {
        "name": "e8m0_inband_lut2",
        "target_match": "layers.*.mlp.experts.*.{gate,up,down}_proj.scales",
        "scope": "per_tensor",
        "pipeline": [
            {"op": "row_delta"},
            {"op": "lut_inband", "index_bits": 2},
            {"op": "align_pad", "boundary_bytes": 64},
        ],
        "constraints": {"require_bit_exact_sha256": True},
    }
    rep_inb = execute_sim_pipeline(cat, inband_spec, full=True)
    assert rep_inb["sha256_parity_ok"] is True
    assert rep_inb["constraints_passed"] is True

    # 4. PFOR tiled pipeline
    pfor_spec = {
        "name": "e8m0_pfor_128",
        "target_match": "layers.*.mlp.experts.*.{gate,up,down}_proj.scales",
        "scope": "per_tensor",
        "pipeline": [
            {"op": "pfor_tiled", "tile_elements": 128, "max_exceptions": 2},
            {"op": "align_pad", "boundary_bytes": 64},
        ],
        "constraints": {"require_bit_exact_sha256": True},
    }
    rep_pfor = execute_sim_pipeline(cat, pfor_spec, full=True)
    assert rep_pfor["sha256_parity_ok"] is True

    # 5. Bimodal FP4 32-element block pipeline on 4-bit E2M1 weights
    bimodal_spec = {
        "name": "mxfp4_bimodal_block32",
        "target_match": "layers.*.mlp.experts.*.{gate,up,down}_proj.weight",
        "scope": "per_tensor",
        "pipeline": [
            {"op": "bimodal_fp4_block32", "max_top_outliers": 1},
            {"op": "align_pad", "boundary_bytes": 128},
        ],
        "constraints": {"require_bit_exact_sha256": True},
    }
    rep_bm = execute_sim_pipeline(cat, bimodal_spec, full=False)
    assert rep_bm["sha256_parity_ok"] is True
    assert rep_bm["effective_bpw"] < 3.68
