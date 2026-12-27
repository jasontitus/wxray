"""Comprehensive adversarial regression tests locking in C++20 core, catalog, probe, advisor,
simulator, cross-platform kernel verifier, and CLI validation fixes.
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file
from typer.testing import CliRunner

from weight_xray import _wxray_core
from weight_xray.advisor import _build_unit_options, run_checkpoint_advisor
from weight_xray.catalog import load_checkpoint_catalog
from weight_xray.cli import app
from weight_xray.optimize.engine import verify_local_kernel
from weight_xray.optimize.manifest import OptimizerManifest
from weight_xray.optimize.proposer import REFERENCE_NEON_LUT2_SOURCE
from weight_xray.render_xray import estimate_token_count, render_xray_digest
from weight_xray.runner import analyze_equivalence_group, compute_group_footprint_estimates
from weight_xray.sim_dsl import execute_sim_pipeline, normalize_sim_spec, tensor_meta_to_native_dict

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_raw_safetensors(out_file: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr_obj = {}
    chunks = []
    off = 0
    for name, (dt, shape, payload) in tensors.items():
        hdr_obj[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(payload)]}
        chunks.append(payload)
        off += len(payload)
    hdr_bytes = json.dumps(hdr_obj).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_padded = hdr_bytes + (b" " * pad)
    with out_file.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_padded)))
        f.write(hdr_padded)
        for ch in chunks:
            f.write(ch)


def test_portable_sha256_matches_fips_digest(tmp_path: Path) -> None:
    """Ensures C++ Sha256Streamer computes real FIPS 180-4 SHA-256 digests on every OS (never 64 zeros)."""
    payload = bytes((i * 73 + 19) & 0xFF for i in range(4096))
    expected_sha = hashlib.sha256(payload).hexdigest()
    assert expected_sha != "0" * 64

    st_file = tmp_path / "sha_check.safetensors"
    _write_raw_safetensors(st_file, {"layers.0.mlp.gate_proj.scales": ("U8", [64, 64], payload)})
    cat = load_checkpoint_catalog(st_file)

    rep = execute_sim_pipeline(
        cat,
        {
            "name": "sha_fips_check",
            "target_match": "*",
            "scope": "per_tensor",
            "pipeline": [{"op": "lut_oob", "index_bits": 2, "table_entries": 4}],
            "constraints": {"require_bit_exact_sha256": True},
        },
        full=True,
    )
    assert rep["sha256_parity_ok"] is True
    assert rep["raw_sha256"] == expected_sha
    assert rep["decoded_sha256"] == expected_sha


def test_corrupt_containers_path_traversal_and_descriptor_bounds(tmp_path: Path) -> None:
    """Adversarially tests malformed Safetensors, GGUF headers, index.json path traversal, and negative C++ offsets."""
    # 1. Truncated & out-of-bounds Safetensors files
    too_small = tmp_path / "tiny.safetensors"
    too_small.write_bytes(b"1234")
    with pytest.raises(ValueError, match="too small"):
        load_checkpoint_catalog(too_small)

    huge_hdr = tmp_path / "huge_hdr.safetensors"
    huge_hdr.write_bytes(struct.pack("<Q", 999_999) + b"{}")
    with pytest.raises(ValueError, match="header length"):
        load_checkpoint_catalog(huge_hdr)

    bad_offsets = tmp_path / "bad_offsets.safetensors"
    hdr = json.dumps({"w": {"dtype": "U8", "shape": [16], "data_offsets": [8, 4]}}).encode("utf-8")
    bad_offsets.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 16)
    with pytest.raises(ValueError, match="Out-of-bounds data_offsets"):
        load_checkpoint_catalog(bad_offsets)

    oob_offsets = tmp_path / "oob_offsets.safetensors"
    hdr2 = json.dumps({"w": {"dtype": "U8", "shape": [16], "data_offsets": [0, 64]}}).encode("utf-8")
    oob_offsets.write_bytes(struct.pack("<Q", len(hdr2)) + hdr2 + b"\x00" * 16)
    with pytest.raises(ValueError, match="Out-of-bounds data_offsets"):
        load_checkpoint_catalog(oob_offsets)

    # 2. index.json path traversal & missing shards
    traversal_dir = tmp_path / "traversal_ckpt"
    traversal_dir.mkdir()
    outside_shard = tmp_path / "escape.safetensors"
    _write_raw_safetensors(outside_shard, {"w": ("U8", [4], b"abcd")})
    (traversal_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "../escape.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes checkpoint directory"):
        load_checkpoint_catalog(traversal_dir)

    missing_dir = tmp_path / "missing_ckpt"
    missing_dir.mkdir()
    (missing_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "shard-001.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="Missing safetensors shard"):
        load_checkpoint_catalog(missing_dir)

    # 3. Corrupt GGUF files
    bad_gguf = tmp_path / "corrupt.gguf"
    bad_gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + b"\x05\x00")
    with pytest.raises(ValueError, match="Truncated GGUF"):
        load_checkpoint_catalog(bad_gguf)

    # 4. Native C++ descriptor bounds & unknown dtype rejection
    valid_st = tmp_path / "valid.safetensors"
    _write_raw_safetensors(valid_st, {"w": ("U8", [16], b"\x01" * 16)})
    with pytest.raises((ValueError, TypeError, OverflowError)):
        _wxray_core.run_p1_p2_p3(
            [
                {
                    "name": "w",
                    "shard_path": str(valid_st),
                    "byte_offset": -4,
                    "byte_length": 16,
                    "rows": 4,
                    "cols": 4,
                    "logical_dtype": "uint8",
                }
            ],
            1,
            False,
        )
    with pytest.raises(ValueError, match="Unsupported logical_dtype"):
        _wxray_core.run_p1_p2_p3(
            [
                {
                    "name": "w",
                    "shard_path": str(valid_st),
                    "byte_offset": 0,
                    "byte_length": 16,
                    "rows": 4,
                    "cols": 4,
                    "logical_dtype": "mystery_fp99",
                }
            ],
            1,
            False,
        )


def test_64bit_bool_fp8_e5m2_u8_scale_ratio_mha_collapse_and_gguf_cleanup(tmp_path: Path) -> None:
    """Tests F64/I64/U64/BOOL/FP8_E5M2 dtypes, 4-way {q,k,v,o}_proj collapse, U8 block-32 scale classification,
    full GGUF Q4_K type table, and leak-free temporary GGUF directory cleanup.
    """
    rng = np.random.default_rng(123)
    ckpt = tmp_path / "wide_dtypes"
    ckpt.mkdir()

    # FP64 matrix with 4 constant zero low bytes (upcast FP32 stored in FP64)
    f32_vals = rng.normal(0.0, 0.05, size=(128, 128)).astype(np.float32)
    f64_upcast = f32_vals.astype(np.float64)
    # Zero lower 4 bytes of IEEE754 binary64 mantissa
    f64_u64 = (f64_upcast.view(np.uint64) & np.uint64(0xFFFFFFFF00000000)).copy()

    # 8-bit U8 weights paired with 1-byte U8 scale per 32 elements (ratio_b = 32 -> must stay uint8, NOT fp4_e2m1!)
    u8_w = rng.integers(0, 256, size=(64, 128), dtype=np.uint8)
    u8_s = rng.integers(120, 128, size=(64, 4), dtype=np.uint8)

    raw_tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.embed_f64.weight": ("F64", [128, 128], f64_u64.tobytes()),
        "model.idx_i64.weight": ("I64", [64, 32], rng.integers(-10, 10, size=(64, 32), dtype=np.int64).tobytes()),
        "model.mask_bool.weight": ("BOOL", [64, 64], rng.integers(0, 2, size=(64, 64), dtype=np.uint8).tobytes()),
        "model.fp8_e5m2.weight": ("F8_E5M2", [64, 128], rng.integers(0, 120, size=(64, 128), dtype=np.uint8).tobytes()),
        "model.layers.0.mlp.fc1.weight": ("U8", [64, 128], u8_w.tobytes()),
        "model.layers.0.mlp.fc1.scales": ("U8", [64, 4], u8_s.tobytes()),
    }
    # 4 equal-shape MHA projections -> must collapse to {q,k,v,o}_proj instead of orphaning o_proj
    for role in ("q_proj", "k_proj", "v_proj", "o_proj"):
        mha_w = rng.normal(0.0, 0.02, size=(64, 64)).astype(np.float16)
        raw_tensors[f"model.layers.0.self_attn.{role}.weight"] = ("F16", [64, 64], mha_w.tobytes())

    _write_raw_safetensors(ckpt / "model.safetensors", raw_tensors)
    cat = load_checkpoint_catalog(ckpt)
    by_name = cat.tensor_by_name
    assert by_name["model.embed_f64.weight"].logical_dtype == "fp64"
    assert by_name["model.embed_f64.weight"].num_logical_elements == 128 * 128
    assert by_name["model.idx_i64.weight"].logical_dtype == "int64"
    assert by_name["model.mask_bool.weight"].logical_dtype == "uint8"
    assert by_name["model.fp8_e5m2.weight"].logical_dtype == "fp8_e5m2"
    assert by_name["model.layers.0.mlp.fc1.weight"].logical_dtype == "uint8"
    assert by_name["model.layers.0.mlp.fc1.weight"].quant_block_size == 32

    patterns = {g.pattern for g in cat.groups}
    assert "layers.0.self_attn.{q,k,v,o}_proj.weight" in patterns
    assert "layers.0.self_attn.o_proj.weight" not in patterns

    # Run P1..P8 on FP64 and FP8_E5M2
    f64_grp = cat.match_groups("embed_f64.weight")[0]
    pr64, diag64 = analyze_equivalence_group(cat, f64_grp, {"P1", "P2", "P3", "P4", "P8"}, full=True)
    assert pr64["p1_bitplanes"]["physical_bit_width"] == 64
    assert len(pr64["p1_bitplanes"]["byte_plane_h0_bits"]) == 8
    assert pr64["p2_support"]["constant_low_bytes"] == [0, 0, 0, 0]
    assert pr64["p8_quant_advisor"]["is_floating_point"] is True
    assert pr64["p8_quant_advisor"]["sqnr4_gsq_db"] > 15.0
    assert any("32-bit storage" in b for b in diag64)

    e5_grp = cat.match_groups("fp8_e5m2.weight")[0]
    pre5, _ = analyze_equivalence_group(cat, e5_grp, {"P1", "P2", "P8"}, full=True)
    assert pre5["p1_bitplanes"]["exponent_entropy_bits"] > 0.0

    # GGUF Q4_K (type 12: 256 elems / 144 bytes) + Q4_0 scratch cleanup verification
    gguf_file = tmp_path / "q4k_and_q40.gguf"
    q4k_payload = bytes(rng.integers(0, 256, size=16 * 144, dtype=np.uint8))  # 16 x 256 = 4096 elems = 16 blocks
    q40_payload = bytes(rng.integers(0, 256, size=128 * 18, dtype=np.uint8))  # 16 x 256 = 4096 elems = 128 blocks
    with gguf_file.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 2, 0))
        for tname, gtype, rel_off in ((b"blk.0.ffn_up.weight", 12, 0), (b"blk.0.ffn_down.weight", 2, len(q4k_payload))):
            f.write(struct.pack("<Q", len(tname)) + tname)
            f.write(struct.pack("<IQQIQ", 2, 256, 16, gtype, rel_off))
        pad = (32 - (f.tell() % 32)) % 32
        f.write(b"\x00" * pad)
        f.write(q4k_payload)
        f.write(q40_payload)

    tmp_root = Path(tempfile.gettempdir())
    before_gguf_dirs = set(tmp_root.glob("wxray_gguf_*"))

    g_cat = load_checkpoint_catalog(gguf_file)
    q4k_grp = g_cat.match_groups("layers.0.ffn_up.weight")[0]
    assert q4k_grp.logical_dtype == "gguf_q4_k"
    assert q4k_grp.quant_block_size == 256
    assert q4k_grp.tensors[0].num_logical_elements == 4096

    for grp in g_cat.groups:
        analyze_equivalence_group(g_cat, grp, {"P1", "P2", "P3", "P5", "P7"}, full=True)

    after_gguf_dirs = set(tmp_root.glob("wxray_gguf_*"))
    assert after_gguf_dirs - before_gguf_dirs == set()

    adv_rep = run_checkpoint_advisor(g_cat, full=True)
    by_unit = {u["unit_name"]: u for u in adv_rep["unit_profiles"]}
    assert by_unit["layers.0.ffn_up.weight"]["sub8_lossless_only"] is True


def test_mlx_mixed_bitwidth_and_copy_paste_multidigit_match_groups(tmp_path: Path) -> None:
    """Tests per-tensor MLX U32 bitwidth inference (8b/4b/2b/3b) and multi-digit [lo-hi] match_groups."""
    mlx_dir = tmp_path / "mlx_mixed"
    mlx_dir.mkdir()
    rng = np.random.default_rng(7)

    tensors: dict[str, np.ndarray] = {}
    # 256 logical cols, group_size=64 -> scale shape = (32, 4)
    # L0: 8-bit -> 64 U32 cols; L1: 4-bit -> 32 U32 cols; L2: 2-bit -> 16 U32 cols; L3: 3-bit -> 24 U32 cols
    for l_idx, u32_cols in ((0, 64), (1, 32), (2, 16), (3, 24)):
        tensors[f"language_model.model.layers.{l_idx}.mlp.gate_proj.weight"] = rng.integers(
            0, 2**32, size=(32, u32_cols), dtype=np.uint32
        )
        tensors[f"language_model.model.layers.{l_idx}.mlp.gate_proj.scales"] = np.ones((32, 4), dtype=np.float16)
        tensors[f"language_model.model.layers.{l_idx}.mlp.gate_proj.biases"] = np.zeros((32, 4), dtype=np.float16)
    # Add multi-digit layers 10, 11, 12 at 4-bit to test [10-12] numeric range matching
    for l_idx in (10, 11, 12):
        tensors[f"language_model.model.layers.{l_idx}.mlp.gate_proj.weight"] = rng.integers(
            0, 2**32, size=(32, 32), dtype=np.uint32
        )
        tensors[f"language_model.model.layers.{l_idx}.mlp.gate_proj.scales"] = np.ones((32, 4), dtype=np.float16)
        tensors[f"language_model.model.layers.{l_idx}.mlp.gate_proj.biases"] = np.zeros((32, 4), dtype=np.float16)

    save_file(tensors, str(mlx_dir / "model.safetensors"))
    (mlx_dir / "config.json").write_text(json.dumps({"quantization": {"group_size": 64, "bits": 4}}), encoding="utf-8")

    cat = load_checkpoint_catalog(mlx_dir)
    t_by_l = {t.layer_idx: t for t in cat.tensors if t.component == "weight"}
    assert t_by_l[0].logical_dtype == "uint8"
    assert t_by_l[0].num_logical_elements == 32 * 256
    assert t_by_l[1].logical_dtype == "uint4"
    assert t_by_l[1].num_logical_elements == 32 * 256
    assert t_by_l[2].logical_dtype == "uint2"
    assert t_by_l[2].num_logical_elements == 32 * 256
    assert t_by_l[3].logical_dtype == "uint8"
    assert t_by_l[3].num_logical_elements == 32 * 256  # 3-bit override preserves exact 8,192 logical params!

    # Copy-paste exact group pattern with [1..12]
    q4_grp = next(g for g in cat.groups if g.logical_dtype == "uint4")
    assert cat.match_groups(q4_grp.pattern) == [q4_grp]

    # Multi-digit numeric sub-range [10-12] + optional `model.` prefix (even though raw tensor starts with `language_model.model.`)
    sub = cat.match_groups("model.layers.[10-12].mlp.gate_proj.weight")
    assert len(sub) == 1
    assert [t.layer_idx for t in sub[0].tensors] == [10, 11, 12]


def test_p5_int4_twos_complement_16bit_scales_and_p6_bf16_tail_and_siblings(tmp_path: Path) -> None:
    """Tests P5 two's-complement INT4 (0x8 = -8 is non-zero top-bin, 0xF = -1 is inner-bin),
    P5 16-bit FP16 scale coupling, P6 non-colliding sibling roles, and P6 16-bit BF16 lower-byte accounting.
    """
    # 1. Direct P5 INT4 check on all-0x8 (-8) nibbles vs all-0xF (-1) nibbles
    int4_file = tmp_path / "int4_check.bin"
    # 1024 bytes = 2048 INT4 nibbles, all 0x8 (-8 in two's complement)
    int4_file.write_bytes(b"\x88" * 1024)
    p5_neg8 = dict(
        _wxray_core.run_p5(
            [
                {
                    "name": "layers.0.w",
                    "shard_path": str(int4_file),
                    "byte_offset": 0,
                    "byte_length": 1024,
                    "rows": 32,
                    "cols": 64,
                    "logical_dtype": "int4",
                }
            ],
            [],
            32,
            False,
            1,
            False,
        )
    )
    assert p5_neg8["zero_density"] == 0.0
    assert p5_neg8["blocks_max_bin_le_3_pct"] == 0.0

    # All 0xFF = two -1 nibbles per byte (inner magnitude bin in [-4..+3])
    int4_inner = tmp_path / "int4_inner.bin"
    int4_inner.write_bytes(b"\xFF" * 1024)
    p5_neg1 = dict(
        _wxray_core.run_p5(
            [
                {
                    "name": "layers.0.w",
                    "shard_path": str(int4_inner),
                    "byte_offset": 0,
                    "byte_length": 1024,
                    "rows": 32,
                    "cols": 64,
                    "logical_dtype": "int4",
                }
            ],
            [],
            32,
            False,
            1,
            False,
        )
    )
    assert p5_neg1["zero_density"] == 0.0
    assert p5_neg1["blocks_max_bin_le_3_pct"] == 100.0

    # 2. P6 BF16 MoE experts: lower 8-bit plane is random noise across experts -> after_col_mode_oob_k4 effective_bpw >= 9.5;
    #    within each expert, gate_proj and up_proj are exact 16-bit copies while q_proj has disjoint values!
    rng = np.random.default_rng(55)
    moe_bf16_dir = tmp_path / "moe_bf16"
    moe_bf16_dir.mkdir()
    raw_bf16: dict[str, tuple[str, list[int], bytes]] = {}
    for e_i in range(4):
        lo = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        hi = np.full((64, 64), 0x3C, dtype=np.uint8)
        bf16_bytes = np.stack([lo, hi], axis=-1).tobytes()
        for role in ("gate_proj", "up_proj"):
            raw_bf16[f"model.layers.0.mlp.experts.{e_i}.{role}.weight"] = ("BF16", [64, 64], bf16_bytes)
        # Disjoint attention q_proj with completely different values in the same layer/shape
        q_lo = np.zeros((64, 64), dtype=np.uint8)
        q_hi = np.full((64, 64), 0x40, dtype=np.uint8)
        raw_bf16[f"model.layers.0.self_attn.experts.{e_i}.q_proj.weight"] = (
            "BF16",
            [64, 64],
            np.stack([q_lo, q_hi], axis=-1).tobytes(),
        )

    _write_raw_safetensors(moe_bf16_dir / "model.safetensors", raw_bf16)
    cat = load_checkpoint_catalog(moe_bf16_dir)
    all_descs = [tensor_meta_to_native_dict(t) for t in cat.tensors]
    p6 = dict(_wxray_core.run_p6(all_descs, 2, False))
    assert p6["has_moe_consensus"] is True
    assert p6["after_col_mode_oob_k4"]["effective_bpw"] >= 9.5
    # Sibling match only compares gate_proj vs up_proj (exact 16-bit copy -> 100% match, 0.0 diff H0), never colliding q_proj!
    assert p6["has_sibling_coupling"] is True
    assert p6["sibling_exact_match_rate"] == pytest.approx(1.0, abs=1e-6)
    assert p6["sibling_diff_h0_bpw"] == pytest.approx(0.0, abs=1e-6)


def test_p7_strict_validation_custom_chunks_and_sampled_dict_amortization(tmp_path: Path) -> None:
    """Verifies P7 rejects unknown codecs/filters/chunks/dicts, supports custom <N>k/<N>m chunks,
    rejects Apple-only codecs on non-darwin, and properly amortizes layer_zdict under sampling.
    """
    buf = bytes([120, 121, 122, 120] * 1024)
    for bad_filter, bad_codec in (("bogus_filter", "lz4"), ("raw", "bogus_codec")):
        with pytest.raises(ValueError):
            _wxray_core.test_filter_codec_roundtrip(buf, 64, 8, bad_filter, bad_codec)

    if sys.platform != "darwin":
        for apple_codec in ("lzbitmap", "lzfse"):
            with pytest.raises(ValueError, match="Apple libcompression"):
                _wxray_core.test_filter_codec_roundtrip(buf, 64, 8, "raw", apple_codec)

    # Single-layer checkpoint with 32 experts x 64 KB = 2 MiB; evaluate with 128 KB max_eval_bytes budget
    ckpt = tmp_path / "zdict_amort"
    ckpt.mkdir()
    rng = np.random.default_rng(314)
    base_pattern = rng.choice(np.array([120, 121, 122, 123], dtype=np.uint8), size=(256, 256))
    tensors = {}
    for e_i in range(32):
        jit = rng.choice(np.array([0, 0, 0, 1], dtype=np.uint8), size=(256, 256))
        tensors[f"model.layers.0.mlp.experts.{e_i}.gate_proj.scales"] = (base_pattern + jit).astype(np.uint8)
    save_file(tensors, str(ckpt / "model.safetensors"))

    cat = load_checkpoint_catalog(ckpt)
    descs = [tensor_meta_to_native_dict(t) for t in cat.tensors]

    with pytest.raises(ValueError):
        _wxray_core.run_p7(descs, ["bogus_chunk"], ["raw"], ["lz4"], ["none"], 7.5, 1, 131072)
    with pytest.raises(ValueError):
        _wxray_core.run_p7(descs, ["8k"], ["raw"], ["lz4"], ["bogus_dict"], 7.5, 1, 131072)

    rows = _wxray_core.run_p7(descs, ["8k"], ["raw"], ["zstd3"], ["layer_zdict"], 7.5, 2, 131072)
    assert len(rows) == 1
    r = dict(rows[0])
    assert r["bit_exact_verified"] is True
    assert r["shared_dict_bytes"] > 0
    # Sampled 128 KB out of 2 MB layer: amortized dictionary charge must NOT collapse ratio below 1.5x!
    assert r["ratio"] > 2.0


def test_p8_nmse_aggregation_and_advisor_gaussian_wht_and_kv_validation(tmp_path: Path) -> None:
    """Verifies P8 aggregates group SQNR via element-weighted NMSE (not arithmetic dB mean),
    Gaussian matrices skip STQ_4B when WHT gain < 0.25 dB, negative SQNR is preserved on stq175,
    and kv_reserve_gb >= target_ram_gb is rejected.
    """
    ckpt = tmp_path / "p8_nmse"
    ckpt.mkdir()
    rng = np.random.default_rng(2027)

    # Layer 0: pure isotropic Gaussian (~9.3 dB 2-bit GSQ)
    g0 = rng.normal(0.0, 0.05, size=(256, 256)).astype(np.float32)
    # Layer 1: extreme outlier matrix where 2-bit RTN collapses (< 0 dB, NMSE > 1.0)
    g1 = rng.normal(0.0, 0.01, size=(256, 256)).astype(np.float32)
    g1[:, 0] = 250.0
    save_file(
        {
            "model.layers.0.mlp.up_proj.weight": g0,
            "model.layers.1.mlp.up_proj.weight": g1,
            "model.gauss_only.weight": g0.copy(),
        },
        str(ckpt / "model.safetensors"),
    )

    cat = load_checkpoint_catalog(ckpt)
    mix_grp = cat.match_groups("layers.*.mlp.up_proj.weight")[0]
    pr_mix, _ = analyze_equivalence_group(cat, mix_grp, {"P8"}, full=True)
    # Layer 0 alone has ~6.0 dB 2b RTN, Layer 1 alone has negative dB 2b RTN;
    # NMSE-weighted group 2b RTN must be dominated by Layer 1's high error (< 3.0 dB), not arithmetic average!
    assert pr_mix["p8_quant_advisor"]["sqnr2_rtn_db"] < 3.0

    # Pure Gaussian matrix: 4-bit candidate must NOT pay runtime WHT (`STQ_4B`) when rotation gain < 0.25 dB
    g_grp = cat.match_groups("gauss_only.weight")[0]
    pr_g, _ = analyze_equivalence_group(cat, g_grp, {"P1", "P2", "P3", "P8"}, full=True)
    fp_g = compute_group_footprint_estimates(g_grp, pr_g)
    opts_g, _ = _build_unit_options(g_grp.pattern, g_grp, "global", pr_g, fp_g, cat.total_bytes, g0.size * 3, False)
    q4_opt = next(o for o in opts_g if o.option_id == "q4")
    assert q4_opt.family in ("Q4_GSQ", "Q4_RTN")

    # Explicit +0.10 dB WHT jitter (< 0.25 dB threshold) chooses Q4_GSQ, whereas +0.30 dB (>= 0.25 dB) chooses STQ_4B
    p8_jit = dict(pr_g["p8_quant_advisor"], sqnr4_gsq_db=21.0, sqnr4_rtn_db=20.2, sqnr4_scaled_db=20.4, sqnr4_rotated_db=21.1)
    opts_jit, _ = _build_unit_options(
        g_grp.pattern, g_grp, "global", dict(pr_g, p8_quant_advisor=p8_jit), fp_g, cat.total_bytes, g0.size, False
    )
    assert next(o for o in opts_jit if o.option_id == "q4").family == "Q4_GSQ"

    p8_hi = dict(p8_jit, sqnr4_rotated_db=21.3)
    opts_hi, _ = _build_unit_options(
        g_grp.pattern, g_grp, "global", dict(pr_g, p8_quant_advisor=p8_hi), fp_g, cat.total_bytes, g0.size, False
    )
    assert next(o for o in opts_hi if o.option_id == "q4").family == "STQ_4B"

    # Synthetic negative s2_stq (-4.0 dB): stq175 must report -4.85 dB, NOT clamped to +1.0 dB!
    neg_probes = {"p8_quant_advisor": dict(pr_g["p8_quant_advisor"], sqnr2_stq_db=-4.0)}
    opts_neg, _ = _build_unit_options(g_grp.pattern, g_grp, "global", neg_probes, fp_g, cat.total_bytes, g0.size, False)
    stq175 = next(o for o in opts_neg if o.option_id == "stq175")
    assert stq175.sqnr_db == pytest.approx(-4.85, abs=0.02)

    with pytest.raises(ValueError, match="strictly less than target_ram_gb"):
        run_checkpoint_advisor(cat, target_ram_gb=4.0, kv_reserve_gb=4.0)


def test_sim_inband_no_double_charge_and_bf16_verify_kernel_cross_platform(tmp_path: Path) -> None:
    """Verifies lut_inband does not double-count inline escapes, rejects invalid sim ops, enforces hard max_tokens,
    and compiles + verifies .agents/skills/wxray/examples/bf16_exp_lut3_neon.cpp across all 4 stages.
    """
    rng = np.random.default_rng(88)
    ckpt = tmp_path / "bf16_and_u8"
    ckpt.mkdir()

    # Skewed U8 tensor with ~10% escapes outside top-3 codes
    u8_data = rng.choice(np.array([10, 11, 12, 50, 51, 52], dtype=np.uint8), size=(128, 128), p=[0.4, 0.3, 0.2, 0.04, 0.03, 0.03])
    # Realistic Gaussian BF16 weights
    f32_w = rng.normal(0.0, 0.02, size=(256, 256)).astype(np.float32)
    bf16_bytes = (f32_w.view(np.uint32) >> 16).astype(np.uint16).tobytes()

    _write_raw_safetensors(
        ckpt / "model.safetensors",
        {
            "model.layers.0.scales": ("U8", [128, 128], u8_data.tobytes()),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [256, 256], bf16_bytes),
        },
    )
    cat = load_checkpoint_catalog(ckpt)

    # 1. Invalid sim op must raise ValueError
    with pytest.raises(ValueError, match=r"(Unknown|Unsupported).*op"):
        execute_sim_pipeline(
            cat,
            {
                "name": "bad_op",
                "target_match": "layers.0.scales",
                "scope": "per_tensor",
                "pipeline": [{"op": "nonexistent_magic_op"}],
            },
            full=True,
        )

    # 2. lut_inband byte accounting: inline escapes live inside primary_stream_bytes, so escape_sidecar_bytes == 0
    rep_inb = execute_sim_pipeline(
        cat,
        {
            "name": "inband_exact_bytes",
            "target_match": "layers.0.scales",
            "scope": "per_tensor",
            "pipeline": [{"op": "lut_inband", "index_bits": 2}],
            "constraints": {"require_bit_exact_sha256": True},
        },
        full=True,
    )
    assert rep_inb["sha256_parity_ok"] is True
    assert rep_inb["escape_sidecar_bytes"] == 0
    assert (
        rep_inb["compressed_total_bytes"]
        == rep_inb["primary_stream_bytes"]
        + rep_inb["metadata_header_bytes"]
        + rep_inb["shared_context_bytes"]
        + rep_inb["alignment_padding_bytes"]
    )
    assert rep_inb["projected_full_group_compressed_bytes"] == rep_inb["compressed_total_bytes"]

    # 3. Hard token budget enforcement in render_xray_digest even for tight max_tokens=120
    bf16_grp = cat.match_groups("layers.0.self_attn.q_proj.weight")[0]
    pr_bf16, diag_bf16 = analyze_equivalence_group(cat, bf16_grp, {"P1", "P2", "P3", "P4"}, full=True)
    short_digest = render_xray_digest(cat, [(bf16_grp, pr_bf16, diag_bf16)], max_tokens=120)
    assert estimate_token_count(short_digest) <= 120

    # 4. 4-stage verify_local_kernel on bf16_exp_lut3_neon.cpp with output_dir=None (verifying temp dir cleanup!)
    tmp_root = Path(tempfile.gettempdir())
    before_vk_dirs = set(tmp_root.glob("wxray_verify_kernel_*"))
    bf16_cpp = REPO_ROOT / ".agents" / "skills" / "wxray" / "examples" / "bf16_exp_lut3_neon.cpp"
    ev = verify_local_kernel(
        checkpoint_path=ckpt,
        tensor_group="layers.0.self_attn.q_proj.weight",
        cpp_path=bf16_cpp,
        use_shared_col_mode=False,
        target_max_bpw=12.5,
        min_unpack_gbps=0.5,
        output_dir=None,
    )
    after_vk_dirs = set(tmp_root.glob("wxray_verify_kernel_*"))
    assert after_vk_dirs - before_vk_dirs == set()
    assert ev["stage1_compile_ok"] is True, ev.get("feedback")
    assert ev["stage2_parity_ok"] is True, ev.get("feedback")
    assert ev["stage4_full_sha256_ok"] is True, ev.get("feedback")
    assert ev["effective_bpw"] < 12.5
    assert ev["sha256"] == hashlib.sha256(bf16_bytes).hexdigest()


def test_cli_validation_and_triage_script_flag_positions(mxfp4_moe_checkpoint: Path, tmp_path: Path) -> None:
    """Verifies bad CLI options fail cleanly via BadParameter (exit code 2) and triage_checkpoint.sh accepts flags anywhere."""
    bad_invocations = [
        ["scan", str(mxfp4_moe_checkpoint), "--format", "yaml"],
        ["scan", str(mxfp4_moe_checkpoint), "--disk-bw-gbps", "0"],
        ["scan", str(mxfp4_moe_checkpoint), "--max-tokens", "10"],
        ["scan", str(mxfp4_moe_checkpoint), "--threads", "-1"],
        ["inspect", str(mxfp4_moe_checkpoint), "--probes", "P1,P99"],
        ["codecs", str(mxfp4_moe_checkpoint), "--threads", "0,-2"],
        ["codecs", str(mxfp4_moe_checkpoint), "--codecs", "not_a_codec"],
        ["advise", str(mxfp4_moe_checkpoint), "--target-ram-gb", "2.0", "--kv-reserve-gb", "2.5"],
        ["advise", str(mxfp4_moe_checkpoint), "--max-units", "0"],
        ["optimize-engine", str(tmp_path / "missing.json"), "-o", str(tmp_path / "out"), "--max-rounds", "0"],
    ]
    for args in bad_invocations:
        res = runner.invoke(app, args)
        assert res.exit_code != 0, f"Expected failure for {args}"
        assert isinstance(res.exception, SystemExit), f"Unexpected raw crash for {args}: {res.exception!r}"

    # Verify triage_checkpoint.sh works when `--sample` or `--full` precedes output_dir
    out_dir = tmp_path / "triage_flex"
    script = REPO_ROOT / ".agents" / "skills" / "wxray" / "scripts" / "triage_checkpoint.sh"
    proc = subprocess.run(
        [str(script), str(mxfp4_moe_checkpoint), "--sample", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out_dir / "digest.xray.md").is_file()
    doc = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert doc["schema_version"] == "1.0.0"


def test_second_pass_adversarial_regressions(tmp_path: Path) -> None:
    """Locks in all second-pass adversarial review fixes:
    - Concurrent multi-threaded fork/dlopen parity harness + odd-sized GuardedBuffer escape alignment
    - Hardened sim_dsl & bindings unsigned cast ValueError checks
    - P4 sampled 1-row slab vertical neighbor suppression
    - P5 compound *.weight.scales coupling + exact de-interleaved GGUF physical_bpw (4.5 bpw on Q4_0)
    - MLX 3-bit U32 quant_weight role + exact 3.0 physical_bpw across runner, advisor, sim, and kernel verifier
    - Mixed GGUF block + FP32 tensor denominator in sim_engine
    - RAM ladder preservation when kv_reserve_gb > 0 reduces weight budget below lossless_bytes
    - Strict Safetensors, GGUF, brace-glob DoS, and OptimizerManifest validation
    """
    rng = np.random.default_rng(2028)

    # 1. Concurrent 6-thread verify_local_kernel with odd-sized escapes in REFERENCE_NEON_LUT2_SOURCE
    ref_cpp = tmp_path / "ref_lut2_odd_escapes.cpp"
    ref_cpp.write_text(REFERENCE_NEON_LUT2_SOURCE, encoding="utf-8")
    u8_ckpt = tmp_path / "u8_conc"
    u8_ckpt.mkdir()
    # Odd number of escapes (e.g. 5 values outside top-4) so packed size psz is odd under GuardedBuffer!
    u8_mat = np.full((32, 64), 120, dtype=np.uint8)
    u8_mat[0, :4] = np.array([120, 121, 122, 123], dtype=np.uint8)
    u8_mat[1, :5] = np.array([10, 20, 30, 40, 50], dtype=np.uint8)  # 5 escapes -> odd psz!
    _write_raw_safetensors(
        u8_ckpt / "model.safetensors",
        {
            f"model.layers.0.mlp.experts.{e}.scales": ("U8", [32, 64], u8_mat.tobytes())
            for e in range(4)
        },
    )

    def _run_one_verify(worker_id: int) -> dict:
        return verify_local_kernel(
            checkpoint_path=u8_ckpt,
            tensor_group="layers.0.mlp.experts.*.scales",
            cpp_path=ref_cpp,
            use_shared_col_mode=True,
            target_max_bpw=3.0,
            min_unpack_gbps=0.01,
            output_dir=tmp_path / f"conc_vk_{worker_id}",
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_run_one_verify, range(6)))
    for ev in results:
        assert ev["stage1_compile_ok"] is True, ev.get("feedback")
        assert ev["stage2_parity_ok"] is True, ev.get("feedback")
        assert ev["stage4_full_sha256_ok"] is True, ev.get("feedback")

    # 2. Hardened sim_dsl & run_sim unsigned integer validation (must raise ValueError, never TypeError/KeyError)
    u8_cat = load_checkpoint_catalog(u8_ckpt)
    for bad_spec in (
        [],
        {"pipeline": "not_a_list"},
        {"pipeline": [{}]},
        {"pipeline": [{"op": "lut_oob", "index_bits": 99}]},
        {"pipeline": [{"op": "lut_oob", "index_bits": -2}]},
        {"pipeline": [{"op": "pfor_tiled", "tile_elements": -16}]},
        {"pipeline": [{"op": "align_pad", "boundary_bytes": -128}]},
        {"shared_scope_context": {"type": "col_mode", "max_bytes_per_layer": -5}, "pipeline": []},
    ):
        with pytest.raises(ValueError):
            if isinstance(bad_spec, dict):
                execute_sim_pipeline(u8_cat, bad_spec, full=True)
            else:
                normalize_sim_spec(bad_spec)  # type: ignore[arg-type]

    # 3. P4 sampled 1-row slab: wide matrix [16, 262144] FP32 (row_bytes = 1 MiB, 16 MiB total -> sampled 1-row slabs!)
    wide_file = tmp_path / "wide_fp32.bin"
    # Each row r is constant float32 with distinct exponent byte per row; if vertical neighbor crossed 1-row slabs,
    # col_delta_zigzag_h0_bpw would be > 0 instead of 0.0!
    row_chunks = [bytes([0, 0, 0, 60 + r]) * 262144 for r in range(16)]
    wide_file.write_bytes(b"".join(row_chunks))
    p4_wide = dict(
        _wxray_core.run_p4(
            [
                {
                    "name": "lm_head.weight",
                    "shard_path": str(wide_file),
                    "byte_offset": 0,
                    "byte_length": 16 * 262144 * 4,
                    "rows": 16,
                    "cols": 262144,
                    "logical_dtype": "fp32",
                }
            ],
            1,
            False,
        )
    )
    # cap_bytes for 2M FP32 elements is 8 MiB < 16 MiB, and 32 * 1 MiB > 8 MiB -> slab_rows == 1 -> no vertical deltas!
    assert p4_wide["col_delta_zigzag_h0_bpw"] == 0.0
    assert p4_wide["col_zero_delta_rate"] == 0.0

    # 4. De-interleaved GGUF Q4_0 + FP32 norm: P5 couples *.weight.scales, physical_bpw == 4.5, mixed sim denominator
    gguf_mix = tmp_path / "q40_and_f32.gguf"
    # 32 x 64 = 2048 Q4_0 weights = 64 blocks * 18B = 1152 bytes; plus 2048 FP32 norm weights = 8192 bytes
    q40_bytes = bytes(rng.integers(0, 256, size=64 * 18, dtype=np.uint8))
    f32_norm = np.ones((2048,), dtype=np.float32).tobytes()
    with gguf_mix.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 2, 0))
        f.write(struct.pack("<Q", 21) + b"blk.0.ffn_down.weight")
        f.write(struct.pack("<IQQIQ", 2, 64, 32, 2, 0))
        f.write(struct.pack("<Q", 18) + b"output_norm.weight")
        f.write(struct.pack("<IQIQ", 1, 2048, 0, len(q40_bytes)))
        pad = (32 - (f.tell() % 32)) % 32
        f.write(b"\x00" * pad)
        f.write(q40_bytes)
        f.write(f32_norm)

    g_cat = load_checkpoint_catalog(gguf_mix)
    q40_grp = g_cat.match_groups("layers.0.ffn_down.weight")[0]
    pr_q40, _ = analyze_equivalence_group(g_cat, q40_grp, {"P1", "P2", "P3", "P5"}, full=True)
    assert pr_q40["p5_coupled_weights"]["h_weight_given_scale_bpw"] > 3.0
    assert pr_q40["p5_coupled_weights"]["h_weight_given_scale_rel_col_bpw"] > 3.0
    fp_q40 = compute_group_footprint_estimates(q40_grp, pr_q40)
    assert fp_q40["physical_bpw"] == pytest.approx(4.5, abs=1e-4)
    assert fp_q40["simd_effective_bpw"] <= 4.5

    # Mixed GGUF Q4_0 (2048 elems, 1152 B) + FP32 (2048 elems, 8192 B) passthrough sim:
    # Total raw bytes = 9344 B across 4096 total logical elements -> effective_bpw == 9344 * 8 / 4096 = 18.25 bpw!
    rep_mix = execute_sim_pipeline(
        g_cat,
        {"name": "passthrough_mix", "target_match": "*", "scope": "per_tensor", "pipeline": [{"op": "align_pad", "boundary_bytes": 1}]},
        full=True,
    )
    assert rep_mix["effective_bpw"] == pytest.approx((9344 * 8.0) / 4096.0, abs=1e-3)

    # 5. MLX 3-bit U32 group: role == "quant_weight", physical_bpw == 3.0, sub8_lossless_only is True
    mlx3_dir = tmp_path / "mlx_3bit"
    mlx3_dir.mkdir()
    save_file(
        {
            "model.layers.0.mlp.up_proj.weight": rng.integers(0, 2**32, size=(32, 24), dtype=np.uint32),
            "model.layers.0.mlp.up_proj.scales": np.ones((32, 4), dtype=np.float16),
            "model.layers.0.mlp.up_proj.biases": np.zeros((32, 4), dtype=np.float16),
        },
        str(mlx3_dir / "model.safetensors"),
    )
    (mlx3_dir / "config.json").write_text(json.dumps({"quantization": {"group_size": 64, "bits": 3}}), encoding="utf-8")
    cat_mlx3 = load_checkpoint_catalog(mlx3_dir)
    w3_grp = cat_mlx3.match_groups("layers.0.mlp.up_proj.weight")[0]
    assert w3_grp.role == "quant_weight"
    pr_w3, _ = analyze_equivalence_group(cat_mlx3, w3_grp, {"P1", "P2", "P3"}, full=True)
    fp_w3 = compute_group_footprint_estimates(w3_grp, pr_w3)
    assert fp_w3["physical_bpw"] == pytest.approx(3.0, abs=1e-4)
    adv_mlx3 = run_checkpoint_advisor(cat_mlx3, full=True)
    u_w3 = next(u for u in adv_mlx3["unit_profiles"] if u["unit_name"] == "layers.0.mlp.up_proj.weight")
    assert u_w3["sub8_lossless_only"] is True

    # 6. RAM ladder preserves tier when kv_reserve_gb pushes wb < lossless_bytes even though dev_b > raw_total_bytes * 1.05
    # Create ~3.8 MB BF16 checkpoint, test with target ladder around 4.0 GB using kv_reserve_gb = 3.9985 GB -> wb = 1.5 MB!
    bf16_ladder_dir = tmp_path / "bf16_ladder"
    bf16_ladder_dir.mkdir()
    big_bf16 = (rng.normal(0.0, 0.02, size=(1024, 1920)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    _write_raw_safetensors(
        bf16_ladder_dir / "model.safetensors",
        {"model.layers.0.mlp.up_proj.weight": ("BF16", [1024, 1920], big_bf16.tobytes())},
    )
    cat_lad = load_checkpoint_catalog(bf16_ladder_dir)
    adv_lad = run_checkpoint_advisor(cat_lad, kv_reserve_gb=3.9985, full=True)
    assert any(t["tier_label"].startswith("4 GB Target") for t in adv_lad["ram_ladder"])

    # 7. Malformed Safetensors, GGUF, brace-glob DoS, and OptimizerManifest validation
    bad_st_dtype = tmp_path / "bad_dtype.safetensors"
    _write_raw_safetensors(bad_st_dtype, {"w": ("COMPLEX64", [2], b"\x00" * 16)})
    with pytest.raises(ValueError, match="Unsupported safetensors dtype"):
        load_checkpoint_catalog(bad_st_dtype)

    bad_st_shape = tmp_path / "bad_shape.safetensors"
    _write_raw_safetensors(bad_st_shape, {"w": ("BF16", [1000, 1000], b"\x00" * 16)})
    with pytest.raises(ValueError, match="Byte-length mismatch"):
        load_checkpoint_catalog(bad_st_shape)

    with pytest.raises(ValueError, match="too many alternatives"):
        u8_cat.match_groups("{a,b}" * 12)

    # GGUF with depth-10 nested 1-element arrays
    nested_gguf = tmp_path / "nested_arr.gguf"
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 3) + b"arr" + struct.pack("<I", 9))
    for _ in range(10):
        buf.extend(struct.pack("<IQ", 9, 1))
    buf.extend(struct.pack("<IQB", 0, 1, 7))
    nested_gguf.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="nesting depth"):
        load_checkpoint_catalog(nested_gguf)

    # GGUF with non-power-of-two general.alignment = 3
    bad_align_gguf = tmp_path / "bad_align.gguf"
    bad_align_gguf.write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + struct.pack("<Q", 17)
        + b"general.alignment"
        + struct.pack("<II", 4, 3)
    )
    with pytest.raises(ValueError, match="general.alignment"):
        load_checkpoint_catalog(bad_align_gguf)

    # GGUF with unknown ggml_type = 999
    bad_type_gguf = tmp_path / "bad_type.gguf"
    bad_type_gguf.write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 1, 0)
        + struct.pack("<Q", 1)
        + b"w"
        + struct.pack("<IQIQ", 1, 4, 999, 0)
        + b"\x00" * 32
    )
    with pytest.raises(ValueError, match="Unsupported GGUF tensor type"):
        load_checkpoint_catalog(bad_type_gguf)

    # OptimizerManifest validation
    for bad_mf in (
        {"version": 2, "checkpoint": "x", "tensor_group": "y", "proposer": "bad"},
        {"version": 2, "checkpoint": "x", "tensor_group": "y", "objectives": []},
        {"version": 2, "checkpoint": "x", "tensor_group": "y", "proposer": {"concurrency": 0}},
    ):
        with pytest.raises(ValueError):
            OptimizerManifest.model_validate(bad_mf)

