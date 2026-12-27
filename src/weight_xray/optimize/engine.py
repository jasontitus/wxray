"""4-Stage Verification & Multi-Turn Repair Synthesis Engine (weight-xray optimize-engine)."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from weight_xray import _wxray_core
from weight_xray.catalog import CheckpointCatalog, EquivalenceGroup, TensorMeta, load_checkpoint_catalog
from weight_xray.optimize.ir_xray_arm64 import compile_and_xray_arm64
from weight_xray.optimize.ir_xray_metal import compile_and_xray_metal
from weight_xray.optimize.manifest import OptimizerManifest, load_optimizer_manifest
from weight_xray.optimize.proposer import (
    REFERENCE_METAL_LUT2_SOURCE,
    REFERENCE_NEON_LUT2_SOURCE,
    extract_code_block,
    query_proposer_async,
)
from weight_xray.render_xray import (
    estimate_token_count,
    render_xray_digest,
    truncate_text_to_tokens,
)
from weight_xray.runner import analyze_equivalence_group
from weight_xray.sim_dsl import tensor_meta_to_native_dict


def _resolve_target_group(matched: list[EquivalenceGroup], pattern: str) -> EquivalenceGroup:
    if len(matched) == 1:
        return matched[0]
    dtypes = sorted({g.logical_dtype for g in matched})
    if len(dtypes) > 1:
        raise ValueError(
            f"Pattern {pattern!r} matched {len(matched)} groups across incompatible dtypes {dtypes}; "
            "narrow --match / tensor_group to a single logical dtype."
        )
    merged_tensors = [t for g in matched for t in g.tensors]
    return EquivalenceGroup(
        pattern=pattern,
        role=matched[0].role,
        logical_dtype=matched[0].logical_dtype,
        tensors=merged_tensors,
        coupled_weight_pattern=matched[0].coupled_weight_pattern,
        quant_block_size=matched[0].quant_block_size,
    )


def _build_adversarial_and_sampled_suite(
    catalog: CheckpointCatalog,
    all_tensors: list[TensorMeta],
    probes: dict[str, Any],
) -> list[TensorMeta]:
    """Combines stratified sampled tensors with the exact global/sampled worst-case outlier tensors."""
    sampled = catalog.sample_tensors(all_tensors, full=False, seed=1017)
    by_name = {t.name: t for t in all_tensors}
    seen = {t.name for t in sampled}

    outlier_names: list[str] = []
    p2 = probes.get("p2_support") or {}
    if p2.get("max_active_tensor"):
        outlier_names.append(p2["max_active_tensor"])

    p3 = probes.get("p3_lut_curves") or {}
    for c in p3.get("oob_curves", []):
        if c.get("worst_tensor"):
            outlier_names.append(c["worst_tensor"])

    p6 = probes.get("p6_consensus") or {}
    for key in ("after_col_mode_oob_k4", "after_col_mode_oob_k2"):
        sub = p6.get(key) or {}
        if sub.get("worst_tensor"):
            outlier_names.append(sub["worst_tensor"])

    # Prepend worst-case outliers first so Stage 2 fails fast on tail bugs
    suite: list[TensorMeta] = []
    for oname in outlier_names:
        if oname in by_name and oname not in {t.name for t in suite}:
            suite.append(by_name[oname])
            seen.add(oname)
    for t in sampled:
        if t.name not in {x.name for x in suite}:
            suite.append(t)
    return suite


def format_stage2_failure_diagnostic(eval_res: dict[str, Any]) -> str:
    if eval_res.get("crashed"):
        return (
            f"[STAGE 2 RUNTIME FAULT] {eval_res.get('error_message')} "
            f"(signal={eval_res.get('crash_signal')}). Ensure vector loads/stores do not overrun rows*cols."
        )
    idx = int(eval_res.get("mismatch_index", -1))
    if idx >= 0:
        esc_note = (
            "YES (non-top-4 outlier -> check sparse escape index/offset scatter!)"
            if eval_res.get("mismatch_is_escape")
            else "NO (top-4 LUT symbol -> check 2-bit shift/interleave or col_mode addition!)"
        )
        return (
            f"[STAGE 2 ROUND-TRIP MISMATCH] tensor={eval_res.get('failed_tensor')}\n"
            f"  first_diff_flat_idx={idx} (row={eval_res.get('mismatch_row')}, "
            f"col={eval_res.get('mismatch_col')}, lane_in_32={eval_res.get('mismatch_lane32')})\n"
            f"  expected=0x{int(eval_res.get('expected_byte', 0)):02X}, "
            f"actual=0x{int(eval_res.get('actual_byte', 0)):02X} | is_escape_element={esc_note}"
        )
    return f"[STAGE 2 ERROR] {eval_res.get('error_message')}"


def build_initial_synthesis_prompt(
    manifest: OptimizerManifest,
    xray_digest: str,
    baseline_code: str,
    backend: str,
) -> list[dict[str, str]]:
    fence_lang = "metal" if backend == "metal" else "cpp"
    if backend == "metal":
        abi_spec = (
            "Write a Metal Shading Language (.metal) compute kernel named "
            f"`{manifest.metal_kernel_name}` matching:\n"
            "  kernel void wxray_unpack_expert_metal(\n"
            "      device const uchar* packed_in [[buffer(0)]],\n"
            "      device const uchar* shared_ctx [[buffer(1)]],\n"
            "      device uchar* raw_out [[buffer(2)]],\n"
            "      constant MetalUnpackParams& p [[buffer(3)]],\n"
            "      uint tid [[thread_position_in_grid]])\n"
            "where `struct MetalUnpackParams { uint num_elems; uint rows; uint cols; uint packed_bytes; };`."
        )
    else:
        abi_spec = (
            "Write a self-contained C++20 / ARM64 NEON file (`#include <arm_neon.h>`) exporting two `extern \"C\"` functions:\n"
            "1) `size_t wxray_pack_expert(const uint8_t* raw_in, size_t num_elems, uint32_t rows, uint32_t cols, "
            "const uint8_t* shared_ctx, size_t shared_ctx_bytes, uint8_t* packed_out, size_t packed_cap)`\n"
            "2) `void wxray_unpack_expert_neon(const uint8_t* __restrict packed_in, size_t packed_bytes, "
            "const uint8_t* __restrict shared_ctx, uint8_t* __restrict raw_out, uint32_t rows, uint32_t cols)`"
        )

    obj = manifest.objectives
    user_msg = (
        f"{xray_digest}\n\n"
        f"[OBJECTIVES]\n"
        f"* Bit-exact lossless SHA-256 parity: {obj.must_be_bit_exact}\n"
        f"* Target max effective bpw: <= {obj.target_max_bpw:.3f} bpw\n"
        f"* Target min unpack throughput: >= {obj.min_neon_unpack_gbps:.1f} GB/s\n"
        f"* Shared per-layer 1D ColMode buffer passed in `shared_ctx` (length `cols`): {obj.use_shared_col_mode}\n\n"
        f"[ABI CONTRACT]\n{abi_spec}\n"
    )
    if baseline_code:
        # Trim baseline code if needed to stay strictly within max_prompt_tokens
        tok_path = manifest.proposer.tokenizer_path
        used_toks = estimate_token_count(user_msg, tok_path)
        avail_toks = max(0, manifest.proposer.max_prompt_tokens - used_toks - 120)
        if avail_toks > 0:
            trimmed = truncate_text_to_tokens(baseline_code, avail_toks, tok_path)
            if trimmed:
                user_msg += f"\n[BASELINE KERNEL]\n```{fence_lang}\n{trimmed}\n```\n"

    return [
        {
            "role": "system",
            "content": (
                "You are an expert Apple Silicon ARM64 NEON and Metal kernel engineer. "
                "Synthesize branchless, bit-exact lossless weight pack/unpack kernels. "
                "Return valid compilable code inside a single fenced code block."
            ),
        },
        {"role": "user", "content": user_msg},
    ]


def evaluate_neon_candidate_4stage(
    candidate_code: str,
    work_dir: Path,
    stem: str,
    stage2_descs: list[dict[str, Any]],
    full_descs: list[dict[str, Any]],
    manifest: OptimizerManifest,
) -> dict[str, Any]:
    """Runs Stages 1, 2, 3, and 4 sequentially on an ARM64 NEON (or host SIMD) candidate."""
    # Stage 1: Compile & Host SIMD Assembly X-Ray
    ir_rep = compile_and_xray_arm64(candidate_code, work_dir, stem=stem)
    record: dict[str, Any] = {
        "backend": "neon",
        "stage1_compile_ok": ir_rep.compile_ok,
        "stage1_ir_xray": ir_rep.to_xray_text(),
        "neon_q_instructions": ir_rep.neon_q_instructions,
        "sp_spills": ir_rep.sp_spill_stores + ir_rep.sp_spill_loads,
    }
    if not ir_rep.compile_ok or ir_rep.dylib_path is None:
        record["failed_stage"] = "compile_and_ir_xray"
        record["feedback"] = ir_rep.to_xray_text()
        return record

    dylib_str = str(ir_rep.dylib_path)
    use_col = manifest.objectives.use_shared_col_mode

    # Stage 2: Adversarial + Sampled Bit-Exact Round-Trip (fork-isolated + guard-paged)
    s2 = dict(_wxray_core.evaluate_neon_dylib(dylib_str, stage2_descs, use_col, False, True))
    record["stage2_parity_ok"] = bool(s2["ok"])
    if not s2["ok"]:
        record["failed_stage"] = "roundtrip_parity_sampled_plus_worst_outliers"
        record["feedback"] = ir_rep.to_xray_text() + "\n" + format_stage2_failure_diagnostic(s2)
        record["stage2_details"] = s2
        return record

    # Stage 3: Try-1 Fast Microbenchmark (Warm L2 + Cold 256MB DRAM ring)
    s3 = dict(_wxray_core.evaluate_neon_dylib(dylib_str, stage2_descs, use_col, True, False))
    record["stage3_bench_ok"] = bool(s3["ok"])
    record["try1_effective_bpw"] = float(s3["effective_bpw"])
    record["try1_warm_gbps"] = float(s3["warm_unpack_gbps"])
    record["try1_cold_gbps"] = float(s3["cold_unpack_gbps"])
    record["try1_avg_us"] = float(s3["avg_unpack_us"])

    # Stage 4: Full-Shard SHA-256 Gate & Final Metrics
    s4 = dict(_wxray_core.evaluate_neon_dylib(dylib_str, full_descs, use_col, True, False))
    record["stage4_full_sha256_ok"] = bool(s4["ok"] and s4["sha256_verified"])
    record["effective_bpw"] = float(s4["effective_bpw"])
    record["warm_unpack_gbps"] = float(s4["warm_unpack_gbps"])
    record["cold_unpack_gbps"] = float(s4["cold_unpack_gbps"])
    record["avg_unpack_us"] = float(s4["avg_unpack_us"])
    record["total_raw_bytes"] = int(s4["total_raw_bytes"])
    record["total_packed_bytes"] = int(s4["total_packed_bytes"])
    record["gb_saved"] = max(0.0, (int(s4["total_raw_bytes"]) - int(s4["total_packed_bytes"])) / 1e9)
    record["sha256"] = s4["raw_sha256"]
    record["dylib_path"] = dylib_str

    obj = manifest.objectives
    meets_bpw = record["effective_bpw"] <= obj.target_max_bpw
    meets_speed = record["warm_unpack_gbps"] >= obj.min_neon_unpack_gbps
    record["objectives_met"] = bool(record["stage4_full_sha256_ok"] and meets_bpw and meets_speed)

    if not record["objectives_met"]:
        reasons = []
        if not meets_bpw:
            reasons.append(f"effective_bpw={record['effective_bpw']:.3f} > target {obj.target_max_bpw:.3f}")
        if not meets_speed:
            reasons.append(f"warm_unpack_gbps={record['warm_unpack_gbps']:.1f} < target {obj.min_neon_unpack_gbps:.1f}")
        record["feedback"] = (
            f"{ir_rep.to_xray_text()}\n[STAGE 3/4 PERFORMANCE FEEDBACK] Bit-exact SHA-256 PASSED, "
            f"but objectives missed: {'; '.join(reasons)}. Optimize inner loop unrolling / reduce branches."
        )
    else:
        record["feedback"] = "ALL 4 STAGES & OBJECTIVES PASSED."
    return record


def evaluate_metal_candidate_4stage(
    packer_c_code: str,
    metal_code: str,
    work_dir: Path,
    stem: str,
    stage2_descs: list[dict[str, Any]],
    full_descs: list[dict[str, Any]],
    manifest: OptimizerManifest,
) -> dict[str, Any]:
    """Runs Stages 1-4 on a Metal unpack kernel paired with a host C packer."""
    arm_rep = compile_and_xray_arm64(packer_c_code, work_dir, stem=f"{stem}_packer")
    if not arm_rep.compile_ok or arm_rep.dylib_path is None:
        return {
            "backend": "metal",
            "stage1_compile_ok": False,
            "failed_stage": "compile_and_ir_xray",
            "feedback": arm_rep.to_xray_text(),
        }

    mtl_rep = compile_and_xray_metal(metal_code, work_dir, stem=stem, allow_runtime_fallback=True)
    record: dict[str, Any] = {
        "backend": "metal",
        "stage1_compile_ok": mtl_rep.compile_ok,
        "stage1_ir_xray": mtl_rep.to_xray_text(),
        "air_alloca_spills": mtl_rep.air_alloca_spills,
        "air_cond_branches": mtl_rep.air_cond_branches,
    }
    if not mtl_rep.compile_ok:
        record["failed_stage"] = "compile_and_ir_xray"
        record["feedback"] = mtl_rep.to_xray_text()
        return record

    use_col = manifest.objectives.use_shared_col_mode
    s2 = dict(
        _wxray_core.evaluate_metal_kernel(
            str(arm_rep.dylib_path),
            metal_code,
            manifest.metal_kernel_name,
            stage2_descs,
            use_col,
            False,
        )
    )
    record["metal_gpu_available"] = bool(s2["metal_gpu_available"])
    record["metal_device_name"] = s2["metal_device_name"]
    record["metal_simd_width"] = int(s2["metal_simd_width"])

    if not s2["metal_gpu_available"]:
        record["stage2_parity_ok"] = False
        record["failed_stage"] = "metal_device_unavailable_in_sandbox"
        record["feedback"] = s2["error_message"]
        return record

    if not s2["ok"]:
        record["stage2_parity_ok"] = False
        record["failed_stage"] = "roundtrip_parity_sampled_plus_worst_outliers"
        record["feedback"] = mtl_rep.to_xray_text() + "\n" + format_stage2_failure_diagnostic(s2)
        return record

    record["stage2_parity_ok"] = True
    s4 = dict(
        _wxray_core.evaluate_metal_kernel(
            str(arm_rep.dylib_path),
            metal_code,
            manifest.metal_kernel_name,
            full_descs,
            use_col,
            True,
        )
    )
    record["stage4_full_sha256_ok"] = bool(s4["ok"] and s4["sha256_verified"])
    record["effective_bpw"] = float(s4["effective_bpw"])
    record["warm_unpack_gbps"] = float(s4["warm_unpack_gbps"])
    record["cold_unpack_gbps"] = float(s4.get("cold_unpack_gbps", s4["warm_unpack_gbps"]))
    record["avg_unpack_us"] = float(s4["avg_unpack_us"])
    record["total_raw_bytes"] = int(s4.get("total_raw_bytes", 0))
    record["total_packed_bytes"] = int(s4.get("total_packed_bytes", 0))
    record["gb_saved"] = max(0.0, (record["total_raw_bytes"] - record["total_packed_bytes"]) / 1e9)
    record["sha256"] = s4["raw_sha256"]

    obj = manifest.objectives
    meets_bpw = record["effective_bpw"] <= obj.target_max_bpw
    meets_speed = record["warm_unpack_gbps"] >= obj.min_neon_unpack_gbps
    record["objectives_met"] = bool(record["stage4_full_sha256_ok"] and meets_bpw and meets_speed)
    if not record["objectives_met"]:
        reasons = []
        if not meets_bpw:
            reasons.append(f"effective_bpw={record['effective_bpw']:.3f} > target {obj.target_max_bpw:.3f}")
        if not meets_speed:
            reasons.append(f"warm_unpack_gbps={record['warm_unpack_gbps']:.1f} < target {obj.min_neon_unpack_gbps:.1f}")
        record["feedback"] = (
            f"{mtl_rep.to_xray_text()}\n[STAGE 3/4 PERFORMANCE FEEDBACK] Bit-exact SHA-256 PASSED, "
            f"but objectives missed: {'; '.join(reasons)}."
        )
    else:
        record["feedback"] = "ALL 4 STAGES & OBJECTIVES PASSED."
    return record


async def _run_async_llm_candidates(
    manifest: OptimizerManifest,
    output_dir: Path,
    xray_digest: str,
    baseline_code: str,
    stage2_descs: list[dict[str, Any]],
    full_descs: list[dict[str, Any]],
    max_rounds: int,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(manifest.proposer.concurrency)
    traj_dir = output_dir / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    work_root = output_dir / "candidates"

    backend = "metal" if manifest.target_backend == "metal" else "neon"
    lang_hint = "metal" if backend == "metal" else "cpp"

    async def worker(slot_id: int) -> dict[str, Any]:
        messages = build_initial_synthesis_prompt(manifest, xray_digest, baseline_code, backend)
        traj_events: list[dict[str, Any]] = []
        best_eval: dict[str, Any] = {"slot_id": slot_id, "stage4_full_sha256_ok": False}

        for r_idx in range(max_rounds):
            async with sem:
                reply_text, llm_meta = await query_proposer_async(manifest.proposer, messages, lang_hint=lang_hint)
            code = extract_code_block(reply_text, lang_hint=lang_hint)
            c_dir = work_root / f"cand_{slot_id:02d}_r{r_idx}"
            if backend == "metal":
                ev = await asyncio.to_thread(
                    evaluate_metal_candidate_4stage,
                    REFERENCE_NEON_LUT2_SOURCE,
                    code,
                    c_dir,
                    f"c{slot_id}_r{r_idx}",
                    stage2_descs,
                    full_descs,
                    manifest,
                )
            else:
                ev = await asyncio.to_thread(
                    evaluate_neon_candidate_4stage,
                    code,
                    c_dir,
                    f"c{slot_id}_r{r_idx}",
                    stage2_descs,
                    full_descs,
                    manifest,
                )

            ev["slot_id"] = slot_id
            ev["round"] = r_idx
            ev["llm_meta"] = llm_meta
            traj_events.append(
                {
                    "round": r_idx,
                    "messages": list(messages),
                    "response": reply_text,
                    "evaluation": ev,
                }
            )
            if ev.get("stage4_full_sha256_ok"):
                best_eval = ev
            if ev.get("objectives_met"):
                break

            messages.append({"role": "assistant", "content": reply_text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Candidate failed or missed objectives:\n{ev.get('feedback')}\n"
                        "Fix the issue and output the complete updated code inside a single fenced code block."
                    ),
                }
            )

        traj_file = traj_dir / f"candidate_{slot_id:02d}.jsonl"
        with traj_file.open("w", encoding="utf-8") as f:
            for item in traj_events:
                f.write(json.dumps(item) + "\n")
        return best_eval

    tasks = [asyncio.create_task(worker(i)) for i in range(manifest.proposer.concurrency)]
    return await asyncio.gather(*tasks)


def verify_local_kernel(
    checkpoint_path: str | Path,
    tensor_group: str,
    cpp_path: str | Path,
    metal_path: str | Path | None = None,
    metal_kernel_name: str = "wxray_unpack_expert_metal",
    use_shared_col_mode: bool = True,
    target_max_bpw: float = 2.05,
    min_unpack_gbps: float = 15.0,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Directly runs the 4-stage compile, IR X-Ray, guard-page outlier parity, microbench & full SHA-256
    verification harness on locally authored C++/NEON (and optional .metal) kernel files without requiring
    an optimizer.json manifest or external LLM server.
    """
    t_start = time.monotonic()
    cpp_file = Path(cpp_path).expanduser().resolve()
    if not cpp_file.is_file():
        raise FileNotFoundError(f"C++ kernel source file does not exist: {cpp_file}")
    mtl_file: Path | None = None
    if metal_path is not None:
        mtl_file = Path(metal_path).expanduser().resolve()
        if not mtl_file.is_file():
            raise FileNotFoundError(f"Metal shader file does not exist: {mtl_file}")

    catalog = load_checkpoint_catalog(checkpoint_path)
    matched = catalog.match_groups(tensor_group)
    if not matched:
        raise ValueError(f"No tensor groups matched pattern: {tensor_group!r}")

    grp = _resolve_target_group(matched, tensor_group)
    probes, _ = analyze_equivalence_group(
        catalog,
        grp,
        enabled_probes={"P1", "P2", "P3", "P4", "P6"},
        full=False,
    )
    stage2_tensors = _build_adversarial_and_sampled_suite(catalog, grp.tensors, probes)
    stage2_descs = [tensor_meta_to_native_dict(t) for t in stage2_tensors]
    full_descs = [tensor_meta_to_native_dict(t) for t in grp.tensors]

    cpp_code = cpp_file.read_text(encoding="utf-8")
    backend = "metal" if mtl_file is not None else "neon"
    manifest = OptimizerManifest(
        version=2,
        target_backend=backend,
        checkpoint=str(catalog.path),
        tensor_group=grp.pattern,
        metal_kernel_name=metal_kernel_name,
        objectives={
            "must_be_bit_exact": True,
            "target_max_bpw": target_max_bpw,
            "min_neon_unpack_gbps": min_unpack_gbps,
            "use_shared_col_mode": use_shared_col_mode,
        },
    )

    with ExitStack() as stack:
        if output_dir is not None:
            work_dir = Path(output_dir).expanduser().resolve()
            work_dir.mkdir(parents=True, exist_ok=True)
            keep_artifacts = True
        else:
            work_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="wxray_verify_kernel_")))
            keep_artifacts = False

        if mtl_file is not None:
            mtl_code = mtl_file.read_text(encoding="utf-8")
            ev = evaluate_metal_candidate_4stage(
                packer_c_code=cpp_code,
                metal_code=mtl_code,
                work_dir=work_dir,
                stem=mtl_file.stem,
                stage2_descs=stage2_descs,
                full_descs=full_descs,
                manifest=manifest,
            )
        else:
            ev = evaluate_neon_candidate_4stage(
                candidate_code=cpp_code,
                work_dir=work_dir,
                stem=cpp_file.stem,
                stage2_descs=stage2_descs,
                full_descs=full_descs,
                manifest=manifest,
            )

        ev["checkpoint"] = str(catalog.path)
        ev["tensor_group"] = grp.pattern
        ev["tensor_count"] = grp.tensor_count
        ev["whole_checkpoint_before_bytes"] = catalog.total_bytes
        saved_b = max(0, int(ev.get("total_raw_bytes", 0)) - int(ev.get("total_packed_bytes", 0)))
        ev["whole_checkpoint_after_bytes"] = max(0, catalog.total_bytes - saved_b)
        ev["whole_checkpoint_ram_saved_pct"] = round(100.0 * saved_b / max(1, catalog.total_bytes), 2)
        ev["work_dir"] = str(work_dir) if keep_artifacts else None
        if not keep_artifacts:
            ev.pop("dylib_path", None)
        ev["elapsed_sec"] = round(time.monotonic() - t_start, 3)
        if keep_artifacts:
            (work_dir / "eval_result.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
    return ev


def run_optimize_engine(
    manifest_path: str | Path,
    output_dir: str | Path,
    max_rounds: int = 3,
    dry_run_reference: bool = False,
    local_cpp_path: str | Path | None = None,
    local_metal_path: str | Path | None = None,
) -> dict[str, Any]:
    if max_rounds < 1:
        raise ValueError(f"max_rounds must be >= 1, got {max_rounds}")
    t_start = time.monotonic()
    manifest = load_optimizer_manifest(manifest_path)
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    catalog = load_checkpoint_catalog(manifest.checkpoint)
    matched = catalog.match_groups(manifest.tensor_group)
    if not matched:
        raise ValueError(f"No tensor groups matched tensor_group={manifest.tensor_group!r}")

    grp = _resolve_target_group(matched, manifest.tensor_group)
    opt_codecs = ["lz4", "lzbitmap", "huf0", "zstd19"] if sys.platform == "darwin" else ["lz4", "huf0", "zstd19"]
    probes, diag = analyze_equivalence_group(
        catalog,
        grp,
        enabled_probes={"P1", "P2", "P3", "P4", "P6", "P7"},
        full=False,
        p7_chunks=["16k", "expert"],
        p7_filters=["raw", "bitshuffle", "col_xor"],
        p7_codecs=opt_codecs,
        p7_dicts=["none", "consensus_prefix", "layer_shared_table"],
    )
    digest_max_tokens = min(2400, max(256, int(manifest.proposer.max_prompt_tokens * 0.68)))
    xray_digest = render_xray_digest(
        catalog,
        [(grp, probes, diag)],
        max_tokens=digest_max_tokens,
        tokenizer_path=manifest.proposer.tokenizer_path,
    )
    (out_path / "xray_digest.md").write_text(xray_digest, encoding="utf-8")

    stage2_tensors = _build_adversarial_and_sampled_suite(catalog, grp.tensors, probes)
    stage2_descs = [tensor_meta_to_native_dict(t) for t in stage2_tensors]
    full_descs = [tensor_meta_to_native_dict(t) for t in grp.tensors]

    baseline_code = ""
    if manifest.baseline_kernel and Path(manifest.baseline_kernel).exists():
        baseline_code = Path(manifest.baseline_kernel).read_text(encoding="utf-8")

    evaluations: list[dict[str, Any]] = []
    if local_cpp_path is not None:
        cpp_file = Path(local_cpp_path).expanduser().resolve()
        if not cpp_file.is_file():
            raise FileNotFoundError(f"C++ kernel source file does not exist: {cpp_file}")
        cpp_code = cpp_file.read_text(encoding="utf-8")
        if local_metal_path is not None:
            mtl_file = Path(local_metal_path).expanduser().resolve()
            if not mtl_file.is_file():
                raise FileNotFoundError(f"Metal shader file does not exist: {mtl_file}")
            ev_local = evaluate_metal_candidate_4stage(
                cpp_code,
                mtl_file.read_text(encoding="utf-8"),
                out_path / "local_metal",
                mtl_file.stem,
                stage2_descs,
                full_descs,
                manifest,
            )
        else:
            ev_local = evaluate_neon_candidate_4stage(
                cpp_code,
                out_path / "local_neon",
                cpp_file.stem,
                stage2_descs,
                full_descs,
                manifest,
            )
        evaluations.append(ev_local)
        traj_dir = out_path / "trajectories"
        traj_dir.mkdir(parents=True, exist_ok=True)
        (traj_dir / "local_candidate.jsonl").write_text(json.dumps(ev_local) + "\n", encoding="utf-8")
    elif dry_run_reference:
        if manifest.target_backend in ("neon", "metal_or_neon"):
            ev_neon = evaluate_neon_candidate_4stage(
                REFERENCE_NEON_LUT2_SOURCE,
                out_path / "reference_neon",
                "ref_neon_lut2",
                stage2_descs,
                full_descs,
                manifest,
            )
            evaluations.append(ev_neon)
        if manifest.target_backend == "metal" or (
            manifest.target_backend == "metal_or_neon" and sys.platform == "darwin"
        ):
            ev_mtl = evaluate_metal_candidate_4stage(
                REFERENCE_NEON_LUT2_SOURCE,
                REFERENCE_METAL_LUT2_SOURCE,
                out_path / "reference_metal",
                "ref_metal_lut2",
                stage2_descs,
                full_descs,
                manifest,
            )
            evaluations.append(ev_mtl)

        traj_dir = out_path / "trajectories"
        traj_dir.mkdir(parents=True, exist_ok=True)
        (traj_dir / "reference_run.jsonl").write_text(
            "\n".join(json.dumps(e) for e in evaluations) + "\n", encoding="utf-8"
        )
    else:
        evaluations = asyncio.run(
            _run_async_llm_candidates(
                manifest, out_path, xray_digest, baseline_code, stage2_descs, full_descs, max_rounds
            )
        )

    verified = [e for e in evaluations if e.get("stage4_full_sha256_ok")]
    verified.sort(key=lambda e: (float(e.get("effective_bpw", 99.0)), -float(e.get("warm_unpack_gbps", 0.0))))

    pareto_path = out_path / "pareto_frontier.json"
    pareto_path.write_text(json.dumps(verified, indent=2), encoding="utf-8")

    summary = {
        "manifest_version": manifest.version,
        "checkpoint": str(catalog.path),
        "tensor_group": grp.pattern,
        "digest_tokens_est": estimate_token_count(xray_digest, manifest.proposer.tokenizer_path),
        "evaluated_candidates": len(evaluations),
        "verified_candidates": len(verified),
        "any_objective_met": any(bool(e.get("objectives_met")) for e in verified),
        "best_candidate": verified[0] if verified else (evaluations[0] if evaluations else None),
        "pareto_frontier_path": str(pareto_path),
        "elapsed_sec": round(time.monotonic() - t_start, 3),
    }
    (out_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
