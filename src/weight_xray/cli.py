"""CLI Entrypoints for weight-xray / wxray (scan, inspect, codecs, sim, verify-kernel, optimize-engine)."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from weight_xray.catalog import load_checkpoint_catalog
from weight_xray.render_json import build_json_document, render_json_string
from weight_xray.render_xray import _fmt_bytes, render_xray_digest
from weight_xray.runner import analyze_equivalence_group, estimate_opportunity_bytes, find_duplicate_tensors
from weight_xray.sim_dsl import execute_sim_pipeline

app = typer.Typer(
    name="wxray",
    help="wxray: Inference-Viable Lossless Weight Analysis, Codec Tomography & Kernel Synthesis Engine",
    add_completion=False,
    no_args_is_help=True,
)


def _split_csv(val: str) -> list[str]:
    return [x.strip() for x in val.split(",") if x.strip()]


def _emit_output(text: str, output_path: Path | None) -> None:
    if output_path is not None:
        out = output_path.expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + ("\n" if not text.endswith("\n") else ""), encoding="utf-8")
    typer.echo(text)


@app.command("scan")
def cmd_scan(
    checkpoint_path: Path = typer.Argument(..., help="Path to .safetensors, shard dir, MLX dir, or .gguf"),
    sample: bool = typer.Option(True, "--sample/--no-sample", help="Deterministic stratified sample"),
    full: bool = typer.Option(False, "--full", help="Full checkpoint sweep"),
    seed: int = typer.Option(1017, "--seed", help="Deterministic sampling seed"),
    fmt: str = typer.Option("xray", "--format", "-f", help="Output format: xray | json"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Optional file path to save output"),
    disk_bw_gbps: float = typer.Option(7.5, "--disk-bw-gbps", help="Reference storage read bandwidth (GB/s)"),
    max_tokens: int = typer.Option(2500, "--max-tokens", help="Token budget for --format xray"),
    threads: int = typer.Option(0, "--threads", help="Worker thread count (0 = auto P-cores)"),
) -> None:
    """Global checkpoint byte-budget & ranked compression opportunity digest."""
    run_full = full or (not sample)
    catalog = load_checkpoint_catalog(checkpoint_path)

    scored_results = []
    minor_cutoff = max(65536, catalog.total_bytes // 500)
    for grp in catalog.groups:
        is_minor = (not run_full) and (grp.total_bytes < minor_cutoff) and (len(catalog.groups) > 8)
        probes_set = {"P1", "P2", "P3"} if is_minor else {"P1", "P2", "P3", "P4", "P5", "P6", "P7"}
        scan_codecs = ["lz4", "lzbitmap", "huf0", "fse", "zstd19"] if run_full else ["lz4", "lzbitmap", "huf0", "fse", "zstd3"]
        probes, diag = analyze_equivalence_group(
            catalog,
            grp,
            enabled_probes=probes_set,
            full=run_full,
            seed=seed,
            p7_chunks=["16k", "expert"],
            p7_filters=["raw", "field_split", "bitshuffle", "col_xor"],
            p7_codecs=scan_codecs,
            p7_dicts=["none", "consensus_prefix", "layer_shared_table"],
            disk_bw_gbps=disk_bw_gbps,
            multi_threads=4,
            num_threads=threads,
        )
        opp = estimate_opportunity_bytes(grp, probes)
        scored_results.append((opp, grp, probes, diag))

    scored_results.sort(key=lambda item: (-item[0], -item[1].total_bytes))
    ordered = [(grp, probes, diag) for _, grp, probes, diag in scored_results]
    duplicates = find_duplicate_tensors(catalog)

    if fmt.lower() == "json":
        doc = build_json_document(catalog, ordered, mode="full" if run_full else "sample")
        doc["checkpoint"]["duplicate_tensors"] = duplicates
        _emit_output(render_json_string(doc), output)
    else:
        digest = render_xray_digest(
            catalog, ordered, disk_bw_gbps=disk_bw_gbps, max_tokens=max_tokens, duplicates=duplicates
        )
        _emit_output(digest, output)


@app.command("inspect")
def cmd_inspect(
    checkpoint_path: Path = typer.Argument(..., help="Path to checkpoint"),
    match: str | None = typer.Option(None, "--match", "-m", help="Glob/brace pattern (model. prefix optional)"),
    probes: str = typer.Option("P1,P2,P3,P4,P5,P6", "--probes", "-p", help="Comma-separated probes (P1..P8)"),
    couple_weights: str | None = typer.Option(
        None, "--couple-weights", help="Explicit weight pattern to couple with scale tensors for P5"
    ),
    allow_permutations: bool = typer.Option(
        False, "--allow-permutations", help="Opt-in algebraic channel permutation probe in P5"
    ),
    full: bool = typer.Option(False, "--full", help="Full sweep instead of stratified sample"),
    seed: int = typer.Option(1017, "--seed", help="Sampling seed"),
    fmt: str = typer.Option("xray", "--format", "-f", help="Output format: xray | json"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Optional file path to save output"),
    max_tokens: int = typer.Option(2500, "--max-tokens", help="Token budget for --format xray"),
    threads: int = typer.Option(0, "--threads", help="Worker thread count"),
) -> None:
    """Deep statistical probe suite (P1-P6) on specific tensor equivalence groups."""
    catalog = load_checkpoint_catalog(checkpoint_path)
    matched = catalog.match_groups(match)
    if not matched:
        raise typer.BadParameter(f"No tensor groups matched pattern: {match!r}")

    probe_set = {p.upper() for p in _split_csv(probes)}
    results = []
    for grp in matched:
        pr, diag = analyze_equivalence_group(
            catalog,
            grp,
            enabled_probes=probe_set,
            full=full,
            seed=seed,
            couple_weights_pattern=couple_weights,
            allow_permutations=allow_permutations,
            num_threads=threads,
        )
        results.append((grp, pr, diag))

    if fmt.lower() == "json":
        doc = build_json_document(catalog, results, mode="full" if full else "sample")
        _emit_output(render_json_string(doc), output)
    else:
        _emit_output(render_xray_digest(catalog, results, max_tokens=max_tokens), output)


@app.command("codecs")
def cmd_codecs(
    checkpoint_path: Path = typer.Argument(..., help="Path to checkpoint"),
    match: str | None = typer.Option(None, "--match", "-m", help="Glob/brace pattern for tensor groups"),
    chunks: str = typer.Option("4k,16k,256k,expert,layer", "--chunks", help="Comma-separated chunk sizes"),
    filters: str = typer.Option(
        "raw,field_split,byte_shuffle,bitshuffle,col_xor", "--filters", help="Comma-separated SIMD pre-filters"
    ),
    codecs: str = typer.Option(
        "lz4,lzbitmap,lzfse,huf0,fse,turbopfor,zstd1,zstd3,zstd19", "--codecs", help="Comma-separated codecs"
    ),
    with_dict: str = typer.Option(
        "none,layer_zdict,consensus_prefix,layer_shared_table", "--with-dict", help="Dictionary modes"
    ),
    disk_bw_gbps: float = typer.Option(7.5, "--disk-bw-gbps", help="Storage read speed in GB/s"),
    threads: str = typer.Option("1,4", "--threads", help="Thread counts, e.g. '1,4' or '8'"),
    full: bool = typer.Option(False, "--full", help="Full checkpoint sweep"),
    seed: int = typer.Option(1017, "--seed", help="Sampling seed"),
    fmt: str = typer.Option("xray", "--format", "-f", help="Output format: xray | json"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Optional file path to save output"),
    max_tokens: int = typer.Option(2500, "--max-tokens", help="Token budget for --format xray"),
) -> None:
    """Multi-chunk filter x codec empirical matrix & live CPU Net Effective I/O benchmark (P7)."""
    catalog = load_checkpoint_catalog(checkpoint_path)
    matched = catalog.match_groups(match)
    if not matched:
        raise typer.BadParameter(f"No tensor groups matched pattern: {match!r}")

    t_vals = [int(x) for x in _split_csv(threads)]
    mt = max(t_vals) if t_vals else 4

    results = []
    for grp in matched:
        pr, diag = analyze_equivalence_group(
            catalog,
            grp,
            enabled_probes={"P1", "P2", "P3", "P7"},
            full=full,
            seed=seed,
            p7_chunks=_split_csv(chunks),
            p7_filters=_split_csv(filters),
            p7_codecs=_split_csv(codecs),
            p7_dicts=_split_csv(with_dict),
            disk_bw_gbps=disk_bw_gbps,
            multi_threads=mt,
        )
        results.append((grp, pr, diag))

    if fmt.lower() == "json":
        doc = build_json_document(catalog, results, mode="full" if full else "sample")
        _emit_output(render_json_string(doc), output)
    else:
        _emit_output(render_xray_digest(catalog, results, disk_bw_gbps=disk_bw_gbps, max_tokens=max_tokens), output)


@app.command("sim")
def cmd_sim(
    checkpoint_path: Path = typer.Argument(..., help="Path to checkpoint"),
    spec_pos: Path | None = typer.Argument(None, help="Optional positional path to candidate_pipeline.json"),
    spec: Path | None = typer.Option(None, "--spec", "-s", help="Path to candidate_pipeline.json"),
    full: bool = typer.Option(False, "--full", help="Run across all tensors (vs stratified sample)"),
    verify_sha256: bool = typer.Option(True, "--verify-sha256/--no-verify-sha256", help="Verify round-trip SHA-256"),
    seed: int = typer.Option(1017, "--seed", help="Sampling seed"),
    fmt: str = typer.Option("xray", "--format", "-f", help="Output format: xray | json"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Optional file path to save output"),
) -> None:
    """Fast composable DSL simulator for exact byte counts, alignment slack & static tail bounds."""
    resolved_spec = spec or spec_pos
    if resolved_spec is None:
        raise typer.BadParameter("Provide a pipeline spec JSON via `--spec <path>` or positional argument.")

    catalog = load_checkpoint_catalog(checkpoint_path)
    rep = execute_sim_pipeline(
        catalog,
        resolved_spec,
        full=full,
        seed=seed,
        verify_sha256=verify_sha256,
    )

    if fmt.lower() == "json":
        _emit_output(json.dumps(rep, indent=2), output)
        if not rep["constraints_passed"]:
            raise typer.Exit(code=1)
        return

    status_tag = "PASS" if rep["constraints_passed"] else "FAIL"
    sha_tag = (
        f"VERIFIED ({rep['raw_sha256'][:16]}...)"
        if (rep["sha256_checked"] and rep["sha256_parity_ok"])
        else ("MISMATCH!" if rep["sha256_checked"] else "SKIPPED")
    )
    lines = [
        f"=== WEIGHT-XRAY SIMULATOR: {rep['name']} [{status_tag}] ===",
        f"TARGET: {rep['target_match']} | SCOPE: {rep['scope']} | MODE: {rep['mode']} "
        f"({rep['evaluated_tensors']} tensors, {rep['evaluated_units']} units)",
        f"GROUP SIZE (BEFORE -> AFTER): {_fmt_bytes(int(rep['raw_total_bytes']))} -> {_fmt_bytes(int(rep['compressed_total_bytes']))} "
        f"| RATIO: {rep['compression_ratio']:.3f}x | EFFECTIVE: {rep['effective_bpw']:.4f} bpw",
        f"WHOLE-MODEL RAM (BEFORE -> AFTER): {_fmt_bytes(int(rep['whole_checkpoint_before_bytes']))} -> "
        f"{_fmt_bytes(int(rep['whole_checkpoint_after_bytes']))} "
        f"(saves {_fmt_bytes(int(rep['projected_full_group_saved_bytes']))} | -{rep['whole_checkpoint_ram_saved_pct']:.2f}% total model RAM)",
        f"BREAKDOWN: primary={rep['primary_stream_bytes']:,} B | shared_ctx={rep['shared_context_bytes']:,} B "
        f"(max/layer={rep['max_actual_shared_bytes_per_layer']:,} B) | headers={rep['metadata_header_bytes']:,} B "
        f"| escapes={rep['escape_sidecar_bytes']:,} B | align_pad={rep['alignment_padding_bytes']:,} B",
        f"TAILS: eps_mean={rep['escape_rate_mean'] * 100.0:.4f}% | eps_p99={rep['escape_rate_p99'] * 100.0:.4f}% "
        f"| max_escape_buf/unit={rep['max_escape_buffer_bytes_per_unit']:,} B (worst: {rep['worst_unit_name']})",
        f"SHA-256: {sha_tag}",
    ]
    for fail in rep["constraint_failures"]:
        lines.append(f"  [CONSTRAINT VIOLATION] {fail}")
    _emit_output("\n".join(lines), output)
    if not rep["constraints_passed"]:
        raise typer.Exit(code=1)


@app.command("verify-kernel")
def cmd_verify_kernel(
    checkpoint_path: Path = typer.Argument(..., help="Path to checkpoint"),
    match: str = typer.Option(..., "--match", "-m", help="Glob/brace pattern for target tensor group"),
    cpp: Path = typer.Option(..., "--cpp", help="Path to C++20 / ARM64 NEON pack+unpack source file"),
    metal: Path | None = typer.Option(None, "--metal", help="Optional path to .metal unpack shader file"),
    metal_fn: str = typer.Option("wxray_unpack_expert_metal", "--metal-fn", help="Metal kernel function name"),
    shared_col_mode: bool = typer.Option(
        True, "--shared-col-mode/--no-shared-col-mode", help="Pass per-layer 1D ColMode in shared_ctx"
    ),
    target_max_bpw: float = typer.Option(2.05, "--target-max-bpw", help="Target max effective bits per weight"),
    min_gbps: float = typer.Option(15.0, "--min-gbps", help="Target minimum warm unpack throughput (GB/s)"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Directory for compiled dylib, ASM/AIR & JSON"),
    fmt: str = typer.Option("xray", "--format", "-f", help="Output format: xray | json"),
) -> None:
    """Directly verify & benchmark a locally authored C++/NEON or Metal kernel through all 4 stages."""
    from weight_xray.optimize.engine import verify_local_kernel

    ev = verify_local_kernel(
        checkpoint_path=checkpoint_path,
        tensor_group=match,
        cpp_path=cpp,
        metal_path=metal,
        metal_kernel_name=metal_fn,
        use_shared_col_mode=shared_col_mode,
        target_max_bpw=target_max_bpw,
        min_unpack_gbps=min_gbps,
        output_dir=output,
    )

    if fmt.lower() == "json":
        typer.echo(json.dumps(ev, indent=2))
    else:
        sha_ok = bool(ev.get("stage4_full_sha256_ok"))
        obj_ok = bool(ev.get("objectives_met"))
        badge = "PASS (ALL OBJECTIVES MET)" if obj_ok else ("SHA256_OK (OBJECTIVES MISSED)" if sha_ok else "FAIL")
        lines = [
            f"=== WEIGHT-XRAY 4-STAGE KERNEL VERIFIER [{badge}] ===",
            f"BACKEND: {ev.get('backend')} | GROUP: {ev.get('tensor_group')} ({ev.get('tensor_count')} tensors)",
            f"{ev.get('stage1_ir_xray', '')}",
        ]
        if sha_ok:
            g_raw = int(ev.get("total_raw_bytes", 0))
            g_pk = int(ev.get("total_packed_bytes", 0))
            w_bef = int(ev.get("whole_checkpoint_before_bytes", g_raw))
            w_aft = int(ev.get("whole_checkpoint_after_bytes", g_pk))
            w_pct = float(ev.get("whole_checkpoint_ram_saved_pct", 0.0))
            lines.append(
                f"GROUP SIZE (BEFORE -> AFTER): {_fmt_bytes(g_raw)} -> {_fmt_bytes(g_pk)} "
                f"({g_raw / max(1, g_pk):.3f}x | EFFECTIVE: {ev.get('effective_bpw', 0.0):.4f} bpw)"
            )
            lines.append(
                f"WHOLE-MODEL RAM (BEFORE -> AFTER): {_fmt_bytes(w_bef)} -> {_fmt_bytes(w_aft)} "
                f"(saves {_fmt_bytes(max(0, w_bef - w_aft))} | -{w_pct:.2f}% total model RAM)"
            )
            lines.append(
                f"SPEED: warm={ev.get('warm_unpack_gbps', 0.0):.2f} GB/s | "
                f"cold={ev.get('cold_unpack_gbps', 0.0):.2f} GB/s | "
                f"latency={ev.get('avg_unpack_us', 0.0):.2f} us/tensor | SHA-256: {ev.get('sha256', '')[:16]}..."
            )
            if not obj_ok:
                lines.append(f"FEEDBACK: {ev.get('feedback', '')}")
        else:
            lines.append(f"FAILURE ({ev.get('failed_stage', 'unknown')}): {ev.get('feedback', '')}")
        lines.append(f"ARTIFACTS: {ev.get('work_dir')}")
        typer.echo("\n".join(lines))

    if not ev.get("stage4_full_sha256_ok"):
        raise typer.Exit(code=1)


@app.command("optimize-engine")
def cmd_optimize_engine(
    manifest_path: Path = typer.Argument(..., help="Path to optimizer.json v2 manifest"),
    output: Path = typer.Option(..., "--output", "-o", help="Run output directory for kernels, Pareto & trajectories"),
    max_rounds: int = typer.Option(3, "--max-rounds", help="Maximum multi-turn repair iterations per candidate"),
    cpp: Path | None = typer.Option(
        None, "--cpp", help="Evaluate a locally authored C++/NEON file directly instead of querying an HTTP LLM"
    ),
    metal: Path | None = typer.Option(None, "--metal", help="Optional locally authored .metal shader file"),
    dry_run_reference: bool = typer.Option(
        False,
        "--dry-run-reference",
        help="Validate the full 4-stage engine locally using built-in reference NEON/Metal kernels without network LLM calls",
    ),
) -> None:
    """Closed-loop LLM codec + Metal/NEON unpack kernel synthesis engine (*-xray parity)."""
    from weight_xray.optimize.engine import run_optimize_engine

    summary = run_optimize_engine(
        manifest_path=manifest_path,
        output_dir=output,
        max_rounds=max_rounds,
        dry_run_reference=dry_run_reference,
        local_cpp_path=cpp,
        local_metal_path=metal,
    )
    typer.echo(json.dumps(summary, indent=2))
    if not summary.get("any_objective_met", False) and summary.get("verified_candidates", 0) == 0:
        raise typer.Exit(code=1)


@app.command("advise")
def cmd_advise(
    checkpoint_path: Path = typer.Argument(..., help="Path to .safetensors, shard dir, MLX dir, or .gguf"),
    target_ram_gb: float | None = typer.Option(
        None,
        "--target-ram-gb",
        "-t",
        help="Target device RAM budget in GB (solves RCO mixed-precision allocation to fit)",
    ),
    kv_reserve_gb: float = typer.Option(
        0.0,
        "--kv-reserve-gb",
        help="GB of RAM inside target-ram-gb to reserve for KV cache & runtime activations",
    ),
    full: bool = typer.Option(False, "--full", help="Full sweep instead of fast stratified sample"),
    seed: int = typer.Option(1017, "--seed", help="Deterministic sampling seed"),
    fmt: str = typer.Option("xray", "--format", "-f", help="Output format: xray | json"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Optional file path to save output"),
    allow_entropy_coding: bool = typer.Option(
        False, "--allow-entropy-coding", help="Include variable-length FSE-coded RTN indices in the RAM plan"
    ),
    max_units: int = typer.Option(16, "--max-units", help="Max allocation groups shown in xray digest"),
    threads: int = typer.Option(0, "--threads", help="Worker thread count (0 = auto P-cores)"),
) -> None:
    """High-compression quantization suitability (STQ/GSQ/AWQ/SVDQuant) & RCO target-RAM budget planner."""
    import math

    from weight_xray.advisor import render_advisor_xray, run_checkpoint_advisor

    if target_ram_gb is not None and (not math.isfinite(target_ram_gb) or target_ram_gb <= 0.0):
        raise typer.BadParameter(f"--target-ram-gb must be finite and > 0, got {target_ram_gb!r}")
    if not math.isfinite(kv_reserve_gb) or kv_reserve_gb < 0.0:
        raise typer.BadParameter(f"--kv-reserve-gb must be finite and >= 0, got {kv_reserve_gb!r}")

    catalog = load_checkpoint_catalog(checkpoint_path)
    rep = run_checkpoint_advisor(
        catalog,
        target_ram_gb=target_ram_gb,
        kv_reserve_gb=kv_reserve_gb,
        full=full,
        seed=seed,
        num_threads=threads,
        allow_entropy_coding=allow_entropy_coding,
    )
    if fmt.lower() == "json":
        _emit_output(render_json_string(rep), output)
    else:
        _emit_output(render_advisor_xray(rep, max_units=max_units), output)


def app_main() -> None:
    app()


if __name__ == "__main__":
    app_main()
