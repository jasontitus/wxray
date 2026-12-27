"""Stage 1 Host SIMD (ARM64 NEON / x86_64 AVX2-SSSE3) Compiler & Assembly X-Ray Extractor."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Arm64IrXrayReport:
    compile_ok: bool
    dylib_path: Path | None = None
    asm_path: Path | None = None
    compiler_stderr: str = ""
    vectorized_loops: int = 0
    missed_vector_loops: int = 0
    neon_q_instructions: int = 0
    neon_opcode_counts: dict[str, int] = field(default_factory=dict)
    sp_spill_stores: int = 0
    sp_spill_loads: int = 0
    inner_branch_count: int = 0
    estimated_unroll_factor: int = 1

    def to_xray_text(self) -> str:
        if not self.compile_ok:
            return f"[STAGE 1 ARM64 COMPILE FAILED]\n{self.compiler_stderr.strip()[:1200]}"
        ops = ", ".join(f"{k}:{v}" for k, v in sorted(self.neon_opcode_counts.items(), key=lambda x: -x[1])[:8])
        return (
            f"[STAGE 1 ARM64 NEON ASM X-RAY] q_simd_ops={self.neon_q_instructions} "
            f"unroll~={self.estimated_unroll_factor}x vec_loops={self.vectorized_loops} "
            f"spills(str/ldr)={self.sp_spill_stores}/{self.sp_spill_loads} "
            f"branches={self.inner_branch_count} | ops=[{ops}]"
        )


_NEON_MNEMONICS = {
    "ld1", "ld2", "ld3", "ld4", "ldr", "ldp",
    "st1", "st2", "st3", "st4", "str", "stp",
    "tbl", "tbx", "ushr", "sshr", "shl", "ushl", "sri", "sli",
    "and", "orr", "eor", "bic", "add", "sub", "uzp1", "uzp2", "zip1", "zip2",
    "dup", "movi", "cmeq", "uminv",
}


def _discover_cxx_compiler() -> tuple[str | None, bool]:
    """Returns (compiler_executable, is_clang)."""
    env_cxx = os.environ.get("CXX", "").strip()
    candidates = [env_cxx] if env_cxx else []
    candidates.extend(["clang++", "/usr/bin/clang++", "g++", "c++"])
    for cand in candidates:
        if not cand:
            continue
        resolved = shutil.which(cand) or (cand if Path(cand).is_file() else None)
        if resolved:
            ver = subprocess.run([resolved, "--version"], capture_output=True, text=True)
            is_clang = "clang" in Path(resolved).name.lower() or "clang" in (ver.stdout or "").lower()
            return resolved, is_clang
    return None, False


def compile_and_xray_arm64(source_code: str, work_dir: Path, stem: str = "candidate") -> Arm64IrXrayReport:
    work_dir.mkdir(parents=True, exist_ok=True)
    cxx, is_clang = _discover_cxx_compiler()
    if cxx is None:
        return Arm64IrXrayReport(
            compile_ok=False,
            compiler_stderr="No C++20 compiler (clang++ or g++) found on PATH or $CXX",
        )

    is_darwin = sys.platform == "darwin"
    machine = platform.machine().lower()
    is_arm64 = machine in ("arm64", "aarch64")

    src_path = work_dir / f"{stem}.cpp"
    asm_path = work_dir / f"{stem}.s"
    lib_ext = ".dylib" if is_darwin else ".so"
    dylib_path = work_dir / f"lib{stem}{lib_ext}"
    src_path.write_text(source_code, encoding="utf-8")

    arch_flag = "-mcpu=native" if is_arm64 else "-march=native"
    common_flags = [cxx, "-std=c++20", "-O3", arch_flag, "-fno-math-errno"]
    if not is_darwin:
        common_flags.append("-fPIC")

    # 1. Emit optimized assembly + vectorizer remarks
    asm_cmd = list(common_flags)
    if is_clang:
        asm_cmd.extend(["-Rpass=loop-vectorize", "-Rpass-missed=loop-vectorize"])
    asm_cmd.extend(["-S", str(src_path), "-o", str(asm_path)])
    asm_proc = subprocess.run(asm_cmd, capture_output=True, text=True, timeout=60)
    if asm_proc.returncode != 0:
        return Arm64IrXrayReport(compile_ok=False, compiler_stderr=asm_proc.stderr)

    # 2. Build shared library (.dylib on macOS, .so on Linux) for Stage 2-4 execution
    shared_flag = "-dynamiclib" if is_darwin else "-shared"
    dylib_cmd = [*common_flags, shared_flag, str(src_path), "-o", str(dylib_path)]
    dy_proc = subprocess.run(dylib_cmd, capture_output=True, text=True, timeout=60)
    if dy_proc.returncode != 0:
        return Arm64IrXrayReport(compile_ok=False, compiler_stderr=dy_proc.stderr)

    remarks = asm_proc.stderr
    vec_loops = len(re.findall(r"vectorized loop", remarks))
    missed_loops = len(re.findall(r"loop not vectorized", remarks))

    asm_text = asm_path.read_text(encoding="utf-8", errors="replace")
    # Isolate hot unpack function body `_wxray_unpack_expert_neon:` (Mach-O) or `wxray_unpack_expert_neon:` (ELF)
    fn_match = re.search(
        r"(?:^|\n)_?wxray_unpack_expert_neon:.*?(?:\.cfi_endproc|;-- End function|\.size\s+_?wxray_unpack_expert_neon|\Z)",
        asm_text,
        flags=re.DOTALL,
    )
    hot_body = fn_match.group(0) if fn_match else asm_text

    op_counter: Counter[str] = Counter()
    neon_q_ops = 0
    spill_str = 0
    spill_ldr = 0
    branches = 0
    vst_count_in_main_loop = 0

    for raw_line in hot_body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith((".", ";", "//", "#")) or line.endswith(":"):
            continue
        parts = line.split(None, 1)
        mnem = parts[0].split(".")[0].lower()
        operands = parts[1] if len(parts) > 1 else ""

        if is_arm64:
            is_vec_reg = bool(re.search(r"\b(v\d+\.(?:16b|8b|8h|4s|2d)|q\d+)\b", operands))
            if is_vec_reg:
                neon_q_ops += 1
                if mnem in _NEON_MNEMONICS:
                    op_counter[mnem] += 1
                if mnem in ("st1", "st2", "st4", "str", "stp"):
                    vst_count_in_main_loop += 1
            elif mnem == "tbl":
                neon_q_ops += 1
                op_counter["tbl"] += 1

            # Stack frame spill detection (excluding prologue/epilogue callee-saved pushes with `!` or post-index)
            if "[sp" in operands and "!" not in operands and "], #" not in operands:
                if mnem in ("str", "stp", "stur"):
                    spill_str += 1
                elif mnem in ("ldr", "ldp", "ldur"):
                    spill_ldr += 1

            if mnem.startswith("b.") or mnem in ("cbz", "cbnz", "tbz", "tbnz"):
                branches += 1
        else:
            # x86_64 SSE/AVX/AVX-512 vector instruction & spill accounting
            is_x86_vec = bool(re.search(r"%?(?:xmm|ymm|zmm)\d+\b", operands))
            if is_x86_vec:
                neon_q_ops += 1
                op_counter[mnem] += 1
                if mnem.startswith(("movdqu", "movdqa", "movups", "movaps", "vmovdqu", "vmovdqa", "vmovups", "vmovaps")):
                    if operands.rstrip().endswith(")"):
                        vst_count_in_main_loop += 1
                        if "(%rsp)" in operands or "(%rbp)" in operands:
                            spill_str += 1
                    elif "(%rsp)" in operands or "(%rbp)" in operands:
                        spill_ldr += 1
            if mnem.startswith("j") and mnem != "jmp":
                branches += 1

    est_unroll = max(1, min(16, vst_count_in_main_loop))
    return Arm64IrXrayReport(
        compile_ok=True,
        dylib_path=dylib_path,
        asm_path=asm_path,
        compiler_stderr=remarks,
        vectorized_loops=vec_loops,
        missed_vector_loops=missed_loops,
        neon_q_instructions=neon_q_ops,
        neon_opcode_counts=dict(op_counter),
        sp_spill_stores=spill_str,
        sp_spill_loads=spill_ldr,
        inner_branch_count=branches,
        estimated_unroll_factor=est_unroll,
    )
