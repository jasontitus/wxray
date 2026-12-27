"""Zero-copy checkpoint readers (.safetensors, MLX quantized dirs, .gguf),
AST equivalence-class grouping, QuantGroup binding, and deterministic stratified sampling.
"""

from __future__ import annotations

import fnmatch
import json
import math
import re
import struct
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CACHELINE_BYTES = 128
APPLE_PAGE_BYTES = 16384

_KNOWN_MODEL_PREFIXES = (
    "language_model.model.",
    "model.language_model.",
    "model.llm.",
    "model.",
    "transformer.",
)

_PROJ_ROLES = {
    "gate_proj",
    "up_proj",
    "down_proj",
    "w1",
    "w2",
    "w3",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "qkv_proj",
    "gate_up_proj",
    "fc1",
    "fc2",
}

_ROLE_GROUPS = (
    ({"gate_proj", "up_proj", "down_proj"}, "{gate,up,down}_proj"),
    ({"w1", "w2", "w3"}, "{w1,w2,w3}"),
    ({"q_proj", "k_proj", "v_proj", "o_proj"}, "{q,k,v,o}_proj"),
    ({"q_proj", "k_proj", "v_proj"}, "{q,k,v}_proj"),
)

# GGUF ggml_type table: id -> (name, block_elements, block_bytes, logical_dtype)
GGML_TYPES: dict[int, tuple[str, int, int, str]] = {
    0: ("F32", 1, 4, "fp32"),
    1: ("F16", 1, 2, "fp16"),
    2: ("Q4_0", 32, 18, "gguf_q4_0"),
    3: ("Q4_1", 32, 20, "gguf_q4_1"),
    6: ("Q5_0", 32, 22, "gguf_q5_0"),
    7: ("Q5_1", 32, 24, "gguf_q5_1"),
    8: ("Q8_0", 32, 34, "gguf_q8_0"),
    9: ("Q8_1", 32, 36, "gguf_q8_1"),
    10: ("Q2_K", 256, 84, "gguf_q2_k"),
    11: ("Q3_K", 256, 110, "gguf_q3_k"),
    12: ("Q4_K", 256, 144, "gguf_q4_k"),
    13: ("Q5_K", 256, 176, "gguf_q5_k"),
    14: ("Q6_K", 256, 210, "gguf_q6_k"),
    15: ("Q8_K", 256, 292, "gguf_q8_k"),
    16: ("IQ2_XXS", 256, 66, "gguf_iq2_xxs"),
    17: ("IQ2_XS", 256, 74, "gguf_iq2_xs"),
    18: ("IQ3_XXS", 256, 98, "gguf_iq3_xxs"),
    19: ("IQ1_S", 256, 50, "gguf_iq1_s"),
    20: ("IQ4_NL", 32, 18, "gguf_iq4_nl"),
    21: ("IQ3_S", 256, 110, "gguf_iq3_s"),
    22: ("IQ2_S", 256, 82, "gguf_iq2_s"),
    23: ("IQ4_XS", 256, 136, "gguf_iq4_xs"),
    24: ("I8", 1, 1, "int8"),
    25: ("I16", 1, 2, "int16"),
    26: ("I32", 1, 4, "int32"),
    27: ("I64", 1, 8, "int64"),
    28: ("F64", 1, 8, "fp64"),
    29: ("IQ1_M", 256, 56, "gguf_iq1_m"),
    30: ("BF16", 1, 2, "bf16"),
    34: ("TQ1_0", 256, 54, "gguf_tq1_0"),
    35: ("TQ2_0", 256, 66, "gguf_tq2_0"),
    39: ("MXFP4", 32, 17, "gguf_mxfp4"),
}

_GGUF_LOGICAL_BPW: dict[str, float] = {
    ldt: (blk_bytes * 8.0) / blk_elems
    for _, blk_elems, blk_bytes, ldt in GGML_TYPES.values()
    if ldt.startswith("gguf_")
}


def dtype_physical_bits(logical_dtype: str) -> float:
    if logical_dtype in ("uint2", "gguf_tq2_0"):
        return 2.0
    if logical_dtype in ("fp4_e2m1", "int4", "uint4", "gguf_q4_0", "gguf_mxfp4"):
        return 4.0
    if logical_dtype == "gguf_q8_0":
        return 8.0
    if logical_dtype in _GGUF_LOGICAL_BPW:
        return _GGUF_LOGICAL_BPW[logical_dtype]
    if logical_dtype in ("bf16", "fp16", "int16", "uint16"):
        return 16.0
    if logical_dtype in ("fp32", "int32", "uint32"):
        return 32.0
    if logical_dtype in ("fp64", "int64", "uint64"):
        return 64.0
    return 8.0


def align_slack(byte_len: int, boundary: int) -> int:
    rem = byte_len % boundary
    return 0 if rem == 0 else (boundary - rem)


def splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def deterministic_choice(n: int, k: int, seed: int) -> list[int]:
    """Selects k deterministic indices from [0, n), always including index 0 when n > 0."""
    if n <= k:
        return list(range(n))
    scored = []
    for idx in range(1, n):
        scored.append((splitmix64((seed << 16) ^ idx), idx))
    scored.sort(key=lambda item: item[0])
    chosen = [0] + [idx for _, idx in scored[: max(0, k - 1)]]
    chosen.sort()
    return chosen


@dataclass
class TensorMeta:
    name: str
    canonical_name: str
    shard_path: str
    byte_offset: int
    byte_length: int
    raw_dtype: str
    logical_dtype: str
    shape: tuple[int, ...]
    rows: int
    cols: int
    layer_idx: int = -1
    expert_idx: int = -1
    proj_role: str = ""
    component: str = "weight"  # weight | scales | biases | super_scales | norm_or_other
    gguf_type_id: int = -1
    coupled_weight_name: str | None = None
    quant_block_size: int = 32
    logical_elements_override: int = 0

    @property
    def num_logical_elements(self) -> int:
        if self.logical_elements_override > 0:
            return self.logical_elements_override
        if self.logical_dtype.startswith("gguf_"):
            return max(1, int(math.prod(self.shape))) if self.shape else max(1, self.byte_length)
        if self.logical_dtype == "uint2":
            return self.byte_length * 4
        if self.logical_dtype in ("fp4_e2m1", "int4", "uint4"):
            return self.byte_length * 2
        if self.logical_dtype in ("e8m0_u8", "uint8", "int8", "fp8_e4m3", "fp8_e5m2"):
            return self.byte_length
        if self.logical_dtype in ("bf16", "fp16", "int16", "uint16"):
            return self.byte_length // 2
        if self.logical_dtype in ("fp32", "int32", "uint32"):
            return self.byte_length // 4
        if self.logical_dtype in ("fp64", "int64", "uint64"):
            return self.byte_length // 8
        return self.byte_length


@dataclass
class EquivalenceGroup:
    pattern: str
    role: str  # quant_scale | quant_weight | quant_bias | dense_weight | norm_or_embed
    logical_dtype: str
    tensors: list[TensorMeta] = field(default_factory=list)
    coupled_weight_pattern: str | None = None
    quant_block_size: int = 32

    @property
    def tensor_count(self) -> int:
        return len(self.tensors)

    @property
    def total_bytes(self) -> int:
        return sum(t.byte_length for t in self.tensors)

    @property
    def shape_summary(self) -> str:
        shapes = sorted({t.shape for t in self.tensors}, reverse=True)
        if not shapes:
            return "[]"
        if len(shapes) == 1:
            return "[" + ", ".join(str(d) for d in shapes[0]) + "]"
        first = "[" + ", ".join(str(d) for d in shapes[0]) + "]"
        last = "[" + ", ".join(str(d) for d in shapes[-1]) + "]"
        return f"{first}..{last}"

    @property
    def cacheline_slack_bytes(self) -> int:
        return sum(align_slack(t.byte_length, CACHELINE_BYTES) for t in self.tensors)

    @property
    def page_16k_slack_bytes(self) -> int:
        return sum(align_slack(t.byte_length, APPLE_PAGE_BYTES) for t in self.tensors)

    @property
    def unaligned_16k_offset_count(self) -> int:
        return sum(1 for t in self.tensors if (t.byte_offset % APPLE_PAGE_BYTES) != 0)


@dataclass
class CheckpointCatalog:
    path: Path
    container: str  # safetensors | safetensors_mxfp4 | safetensors_mlx | gguf
    shards: list[Path]
    config: dict[str, Any]
    tensors: list[TensorMeta]
    tensor_by_name: dict[str, TensorMeta]
    groups: list[EquivalenceGroup]

    @property
    def total_bytes(self) -> int:
        return sum(t.byte_length for t in self.tensors)

    @property
    def cacheline_128b_waste(self) -> int:
        return sum(align_slack(t.byte_length, CACHELINE_BYTES) for t in self.tensors)

    @property
    def page_16k_waste(self) -> int:
        return sum(align_slack(t.byte_length, APPLE_PAGE_BYTES) for t in self.tensors)

    def match_groups(self, pattern: str | None) -> list[EquivalenceGroup]:
        if not pattern:
            return self.groups
        canon_top = _strip_known_model_prefix(pattern)
        exact = [grp for grp in self.groups if grp.pattern in (pattern, canon_top)]
        if exact:
            return exact
        expanded_raw = _expand_brace_globs(pattern)
        expanded_canon = [_strip_known_model_prefix(p) for p in expanded_raw]
        raw_matchers = [_compile_glob_matcher(p) for p in expanded_raw]
        canon_matchers = [_compile_glob_matcher(p) for p in expanded_canon]

        matched: list[EquivalenceGroup] = []
        for grp in self.groups:
            if any(m(grp.pattern) for m in (*raw_matchers, *canon_matchers)):
                matched.append(grp)
                continue
            # Match against constituent tensor canonical and raw names (supporting [lo-hi] / [lo..hi] numeric ranges)
            sub = [
                t
                for t in grp.tensors
                if any(m(t.canonical_name) for m in canon_matchers)
                or any(m(t.name) for m in raw_matchers)
            ]
            if sub:
                if len(sub) == len(grp.tensors):
                    matched.append(grp)
                else:
                    matched.append(
                        EquivalenceGroup(
                            pattern=grp.pattern,
                            role=grp.role,
                            logical_dtype=grp.logical_dtype,
                            tensors=sub,
                            coupled_weight_pattern=grp.coupled_weight_pattern,
                            quant_block_size=grp.quant_block_size,
                        )
                    )
        return matched

    def sample_tensors(
        self,
        tensors: list[TensorMeta],
        full: bool = False,
        seed: int = 1017,
        experts_per_layer: int = 32,
    ) -> list[TensorMeta]:
        total_group_bytes = sum(t.byte_length for t in tensors)
        if full or (len(tensors) <= 64 and total_group_bytes <= 64 * 1024 * 1024):
            return tensors

        all_layers = sorted({t.layer_idx for t in tensors if t.layer_idx >= 0})
        if not all_layers:
            idxs = deterministic_choice(len(tensors), min(len(tensors), 64), seed)
            return [tensors[i] for i in idxs]

        max_l = len(all_layers) - 1
        chosen_layer_positions = {
            0,
            min(1, max_l),
            int(round(0.25 * max_l)),
            int(round(0.50 * max_l)),
            int(round(0.75 * max_l)),
            max_l,
        }
        sampled_layers = {all_layers[p] for p in chosen_layer_positions}

        # Synchronize expert selection per sampled layer across all projection roles
        experts_by_layer: dict[int, list[int]] = defaultdict(list)
        for t in tensors:
            if t.layer_idx in sampled_layers and t.expert_idx >= 0:
                experts_by_layer[t.layer_idx].append(t.expert_idx)

        chosen_experts_per_layer: dict[int, set[int]] = {}
        for l_idx in sampled_layers:
            uniq_e = sorted(set(experts_by_layer.get(l_idx, [])))
            if uniq_e:
                picks = deterministic_choice(len(uniq_e), experts_per_layer, seed ^ (l_idx + 1))
                chosen_experts_per_layer[l_idx] = {uniq_e[p] for p in picks}
            else:
                chosen_experts_per_layer[l_idx] = set()

        selected: list[TensorMeta] = []
        for t in tensors:
            if t.layer_idx < 0:
                selected.append(t)
            elif t.layer_idx in sampled_layers:
                if t.expert_idx < 0 or t.expert_idx in chosen_experts_per_layer[t.layer_idx]:
                    selected.append(t)
        return selected


def _strip_known_model_prefix(name: str) -> str:
    for prefix in _KNOWN_MODEL_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _expand_brace_globs(pat: str, max_expansions: int = 256) -> list[str]:
    queue = [pat]
    out: list[str] = []
    while queue:
        cur = queue.pop(0)
        m = re.search(r"\{([^{}]+)\}", cur)
        if not m:
            out.append(cur)
            if len(out) > max_expansions:
                raise ValueError(f"Filter pattern expands to too many alternatives (> {max_expansions})")
            continue
        prefix = cur[: m.start()]
        suffix = cur[m.end() :]
        opts = m.group(1).split(",")
        if len(out) + len(queue) + len(opts) - 1 > max_expansions:
            raise ValueError(f"Filter pattern expands to too many alternatives (> {max_expansions})")
        for opt in opts:
            queue.append(prefix + opt.strip() + suffix)
    return out


def _compile_glob_matcher(pat: str) -> Callable[[str], bool]:
    """Compiles a glob pattern where `[lo-hi]` or `[lo..hi]` matches integer ranges (including multi-digit indices)."""
    parts: list[str] = []
    range_bounds: list[tuple[int, int, int]] = []
    i = 0
    n = len(pat)
    while i < n:
        ch = pat[i]
        if ch == "*":
            parts.append(".*")
            i += 1
        elif ch == "?":
            parts.append(".")
            i += 1
        elif ch == "[":
            m_num = re.match(r"\[(\d+)(?:-|\.\.)(\d+)\]", pat[i:])
            if m_num:
                lo = int(m_num.group(1))
                hi = int(m_num.group(2))
                if lo > hi:
                    lo, hi = hi, lo
                range_bounds.append((len(range_bounds) + 1, lo, hi))
                parts.append(r"(\d+)")
                i += m_num.end()
                continue
            j = pat.find("]", i + 1)
            if j == -1:
                parts.append(re.escape("["))
                i += 1
            else:
                # Delegate single-character class translation to fnmatch
                cls_re = fnmatch.translate(pat[i : j + 1])
                # Strip fnmatch's end anchor wrapper (e.g. `(?s:[abc])\Z`)
                inner_m = re.match(r"\(\?s:(.*)\)\\[Zz]\Z", cls_re)
                parts.append(inner_m.group(1) if inner_m else re.escape(pat[i : j + 1]))
                i = j + 1
        else:
            parts.append(re.escape(ch))
            i += 1

    rx = re.compile(r"\A" + "".join(parts) + r"\Z", flags=re.DOTALL)
    if not range_bounds:
        return lambda s: rx.match(s) is not None

    def _match(s: str) -> bool:
        m = rx.match(s)
        if m is None:
            return False
        return all(lo <= int(m.group(gidx)) <= hi for gidx, lo, hi in range_bounds)

    return _match


def _canonicalize_tensor_name(raw_name: str) -> tuple[str, int, int, str, str]:
    """Returns (canonical_name, layer_idx, expert_idx, proj_role, component)."""
    name = _strip_known_model_prefix(raw_name)

    parts = name.split(".")
    layer_idx = -1
    expert_idx = -1
    proj_role = ""
    component = parts[-1] if parts else "weight"

    for i, tok in enumerate(parts):
        if tok in ("layers", "h", "blocks", "blk") and i + 1 < len(parts) and parts[i + 1].isdigit():
            layer_idx = int(parts[i + 1])
            parts[i] = "layers"
        elif tok == "experts" and i + 1 < len(parts) and parts[i + 1].isdigit():
            expert_idx = int(parts[i + 1])
        elif tok in _PROJ_ROLES:
            proj_role = tok

    if not proj_role and component.startswith(("w13_", "w2_", "w1_", "w3_", "gate_up_proj_", "down_proj_")):
        proj_role = component.split("_weight", 1)[0]

    if component in ("scales", "scale", "weight_scale", "d") or component.endswith(("_weight_scale", "_scales")):
        comp_norm = "scales"
    elif component in ("biases", "qzeros", "zeros") or component.endswith("_biases"):
        comp_norm = "biases"
    elif component in ("super_scales", "weight_scale_2", "scale_2") or component.endswith(
        ("_weight_scale_2", "_scale_2", "_outer_scale_denominator")
    ):
        comp_norm = "super_scales"
    elif component in ("weight", "qweight") or component.endswith("_weight"):
        comp_norm = "weight"
    else:
        comp_norm = "other"

    return ".".join(parts), layer_idx, expert_idx, proj_role, comp_norm


def _template_from_canonical(t: TensorMeta, collapse_role: str | None = None) -> str:
    parts = t.canonical_name.split(".")
    out: list[str] = []
    i = 0
    while i < len(parts):
        tok = parts[i]
        if tok == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            out.append("layers")
            out.append("<L>")
            i += 2
            continue
        if tok == "experts" and i + 1 < len(parts) and parts[i + 1].isdigit():
            out.append("experts")
            out.append("<E>")
            i += 2
            continue
        if collapse_role and tok == t.proj_role:
            out.append(collapse_role)
        else:
            out.append(tok)
        i += 1
    return ".".join(out)


def _format_index_range(indices: list[int]) -> str:
    uniq = sorted(set(indices))
    if not uniq:
        return "*"
    if len(uniq) == 1:
        return str(uniq[0])
    if uniq[-1] - uniq[0] + 1 == len(uniq):
        return f"[{uniq[0]}-{uniq[-1]}]"
    return f"[{uniq[0]}..{uniq[-1]}]"


def _infer_safetensors_logical_dtypes(
    raw_entries: list[dict[str, Any]], config: dict[str, Any]
) -> tuple[list[TensorMeta], str, int]:
    """Maps raw safetensors headers + config.json to logical dtypes and binds QuantGroups."""
    quant_cfg = config.get("quantization") or config.get("quantization_config") or {}
    q_mode = str(quant_cfg.get("mode") or quant_cfg.get("quant_method") or "").lower()
    q_bits = int(
        quant_cfg.get("bits")
        or quant_cfg.get("weight_bits")
        or quant_cfg.get("w_bit")
        or quant_cfg.get("num_bits")
        or (2 if q_mode in ("bitnet", "ternary") else 0)
    )
    q_group_size = int(quant_cfg.get("group_size", 0) or 0)

    by_canon: dict[str, dict[str, Any]] = {}
    parsed_prelim: list[tuple[dict[str, Any], str, int, int, str, str]] = []
    for ent in raw_entries:
        canon, l_idx, e_idx, role, comp = _canonicalize_tensor_name(ent["name"])
        by_canon[canon] = ent
        parsed_prelim.append((ent, canon, l_idx, e_idx, role, comp))

    has_mxfp4 = q_mode == "mxfp4"
    has_mlx_affine = ("quantization" in config) and q_mode != "mxfp4"
    default_block_size = q_group_size if q_group_size > 0 else 32

    metas: list[TensorMeta] = []
    for ent, canon, l_idx, e_idx, role, comp in parsed_prelim:
        raw_dt = str(ent["dtype"]).upper()
        shape = tuple(int(x) for x in ent["shape"])
        blen = int(ent["byte_length"])
        tensor_block_size = default_block_size
        logical_elems_override = 0

        stem = canon.rsplit(".", 1)[0] if "." in canon else canon
        scale_ent = (
            by_canon.get(f"{stem}.scales")
            or by_canon.get(f"{stem}.weight_scale")
            or by_canon.get(f"{canon}_scale")
            or by_canon.get(f"{canon}_scales")
        )
        weight_ent = by_canon.get(f"{stem}.weight") or by_canon.get(f"{stem}.qweight")
        if weight_ent is None and canon.endswith("_scale"):
            weight_ent = by_canon.get(canon[: -len("_scale")])
        elif weight_ent is None and canon.endswith("_scales"):
            weight_ent = by_canon.get(canon[: -len("_scales")])
        has_scales = scale_ent is not None
        has_biases = (f"{stem}.biases" in by_canon) or (f"{stem}.qzeros" in by_canon)

        logical_dt = "uint8"
        coupled_weight: str | None = None

        if raw_dt == "BF16":
            logical_dt = "bf16"
        elif raw_dt == "F16":
            logical_dt = "fp16"
        elif raw_dt == "F32":
            logical_dt = "fp32"
        elif raw_dt == "F64":
            logical_dt = "fp64"
        elif raw_dt in ("F8_E4M3", "FP8_E4M3", "F8_E4M3FN", "F8_E4M3FNUZ"):
            logical_dt = "fp8_e4m3"
        elif raw_dt in ("F8_E5M2", "FP8_E5M2", "F8_E5M2FNUZ"):
            logical_dt = "fp8_e5m2"
        elif raw_dt in ("F8_E8M0", "F8_E8M0FNU", "E8M0"):
            logical_dt = "e8m0_u8"
        elif raw_dt in ("F4", "F4_E2M1", "FP4", "FP4_E2M1"):
            logical_dt = "fp4_e2m1"
            has_mxfp4 = True
        elif raw_dt == "BOOL":
            logical_dt = "uint8"
        elif raw_dt == "U8":
            if comp == "scales":
                # E8M0 scales in MXFP4/MXFP8 are U8 without biases paired with 4-bit or 8-bit weights
                logical_dt = "e8m0_u8"
                if weight_ent is not None:
                    coupled_weight = weight_ent["name"]
                    ratio_bytes = int(weight_ent["byte_length"]) // max(1, blen)
                    if ratio_bytes in (8, 16) and not has_biases:
                        has_mxfp4 = True
                        tensor_block_size = ratio_bytes * 2
                    elif ratio_bytes >= 32 and not has_biases:
                        tensor_block_size = ratio_bytes
            elif comp == "weight" and has_scales:
                if q_bits == 2 and q_mode != "mxfp4":
                    logical_dt = "uint2"
                elif (
                    scale_ent
                    and str(scale_ent["dtype"]).upper() in ("U8", "F8_E4M3", "FP8_E4M3", "F8_E4M3FN")
                    and not has_biases
                ):
                    ratio_b = blen // max(1, int(scale_ent["byte_length"]))
                    if ratio_b in (8, 16):
                        logical_dt = "fp4_e2m1"
                        has_mxfp4 = True
                        tensor_block_size = ratio_b * 2
                    elif q_mode == "mxfp4" or q_bits == 4:
                        logical_dt = "fp4_e2m1"
                        has_mxfp4 = True
                    else:
                        # 8-bit weight stream (e.g. MXFP8 / INT8 / U8 with 1B block scale where ratio_b >= 32)
                        logical_dt = "uint8"
                        if ratio_b >= 16:
                            tensor_block_size = ratio_b
                elif q_bits == 4 or (
                    scale_ent and (blen // max(1, int(scale_ent["byte_length"]) // 2)) in (16, 32, 64)
                ):
                    logical_dt = "uint4" if has_biases else "fp4_e2m1"
                    if scale_ent and int(scale_ent["byte_length"]) > 0:
                        est_bs = (blen * 2) // max(1, int(scale_ent["byte_length"]) // 2)
                        if est_bs in (16, 32, 64, 128):
                            tensor_block_size = est_bs
                else:
                    logical_dt = "uint8"
            else:
                logical_dt = "uint8"
        elif raw_dt == "U32":
            # MLX packs quantized weights into U32 words (little-endian identical byte stream to U8 nibbles/crumbs)
            if comp == "weight" and has_scales:
                eff_bits = q_bits
                if scale_ent and q_group_size > 0 and shape:
                    s_shape = tuple(int(x) for x in scale_ent["shape"])
                    if s_shape and s_shape[-1] > 0 and shape[:-1] == s_shape[:-1]:
                        inferred_lcols = s_shape[-1] * q_group_size
                        total_rbits = shape[-1] * 32
                        if inferred_lcols > 0 and total_rbits % inferred_lcols == 0:
                            cand_b = total_rbits // inferred_lcols
                            if cand_b in (2, 3, 4, 6, 8):
                                eff_bits = cand_b

                if q_mode == "mxfp4" or (scale_ent and str(scale_ent["dtype"]).upper() == "U8" and not has_biases):
                    logical_dt = "fp4_e2m1"
                    has_mxfp4 = True
                    if scale_ent and int(scale_ent["byte_length"]) > 0:
                        est_bs = (blen * 2) // max(1, int(scale_ent["byte_length"]))
                        tensor_block_size = est_bs if est_bs in (16, 32, 64, 128) else 32
                    else:
                        tensor_block_size = 32
                elif eff_bits == 2:
                    logical_dt = "uint2"
                    has_mlx_affine = True
                elif eff_bits == 8:
                    logical_dt = "uint8"
                    has_mlx_affine = True
                elif eff_bits in (3, 6):
                    # 3-bit / 6-bit bitpacked MLX streams span byte boundaries; analyze losslessly as byte stream
                    logical_dt = "uint8"
                    has_mlx_affine = True
                    logical_elems_override = max(1, (blen * 8) // eff_bits)
                else:
                    logical_dt = "uint4"
                    has_mlx_affine = True
            else:
                logical_dt = "uint32"
        elif raw_dt == "I8":
            logical_dt = "int8"
        elif raw_dt == "I16":
            logical_dt = "int16"
        elif raw_dt == "U16":
            logical_dt = "uint16"
        elif raw_dt == "I32":
            logical_dt = "int32"
        elif raw_dt == "I64":
            logical_dt = "int64"
        elif raw_dt == "U64":
            logical_dt = "uint64"

        if comp == "scales" and coupled_weight is None and weight_ent is not None:
            coupled_weight = weight_ent["name"]

        # Compute 2D (rows, cols) in logical elements
        if len(shape) == 0:
            rows, cols = 1, 1
        elif len(shape) == 1:
            rows = 1
            cols = shape[0]
        else:
            rows = int(math.prod(shape[:-1]))
            cols = shape[-1]

        # Adjust cols when multiple sub-byte/packed elements live inside each container element
        if logical_dt == "uint2":
            if raw_dt == "U8":
                cols *= 4
            elif raw_dt == "U32":
                cols *= 16
        elif logical_dt in ("fp4_e2m1", "int4", "uint4"):
            if raw_dt == "U8":
                cols *= 2
            elif raw_dt == "U32":
                cols *= 8
        elif logical_dt == "uint8" and raw_dt == "U32":
            cols *= 4

        metas.append(
            TensorMeta(
                name=ent["name"],
                canonical_name=canon,
                shard_path=ent["shard_path"],
                byte_offset=ent["byte_offset"],
                byte_length=blen,
                raw_dtype=raw_dt,
                logical_dtype=logical_dt,
                shape=shape,
                rows=max(1, rows),
                cols=max(1, cols),
                layer_idx=l_idx,
                expert_idx=e_idx,
                proj_role=role,
                component=comp,
                coupled_weight_name=coupled_weight,
                quant_block_size=tensor_block_size,
                logical_elements_override=logical_elems_override,
            )
        )

    container = "safetensors"
    if has_mxfp4:
        container = "safetensors_mxfp4"
    elif has_mlx_affine:
        container = "safetensors_mlx"
    return metas, container, default_block_size


def _read_safetensors_header(shard_path: Path) -> list[dict[str, Any]]:
    file_size = shard_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Corrupt safetensors file (too small: {file_size} B): {shard_path}")
    with shard_path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) < 8:
            raise ValueError(f"Corrupt safetensors header in {shard_path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        if hdr_len == 0 or hdr_len > 100 * 1024 * 1024 or 8 + hdr_len > file_size:
            raise ValueError(f"Invalid or truncated safetensors header length ({hdr_len}) in {shard_path}")
        hdr_raw = f.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"Truncated safetensors header in {shard_path}")
    try:
        header = json.loads(hdr_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed safetensors JSON header in {shard_path}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {shard_path}")

    data_base = 8 + hdr_len
    entries: list[dict[str, Any]] = []
    shard_str = str(shard_path.resolve())
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict) or "data_offsets" not in info or "dtype" not in info or "shape" not in info:
            raise ValueError(f"Malformed tensor entry {name!r} in {shard_path}")
        raw_dt = info["dtype"]
        if not isinstance(raw_dt, str) or raw_dt.upper() not in _SAFETENSORS_DTYPE_BITS:
            raise ValueError(f"Unsupported safetensors dtype {raw_dt!r} for tensor {name!r} in {shard_path}")
        dt_bits = _SAFETENSORS_DTYPE_BITS[raw_dt.upper()]

        offsets = info["data_offsets"]
        if (
            not isinstance(offsets, (list, tuple))
            or len(offsets) != 2
            or any(isinstance(x, bool) or not isinstance(x, int) for x in offsets)
        ):
            raise ValueError(f"Invalid data_offsets for tensor {name!r} in {shard_path}")
        begin, end = offsets[0], offsets[1]
        if begin < 0 or end < begin or data_base + end > file_size:
            raise ValueError(
                f"Out-of-bounds data_offsets [{begin}, {end}] for tensor {name!r} in {shard_path} (file_size={file_size})"
            )
        raw_shape = info["shape"]
        if not isinstance(raw_shape, (list, tuple)) or any(
            isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in raw_shape
        ):
            raise ValueError(f"Invalid shape {raw_shape!r} for tensor {name!r} in {shard_path}")
        shape_ints = [int(d) for d in raw_shape]
        n_elems = int(math.prod(shape_ints)) if shape_ints else 1
        expected_bytes = (n_elems * dt_bits + 7) // 8
        if (end - begin) != expected_bytes:
            raise ValueError(
                f"Byte-length mismatch for tensor {name!r} in {shard_path}: "
                f"shape={shape_ints} dtype={raw_dt} expects {expected_bytes} B, got {end - begin} B"
            )
        entries.append(
            {
                "name": str(name),
                "dtype": raw_dt,
                "shape": shape_ints,
                "shard_path": shard_str,
                "byte_offset": data_base + begin,
                "byte_length": end - begin,
            }
        )
    return entries


_SAFETENSORS_DTYPE_BITS: dict[str, int] = {
    "BOOL": 8,
    "U8": 8,
    "I8": 8,
    "F8_E4M3": 8,
    "FP8_E4M3": 8,
    "F8_E4M3FN": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2": 8,
    "FP8_E5M2": 8,
    "F8_E5M2FNUZ": 8,
    "F8_E8M0": 8,
    "F8_E8M0FNU": 8,
    "E8M0": 8,
    "F16": 16,
    "BF16": 16,
    "I16": 16,
    "U16": 16,
    "F32": 32,
    "I32": 32,
    "U32": 32,
    "F64": 64,
    "I64": 64,
    "U64": 64,
    "F4": 4,
    "F4_E2M1": 4,
    "FP4": 4,
    "FP4_E2M1": 4,
}


def _read_exact(f: Any, n: int, shard_path: Path) -> bytes:
    if n < 0:
        raise ValueError(f"Negative read length ({n}) in {shard_path}")
    buf = f.read(n)
    if len(buf) != n:
        raise ValueError(f"Truncated GGUF file while reading {n} bytes from {shard_path}")
    return buf


def _read_gguf_string(f: Any, shard_path: Path) -> str:
    (slen,) = struct.unpack("<Q", _read_exact(f, 8, shard_path))
    if slen > 16 * 1024 * 1024:
        raise ValueError(f"Corrupt GGUF string length ({slen}) in {shard_path}")
    return _read_exact(f, slen, shard_path).decode("utf-8", errors="replace")


def _skip_gguf_value(f: Any, vtype: int, shard_path: Path, file_size: int, depth: int = 0) -> Any:
    if depth > 8:
        raise ValueError(f"Excessive GGUF metadata array nesting depth (> 8) in {shard_path}")
    if vtype == 0:  # UINT8
        return struct.unpack("<B", _read_exact(f, 1, shard_path))[0]
    if vtype == 1:  # INT8
        return struct.unpack("<b", _read_exact(f, 1, shard_path))[0]
    if vtype == 2:  # UINT16
        return struct.unpack("<H", _read_exact(f, 2, shard_path))[0]
    if vtype == 3:  # INT16
        return struct.unpack("<h", _read_exact(f, 2, shard_path))[0]
    if vtype == 4:  # UINT32
        return struct.unpack("<I", _read_exact(f, 4, shard_path))[0]
    if vtype == 5:  # INT32
        return struct.unpack("<i", _read_exact(f, 4, shard_path))[0]
    if vtype == 6:  # FLOAT32
        return struct.unpack("<f", _read_exact(f, 4, shard_path))[0]
    if vtype == 7:  # BOOL
        return struct.unpack("<?", _read_exact(f, 1, shard_path))[0]
    if vtype == 8:  # STRING
        return _read_gguf_string(f, shard_path)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12, shard_path))
        if count > 100_000_000:
            raise ValueError(f"Excessive GGUF array length ({count}) in {shard_path}")
        if count <= 32:
            return [_skip_gguf_value(f, elem_type, shard_path, file_size, depth + 1) for _ in range(count)]
        # Fast skip for large tokenizer arrays
        fixed_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if elem_type in fixed_sizes:
            skip_bytes = count * fixed_sizes[elem_type]
            if f.tell() + skip_bytes > file_size:
                raise ValueError(f"Truncated GGUF array payload in {shard_path}")
            f.seek(skip_bytes, 1)
        else:
            for _ in range(count):
                _skip_gguf_value(f, elem_type, shard_path, file_size, depth + 1)
        return None
    if vtype == 10:  # UINT64
        return struct.unpack("<Q", _read_exact(f, 8, shard_path))[0]
    if vtype == 11:  # INT64
        return struct.unpack("<q", _read_exact(f, 8, shard_path))[0]
    if vtype == 12:  # FLOAT64
        return struct.unpack("<d", _read_exact(f, 8, shard_path))[0]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _read_gguf_shard(shard_path: Path) -> tuple[list[TensorMeta], dict[str, Any]]:
    metas: list[TensorMeta] = []
    kv_meta: dict[str, Any] = {}
    shard_str = str(shard_path.resolve())
    file_size = shard_path.stat().st_size
    if file_size < 24:
        raise ValueError(f"Corrupt GGUF file (too small: {file_size} B): {shard_path}")

    with shard_path.open("rb") as f:
        magic = _read_exact(f, 4, shard_path)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {shard_path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20, shard_path))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {shard_path}")
        if n_tensors > 1_000_000 or n_kv > 1_000_000:
            raise ValueError(f"Excessive GGUF header counts (tensors={n_tensors}, kv={n_kv}) in {shard_path}")

        for _ in range(n_kv):
            key = _read_gguf_string(f, shard_path)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4, shard_path))
            val = _skip_gguf_value(f, vtype, shard_path, file_size)
            if val is not None:
                kv_meta[key] = val

        raw_align = kv_meta.get("general.alignment", 32)
        if raw_align is None:
            alignment = 32
        elif isinstance(raw_align, bool) or not isinstance(raw_align, int):
            raise ValueError(f"Invalid GGUF general.alignment ({raw_align!r}) in {shard_path}")
        else:
            alignment = raw_align
        if alignment <= 0 or alignment > 1024 * 1024 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Invalid GGUF general.alignment ({alignment}) in {shard_path}")

        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            tname = _read_gguf_string(f, shard_path)
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4, shard_path))
            if n_dims > 16:
                raise ValueError(f"Invalid GGUF tensor rank ({n_dims}) for {tname!r} in {shard_path}")
            dims = tuple(struct.unpack("<Q", _read_exact(f, 8, shard_path))[0] for _ in range(n_dims))
            ggml_type, rel_offset = struct.unpack("<IQ", _read_exact(f, 12, shard_path))
            # GGUF stores dims inner-most first (ne[0] = cols, ne[1] = rows)
            shape = tuple(reversed(dims)) if dims else (1,)
            raw_tensors.append((tname, shape, ggml_type, rel_offset))

        pos = f.tell()
        rem = pos % alignment
        data_base = pos if rem == 0 else (pos + alignment - rem)

    for tname, shape, ggml_type, rel_offset in raw_tensors:
        if ggml_type not in GGML_TYPES:
            raise ValueError(f"Unsupported GGUF tensor type id ({ggml_type}) for {tname!r} in {shard_path}")
        raw_dt_name, blk_elems, blk_bytes, logical_dt = GGML_TYPES[ggml_type]
        rows = int(math.prod(shape[:-1])) if len(shape) > 1 else 1
        cols = shape[-1] if shape else 1
        if rows == 0 or cols == 0:
            byte_len = 0
        else:
            blocks_per_row = (cols + blk_elems - 1) // blk_elems
            byte_len = rows * blocks_per_row * blk_bytes
        abs_offset = data_base + rel_offset
        if abs_offset < data_base or byte_len < 0 or abs_offset + byte_len > file_size:
            raise ValueError(
                f"Out-of-bounds GGUF tensor {tname!r} (offset={abs_offset}, len={byte_len}, file_size={file_size}) in {shard_path}"
            )
        canon, l_idx, e_idx, role, comp = _canonicalize_tensor_name(tname)
        metas.append(
            TensorMeta(
                name=tname,
                canonical_name=canon,
                shard_path=shard_str,
                byte_offset=abs_offset,
                byte_length=byte_len,
                raw_dtype=raw_dt_name,
                logical_dtype=logical_dt,
                shape=shape,
                rows=max(1, rows),
                cols=max(1, cols),
                layer_idx=l_idx,
                expert_idx=e_idx,
                proj_role=role,
                component=comp,
                gguf_type_id=ggml_type,
                quant_block_size=blk_elems if blk_elems > 1 else 32,
            )
        )
    return metas, kv_meta


def _build_equivalence_groups(tensors: list[TensorMeta], block_size: int = 32) -> list[EquivalenceGroup]:
    # Step 1: Group by template without role collapse (keyed by template, logical_dtype, and per-tensor quant_block_size)
    by_exact_tpl: dict[tuple[str, str, int], list[TensorMeta]] = defaultdict(list)
    for t in tensors:
        tpl = _template_from_canonical(t, collapse_role=None)
        qbs = t.quant_block_size if t.quant_block_size > 0 else block_size
        by_exact_tpl[(tpl, t.logical_dtype, qbs)].append(t)

    # Step 2: Merge sibling projection roles ({gate,up,down}_proj, {q,k,v,o}_proj, {q,k,v}_proj) when byte_length & dtype match
    merged_buckets: dict[tuple[str, str, int], list[TensorMeta]] = defaultdict(list)
    consumed_keys: set[tuple[str, str, int]] = set()

    for role_set, collapsed_label in _ROLE_GROUPS:
        # Find candidate groups sharing the collapsed template and identical per-tensor byte size
        candidates: dict[tuple[str, str, int, int], list[tuple[str, tuple[str, str, int]]]] = defaultdict(list)
        for (tpl, ldt, qbs), tlist in by_exact_tpl.items():
            if (tpl, ldt, qbs) in consumed_keys or not tlist:
                continue
            r = tlist[0].proj_role
            if r in role_set and len({t.byte_length for t in tlist}) == 1:
                ctpl = _template_from_canonical(tlist[0], collapse_role=collapsed_label)
                candidates[(ctpl, ldt, qbs, tlist[0].byte_length)].append((r, (tpl, ldt, qbs)))

        for (ctpl, ldt, qbs, _), role_keys in candidates.items():
            present_roles = {rk[0] for rk in role_keys}
            if present_roles == role_set:
                for _, orig_key in role_keys:
                    consumed_keys.add(orig_key)
                    merged_buckets[(ctpl, ldt, qbs)].extend(by_exact_tpl[orig_key])

    for key, tlist in by_exact_tpl.items():
        if key not in consumed_keys:
            merged_buckets[key].extend(tlist)

    groups: list[EquivalenceGroup] = []
    for (tpl, ldt, qbs), tlist in merged_buckets.items():
        tlist.sort(key=lambda x: (x.layer_idx, x.expert_idx, x.proj_role, x.name))
        layers = [t.layer_idx for t in tlist if t.layer_idx >= 0]
        experts = [t.expert_idx for t in tlist if t.expert_idx >= 0]
        pattern = tpl
        if "<L>" in pattern:
            pattern = pattern.replace("<L>", _format_index_range(layers))
        if "<E>" in pattern:
            pattern = pattern.replace("<E>", _format_index_range(experts))

        comp = tlist[0].component
        if comp == "scales" or comp == "super_scales":
            role = "quant_scale"
        elif comp == "biases":
            role = "quant_bias"
        elif comp == "weight" and (
            ldt in ("uint2", "fp4_e2m1", "int4", "uint4", "fp8_e4m3")
            or ldt.startswith(("gguf_q", "gguf_iq", "gguf_tq"))
            or ldt == "gguf_mxfp4"
            or tlist[0].logical_elements_override > 0
            or (tlist[0].raw_dtype == "U32" and ldt == "uint8")
        ):
            role = "quant_weight"
        elif comp == "weight":
            role = "dense_weight"
        else:
            role = "norm_or_embed"

        coupled_pat: str | None = None
        if any(t.coupled_weight_name for t in tlist) and pattern.endswith(".scales"):
            coupled_pat = pattern[: -len(".scales")] + ".weight"
        elif any(t.coupled_weight_name for t in tlist) and pattern.endswith(".weight_scale"):
            coupled_pat = pattern[: -len(".weight_scale")] + ".weight"
        elif any(t.coupled_weight_name for t in tlist) and pattern.endswith("_weight_scale"):
            coupled_pat = pattern[: -len("_weight_scale")] + "_weight"

        groups.append(
            EquivalenceGroup(
                pattern=pattern,
                role=role,
                logical_dtype=ldt,
                tensors=tlist,
                coupled_weight_pattern=coupled_pat,
                quant_block_size=qbs,
            )
        )

    groups.sort(key=lambda g: (-g.total_bytes, g.pattern))
    return groups


def _load_json_dict(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed JSON file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _resolve_index_shards(base_dir: Path, idx_file: Path) -> list[Path]:
    idx_data = _load_json_dict(idx_file)
    wmap = idx_data.get("weight_map")
    if not isinstance(wmap, dict):
        raise ValueError(f"Missing or invalid 'weight_map' in {idx_file}")
    shard_names = sorted({str(v) for v in wmap.values() if str(v).strip()})
    if not shard_names:
        raise ValueError(f"No shard files listed in {idx_file}")
    base_resolved = base_dir.resolve()
    shards: list[Path] = []
    for s in shard_names:
        cand = (base_dir / s).resolve()
        try:
            cand.relative_to(base_resolved)
        except ValueError as exc:
            raise ValueError(f"Shard path {s!r} in {idx_file} escapes checkpoint directory {base_resolved}") from exc
        if not cand.is_file():
            raise FileNotFoundError(f"Missing safetensors shard referenced by {idx_file.name}: {cand}")
        shards.append(cand)
    return shards


def load_checkpoint_catalog(checkpoint_path: str | Path) -> CheckpointCatalog:
    p = Path(checkpoint_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {p}")

    config: dict[str, Any] = {}
    shards: list[Path] = []

    if p.is_file():
        if p.suffix.lower() == ".gguf":
            tensors, kv_meta = _read_gguf_shard(p)
            groups = _build_equivalence_groups(tensors, block_size=32)
            return CheckpointCatalog(
                path=p,
                container="gguf",
                shards=[p],
                config=kv_meta,
                tensors=tensors,
                tensor_by_name={t.name: t for t in tensors},
                groups=groups,
            )
        if p.name == "model.safetensors.index.json":
            base_dir = p.parent
            shards = _resolve_index_shards(base_dir, p)
            if (base_dir / "config.json").exists():
                config = _load_json_dict(base_dir / "config.json")
        elif p.suffix.lower() == ".safetensors":
            shards = [p]
            if (p.parent / "config.json").exists():
                config = _load_json_dict(p.parent / "config.json")
        else:
            raise ValueError(f"Unsupported checkpoint file format: {p}")
    else:
        # Directory: inspect config.json, index.json, *.safetensors, or *.gguf
        if (p / "config.json").exists():
            config = _load_json_dict(p / "config.json")
        if (p / "quantize_config.json").exists():
            qcfg = _load_json_dict(p / "quantize_config.json")
            config.setdefault("quantization_config", qcfg)

        index_file = p / "model.safetensors.index.json"
        if index_file.exists():
            shards = _resolve_index_shards(p, index_file)
        else:
            st_files = sorted(p.glob("*.safetensors"))
            if st_files:
                shards = st_files
            else:
                gguf_files = sorted(p.glob("*.gguf"))
                if gguf_files:
                    all_tensors: list[TensorMeta] = []
                    merged_kv: dict[str, Any] = {}
                    for gf in gguf_files:
                        ts, kv = _read_gguf_shard(gf)
                        all_tensors.extend(ts)
                        merged_kv.update(kv)
                    groups = _build_equivalence_groups(all_tensors, block_size=32)
                    return CheckpointCatalog(
                        path=p,
                        container="gguf",
                        shards=gguf_files,
                        config=merged_kv,
                        tensors=all_tensors,
                        tensor_by_name={t.name: t for t in all_tensors},
                        groups=groups,
                    )
                raise ValueError(f"No .safetensors or .gguf files found in directory: {p}")

    raw_entries: list[dict[str, Any]] = []
    for sh in shards:
        raw_entries.extend(_read_safetensors_header(sh))

    tensors, container, block_size = _infer_safetensors_logical_dtypes(raw_entries, config)
    groups = _build_equivalence_groups(tensors, block_size=block_size)
    return CheckpointCatalog(
        path=p,
        container=container,
        shards=shards,
        config=config,
        tensors=tensors,
        tensor_by_name={t.name: t for t in tensors},
        groups=groups,
    )
