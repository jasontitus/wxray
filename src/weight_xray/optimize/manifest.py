"""optimizer.json version-2 manifest schema (*-xray parity) using zero-dependency stdlib dataclasses."""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ProposerConfig:
    provider: str = "mlx-serve"
    base_url: str = "http://127.0.0.1:8080/v1"
    api_key: str = "EMPTY"
    model: str = "Inkling-2-Mini"
    concurrency: int = 8
    max_prompt_tokens: int = 3500
    max_tokens: int = 4096
    temperature: float = 0.6
    reasoning_effort: str = "low"
    truncation_rescue_prefill: bool = True
    tokenizer_path: str | None = None

    def __post_init__(self) -> None:
        self.concurrency = int(self.concurrency)
        self.max_prompt_tokens = int(self.max_prompt_tokens)
        self.max_tokens = int(self.max_tokens)
        self.temperature = float(self.temperature)
        if not (1 <= self.concurrency <= 64):
            raise ValueError(f"proposer.concurrency must be in [1, 64], got {self.concurrency}")
        if self.max_prompt_tokens < 512:
            raise ValueError(f"proposer.max_prompt_tokens must be >= 512, got {self.max_prompt_tokens}")
        if self.max_tokens < 256:
            raise ValueError(f"proposer.max_tokens must be >= 256, got {self.max_tokens}")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError(f"proposer.temperature must be finite and >= 0, got {self.temperature}")


@dataclass
class ObjectivesConfig:
    must_be_bit_exact: bool = True
    target_max_bpw: float = 2.05
    min_neon_unpack_gbps: float = 35.0
    max_metal_tok_s_regression_pct: float = 0.0
    use_shared_col_mode: bool = True

    def __post_init__(self) -> None:
        self.must_be_bit_exact = bool(self.must_be_bit_exact)
        self.target_max_bpw = float(self.target_max_bpw)
        self.min_neon_unpack_gbps = float(self.min_neon_unpack_gbps)
        self.max_metal_tok_s_regression_pct = float(self.max_metal_tok_s_regression_pct)
        self.use_shared_col_mode = bool(self.use_shared_col_mode)
        if not math.isfinite(self.target_max_bpw) or self.target_max_bpw <= 0.0:
            raise ValueError(f"objectives.target_max_bpw must be finite and > 0, got {self.target_max_bpw}")
        if not math.isfinite(self.min_neon_unpack_gbps) or self.min_neon_unpack_gbps < 0.0:
            raise ValueError(
                f"objectives.min_neon_unpack_gbps must be finite and >= 0, got {self.min_neon_unpack_gbps}"
            )


@dataclass
class OptimizerManifest:
    checkpoint: str
    tensor_group: str
    version: int = 2
    target_backend: str = "metal_or_neon"  # neon | metal | metal_or_neon
    baseline_kernel: str | None = None
    metal_kernel_name: str = "wxray_unpack_expert_metal"
    proposer: ProposerConfig = field(default_factory=ProposerConfig)
    objectives: ObjectivesConfig = field(default_factory=ObjectivesConfig)
    verification_stages: list[str] = field(
        default_factory=lambda: [
            "compile_and_ir_xray",
            "roundtrip_parity_sampled_plus_worst_outliers",
            "try1_microbench",
            "full_shard_sha256_and_final_bench",
        ]
    )

    def __post_init__(self) -> None:
        if isinstance(self.proposer, dict):
            try:
                self.proposer = ProposerConfig(**self.proposer)
            except TypeError as exc:
                raise ValueError(f"Invalid proposer config: {exc}") from exc
        if not isinstance(self.proposer, ProposerConfig):
            raise ValueError(f"'proposer' must be a JSON object, got {type(self.proposer).__name__}")
        if int(self.proposer.concurrency) < 1:
            raise ValueError(f"proposer.concurrency must be >= 1, got {self.proposer.concurrency!r}")
        if int(self.proposer.max_tokens) < 1:
            raise ValueError(f"proposer.max_tokens must be >= 1, got {self.proposer.max_tokens!r}")

        if isinstance(self.objectives, dict):
            try:
                self.objectives = ObjectivesConfig(**self.objectives)
            except TypeError as exc:
                raise ValueError(f"Invalid objectives config: {exc}") from exc
        if not isinstance(self.objectives, ObjectivesConfig):
            raise ValueError(f"'objectives' must be a JSON object, got {type(self.objectives).__name__}")
        if not isinstance(self.verification_stages, list) or not all(
            isinstance(s, str) for s in self.verification_stages
        ):
            raise ValueError("'verification_stages' must be a list of stage names")

        try:
            if isinstance(self.version, bool):
                raise TypeError
            self.version = int(self.version)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid optimizer manifest version: {self.version!r}") from exc
        if self.version != 2:
            raise ValueError(f"Unsupported optimizer manifest version {self.version} (expected 2)")
        if self.target_backend not in ("neon", "metal", "metal_or_neon"):
            raise ValueError(
                f"target_backend must be 'neon', 'metal', or 'metal_or_neon', got {self.target_backend!r}"
            )
        if not str(self.checkpoint).strip():
            raise ValueError("checkpoint path in optimizer manifest must be non-empty")
        if not str(self.tensor_group).strip():
            raise ValueError("tensor_group in optimizer manifest must be non-empty")

    @classmethod
    def model_validate(cls, raw: dict[str, Any]) -> OptimizerManifest:
        if not isinstance(raw, dict):
            raise ValueError("Optimizer manifest must be a JSON object")
        allowed = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw.keys()) - allowed
        if unknown:
            raise ValueError(f"Unknown fields in optimizer manifest: {sorted(unknown)}")
        try:
            return cls(**raw)
        except TypeError as exc:
            raise ValueError(f"Invalid optimizer manifest: {exc}") from exc

    def model_dump(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def model_dump_json(self, indent: int | None = None) -> str:
        return json.dumps(self.model_dump(), indent=indent)


def _resolve_manifest_path(base_dir: Path, raw_val: str | None) -> str | None:
    if raw_val is None:
        return None
    s = str(raw_val).strip()
    if not s:
        return None
    p = Path(s).expanduser()
    if not p.is_absolute():
        cand = base_dir / p
        if cand.exists():
            return str(cand.resolve())
    return s


def load_optimizer_manifest(path: str | Path) -> OptimizerManifest:
    manifest_file = Path(path).expanduser().resolve()
    base_dir = manifest_file.parent
    try:
        raw = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse optimizer manifest {manifest_file}: {exc}") from exc
    man = OptimizerManifest.model_validate(raw)
    man.checkpoint = _resolve_manifest_path(base_dir, man.checkpoint) or man.checkpoint
    man.baseline_kernel = _resolve_manifest_path(base_dir, man.baseline_kernel)
    man.proposer.tokenizer_path = _resolve_manifest_path(base_dir, man.proposer.tokenizer_path)
    return man
