"""Configuration and presets for ReasonForge."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ReasonForgeConfig:
    """Configuration for the 1:2:1 Prelude-Core-Coda ReasonForge Transformer."""

    # Model dimensions (1:2:1 Prelude : Core : Coda split)
    d_model: int = 768
    n_prelude: int = 4
    n_core: int = 8
    n_coda: int = 4
    n_heads: int = 12
    n_kv_heads: int = 4
    d_ff: int = 2048
    vocab_size: int = 32768
    max_seq_len: int = 2048

    # Architecture hyperparameters
    rope_theta: float = 50000.0
    rms_norm_eps: float = 1e-6
    logit_softcap: float = 30.0
    tie_embeddings: bool = True
    use_value_residual: bool = True
    dropout: float = 0.0

    # Recurrent depth / Axis A parameters
    default_loops: int = 3
    max_loops: int = 16
    tbptt_loops: int = 2
    use_adaptive_halt: bool = True
    halt_kl_weight: float = 0.01

    # Special tokens (IDs + Axis B delimiters)
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    think_start_token: str = "<think>"
    think_end_token: str = "</think>"
    answer_start_token: str = "<answer>"
    answer_end_token: str = "</answer>"

    # Optional metadata
    preset_name: str | None = None

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.n_core < 1:
            raise ValueError(f"n_core must be >= 1, got {self.n_core}")
        if self.default_loops < 1:
            raise ValueError(f"default_loops must be >= 1, got {self.default_loops}")
        if self.max_loops < self.default_loops:
            raise ValueError(
                f"max_loops ({self.max_loops}) must be >= default_loops ({self.default_loops})"
            )
        if self.tbptt_loops < 1:
            raise ValueError(f"tbptt_loops must be >= 1, got {self.tbptt_loops}")
        if self.rms_norm_eps <= 0:
            raise ValueError(f"rms_norm_eps must be > 0, got {self.rms_norm_eps}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_unique_layers(self) -> int:
        return self.n_prelude + self.n_core + self.n_coda

    def effective_layers(self, num_loops: int | None = None) -> int:
        loops = self.default_loops if num_loops is None else num_loops
        return self.n_prelude + self.n_core * loops + self.n_coda

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReasonForgeConfig:
        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_names}
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ReasonForgeConfig:
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
        # Support either flat config or nested {"model": {...}} layout.
        if "model" in raw and isinstance(raw["model"], dict):
            merged = {**raw["model"]}
            if "preset_name" not in merged and "preset_name" in raw:
                merged["preset_name"] = raw["preset_name"]
            return cls.from_dict(merged)
        return cls.from_dict(raw)

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> ReasonForgeConfig:
        key = name.lower().strip()
        if key not in PRESETS:
            available = ", ".join(sorted(PRESETS))
            raise ValueError(f"Unknown preset {name!r}. Available presets: {available}")
        cfg_dict = {**PRESETS[key], "preset_name": key, **overrides}
        return cls.from_dict(cfg_dict)


# Exact 1:2:1 presets matching docs/ARCHITECTURE_DECISION.md §4.1:
#   tiny:  d=256,  P/C/O=1/2/1,  h=4/2  (d_head=64),  d_ff=768,  V=4096   -> 4.33M unique (5.91M @ R=2)
#   small: d=768,  P/C/O=4/8/4,  h=12/4 (d_head=64),  d_ff=2048, V=32768  -> 127.06M unique (278.13M @ R=4)
#   base:  d=1280, P/C/O=4/8/4,  h=20/4 (d_head=64),  d_ff=3840, V=49152  -> 365.12M unique (813.51M @ R=4)
#   large: d=2048, P/C/O=6/12/6, h=16/4 (d_head=128), d_ff=5632, V=49152  -> 1.19B unique (2.81B @ R=4)
PRESETS: dict[str, dict[str, Any]] = {
    "tiny": {
        "d_model": 256,
        "n_prelude": 1,
        "n_core": 2,
        "n_coda": 1,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": 768,
        "vocab_size": 4096,
        "max_seq_len": 512,
        "default_loops": 2,
        "max_loops": 8,
        "tbptt_loops": 2,
    },
    "small": {
        "d_model": 768,
        "n_prelude": 4,
        "n_core": 8,
        "n_coda": 4,
        "n_heads": 12,
        "n_kv_heads": 4,
        "d_ff": 2048,
        "vocab_size": 32768,
        "max_seq_len": 2048,
        "default_loops": 3,
        "max_loops": 16,
        "tbptt_loops": 2,
    },
    "base": {
        "d_model": 1280,
        "n_prelude": 4,
        "n_core": 8,
        "n_coda": 4,
        "n_heads": 20,
        "n_kv_heads": 4,
        "d_ff": 3840,
        "vocab_size": 49152,
        "max_seq_len": 2048,
        "default_loops": 3,
        "max_loops": 16,
        "tbptt_loops": 2,
    },
    "large": {
        "d_model": 2048,
        "n_prelude": 6,
        "n_core": 12,
        "n_coda": 6,
        "n_heads": 16,
        "n_kv_heads": 4,
        "d_ff": 5632,
        "vocab_size": 49152,
        "max_seq_len": 4096,
        "default_loops": 3,
        "max_loops": 16,
        "tbptt_loops": 2,
    },
}
