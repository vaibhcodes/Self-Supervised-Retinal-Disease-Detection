"""YAML configuration loader, schema validator, and directory initializer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_TOP_LEVEL_KEYS = (
    "exp_name",
    "source_size",
    "image_size",
    "data_dir",
    "artifacts_dir",
    "pretrain",
    "finetune",
    "eval",
)

REQUIRED_PRETRAIN_KEYS = ("epochs", "micro_batch_size", "grad_accum_steps")
REQUIRED_FINETUNE_KEYS = ("max_epochs", "patience")


def _resolve_project_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_config(yaml_path: str | Path) -> dict[str, Any]:
    """Load YAML config, validate required keys, and create data/artifacts directories."""
    cfg_path = Path(yaml_path)
    if not cfg_path.is_absolute() and not cfg_path.exists():
        candidate = PROJECT_ROOT / cfg_path
        if candidate.exists():
            cfg_path = candidate

    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a YAML mapping, got {type(cfg).__name__}")

    missing_top = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in cfg]
    if missing_top:
        raise ValueError(f"Missing required config keys: {missing_top}")

    pretrain_cfg = cfg["pretrain"]
    if not isinstance(pretrain_cfg, dict):
        raise ValueError("Config key 'pretrain' must be a mapping")
    missing_pre = [k for k in REQUIRED_PRETRAIN_KEYS if k not in pretrain_cfg]
    if missing_pre:
        raise ValueError(f"Missing required 'pretrain' keys: {missing_pre}")

    finetune_cfg = cfg["finetune"]
    if not isinstance(finetune_cfg, dict):
        raise ValueError("Config key 'finetune' must be a mapping")
    missing_ft = [k for k in REQUIRED_FINETUNE_KEYS if k not in finetune_cfg]
    if missing_ft:
        raise ValueError(f"Missing required 'finetune' keys: {missing_ft}")

    if not isinstance(cfg["eval"], dict):
        raise ValueError("Config key 'eval' must be a mapping")

    data_dir = _resolve_project_path(cfg["data_dir"])
    artifacts_dir = _resolve_project_path(cfg["artifacts_dir"])

    cfg["data_dir"] = str(data_dir)
    cfg["artifacts_dir"] = str(artifacts_dir)

    data_dir.mkdir(parents=True, exist_ok=True)
    for sub in (
        artifacts_dir,
        artifacts_dir / "audit",
        artifacts_dir / "splits",
        artifacts_dir / "pretrain",
        artifacts_dir / "finetune",
        artifacts_dir / "results",
        artifacts_dir / "results" / "gradcam",
        artifacts_dir / "results" / "figures",
    ):
        sub.mkdir(parents=True, exist_ok=True)

    return cfg
