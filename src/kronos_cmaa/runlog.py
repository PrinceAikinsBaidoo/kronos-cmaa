"""Every run writes results/<utc-timestamp>_<name>/ with everything needed to trace a number:
config, metrics, predictions, git commit (and whether the tree was dirty), input data hashes,
seed, and package versions. Numbers that are not in a run folder do not go in the paper."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import pandas as pd
import yaml

from kronos_cmaa import PROJECT_ROOT, RESULTS
from kronos_cmaa.data.binance import sha256_file

PACKAGES = ["numpy", "pandas", "pyarrow", "scipy", "statsmodels", "arch"]
OPTIONAL_PACKAGES = ["torch", "einops", "huggingface_hub", "safetensors"]


def _optional_versions() -> dict:
    out = {}
    for p in OPTIONAL_PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def _hardware_and_kronos() -> dict:
    """GPU and pinned Kronos code commit, when they are present."""
    out = {}
    kronos = PROJECT_ROOT / "third_party" / "kronos"
    if kronos.exists():
        try:
            out["kronos_code_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=kronos, capture_output=True,
                                                       text=True, check=True).stdout.strip()
        except Exception:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
            out["cuda"] = torch.version.cuda
    except ImportError:
        pass
    return out


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def start_run(name: str, config: dict, inputs: list[Path], seed: int | None = None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = RESULTS / f"{stamp}_{name}"
    run.mkdir(parents=True)
    commit = _git("rev-parse", "HEAD") or "no-commit-yet"
    # results/ is excluded: a parallel run writing its own folder there is not a code change.
    dirty = bool(_git("status", "--porcelain", "--", ".", ":(exclude)results"))
    meta = {
        "name": name,
        "started_utc": stamp,
        "git_commit": commit,
        "git_dirty": dirty,
        "seed": seed,
        "python": platform.python_version(),
        "packages": {**{p: metadata.version(p) for p in PACKAGES}, **_optional_versions()},
        **_hardware_and_kronos(),
        "inputs": {str(p.relative_to(PROJECT_ROOT)): sha256_file(p) for p in inputs},
    }
    (run / "meta.json").write_text(json.dumps(meta, indent=2))
    (run / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return run


def save_metrics(run: Path, metrics: dict) -> None:
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))


def save_predictions(run: Path, df: pd.DataFrame) -> None:
    df.to_parquet(run / "predictions.parquet")
