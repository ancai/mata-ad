"""Shared paths, config IO, frozen-split helpers and provenance utilities.

Every script resolves paths through this module so commands work from any CWD.

Environment overrides
---------------------
PAPER3_DATA_ROOT   directory containing mvtec_anomaly_detection/ and VisA/
                   (default: <repo>/data)
PAPER3_DEVICE      default device for run/submit (default: auto -> cuda/mps/cpu)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DATA_CONFIGS = CONFIGS / "data"
RESULTS = ROOT / "results"
RUNS_DIR = RESULTS / "runs"
METRICS_DIR = RESULTS / "metrics"
PREPARED_DIR = RESULTS / "prepared"
TABLES_DIR = RESULTS / "tables"
FIGURES_DIR = RESULTS / "figures"
SPLITS_DIR = ROOT / "splits"
PAPER_DIR = ROOT / "paper"

MANIFEST_PATH = CONFIGS / "runs.yaml"
RUNS_CSV_PATH = CONFIGS / "runs.csv"
MATRIX_PATH = CONFIGS / "matrix.yaml"
METHODS_PATH = CONFIGS / "methods.yaml"
TRAIN_PATH = CONFIGS / "train.yaml"
EVAL_PATH = CONFIGS / "eval.yaml"


def default_device() -> str:
    return os.environ.get("PAPER3_DEVICE", "auto")


def data_root() -> Path:
    raw = os.environ.get("PAPER3_DATA_ROOT")
    return (Path(raw).expanduser() if raw else ROOT / "data").resolve()


# --------------------------------------------------------------------------- io
def read_yaml(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def write_yaml(path: str | Path, data: Any, header: str | None = None) -> Path:
    """Atomically write YAML, optionally preceded by a comment header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    if header:
        text = header.rstrip("\n") + "\n\n" + text
    tmp = path.parent / f".{path.stem}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, data: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rel(path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def git_commit(path: Path = ROOT) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            check=True, capture_output=True, text=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


# ------------------------------------------------------------------- manifests
def make_run_id(dataset: str, method: str, shot: int, seed: int) -> str:
    return f"{dataset}__{method}__k{int(shot)}__s{int(seed):03d}"


def load_matrix() -> dict:
    return read_yaml(MATRIX_PATH)


def load_methods() -> dict:
    return read_yaml(METHODS_PATH)["methods"]


def load_manifest() -> dict:
    return read_yaml(MANIFEST_PATH)


def load_train_cfg() -> dict:
    return read_yaml(TRAIN_PATH)


def load_eval_cfg() -> dict:
    return read_yaml(EVAL_PATH)


def find_run(run_id: str) -> dict:
    manifest = load_manifest()
    for run in manifest.get("runs", []):
        if run["id"] == run_id:
            return run
    raise SystemExit(f"unknown run id: {run_id} (see configs/runs.yaml)")


# ---------------------------------------------------------------------- dataset
def dataset_config(dataset: str) -> dict:
    return read_yaml(DATA_CONFIGS / f"{dataset}.yaml")


def dataset_root(dataset: str) -> Path:
    cfg = dataset_config(dataset)
    return data_root() / cfg["root_rel"]


def load_split(dataset: str, splits_dir: Path | None = None) -> dict:
    path = (splits_dir or SPLITS_DIR) / f"{dataset}.json"
    if not path.exists():
        raise SystemExit(
            f"missing frozen split manifest {rel(path)}; run "
            f"`python scripts/prepare_data.py --dataset {dataset} --root {dataset_root(dataset)}`"
        )
    return read_json(path)


def select_shots(train_normal: list[str], shot: int, seed: int, category: str = "") -> list[str]:
    """Deterministic selection of `shot` normal training images for few-shot adaptation.

    The same (shot, seed, category) always selects the same sorted subset, so
    paired comparisons across methods are on identical adaptation data.
    """
    shot = int(shot)
    if shot < 0:
        raise ValueError(f"shot must be >= 0, got {shot}")
    files = sorted(train_normal)
    if shot == 0:
        return []
    if shot > len(files):
        raise ValueError(f"shot={shot} exceeds {len(files)} normal images for {category!r}")
    if shot == len(files):
        return files
    rng = random.Random(f"{int(seed)}:{category}")
    indices = sorted(rng.sample(range(len(files)), shot))
    return [files[i] for i in indices]


def strip_ext(name: str) -> str:
    return Path(name).stem
