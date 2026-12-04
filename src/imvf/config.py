"""Load the single project config (config/default.yaml)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def repo_path(relative: str) -> Path:
    """Resolve a path from the config.

    Downloaded and derived data (paths under data/ other than data/reference/)
    can live outside the repository: set IMVF_DATA_ROOT, e.g. to a Google Drive
    folder, and data/raw/... resolves to $IMVF_DATA_ROOT/raw/... . Reference files
    always stay in the repository because they are committed.
    """
    rel = Path(relative)
    root = os.environ.get("IMVF_DATA_ROOT")
    if root and rel.parts[:1] == ("data",) and rel.parts[1:2] != ("reference",):
        return Path(root).joinpath(*rel.parts[1:])
    return REPO_ROOT / rel
