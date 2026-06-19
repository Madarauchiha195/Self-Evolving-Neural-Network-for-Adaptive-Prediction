from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamped_run_dir(kind: str, artifacts_dir: Path = ARTIFACTS_DIR) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return ensure_dir(artifacts_dir / f"{kind}-{stamp}")


def latest_dir(artifacts_dir: Path = ARTIFACTS_DIR) -> Path:
    return ensure_dir(artifacts_dir / "latest")


def publish_latest(run_dir: Path, artifacts_dir: Path = ARTIFACTS_DIR) -> Path:
    target = latest_dir(artifacts_dir)
    for item in run_dir.iterdir():
        destination = target / item.name
        if item.is_dir():
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(item, destination)
        else:
            shutil.copy2(item, destination)
    return target


def save_json(data: Any, path: Path) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
