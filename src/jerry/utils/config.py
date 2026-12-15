"""YAML experiment configs. A config has sections: run, env, ppo, curriculum, eval."""
from __future__ import annotations

from pathlib import Path

import yaml

from jerry import REPO_ROOT


def load_config(path) -> dict:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = REPO_ROOT / p
    with open(p) as f:
        return yaml.safe_load(f)


def save_config(cfg: dict, path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
