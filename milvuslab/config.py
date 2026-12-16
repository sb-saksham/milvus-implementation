"""Reads an environment's config and applies the smoke overrides."""

import os
import tomllib
from pathlib import Path


def _merge(base: dict, overrides: dict) -> dict:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(env: str) -> dict:
    """`envs/<env>/config.toml`; with LASTLAB_SMOKE=1 the [smoke] table replaces the same-named knobs."""
    config = tomllib.loads(Path("envs", env, "config.toml").read_text())
    smoke = config.pop("smoke", {})
    config["smoke"] = os.environ.get("LASTLAB_SMOKE") == "1"
    return _merge(config, smoke) if config["smoke"] else config


def cpu_threads() -> int:
    """The lab pod's CPU limit (CPU_LIMIT), or every core of the machine."""
    return max(1, int(float(os.environ.get("CPU_LIMIT", os.cpu_count()))))
