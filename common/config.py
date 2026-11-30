# SPDX-License-Identifier: Apache-2.0
"""Flat YAML config loader with dotted CLI overrides (no inheritance)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml


def _apply_dotted_override(mapping: dict[str, Any], key_path: str, value: Any) -> None:
    parts = key_path.split(".")
    cursor: Any = mapping
    for part in parts[:-1]:
        if isinstance(cursor, dict):
            if part not in cursor:
                raise KeyError(f"Unknown override path segment {part!r} in {key_path!r}")
            cursor = cursor[part]
        elif isinstance(cursor, list):
            cursor = cursor[int(part)]
        else:
            raise TypeError(f"Cannot traverse into {type(cursor).__name__} at {part!r} in {key_path!r}")
    leaf = parts[-1]
    if isinstance(cursor, dict):
        if leaf not in cursor:
            raise KeyError(f"Unknown override key {leaf!r} in {key_path!r}")
        cursor[leaf] = value
    elif isinstance(cursor, list):
        cursor[int(leaf)] = value
    else:
        raise TypeError(f"Cannot set {leaf!r} on {type(cursor).__name__} in {key_path!r}")


def _reject_inherit(node: Any, path: Path) -> None:
    if isinstance(node, dict):
        if "__inherit__" in node:
            raise ValueError(f"YAML inheritance ('__inherit__') is disallowed in {path}")
        for value in node.values():
            _reject_inherit(value, path)
    elif isinstance(node, list):
        for item in node:
            _reject_inherit(item, path)


def load_config(config_path: str | Path, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Load a flat YAML or JSON config into a plain dict with optional ``key.path=value`` overrides."""
    path = Path(config_path).expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    _reject_inherit(raw, path)
    for entry in overrides:
        if "=" not in entry:
            raise ValueError(f"Override must have form 'key.path=value', got {entry!r}")
        key_path, raw_val = entry.split("=", 1)
        _apply_dotted_override(raw, key_path.strip(), yaml.safe_load(raw_val))
    return raw


def dump_config(data: dict[str, Any], path: str | Path) -> None:
    """Persist a plain dict config next to a run directory (JSON or YAML by extension)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".json":
        out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
