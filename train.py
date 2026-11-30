# SPDX-License-Identifier: Apache-2.0
"""Unified training entrypoint: dispatches to the script bound by ``script`` in the YAML config."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from common.config import load_config


def resolve_entry(script: str):
    """Resolve ``module.path`` or ``module.path:fn`` to a callable ``(cfg)``."""
    module_name, fn_name = script.split(":", 1) if ":" in script else (script, "run")
    module = importlib.import_module(module_name)
    entry = getattr(module, fn_name, None)
    if not callable(entry):
        raise ValueError(f"Training script {script!r} does not define callable {fn_name!r}")
    return entry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    script = cfg.get("script")
    if not isinstance(script, str) or not script:
        raise ValueError(f"Config {args.config} must specify a 'script' module path")
    resolve_entry(script)(cfg)


if __name__ == "__main__":
    main()
