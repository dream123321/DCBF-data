#!/usr/bin/env python3
"""Uniform no-replacement sampling for the fixed paper seed 20262003."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="params.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = json.loads((HERE / args.config).read_text(encoding="utf-8"))
    print(json.dumps(cfg, ensure_ascii=False, indent=2))
    if args.dry_run:
        return
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(int(seed))
        selected = np.sort(rng.choice(int(cfg["pool_frames"]), int(cfg["k"]), replace=False))
        output = Path(os.path.normpath(HERE / cfg["output_template"].format(seed=seed)))
        output.parent.mkdir(parents=True, exist_ok=True)
        np.save(output, selected)
        print(f"seed={seed} saved {len(selected)} -> {output.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()

