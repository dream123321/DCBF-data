#!/usr/bin/env python3
"""Verify the packaged F20 datasets, indexes, and metric tables."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["DCBF", "QUESTS", "CALM", "DIRECT", "MaxVol", "FPS"]
INDEX_NAMES = ["dcbf", "quests", "calm", "direct", "maxvol", "m3gnet_fps"]
FRAME_COUNT = 206019
POOL_COUNT = 1496575
HELDOUT_COUNT = 77916


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(mode="quick"):
    data = ROOT / "data"
    dataset_manifest_path = data / "datasets_manifest.json"
    if not dataset_manifest_path.is_file():
        raise FileNotFoundError(dataset_manifest_path)
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if dataset_manifest.get("force_cutoff_eV_per_A") != 20.0:
        raise ValueError("Dataset manifest is not the F20 split")
    if dataset_manifest.get("pool_frames") != POOL_COUNT:
        raise ValueError("Unexpected F20 training-pool size")
    if dataset_manifest.get("heldout_frames") != HELDOUT_COUNT:
        raise ValueError("Unexpected F20 validation-set size")
    for filename, expected_frames in (() if mode=="quick" else (
        ("train_pool_f20.extxyz", POOL_COUNT),
        ("test_heldout_f20.extxyz", HELDOUT_COUNT),
    )):
        record = dataset_manifest["files"].get(filename)
        path = data / "datasets" / filename
        if not record or not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"Byte-size mismatch for {filename}")
        if sha256(path) != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {filename}")
        if record.get("frames") != expected_frames:
            raise ValueError(f"Unexpected frame count in manifest for {filename}")
    manifest = json.loads((data / "selection_manifest.json")
                          .read_text(encoding="utf-8"))
    if manifest["pool_frames"] != POOL_COUNT:
        raise ValueError("Unexpected candidate pool size")
    if manifest["budget"] != FRAME_COUNT:
        raise ValueError("Unexpected fixed budget")
    for method, name in zip(METHODS, INDEX_NAMES):
        record = manifest["methods"][name]
        path = ROOT / record["path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha256(path) != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {method}")
        indices = np.load(path)
        if indices.dtype.kind not in "iu":
            raise TypeError(f"{method} index array is not integer")
        if len(indices) != FRAME_COUNT:
            raise ValueError(f"{method} has {len(indices)} frames")
        if np.any(indices < 0) or np.any(indices >= POOL_COUNT):
            raise ValueError(f"{method} contains an out-of-range index")
        if np.any(np.diff(indices) <= 0):
            raise ValueError(f"{method} indices are not sorted and unique")
    metrics = pd.read_csv(data / "raw_metrics.csv")
    if metrics["method"].tolist() != [
        "DCBF 12-23", "QUESTS", "CALM", "DIRECT", "MaxVol", "M3GNet-FPS"
    ]:
        raise ValueError("raw_metrics.csv does not contain the six agreed methods")
    if metrics.shape != (6, 11) or not np.isfinite(metrics.iloc[:, 1:].to_numpy()).all():
        raise ValueError("raw_metrics.csv must have six rows and ten finite metrics")
    random = pd.read_csv(data / "random_metrics_per_seed.csv")
    if random["seed"].tolist() != [20262003]:
        raise ValueError("Random seeds do not match the fixed protocol")
    if random.shape != (1, 11) or not np.isfinite(random.iloc[:, 1:].to_numpy()).all():
        raise ValueError("random_metrics_per_seed.csv must have one finite row")
    for seq,seed in enumerate(random["seed"],1):
        regenerated=np.sort(np.random.default_rng(int(seed)).choice(POOL_COUNT,FRAME_COUNT,replace=False))
        np.testing.assert_array_equal(regenerated,np.load(data/"random_seed3.npy"))
    print(f"Verified {mode} inputs for F20 ({POOL_COUNT} train + {HELDOUT_COUNT} validation "
          f"frames), {len(METHODS)} index files, {FRAME_COUNT} frames each, "
          "and ten raw metrics per method.")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    args = parser.parse_args()
    verify(args.mode)
