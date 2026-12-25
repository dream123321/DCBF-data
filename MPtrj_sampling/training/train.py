"""Validate models and, on request, recover CFG inputs or launch one SUS2 training run."""
import argparse
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CFG = yaml.safe_load((HERE / "train.yaml").read_text(encoding="utf-8"))
RUNS = CFG["runs"]


def check(path, expected):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(4194304), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch for {path}")


def selection(row):
    if row.get("full_pool"):
        return np.arange(CFG["pool_size"], dtype="<i8")
    if "draw_seed" in row:
        rng = np.random.default_rng(row["draw_seed"])
        idx = np.sort(rng.choice(CFG["pool_size"], CFG["frames"], replace=False)).astype("<i8")
        buffer = io.BytesIO()
        np.save(buffer, idx)
        if hashlib.sha256(buffer.getvalue()).hexdigest() != row["index_sha256"]:
            raise ValueError("Random does not match the training draw")
    else:
        manifest = json.loads((ROOT / "data/selection_manifest.json").read_text())
        record = manifest["methods"][row["index"]]
        path = ROOT / record["path"]
        check(path, record["sha256"])
        idx = np.load(path, allow_pickle=False)
    if (idx.shape != (CFG["frames"],) or idx.dtype.kind != "i" or idx[0] < 0
            or idx[-1] >= CFG["pool_size"] or np.any(np.diff(idx) <= 0)):
        raise ValueError(row["model"])
    return idx


def global_pool_ids():
    excluded = HERE / "f20_excluded.npy"
    check(excluded, "33d4fcdfaaf6b9a0d9ac315d304908a7cd67b69c658644ae8b1493b01200939a")
    keep = np.ones(1578002, dtype=bool)
    keep[np.load(excluded)] = False
    if keep.sum() != CFG["pool_size"]:
        raise ValueError("Wrong F20 mask")
    return np.flatnonzero(keep)


def verify():
    global_pool_ids()
    check(HERE / "init_scratch.yaml", CFG["architecture_sha256"])
    check(HERE / CFG["initial_model"], CFG["initial_sha256"])
    for name, row in RUNS.items():
        path = HERE / row["model"]
        check(path, row["model_sha256"])
        header = path.read_bytes()[:4096]
        markers = (b"species_count = 84", b"zbl_enabled = true") if row.get("zbl_enabled", True) else (b"species_count = 84",)
        if not all(marker in header for marker in markers):
            raise ValueError(f"Unexpected architecture for {name}")
        if not row.get("zbl_enabled", True) and b"zbl_enabled = true" in header:
            raise ValueError(f"Unexpected ZBL enabled in {name}")
        print(name, len(selection(row)), "model and indices OK")


def read_frames(stream):
    # Preserve all bytes, including whitespace preceding the next frame.
    frame = []
    for line in stream:
        if line.startswith(b"BEGIN_CFG") and frame:
            yield b"".join(frame)
            frame.clear()
        frame.append(line)
    if frame:
        yield b"".join(frame)


def recover(pool, names, out):
    if pool.stat().st_size != 5349499257:
        raise ValueError("Use the original 1,578,002-frame CFG in source order.")
    pool_ids = global_pool_ids()
    membership = np.zeros(1578002, dtype=np.uint16)
    for j, name in enumerate(names):
        membership[pool_ids[selection(RUNS[name])]] |= 1 << j
    hashes = [hashlib.sha256() for _ in names]
    counts = [0 for _ in names]
    pool_hash = hashlib.sha256()
    paths = []
    if out:
        out.mkdir(exist_ok=False, parents=True)
        paths = [out / RUNS[name]["cfg"] for name in names]
    with ExitStack() as stack:
        files = [stack.enter_context(p.with_suffix(".part").open("xb")) for p in paths]
        n = 0
        with pool.open("rb", buffering=8388608) as stream:
            for n, frame in enumerate(read_frames(stream), 1):
                if n > len(membership) or not frame.startswith(b"BEGIN_CFG") or frame.count(b"END_CFG") != 1:
                    raise ValueError(f"Invalid pool at frame {n}")
                pool_hash.update(frame)
                flags = int(membership[n - 1])
                while flags:
                    j = flags.bit_length() - 1
                    flags ^= 1 << j
                    hashes[j].update(frame)
                    counts[j] += 1
                    if out:
                        files[j].write(frame)
    print("pool", n, pool_hash.hexdigest())
    if n != len(membership) or pool_hash.hexdigest() != CFG["source_sha256"]:
        raise ValueError(f"Source CFG failed verification ({n} frames)")
    bad = []
    for j, name in enumerate(names):
        digest = hashes[j].hexdigest()
        expected_frames = RUNS[name].get("frames", CFG["frames"])
        expected_sha = RUNS[name].get("cfg_sha256")
        ok = counts[j] == expected_frames and (expected_sha is None or digest == expected_sha)
        status = "OK" if ok and expected_sha is not None else ("COUNT_OK (no archived cfg_sha256)" if ok else "MISMATCH")
        print(name, counts[j], digest, status)
        if not ok:
            bad.append(name)
    if bad:
        raise ValueError(f"Unverified training inputs: {bad}")
    for path in paths:
        path.with_suffix(".part").rename(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "audit", "extract", "command", "train"])
    parser.add_argument("--method", choices=list(RUNS))
    parser.add_argument("--pool", type=Path, help="Original 1,578,002-frame CFG before the split")
    parser.add_argument("--cfg", type=Path, help="One exact training subset")
    parser.add_argument("--out", type=Path, help="New directory")
    parser.add_argument("--ranks", type=int)
    args = parser.parse_args()
    if args.action == "verify":
        return verify()
    if args.action in ("audit", "extract"):
        if not args.pool or (args.action == "extract" and not (args.out and args.method)):
            parser.error("Use --pool. For extract, provide --out and --method too.")
        return recover(args.pool, [args.method] if args.method else list(RUNS),
                       args.out if args.action == "extract" else None)
    if not args.method:
        parser.error("--method is required")
    row = RUNS[args.method]
    if row.get("full_pool") and not row.get("zbl_enabled", True):
        data = (args.cfg or Path(row["cfg"])).resolve()
        ranks = args.ranks if args.ranks is not None else row["original_ranks"]
        print(f"# Note: {args.method} was trained without ZBL using engine mlp-sus2-fast and a YAML config.")
        print(f"# Initialize from {HERE / 'init_scratch.yaml'} (energy=1, force=0.01, virial=0.001, bfgs, max-iter={row['original_max_iter']}, milestone={CFG['checkpoint_steps']}).")
        print(shlex.join(["mpirun", "-np", str(ranks), "mlp-sus2-fast", "train", "train.yaml"]))
        if args.action == "train":
            raise SystemExit("Full uses a separate YAML-driven mlp-sus2-fast command (no ZBL); see training/README.md.")
        return
    initial = HERE / CFG["initial_model"]
    check(initial, CFG["initial_sha256"])
    data = (args.cfg or Path(row["cfg"])).resolve()
    ranks = args.ranks if args.ranks is not None else row["original_ranks"]
    if ranks < 1:
        parser.error("ranks must be positive")
    options = dict(CFG["options"])
    options.update({"max-iter": CFG["checkpoint_steps"],
                    "curr-pot-name": "current.sus2", "best-pot-name": "best.sus2",
                    "trained-pot-name": "final.sus2", "optimizer-trace-file": "optimizer.csv"})
    cmd = ["mpirun", "-np", str(ranks), CFG["engine"], "train", str(initial), str(data)]
    cmd += [f"--{k}={v}" for k, v in options.items()]
    print(shlex.join(cmd), flush=True)
    if args.action == "train":
        if not args.cfg or not args.out:
            parser.error("train requires --cfg and a new --out directory")
        if "cfg_sha256" in row:
            check(data, row["cfg_sha256"])
        args.out.mkdir(exist_ok=False, parents=True)
        with (args.out / "train.log").open("x") as log:
            subprocess.run(cmd, cwd=args.out, env={**os.environ, **CFG["environment"]},
                           stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
