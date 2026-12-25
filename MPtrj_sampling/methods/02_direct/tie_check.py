"""Optional deterministic tie diagnostic on the arrays saved by symmetry.py."""
import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
from compare_symmetry import load_run, tie_test, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--paper",type=Path,default=Path("data/selected_indices/direct.npy"))
    parser.add_argument("--save",type=Path,help="Optional new .npy file, never overwritten")
    args = parser.parse_args()
    row = load_run(args.run)
    chosen = tie_test(row, 1e-12)
    buf = io.BytesIO()
    np.save(buf, chosen.astype("<i8"), allow_pickle=False)
    print("SHA256",hashlib.sha256(buf.getvalue()).hexdigest())
    print("vs original", summary(chosen, np.load(args.paper)))
    print("vs symmetry only", summary(chosen, row["indices"]))
    if args.save:
        with args.save.open("xb") as f:
            f.write(buf.getvalue())


if __name__ == "__main__":
    main()
