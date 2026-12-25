"""Full held-out 1-NN in standardized 128-D M3GNet space, in bounded memory."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def inputs(folder):
    orig = np.load(folder/"index_and_split.npz")
    cut = np.load(folder/"f20_split_index.npz")
    p, t = cut["pool_global_idx"], cut["test_global_idx"]
    pool_mask = cut["orig_pool_keep_mask"].astype(bool)
    test_mask = np.isin(orig["test_idx"], t)
    assert np.array_equal(orig["pool_idx"][pool_mask], p)
    assert np.array_equal(orig["test_idx"][test_mask], t)
    assert (len(p), len(t)) == (1496575, 77916)
    blocks = orig["block_id"]
    assert not np.intersect1d(blocks[p], blocks[t]).size
    nat = orig["nat"]
    assert (nat[p].sum(), nat[t].sum()) == (46572946, 2393583)
    assert orig["max_force"][np.r_[p,t]].max() <= 20
    idx = {}
    return idx, pool_mask, test_mask, nat[p], nat[t], t


def summarize(d):
    return dict(mean=float(d.mean()), max=float(d.max()), p95=float(np.quantile(d, .95)),
                p99=float(np.quantile(d, .99)), argmax=int(d.argmax()))


def nearest(x, test, workers):
    # Maximizing <q,x> - ||x||^2/2 is equivalent to minimizing ||q-x||.
    shift = -.5 * np.einsum("ij,ij->i", x, x)
    def chunk(start):
        q = test[start:start+384]
        rows = np.arange(len(q))
        score, ix = np.full(len(q), -np.inf), np.zeros(len(q), dtype=np.int64)
        for j in range(0, len(x), 2048):
            v = q @ x[j:j+2048].T
            v += shift[j:j+2048]
            k = v.argmax(axis=1)
            best = v[rows, k]
            take = best > score
            ix[take], score[take] = j+k[take], best[take]
        return np.linalg.norm(q - x[ix], axis=1), ix
    parts = list(workers.map(chunk, range(0,len(test),384)))
    distances, ids = [np.concatenate(a) for a in zip(*parts)]
    # Independent check by direct subtraction, including the worst-covered query.
    for i in [0, 201, 43210, len(test)-1, int(distances.argmax())]:
        check = min(np.linalg.norm(x[j:j+8192]-test[i], axis=1).min()
                    for j in range(0,len(x),8192))
        np.testing.assert_allclose(check, distances[i], atol=1e-10, rtol=1e-10)
    return distances, ids
