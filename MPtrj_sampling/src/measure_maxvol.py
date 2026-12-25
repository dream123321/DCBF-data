"""Compute element-wise information and held-out frame leverage for frozen selections."""
from measure_fps import HERE, inputs, summarize
import argparse
import json
import time
from pathlib import Path
import numpy as np

RIDGE = .001
ENCODER = "e7769a86349df120f7915c34bd05b217c581922cd0e6b691882fd47f527a67eb"


def read(folder, z, n, counts):
    ids = np.fromfile(folder/f"indices_{z}.bin", dtype=np.int64)
    assert len(ids) == n and ids.min() >= 0 and ids.max() < len(counts)
    counts += np.bincount(ids, minlength=len(counts))
    raw = np.empty((n, 15))
    for body, dest in (("two", slice(0,3)), ("three", slice(3,15))):
        raw[:,dest] = np.fromfile(folder/f"{body}_{z}.bin", dtype=np.float64).reshape(n,-1)
    return ids, raw


def basis(x, mu, sd):
    b = np.ones((len(x), 16), dtype=np.float32)
    b[:,1:] = (x - mu) / sd
    # Match the selector's float32 storage and accumulate the Gram matrix in float64.
    return b.astype(np.float64)


def evaluate(args):
    start = time.monotonic()
    idx, _, _, pnat, tnat, t = inputs(args.data)
    pm, tm = [json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
              for folder in (args.pool, args.test)]
    for key in ["model_sha256", "elements", "mtp_type", "body_columns"]:
        assert pm["signature"][key] == tm["signature"][key]
    assert pm["signature"]["model_sha256"] == ENCODER
    elements = pm["signature"]["elements"]
    assert len(elements)==84 and (pm["frame_count"],tm["frame_count"])==(len(pnat),len(tnat))
    pcount, tcount = np.zeros(len(pnat),np.int64), np.zeros(len(tnat),np.int64)
    sizes = np.array([pnat[sel].sum() for sel in idx.values()], dtype=np.int64)
    # Optional sensitivity only. Make the total weight of atoms equal across methods.
    scale = 206019 * pnat.mean() / sizes
    mask = np.zeros((len(idx),len(pnat)),bool)
    for k, sel in enumerate(idx.values()):
        mask[k,sel] = True
    logdet = np.zeros((2,len(idx),84))
    frame_max = np.full((2,len(idx),len(tnat)),-np.inf)
    element_atoms = np.zeros((len(idx),84), dtype=np.int64)
    for z, element in enumerate(elements):
        ids, x = read(args.pool, z, pm["element_counts"][z], pcount)
        test_ids, y = read(args.test, z, tm["element_counts"][z], tcount)
        mu, sd = x.mean(axis=0), x.std(axis=0)
        sd[sd<=1e-12] = 1
        gram = np.zeros((len(idx),16,16))
        for j in range(0,len(x),131072):
            b = basis(x[j:j+131072],mu,sd)
            frames = ids[j:j+131072]
            for k in range(len(idx)):
                selected = b[mask[k,frames]]
                element_atoms[k,z] += len(selected)
                gram[k] += selected.T @ selected
        del ids,x
        qt = basis(y,mu,sd)
        for k in range(len(idx)):
            for run, weight in enumerate([1.,scale[k]]):
                G = gram[k]*weight + RIDGE*np.eye(16)
                L = np.linalg.cholesky(G)
                logdet[run,k,z] = 2*np.log(np.diag(L)).sum()
                np.testing.assert_allclose(logdet[run,k,z],np.linalg.slogdet(G)[1],rtol=1e-8)
                # h = v^T G^-1 v. The maximum atom grade defines the frame grade.
                whitened = qt @ np.linalg.solve(L,np.eye(16)).T
                h = np.einsum("ij,ij->i",whitened,whitened)
                check = qt[:9]
                np.testing.assert_allclose(h[:9], (check*np.linalg.solve(G,check.T).T).sum(1),
                                           rtol=1e-6,atol=1e-10)
                np.maximum.at(frame_max[run,k],test_ids,h)
        del qt, y, whitened
        if z%10==0 or z in (6,83):
            print("Checked", z+1, "elements in",round(time.monotonic()-start,1),"s",flush=True)
    np.testing.assert_array_equal(pcount,pnat)
    np.testing.assert_array_equal(tcount,tnat)
    np.testing.assert_array_equal(element_atoms.sum(1),sizes)
    assert np.isfinite(frame_max).all() and (frame_max>0).all()
    out = {}
    for k,name in enumerate(idx):
        entry = dict(n_atoms=int(sizes[k]), n_test=len(tnat))
        for run, key in enumerate(("primary","equal_atom_weight")):
            h = frame_max[run,k]
            entry[key] = dict(mean_logdet=float(logdet[run,k].mean()), **summarize(h),
                              worst_global_id=int(t[h.argmax()]))
        out[name] = entry
        print(name, entry["primary"], flush=True)
    np.savez_compressed(args.data/"grades.npz",methods=list(idx),elements=elements,
                        frame_max=frame_max,logdet=logdet,element_atoms=element_atoms)
    (HERE/"maxvol.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["data","pool","test"]:
        parser.add_argument(name,type=Path)
    evaluate(parser.parse_args())
