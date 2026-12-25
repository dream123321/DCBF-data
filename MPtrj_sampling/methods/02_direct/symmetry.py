"""Standalone DIRECT sensitivity test. Never replaces the paper selection.
Run from kit root with python -u methods/02_direct/symmetry.py --out results/sym
"""
import argparse, hashlib, sys, time
from pathlib import Path
import numpy as np
import sklearn.cluster._birch as birch
from sklearn.preprocessing import StandardScaler
from importlib.metadata import version
from threadpoolctl import threadpool_info
from run import exact_grouped_select_k_from_clusters as pick

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", default="methods/data/m3gnet_128d_pool.npy")
    p.add_argument("--split", default="methods/data/f20_split_index.npz")
    p.add_argument("--reference", default="data/selected_indices/direct.npy")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--site")
    args = p.parse_args()
    if args.site:
        sys.path.insert(0,args.site)
    from maml.sampling.pca import PrincipalComponentAnalysis
    from maml.sampling.clustering import _cut_ward_tree
    from fastcluster import linkage_vector
    start = time.monotonic()
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    def report(*args):
        print(round(time.monotonic()-start,2),*args,flush=True)
    report(sys.version,[(v,version(v)) for v in ['numpy','scipy','scikit-learn','fastcluster','maml']])
    report([(v.get('architecture'),v.get('version'),v['num_threads']) for v in threadpool_info()])
    mask = np.load(args.split)['orig_pool_keep_mask'].astype(bool)
    X = np.load(args.features, mmap_mode='r')[mask]
    assert X.shape == (1496575,128) and np.isfinite(X).all()
    report('F20 feature SHA256',hashlib.sha256(np.ascontiguousarray(X)).hexdigest())
    Z = StandardScaler().fit_transform(X.astype('f8'))
    del X
    pca = PrincipalComponentAnalysis(weighting_PCs=True)
    E = np.ascontiguousarray(pca.fit(Z).transform(Z),dtype='f8')
    del Z
    report('PCA',E.shape, pca.pca._fit_svd_solver)
    assert E.shape==(1496575,16)
    np.save(out/'projection.npy',E)
    orig = birch.euclidean_distances
    splits = []
    def symmetric(*args,**kwargs):
        D = orig(*args,**kwargs)
        assert D.shape == (51,51)
        i,j = np.unravel_index(D.argmax(),D.shape)
        splits.append((i,j,D[i,j],D[j,i]))
        return np.maximum(D,D.T)
    birch.euclidean_distances = symmetric
    try:
        model = birch.Birch(n_clusters=None,threshold=.032,compute_labels=False).fit(E)
    finally:
        birch.euclidean_distances = orig
    C = model.subcluster_centers_
    assert splits
    report('splits',len(splits),'centers',len(C))
    np.save(out/'splits.npy',splits)
    np.save(out/'centers.npy',C)
    N = model.predict(E)
    del model
    np.save(out/'nearest.npy',N)
    report('starting Ward')
    W = linkage_vector(C,method='ward')[:,:2].astype(np.intp)
    np.save(out/'children.npy',W)
    report('Ward done')
    L = _cut_ward_tree(W,206019,len(C))
    np.save(out/'leaf_labels.npy',L)
    I = pick(E,L[N],dict(zip(L,C)),1)
    assert I.size==206019 and (np.diff(I)>0).all()
    np.save(out/'selected.npy',I)
    R = np.load(args.reference)
    report('match vs paper',np.intersect1d(I,R).size, 'identical',np.array_equal(I,R))
    report('index file SHA256',hashlib.sha256((out/'selected.npy').read_bytes()).hexdigest())

if __name__=='__main__':
    main()
