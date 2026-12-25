"""Audit two independent symmetry.py runs. Each out directory is read-only."""
import argparse
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

K = 206019
N = 1496575


def summary(a, b):
    count = int(np.intersect1d(a, b).size)
    return dict(match=count, replaced=K-count, match_percent=count*100/K,
                jaccard_percent=100*count/(2*K-count), exact=bool(np.array_equal(a, b)))


def load_run(folder):
    def read(k):
        return np.load(folder/(k+'.npy'), mmap_mode='r', allow_pickle=False)
    C, L, M, I = map(read, ['centers','leaf_labels','nearest','selected'])
    assert C.shape[1] == 16 and len(C) == len(L) and M.shape == (N,)
    assert I.shape == (K,) and np.all(np.diff(I)>0) and I[0]>=0 and I[-1]<N
    # Compare cluster membership independently of Ward's arbitrary numbering.
    labels = L[M]
    canonical = np.full(K,N,dtype=np.int64)
    np.minimum.at(canonical,labels,np.arange(N))
    assert np.array_equal(np.sort(labels[I]),np.arange(K))
    last = np.full(K,-1,dtype=np.int64)
    np.maximum.at(last,L,np.arange(len(L)))
    chosen = np.full(K,-1,dtype=np.int64)
    chosen[labels[I]] = I
    return dict(indices=I, embeddings=read('projection'), labels=labels,
                assignment=canonical[labels], centers=C, last=last, chosen=chosen,
                nearest=M, splits=read('splits'), children=read('children'),
                sha256=hashlib.sha256((folder/'selected.npy').read_bytes()).hexdigest())


def distances(row, a, b):
    c = row['centers'][row['last'][row['labels'][a]]]
    return tuple(np.linalg.norm(row['embeddings'][idx] - c,axis=1) for idx in (a,b))


def tie_test(r, tolerance):
    """Secondary diagnostic only. No file of alternative IDs is saved."""
    labels = r['labels']
    dist = np.empty(N)
    for i in range(0, N, 65536):
        part = slice(i,i+65536)
        center = r['centers'][r['last'][labels[part]]]
        dist[part] = np.linalg.norm(r['embeddings'][part] - center, axis=1)
    minimum = np.full(K,np.inf)
    np.minimum.at(minimum,labels,dist)
    candidates = np.flatnonzero(dist <= minimum[labels]+tolerance)
    first = np.full(K,N,dtype=np.int64)
    np.minimum.at(first,labels[candidates],candidates)
    assert np.all(first<N)
    return np.sort(first)


def compare_paper_tree(path, ref, rows):
    from maml.sampling.clustering import _cut_ward_tree
    t=np.load(path)
    centers=t["sub_centers"]
    leaves=_cut_ward_tree(t["children"],K,len(centers))
    groups=leaves[t["nearest_sub"]]
    canonical=np.full(K,N,dtype=np.int64)
    np.minimum.at(canonical,groups,np.arange(N))
    last=np.full(K,-1,dtype=np.int64)
    np.maximum.at(last,leaves,np.arange(len(leaves)))
    assert np.array_equal(np.sort(groups[ref]),np.arange(K))
    result={}
    for name,row in rows.items():
        assignment_diff=int(np.sum(canonical[groups]!=row["assignment"]))
        stats=result[name]={"changed_cluster_assignments":assignment_diff}
        if assignment_diff:
            continue
        new_labels=row["labels"][ref]
        changed=row["chosen"][new_labels]!=ref
        new_c=row["centers"][row["last"][new_labels]]
        old_c=centers[last[groups[ref]]]
        moved=np.max(abs(new_c-old_c),axis=1)>1e-10
        stats["different_representative_centers"]=int(moved.sum())
        stats["replacements_with_center_change"]=int(np.sum(changed & moved))
        stats["replacements_without_center_change"]=int(np.sum(changed & ~moved))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('xill',type=Path)
    parser.add_argument('wsl',type=Path)
    parser.add_argument('--paper',type=Path,default=Path('data/selected_indices/direct.npy'))
    parser.add_argument('--paper-tree',type=Path,help='Optional archived BIRCH/Ward NPZ')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    ref=np.load(args.paper)
    assert ref.shape==(K,) and np.all(np.diff(ref)>0)
    x,w=map(load_run,[args.xill,args.wsl])
    xi,wi=x['indices'],w['indices']
    out=dict(budget=K,pool=N,xill_vs_wsl=summary(xi,wi),
             xill_vs_paper=summary(xi,ref),wsl_vs_paper=summary(wi,ref),
             shared_by_all=int(np.intersect1d(np.intersect1d(xi,wi),ref).size),
             projection_max_abs=float(np.max(abs(x['embeddings']-w['embeddings']))),
             nearest_different=int(np.count_nonzero(x['nearest']!=w['nearest'])),
             same_partition=bool(np.array_equal(x['assignment'],w['assignment'])),
             children_identical=bool(np.array_equal(x['children'],w['children'])),
             xill_sha256=x['sha256'],wsl_sha256=w['sha256'],
             paper_sha256=hashlib.sha256(args.paper.read_bytes()).hexdigest())
    args.out.mkdir(exist_ok=True,parents=True)
    if x['centers'].shape==w['centers'].shape:
        out['centers']=len(x['centers'])
        out['center_max_abs']=float(np.max(abs(x['centers']-w['centers'])))
    if x['splits'].shape==w['splits'].shape:
        sx,sw=[r['splits'][:,:2] for r in (x,w)]
        out['splits']=len(sx)
        out['different_pairs']=int(np.sum(np.any(np.sort(sx)!=np.sort(sw),axis=1)))
        out['reversed_pairs']=int(np.sum((sx[:,0]!=sw[:,0])&(sx[:,0]==sw[:,1])&(sx[:,1]==sw[:,0])))
    if out['same_partition']:
        a=xi
        b=w['chosen'][w['labels'][a]]
        diff=a!=b
        a,b=a[diff],b[diff]
        dx,dy=distances(x,a,b)
        ux,uy=distances(w,a,b)
        gap=np.maximum(abs(dx-dy),abs(ux-uy))
        out.update(ties_at_1e_12=int(np.sum(gap<=1e-12)),max_distance_gap=float(gap.max(initial=0)),
                   exact_ties_both=int(np.sum(gap==0)),
                   second_choice_advantage_max=float(max((dx-dy).max(initial=0),(uy-ux).max(initial=0))))
        with (args.out/'paired_differences.csv').open('w',encoding='utf8',newline='') as f:
            wr=csv.writer(f)
            wr.writerow(['xill_id','wsl_id','xill_dist_xill','xill_dist_wsl','wsl_dist_xill','wsl_dist_wsl'])
            wr.writerows(zip(a,b,dx,dy,ux,uy))
    if args.paper_tree:
        out["paper_tree_comparison"]=compare_paper_tree(args.paper_tree,ref,{"xill":x,"wsl":w})
    tx,tw=[tie_test(r,1e-12) for r in (x,w)]
    out['secondary_tie_test']=dict(rule="lowest F20 ID within 1e-12 absolute of minimum L2 distance",
        xill_vs_wsl=summary(tx,tw),xill_vs_paper=summary(tx,ref),wsl_vs_paper=summary(tw,ref))
    text=json.dumps(out,indent=2)
    print(text)
    (args.out/'comparison.json').write_text(text+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
