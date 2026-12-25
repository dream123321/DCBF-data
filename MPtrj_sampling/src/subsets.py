"""Bind selections to F20 frame order. Write original EXTXYZ bytes without rounding."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'methods/data'
OUT=ROOT/'methods/output'
DATA=ROOT/'data'
KEYS=['dcbf','quests','calm','direct','maxvol','m3gnet_fps']
NAMES=['DCBF','QUESTS','CALM','DIRECT','MaxVol','FPS']
def selections(mode):
    values={}
    for i,name in enumerate(NAMES+['Random']):
        if i<6:
            ref=DATA/'selected_indices'/(KEYS[i]+'.npy')
            run=OUT/KEYS[i]/('optimized.npy' if i==0 else 'selected_indices.npy')
        else:
            ref=DATA/'random_seed3.npy'
            run=OUT/'random'/'selected_indices_seed20262003.npy'
        path=ref if mode=='reference' else run
        ids=np.load(path)
        if ids.shape!=(206019,) or ids.dtype.kind!='i' or not (0<=ids[0]<=ids[-1]<1496575 and np.all(np.diff(ids)>0)):
            raise ValueError(path)
        if mode=='fresh' and not np.array_equal(ids,np.load(ref)):
            raise ValueError(f'{name} differs from paper by {len(np.setdiff1d(ids,np.load(ref)))} frames')
        values[name]=ids
    return values

def export(ids,folder):
    from contextlib import ExitStack
    folder.mkdir(exist_ok=True,parents=True)
    mask=np.zeros(1496575,np.uint16)
    for j,a in enumerate(ids.values()): mask[a]|=1<<j
    counts=np.zeros(len(ids),int)
    hashes=[hashlib.sha256() for _ in ids]
    with ExitStack() as stack:
        files=[stack.enter_context((folder/(k+'.tmp')).open('wb',buffering=4194304)) for k in ids]
        with (DATA/'datasets/train_pool_f20.extxyz').open('rb',buffering=4194304) as f:
            for flags in mask.tolist():
                n=f.readline()
                lines=[f.readline() for _ in range(int(n)+1)]
                if not lines[-1]: raise EOFError
                if flags:
                    block=n+b''.join(lines)
                    while flags:
                        k=flags.bit_length()-1
                        flags^=1<<k
                        files[k].write(block)
                        hashes[k].update(block)
                        counts[k]+=1
            if f.read().strip(): raise ValueError('Extra frames')
    if not np.all(counts==206019): raise ValueError(counts)
    for k in ids: (folder/(k+'.tmp')).replace(folder/(k+'.extxyz'))
    report={k:dict(frames=int(n),sha256=h.hexdigest()) for k,n,h in zip(ids,counts,hashes)}
    (folder/'subsets.json').write_text(json.dumps(report,indent=2))
    print(report)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['fresh','reference'])
    parser.add_argument('--export',action='store_true')
    args=parser.parse_args()
    from verify import verify
    verify('full')
    ids=selections(args.mode)
    if args.export: export(ids, ROOT/'results'/args.mode/'structures')

