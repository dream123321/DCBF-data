"""Run DCBF-E minimization, then improve bin support at the certified cardinality."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import numpy as np
from src.minimum import MPGraph, require, solve_kernel, replay

ROOT=Path(__file__).resolve().parent
GRAPH=ROOT.parent/'data/graph'


def native_path(path):
    path=Path(path).resolve()
    if os.name=='nt':
        return '/mnt/'+path.drive[0].lower()+path.as_posix()[2:]
    return str(path)


def native(tmp, args, log):
    prefix=['wsl.exe','-d','Ubuntu','--exec'] if os.name=='nt' else []
    with log.open('a',encoding='utf-8') as stream:
        subprocess.run(prefix+args,cwd=tmp,check=True,stdout=stream)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def select(graph, tmp):
    log=tmp/'run.log'
    for stem in ['reduce_cover','marginal']:
        native(tmp,['g++','-std=c++17','-O3',native_path(ROOT/'src'/(stem+'.cpp')),'-o',stem],log)
    g=MPGraph(graph)
    print('1/3  Preparing full coverage constraints',flush=True)
    mandatory=g.residual(tmp)
    # Original C and distance are only tie-breakers for interchangeable columns.
    for name in ['mp_C.bin','mp_dist.bin']:
        shutil.copyfile(graph/name,tmp/name)
    native(tmp,['./reduce_cover','mp','E'],log)
    minimum,cert=solve_kernel(mandatory,np.fromfile(tmp/'mp_E_fixed.bin','<i4'),
                              np.fromfile(tmp/'mp_E_kernel.bin','<i4').reshape(-1,2))
    c0,first=g.counts(minimum)
    print('2/3  Certified global minimum',cert,flush=True)
    minimum.astype('<i4').tofile(tmp/'minimum.bin')
    native(tmp,['./marginal',native_path(graph),'improve','minimum.bin','optimized'],log)
    selected=np.fromfile(tmp/'optimized.bin','<i4').astype('<i8')
    c1,last=g.counts(selected)
    require(len(selected)==cert['lower_bound'],'Cardinality changed')
    with (tmp/'optimized_passes.csv').open() as f:
        sweeps=[{k:int(v) for k,v in r.items()} for r in csv.DictReader(f)]
    require(sweeps and sweeps[-1]['exchanges']==0,'Local search did not converge')
    with (tmp/'optimized_moves.csv').open() as f:
        checked=replay(g,minimum,c0,selected,c1,csv.DictReader(f))
    require(checked==sum(s['exchanges'] for s in sweeps),'Swap count mismatch')
    for key,delta in [('at_least_two','gain2'),('at_least_three','gain3')]:
        require(last[key]-first[key]==sum(s[delta] for s in sweeps),'Unverified gain')
    np.save(tmp/'minimum.npy',minimum)
    np.save(tmp/'optimized.npy',selected)
    np.save(tmp/'added.npy',np.setdiff1d(selected,minimum,assume_unique=True))
    np.save(tmp/'removed.npy',np.setdiff1d(minimum,selected,assume_unique=True))
    report=dict(stage1=first,certificate=cert,stage2=last,sweeps=sweeps,verified_exchanges=checked,
                shared=int(np.intersect1d(minimum,selected,assume_unique=True).size),
                gained3=int(((c0<3)&(c1>=3)).sum()),lost3=int(((c0>=3)&(c1<3)).sum()),
                index_sha256=digest(tmp/'optimized.npy'))
    print('3/3  Locked-size exchange complete',last,flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph',type=Path,default=GRAPH,help='Frozen MPtrj graph directory')
    parser.add_argument('--out',type=Path,default=ROOT.parent/'output/dcbf')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='.working-',dir=args.out) as folder:
        tmp=Path(folder).resolve()
        report=select(args.graph.resolve(),tmp)
        report['seconds']=round(time.perf_counter()-start,2)
        (tmp/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        for name in ['minimum.npy','optimized.npy','added.npy','removed.npy',
                     'optimized_moves.csv','optimized_passes.csv','run.log','summary.json']:
            os.replace(tmp/name,args.out/name)
    print('Verified output:',args.out.resolve(),flush=True)


if __name__=='__main__':
    main()
