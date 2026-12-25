"""Evaluate selected frame IDs against aligned per-frame and per-atom features."""
import argparse, json
import measure_fps as fps
import measure_maxvol as mv
import numpy as np
import pandas as pd
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from subsets import selections, CACHE, ROOT, DATA, NAMES

def evaluate(mode, parts):
    ids=selections(mode)
    out=ROOT/'results'/mode
    out.mkdir(parents=True,exist_ok=True)
    split=fps.inputs(CACHE)
    _,pm,tm,pnat,tnat,t=split
    cols=list(pd.read_csv(DATA/'raw_metrics.csv',nrows=0))[1:]
    def save(key,values,which):
        df=pd.DataFrame.from_dict(values, orient='index',columns=[cols[i] for i in which])
        df.to_csv(out/(key+'.csv'),index_label='method')
        print(df,flush=True)
    if 'dcbf' in parts:
        g=CACHE/'graph'
        offsets=np.load(g/'mp_offsets.npy')
        edges=np.fromfile(g/'mp_states.npy',dtype='<u4',offset=128)
        layout=pd.read_csv(g/'offsets.csv')
        from scipy.sparse import csr_matrix
        mat=csr_matrix((np.ones(len(edges),np.uint8),edges.view('<i4'),offsets.astype('<i4')),shape=(1496575,846332))
        values={}
        for k,ix in ids.items():
            hit=np.bincount(mat[ix].indices,minlength=846332)>0
            rates=np.add.reduceat(hit.astype(int),layout.start.values)/layout['size'].values
            values[k]=[round(100*rates[layout.body=='three'].mean(),4)]
        save('dcbf',values,[0])
        del mat,edges
    if 'direct' in parts or 'fps' in parts:
        pool=np.load(CACHE/'m3gnet_128d_pool.npy',mmap_mode='r')[pm].astype('f8')
        test=np.load(CACHE/'m3gnet_test.npy')[tm].astype('f8')
        mu,sd=pool.mean(axis=0),pool.std(axis=0)
        sd[sd==0]=1
        for a in (pool,test):
            a-=mu
            a/=sd
        if 'direct' in parts:
            _,axes=np.linalg.eigh(pool.T@pool/(len(pool)-1))
            values=dict.fromkeys(ids,0)
            for v in (pool@axes[:,::-1][:,:14]).T:
                bi=np.searchsorted(np.linspace(v.min(),v.max(),50001)[1:-1],v,'right')
                for k,ix in ids.items(): values[k]+=np.count_nonzero(np.bincount(bi[ix]))
            save('direct',{k:[v/700000] for k,v in values.items()},[5])
        if 'fps' in parts:
            values={}
            with ThreadPoolExecutor(6) as threads:
                for k,ix in ids.items():
                    d,_=fps.nearest(np.ascontiguousarray(pool[ix]),test,threads)
                    values[k]=[d.max(),d.mean()]
                    print(k,values[k],flush=True)
            save('fps',values,[8,9])
        del pool,test
    if 'maxvol' in parts:
        mv.HERE=out
        mv.inputs=lambda _: (ids,*split[1:])
        mv.evaluate(SimpleNamespace(data=out,pool=CACHE/'descriptor_store_f20',test=CACHE/'test_store'))
        tab=json.loads((out/'maxvol.json').read_text())
        save('maxvol',{k:[r['primary']['mean_logdet'],r['primary']['mean']] for k,r in tab.items()},[6,7])
    if 'quests' in parts:
        from quests_eval import measure
        save('quests',measure(ids,out),[1,2])
    if 'calm' in parts:
        from calm_eval import measure
        save('calm',measure(ids,out),[3,4])
    if 'merge' in parts:
        raw=pd.concat([pd.read_csv(out/(k.lower()+'.csv'),index_col=0,float_precision='round_trip') for k in NAMES],axis=1).loc[list(ids),cols]
        if not np.isfinite(raw.values).all(): raise ValueError('Incomplete metrics')
        raw.to_csv(out/'measured.csv',index_label='method')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['reference','fresh'])
    p.add_argument('parts',nargs='+',choices=[n.lower() for n in NAMES]+['merge'])
    args=p.parse_args()
    evaluate(args.mode,args.parts)

