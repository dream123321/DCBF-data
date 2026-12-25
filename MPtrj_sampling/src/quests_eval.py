import numpy as np, math, ctypes, subprocess
from pathlib import Path
QUESTS_H=.015
# Historical ds_idx enumerated from 1, including all three random trials.
D_SEED=dict(DCBF=204607,QUESTS=204608,CALM=204609,DIRECT=204610,FPS=204611,MaxVol=204612,Random=204615)
class FastQuestsKernel:
    def __init__(self, cpp_path: Path, so_path: Path, nthreads: int):
        self.nthreads = int(nthreads)
        cmd = [
            "g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
            str(cpp_path), "-o", str(so_path),
        ]
        print(f"[BUILD] Compiling {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
        self.lib = ctypes.CDLL(str(so_path))

        self.lib.quests_delta_entropy_lse_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_void_p, ctypes.c_int64,
            ctypes.c_int64, ctypes.c_double, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.quests_delta_entropy_lse_f32.restype = None

        self.lib.gather_and_bucket_dataset_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.gather_and_bucket_dataset_f32.restype = None

    def delta_entropy(self, Y_f32: np.ndarray, X_f32: np.ndarray, h: float = QUESTS_H) -> tuple[np.ndarray, np.ndarray]:
        Y_c = np.ascontiguousarray(Y_f32, dtype=np.float32)
        X_c = np.ascontiguousarray(X_f32, dtype=np.float32)
        M, D = Y_c.shape
        N, D2 = X_c.shape
        assert D == D2
        out_dH = np.empty(M, dtype=np.float64)
        out_md = np.empty(M, dtype=np.float64)
        self.lib.quests_delta_entropy_lse_f32(
            Y_c.ctypes.data, int(M),
            X_c.ctypes.data, int(N),
            int(D), float(h), int(self.nthreads),
            out_dH.ctypes.data, out_md.ctypes.data,
        )
        return out_dH, out_md


def measure(ids,out):
    from subsets import DATA
    from ase.io import iread
    from quests.descriptor import get_descriptors
    import numba
    numba.set_num_threads(1)
    kernel=FastQuestsKernel(Path(__file__).with_name('fast_quests_entropy.cpp'),out/'quests.so',12)
    def descriptors(file,rows,n):
        dest=out/(file+'.f32')
        x=np.memmap(dest,dtype='f4',mode='w+',shape=(n,63))
        off=[0]
        for at in iread(DATA/'datasets'/(file+'.extxyz'),format='extxyz',index=':'):
            a=off[-1]
            x[a:a+len(at)]=get_descriptors([at],k=32,cutoff=5.)
            off.append(a+len(at))
        if len(off)!=rows+1 or off[-1]!=n: raise ValueError(file)
        return x,np.asarray(off)
    test,_=descriptors('test_heldout_f20',77916,2393583)
    Y=np.ascontiguousarray(test[np.sort(np.random.default_rng(202606).choice(len(test),50000,replace=False))])
    import os
    if os.getenv('QUESTS_CACHE'):
        cache=Path(os.environ['QUESTS_CACHE'])
        if (cache/'complete').read_text()!='1496575': raise ValueError('Incomplete cache')
        off=np.load(cache/'offsets.npy')
        x=np.memmap(cache/'pool.f32',mode='r',dtype='f4',shape=(46572946,63))
    else:
        x,off=descriptors('train_pool_f20',1496575,46572946)
    res={}
    for k,sel in ids.items():
        X=np.concatenate([x[off[i]:off[i+1]] for i in sel])
        sample=X[np.sort(np.random.default_rng(D_SEED[k]).choice(len(X),25000,replace=False))]
        dh,_=kernel.delta_entropy(sample,sample)
        oh,_=kernel.delta_entropy(Y,X)
        res[k]=[math.log(float(np.exp(dh).sum())),float((oh>0).mean()*100)]
        print(k,res[k],flush=True)
        del X
    return res
