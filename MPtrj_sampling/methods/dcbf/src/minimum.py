"""DCBF-E global cardinality stage. Input is the original MPtrj frame-to-bin CSR."""
from pathlib import Path
import math
import numpy as np
from scipy.sparse import csc_matrix, csr_matrix
from scipy.optimize import Bounds, LinearConstraint, milp


def require(condition, message):
    if not condition:
        raise ValueError(message)


class MPGraph:
    def __init__(self, folder):
        self.folder = Path(folder)
        offsets = np.load(self.folder / 'mp_offsets.npy', mmap_mode='r')
        edges = np.load(self.folder / 'mp_states.npy', mmap_mode='r')
        self.rep = np.fromfile(self.folder / 'mp_rep.bin', '<i4')
        self.n = len(self.rep)
        require(self.n == 1496575 and offsets.size == self.n+1 and
                offsets.dtype == '<i8' and offsets.offset == 128 and offsets[0] == 0 and
                offsets[-1] == len(edges) and (np.diff(offsets)>0).all() and
                edges.dtype == '<u4' and edges.offset == 128 and len(edges)<2**31,
                'Incompatible MPtrj graph layout')
        require(self.rep.min() >= -1 and self.rep.max() == 96113, 'Unexpected representative IDs')
        self.form_support = np.bincount(self.rep[self.rep>=0])
        require(self.form_support.min() > 0, 'Missing representative for some formula')
        self.support = np.bincount(edges)
        self.b = len(self.support)
        require(self.b == 846332 and self.support.min() > 0, 'Unexpected bin count')
        self.a = csr_matrix((np.ones(len(edges),np.uint8),edges.view('<i4'),
                             offsets.astype('<i4')),shape=(self.n,self.b),copy=False)
        require(self.a.has_canonical_format,'Each frame must vote at most once per bin')

    def counts(self, frames):
        require(len(frames)>0 and frames[0]>=0 and frames[-1]<self.n and
                (np.diff(frames)>0).all(),'Invalid frame IDs')
        count = np.bincount(self.a[frames].indices,minlength=self.b)
        typical = np.unique(self.rep[frames][self.rep[frames]>=0]).size
        require(count.min()>=1 and typical==len(self.form_support),'Original E coverage lost')
        return count,dict(frames=int(len(frames)),bins=int(np.sum(count>0)),typical=int(typical),
                          at_least_two=int(np.sum(count>=2)),at_least_three=int(np.sum(count>=3)))

    def residual(self, dest):
        # Unique-support bins and single eligible representatives are mandatory.
        fixed = (self.rep>=0) & (self.form_support[self.rep]==1)
        rare = self.support==1
        off = self.a.indptr
        ids = self.a.indices
        for a in range(0,self.n,50000):
            b=min(self.n,a+50000)
            fixed[a:b] |= np.logical_or.reduceat(rare[ids[off[a]:off[b]]],off[a:b]-off[a])
        mandatory=np.flatnonzero(fixed)
        residual=np.ones(self.b,bool)
        residual[self.a[mandatory].indices]=False
        represented=np.zeros(len(self.form_support),bool)
        represented[self.rep[fixed & (self.rep>=0)]]=True
        # Emit rows in the same deterministic order as the original E presolve.
        with (dest/'mp_E_pairs.bin').open('wb') as stream:
            for a in range(0,self.n,50000):
                b=min(self.n,a+50000)
                col=ids[off[a]:off[b]]
                take=np.flatnonzero(residual[col])
                row=np.searchsorted(off[a+1:b+1],take+off[a],side='right')+a
                np.column_stack((row,col[take])).astype('<i4').tofile(stream)
            row=np.flatnonzero((self.rep>=0)&~represented[self.rep])
            np.column_stack((row,self.rep[row]+self.b)).astype('<i4').tofile(stream)
        return mandatory


def solve_kernel(mandatory, extra, pairs):
    cols,ci=np.unique(pairs[:,0],return_inverse=True)
    rows,ri=np.unique(pairs[:,1],return_inverse=True)
    candidates=len(cols)
    bound=0
    if len(cols):
        A=csc_matrix((np.ones(len(pairs)),(ri,ci)),shape=(len(rows),len(cols)))
        z=milp(np.ones(len(cols)),integrality=1,bounds=Bounds(0,1),
               constraints=LinearConstraint(A,1,np.inf),options={'mip_rel_gap':0.0})
        require(z.success and z.mip_gap==0, 'Minimum not certified. Stop before exchanges.')
        chosen=z.x>.5
        bound=math.ceil(z.mip_dual_bound-1e-6)
        require((A@chosen>=1).all() and chosen.sum()==bound, 'Kernel bound mismatch')
        cols=cols[chosen]
    selected=np.sort(np.concatenate((mandatory,extra,cols))).astype('<i8')
    lb=len(mandatory)+len(extra)+bound
    require(len(selected)==lb and (np.diff(selected)>0).all(),'Invalid minimum selection')
    return selected,dict(mandatory=int(len(mandatory)),fixed=int(len(extra)),
                         residual_rows=int(len(rows)),residual_candidates=candidates,
                         residual_minimum=bound,lower_bound=lb,optimality_gap=0)


def replay(g, first, initial_counts, last, final_counts, moves):
    """Validate each transition independently using only the bins affected by it."""
    chosen=np.zeros(g.n,bool)
    chosen[first]=True
    counts=initial_counts.copy()
    rep=g.rep[first]
    typical=np.bincount(rep[rep>=0],minlength=len(g.form_support))
    off,ids=g.a.indptr,g.a.indices
    n=0
    for row in moves:
        i,j=int(row['out']),int(row['in'])
        require(0<=i<g.n and 0<=j<g.n and chosen[i] and not chosen[j], 'Invalid swap')
        old=ids[off[i]:off[i+1]]
        new=ids[off[j]:off[j+1]]
        affected=np.union1d(old,new)
        before=counts[affected]
        counts[old]-=1
        counts[new]+=1
        after=counts[affected]
        require(after.min()>0, 'Swap uncovered a bin')
        if g.rep[j]>=0:
            typical[g.rep[j]]+=1
        if g.rep[i]>=0:
            typical[g.rep[i]]-=1
            require(typical[g.rep[i]]>0,'Swap lost a typical representative')
        delta=tuple(int((after>=k).sum()-(before>=k).sum()) for k in (3,2))
        require(delta==(int(row['gain3']),int(row['gain2'])) and delta>(0,0),
                'Swap does not match the stated objective')
        chosen[i]=False
        chosen[j]=True
        n+=1
    require(np.array_equal(np.flatnonzero(chosen),last) and np.array_equal(counts,final_counts),
            'Replay differs from final selection')
    return n
