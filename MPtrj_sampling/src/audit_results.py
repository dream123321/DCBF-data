"""Compare each completed selection and measurement against the archived paper inputs."""
from subsets import selections,OUT,KEYS,DATA,ROOT,NAMES
import numpy as np
import pandas as pd

def audit():
    refs=selections('reference')
    frame=[]
    for i,(name,x) in enumerate(refs.items()):
        if i<6:
            p=OUT/KEYS[i]/('optimized.npy' if not i else 'selected_indices.npy')
        else:
            p=OUT/'random'/'selected_indices_seed20262003.npy'
        if p.exists():
            y=np.load(p)
            frame.append([name,len(y),len(np.intersect1d(x,y)),np.array_equal(x,y)])
    tab=pd.DataFrame(frame,columns=['method','selected','intersection','exact'])
    print(tab.to_string(index=False))
    tab.to_csv(ROOT/'results/selection_check.csv',index=False)
    paper=pd.concat([pd.read_csv(DATA/'raw_metrics.csv').iloc[:,1:],pd.read_csv(DATA/'random_metrics_per_seed.csv').iloc[:,1:]],ignore_index=True)
    paper.index=list(refs)
    for mode in ['reference','fresh']:
        base=ROOT/'results'/mode
        checks=[]
        for key in NAMES:
            p=base/(key.lower()+'.csv')
            if p.exists():
                new=pd.read_csv(p,index_col=0).loc[list(refs)]
                for col in new:
                    delta=(new[col]-paper[col]).abs()
                    checks.append([col,len(delta),delta.max(),np.allclose(new[col],paper[col],atol=1e-8,rtol=1e-8)])
        if checks:
            metrics=pd.DataFrame(checks,columns=['metric','runs','max_abs_diff','within_tolerance'])
            print(mode,metrics.to_string(index=False))
            metrics.to_csv(base/'metric_check.csv',index=False)
if __name__=='__main__': audit()

