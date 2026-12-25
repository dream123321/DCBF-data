"""Create a compact archive by default, or include private inputs with --private."""
import argparse
from pathlib import Path
import json,hashlib,zipfile
from subsets import ROOT
import subprocess,sys

def include(p,private=False):
    r=p.relative_to(ROOT)
    if '__pycache__' in r.parts or p.suffix in {'.so','.pyc','.tmp'}: return False
    if not private and r.parts[:2] in [('data','datasets'),('methods','data')]: return False
    if r.parts[0]=='training':
        return (len(r.parts)==2 and p.name in {'README.md','train.yaml','train.py','init_scratch.yaml','seed_scratch_zbl.sus2','f20_excluded.npy','cfg_audit.txt'}) or (len(r.parts)==3 and r.parts[1]=='models' and p.suffix=='.sus2')
    if r.parts[0]=='results':
        if r.as_posix()=='results/direct_symmetry/comparison.json': return True
        return len(r.parts)==2 and p.name in {'ranking.csv','framework_scores.csv','normalized.csv','score_summary.json','six_framework_ranking.png'}
    if r.parts[0]=='methods':
        return r.parts[1]!='output' and (r.parts[1]=='data' or p.suffix in {'.py','.cpp','.json','.txt'})
    if len(r.parts)==1: return p.suffix in {'.md','.sh','.txt'} or p.name in {'.gitignore','.gitattributes'}
    return r.parts[0] in {'data','src'}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private',action='store_true',help='bundle the source EXTXYZ pair and feature caches')
    private=parser.parse_args().private
    if private: subprocess.run([sys.executable,str(ROOT/'src/check_calm.py')],check=True)
    subprocess.run([sys.executable,str(ROOT/'training/train.py'),'verify'],check=True)
    files=sorted(p for d in [ROOT/'data',ROOT/'methods',ROOT/'src',ROOT/'results',ROOT/'training'] for p in d.rglob('*') if p.is_file() and include(p,private))
    files.extend(p for p in ROOT.iterdir() if p.is_file() and include(p,private))
    final=ROOT.with_suffix('.zip') if private else ROOT.parent/'MPtrj_sampling.zip'
    tmp=final.with_suffix('.building.zip')
    sums={}
    if not private and any(p.suffix.lower() in {'.cfg','.xyz','.extxyz'} or p.stat().st_size>20_000_000 for p in files):
        raise ValueError("Unexpected structures or large files")
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for p in files:
            name=p.relative_to(ROOT).as_posix()
            digest=hashlib.sha256()
            with p.open('rb') as src,z.open(name,'w',force_zip64=True) as dst:
                for block in iter(lambda:src.read(4*1024*1024),b''):
                    digest.update(block)
                    dst.write(block)
            sums[name]=digest.hexdigest()
            if p.stat().st_size>100000000: print(name,flush=True)
        z.writestr('SHA256SUMS',''.join(f'{v}  {k}\n' for k,v in sums.items()))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None: raise ValueError('archive verification failed')
        if not private and len([s for s in sums if s.startswith('training/models/')])!=8: raise ValueError('Expected 8 trained models')
        if private:
            for name,entry in json.loads((ROOT/'data/datasets_manifest.json').read_text()).get('files').items():
                if sums['data/datasets/'+name]!=entry['sha256']: raise ValueError(name)
    tmp.replace(final)
    print(final,final.stat().st_size)
