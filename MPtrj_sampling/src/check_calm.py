from subsets import CACHE
names=['model.yaml','gmm_artifacts.npz','train_pool_calm_scores.npz']
for split in ['amcsd','test_heldout']:
    names.extend(f'grace_130d_{split}_{suffix}' for suffix in ['feats.npy','elems.npy','meta.npz'])
for i in range(144):
    names.extend([f'grace_shards/{prefix}_w{i:03d}.{ext}' for prefix,ext in [('meta','npz'),('elems','u8'),('feats','f32')]])
missing=[n for n in names if not (CACHE/n).is_file() or not (CACHE/n).stat().st_size]
if missing: raise SystemExit(f'CALM requires {len(missing)} more files under methods/data, starting with {missing[:4]}')
import numpy as np
for i in range(144):
    d=CACHE/'grace_shards'
    count=int(np.load(d/f'meta_w{i:03d}.npz')['feat_offset'][-1])
    if (d/f'feats_w{i:03d}.f32').stat().st_size!=count*130*4 or (d/f'elems_w{i:03d}.u8').stat().st_size!=count:
        raise ValueError(f'Incomplete GRACE shard {i}')
print('CALM file sizes checked')
