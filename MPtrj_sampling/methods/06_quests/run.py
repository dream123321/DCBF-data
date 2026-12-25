#!/usr/bin/env python3
"""Official QUESTS descriptor/entropy/MSC selection, sharded as in the paper."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
import os
from pathlib import Path

import numpy as np
from ase import Atoms
def _parse_fast_extxyz_bytes(raw: bytes) -> Atoms:
    lines = raw.decode("utf-8").splitlines()
    nat = int(lines[0].strip())
    hdr = lines[1]
    i1 = hdr.find('Lattice="') + 9
    i2 = hdr.find('"', i1)
    cell = np.fromstring(hdr[i1:i2], sep=" ", dtype=np.float64).reshape(3, 3)
    syms = []
    pos = np.empty((nat, 3), dtype=np.float64)
    for a in range(nat):
        parts = lines[2 + a].split()
        syms.append(parts[0])
        pos[a, 0] = float(parts[1])
        pos[a, 1] = float(parts[2])
        pos[a, 2] = float(parts[3])
    return Atoms(symbols=syms, positions=pos, cell=cell, pbc=True)





HERE = Path(__file__).resolve().parent


def resolve(value: str) -> Path:
    return Path(os.path.normpath(HERE / value))


def scan_offsets(path: Path) -> tuple[np.ndarray, np.ndarray]:
    offsets, lengths = [], []
    with path.open("rb") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            atom_count = int(line.strip())
            stream.readline()
            for _ in range(atom_count):
                stream.readline()
            offsets.append(start)
            lengths.append(stream.tell() - start)
    return np.asarray(offsets, dtype=np.int64), np.asarray(lengths, dtype=np.int64)


def quotas_for(shard_sizes: np.ndarray, total: int) -> np.ndarray:
    raw = shard_sizes * (total / float(shard_sizes.sum()))
    quotas = np.floor(raw).astype(np.int64)
    remainder = total - int(quotas.sum())
    if remainder:
        for index in np.argsort(-(raw - quotas))[:remainder]:
            quotas[index] += 1
    # Preserve the historical tie break when equal fractional remainders sort differently.
    saved=np.loadtxt(HERE/'quotas.txt',dtype=np.int64)
    if saved.shape!=quotas.shape or saved.sum()!=total or not np.array_equal(np.sort(saved),np.sort(quotas)) or not np.array_equal(np.sort(shard_sizes[saved>np.floor(raw)]),np.sort(shard_sizes[quotas>np.floor(raw)])):
        raise ValueError("Invalid paper shard budget")
    return saved


_XYZ = ""
_OFFSETS: np.ndarray | None = None
_LENGTHS: np.ndarray | None = None
_CFG: dict = {}


def init_worker(xyz: str, offsets: np.ndarray, lengths: np.ndarray, cfg: dict) -> None:
    global _XYZ, _OFFSETS, _LENGTHS, _CFG
    _XYZ, _OFFSETS, _LENGTHS, _CFG = xyz, offsets, lengths, cfg


from quests.entropy import DEFAULT_BATCH, DEFAULT_BANDWIDTH, kernel_sum
def exact_official_msc(
    descriptors: list[np.ndarray],
    entropies: np.ndarray,
    size: int,
    h: float = DEFAULT_BANDWIDTH,
) -> list[int]:
    """Bit-for-bit identical to `quests.compression.fps.msc` using vectorized `np.minimum.reduceat`."""
    M = len(descriptors)
    size = min(size, M)
    all_x = np.concatenate(descriptors, axis=0)
    offsets = np.zeros(M + 1, dtype=np.int64)
    for i, d in enumerate(descriptors):
        offsets[i + 1] = offsets[i] + len(d)
    all_kernels = np.zeros(len(all_x), dtype=np.float64)
    alive = np.ones(M, dtype=bool)
    ents_arr = np.asarray(entropies, dtype=np.float64)

    next_i = int(ents_arr.argmax())
    alive[next_i] = False
    compressed = [next_i]

    while len(compressed) < size:
        all_kernels += kernel_sum(all_x, descriptors[next_i], h=h, batch_size=DEFAULT_BATCH)
        per_k = np.minimum.reduceat(all_kernels, offsets[:-1])
        scores = -np.log(per_k) + ents_arr
        alive_idx = np.flatnonzero(alive)
        rel_sel = int(scores[alive_idx].argmax())
        next_i = int(alive_idx[rel_sel])
        alive[next_i] = False
        compressed.append(next_i)
    return compressed


def select_shard(payload: tuple[np.ndarray, int]) -> np.ndarray:
    from quests.entropy import kernel_sum
    import numba
    numba.set_num_threads(1)
    from quests.descriptor import get_descriptors
    from quests.entropy import perfect_entropy

    indices, quota = payload
    descriptors = []
    entropies = np.empty(len(indices), dtype=np.float64)
    with open(_XYZ, "rb") as stream:
        for position, frame in enumerate(indices):
            stream.seek(int(_OFFSETS[frame]))
            atoms = _parse_fast_extxyz_bytes(stream.read(int(_LENGTHS[frame])))
            desc = get_descriptors(
                [atoms], k=int(_CFG["k_neighbors"]), cutoff=float(_CFG["cutoff"])
            )
            descriptors.append(desc)
            entropies[position] = float(
                perfect_entropy(desc, h=float(_CFG["bandwidth"]), batch_size=int(_CFG["batch_size"]))
            )
    if os.getenv('QUESTS_CACHE') and not _CFG.get('pilot'):
        if not hasattr(select_shard,'cache'):
            cache=Path(os.environ['QUESTS_CACHE'])
            select_shard.cache=np.memmap(cache/'pool.f32',mode='r+',dtype='f4',shape=(46572946,63))
            select_shard.off=np.load(cache/'offsets.npy')
        for i,desc in zip(indices,descriptors):
            a,b=select_shard.off[i:i+2]
            select_shard.cache[a:b]=desc
    order = exact_official_msc(
        descriptors,
        entropies,
        size=int(quota),
        h=float(_CFG["bandwidth"]),
    )
    return np.asarray(indices[np.asarray(order, dtype=np.int64)], dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="params.json")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument('--pilot',action='store_true')
    args = parser.parse_args()

    cfg = json.loads((HERE / args.config).read_text(encoding="utf-8"))
    pool = resolve(cfg["pool_xyz"])
    output_path = resolve(cfg["output"])
    print(json.dumps({
        "pool": str(pool.relative_to(HERE.parent.parent)),
        "output": str(output_path.relative_to(HERE.parent)),
        "k": cfg["k"],
        "n_shards": cfg["n_shards"],
        "seed": cfg["seed"],
        "k_neighbors": cfg["k_neighbors"],
        "cutoff": cfg["cutoff"],
        "bandwidth": cfg["bandwidth"],
    }, ensure_ascii=False, indent=2))
    if args.dry_run:
        return

    meta=HERE.parent/'data'
    lengths=np.load(meta/'index_and_split.npz')['xyz_len'][np.load(meta/'f20_split_index.npz')['pool_global_idx']]
    pool=Path(os.environ.get("QUESTS_POOL",pool))
    offsets=np.cumsum(lengths,dtype=np.int64)-lengths
    assert lengths.sum()==pool.stat().st_size
    if args.pilot:
        cfg['cores']=1
        cfg['pilot']=True
    elif os.getenv('QUESTS_CACHE') or os.getenv('QUESTS_POOL'):
        os.environ.setdefault('QUESTS_CACHE',str(pool.parent/'quest_work'))
        cache=Path(os.environ['QUESTS_CACHE'])
        cache.mkdir(exist_ok=True,parents=True)
        nat=np.load(meta/'index_and_split.npz')['nat'][np.load(meta/'f20_split_index.npz')['pool_global_idx']]
        np.save(cache/'offsets.npy',np.r_[0,np.cumsum(nat,dtype='i8')])
        if not (cache/'pool.f32').exists():
            if any((output_path.parent/'shards').glob('*.npy')): raise ValueError('New descriptor cache needs a fresh shard directory')
            with (cache/'pool.f32').open('wb') as f: f.truncate(46572946*63*4)
    else:
        cache=None
    if len(offsets) != int(cfg["pool_frames"]):
        raise RuntimeError(f"Expected {cfg['pool_frames']} frames, found {len(offsets)}")
    permutation = np.random.default_rng(int(cfg["seed"])).permutation(len(offsets))
    shards = np.array_split(permutation, int(cfg["n_shards"]))
    quotas = quotas_for(np.asarray([len(shard) for shard in shards]), int(cfg["k"]))
    payloads = [(shard.astype(np.int64), int(quota)) for shard, quota in zip(shards, quotas)]
    if args.pilot:
        init_worker(str(pool),offsets,lengths,cfg)
        i=int(os.getenv('PILOT_SHARD','0'))
        actual=np.sort(select_shard(payloads[i]))
        expected=np.intersect1d(shards[i],np.load(HERE.parents[1]/'data/selected_indices/quests.npy'))
        print('shard',i,len(actual),len(expected),len(np.intersect1d(actual,expected)))
        np.testing.assert_array_equal(actual,expected)
        return
    descriptor_cache=cache
    cache=output_path.parent/'shards'
    cache.mkdir(parents=True,exist_ok=True)
    todo=[]
    for i,(_,n) in enumerate(payloads):
        part=cache/f'{i}.npy'
        if not part.exists() or len(np.load(part))<n: todo.append(i)

    with ProcessPoolExecutor(
        max_workers=int(cfg["cores"]),
        initializer=init_worker,
        initargs=(str(pool), offsets, lengths, cfg),
    ) as executor:
        for done, values in enumerate(executor.map(select_shard, [payloads[i] for i in todo]), 1):
            part=todo[done-1]
            np.save(cache/'current.npy',values)
            (cache/'current.npy').replace(cache/f'{part}.npy')
            if done % 10 == 0 or done == len(payloads):
                print(f"shards {done}/{len(payloads)}")
    picked=[np.load(cache/f'{i}.npy')[:n] for i,(_,n) in enumerate(payloads)]
    for x,(shard,n) in zip(picked,payloads):
        assert len(x)==n and np.isin(x,shard).all()
    selected = np.sort(np.concatenate(picked).astype(np.int64))
    if len(selected) != int(cfg["k"]) or len(np.unique(selected)) != int(cfg["k"]):
        raise RuntimeError("QUESTS selection did not produce the requested unique budget")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, selected)
    if descriptor_cache: (descriptor_cache/'complete').write_text('1496575')
    print(f"saved {len(selected)} indices -> {output_path.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()

