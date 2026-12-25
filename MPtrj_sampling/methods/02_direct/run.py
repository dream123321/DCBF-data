#!/usr/bin/env python3
"""Official M3GNet-DIRECT pipeline (MAML sampling with paper parameters)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def resolve(value: str) -> Path:
    return Path(os.path.normpath(HERE / value))


def exact_grouped_select_k_from_clusters(
    X_pca: np.ndarray,
    labels: np.ndarray,
    label_centers: dict[int, np.ndarray],
    k: int,
) -> np.ndarray:
    """
    O(N log N) pre-grouped execution of `maml.sampling.stratified_sampling.SelectKFromClusters(
    k=k, allow_duplicate=False, selection_criteria='center')`.
    Bit-for-bit identical to `SelectKFromClusters.transform`.
    """
    order = np.argsort(labels, kind="mergesort")
    sorted_labels = labels[order]
    uniq_labels, starts, counts = np.unique(sorted_labels, return_index=True, return_counts=True)

    selected_indexes = []
    for lbl, st, n_same in zip(uniq_labels, starts, counts):
        indexes_same_label = order[st : st + n_same]  # ascending because mergesort is stable
        features_same_label = X_pca[indexes_same_label]
        center_same_label = label_centers[int(lbl)]
        distance_to_center = np.linalg.norm(features_same_label - center_same_label, axis=1).reshape(n_same)
        select_k_indexes = np.array([int(i) for i in np.linspace(0, n_same - 1, k)])
        selected_indexes.append(
            indexes_same_label[np.argpartition(distance_to_center, select_k_indexes)[select_k_indexes]]
        )
    return np.sort(np.unique(np.concatenate(selected_indexes).astype(np.int64)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="params.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = json.loads((HERE / args.config).read_text(encoding="utf-8"))
    features_path = resolve(cfg["features_npy"])
    split_path = resolve(cfg["split_npz"])
    output_path = resolve(cfg["output"])
    print(json.dumps({
        "features": str(features_path.relative_to(HERE.parent)),
        "split": str(split_path.relative_to(HERE.parent)),
        "output": str(output_path.relative_to(HERE.parent)),
        "k": cfg["k"],
        "birch_threshold_init": cfg["birch_threshold_init"],
        "pca_weighting_pcs": cfg["pca_weighting_pcs"],
    }, ensure_ascii=False, indent=2))
    if args.dry_run:
        return

    from maml.sampling.clustering import BirchClustering
    from maml.sampling.pca import PrincipalComponentAnalysis
    from maml.sampling.stratified_sampling import SelectKFromClusters
    from sklearn.preprocessing import StandardScaler

    features = np.load(features_path, mmap_mode="r")
    mask = np.load(split_path)[cfg["mask_key"]].astype(bool)
    matrix = np.asarray(features[mask], dtype=np.float64)
    if cfg["standardize"]:
        matrix = StandardScaler().fit_transform(matrix)
    pca = PrincipalComponentAnalysis(weighting_PCs=bool(cfg["pca_weighting_pcs"]))
    embedded = np.ascontiguousarray(pca.fit(matrix).transform(matrix), dtype=np.float64)
    from sklearn.cluster import Birch
    from fastcluster import linkage_vector
    from maml.sampling.clustering import _cut_ward_tree
    if os.getenv('DIRECT_PAPER_TREE')=='1':
        tree=np.load(HERE.parent/'data/birch_t0p032_ward_f20_cache.npz')
        centers,nearest,children=(tree[k] for k in ('sub_centers','nearest_sub','children'))
        assert float(tree['threshold_used'])==cfg['birch_threshold_init'] and len(centers)==440724
        output_path=output_path.with_name('paper_tree.npy')
        print('Paper tree: mean feature distance',np.abs(embedded[:5000]-centers[nearest[:5000]]).mean(axis=0))
    else:
        b = Birch(n_clusters=None, threshold=cfg['birch_threshold_init'], compute_labels=False).fit(embedded)
        centers = np.asarray(b.subcluster_centers_, dtype=np.float64)
        print('BIRCH centers', len(centers), flush=True)
        nearest = b.predict(embedded)
        children = linkage_vector(centers, method='ward')[:,:2].astype(np.intp)
    labels = _cut_ward_tree(children, cfg['k'], len(centers))
    selected = exact_grouped_select_k_from_clusters(embedded, labels[nearest], dict(zip(labels,centers)), 1)
    if len(selected) != int(cfg["k"]):
        raise RuntimeError(f"Expected {cfg['k']} frames, obtained {len(selected)}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, selected)
    print(f"saved {len(selected)} indices -> {output_path.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()

