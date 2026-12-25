#!/usr/bin/env python3
"""Recompute the six-framework score for six methods and the single-seed Random baseline."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
METHODS = ["DCBF", "QUESTS", "CALM", "DIRECT", "MaxVol", "FPS", "Random"]
INPUT_NAMES = ["DCBF 12-23", "QUESTS", "CALM", "DIRECT", "MaxVol", "M3GNet-FPS", "Random"]
FRAMEWORKS = ["DCBF", "QUESTS", "CALM", "DIRECT", "MaxVol", "FPS"]
GROUPS = [[0], [1, 2], [3, 4], [5], [6, 7], [8, 9]]
SIGNS = np.array([1, 1, -1, 1, -1, 1, 1, -1, -1, -1], dtype=float)


def average_rank(values):
    return np.array([
        1 + np.sum(values > v + 1e-12)
        + 0.5 * (np.sum(np.abs(values - v) <= 1e-12) - 1)
        for v in values
    ])


def compute(measured=None):
    global RESULTS
    raw = pd.read_csv(DATA / "raw_metrics.csv",nrows=0 if measured else None)
    if measured:
        RESULTS=measured.resolve().parent
        metrics=pd.read_csv(measured,index_col=0,float_precision='round_trip')
        if list(metrics.columns)!=list(raw.columns[1:]) or list(metrics.index)!=METHODS:
            raise ValueError('Expected six methods followed by Random seed 20262003 and ten named metrics')
        raw=metrics.iloc[:6].reset_index(names='method')
        seeds=metrics.iloc[6:]
    else:
        seeds=pd.read_csv(DATA/'random_metrics_per_seed.csv',index_col=0,float_precision='round_trip')
    if not np.isfinite(seeds.values).all(): raise ValueError('Invalid Random metrics')
    if len(seeds)!=1 or (not measured and seeds.index.tolist()!=[20262003]):
        raise ValueError('Expected a single Random selection, seed 20262003')
    random=seeds.reset_index(drop=True)
    random.insert(0,'method','Random')
    raw = pd.concat([raw, random], ignore_index=True)
    raw["method"] = raw["method"].replace(
        {"DCBF 12-23": "DCBF", "M3GNet-FPS": "FPS"}
    )
    raw = raw.set_index("method")
    if list(raw.index) != METHODS:
        raise ValueError(f"Unexpected method order: {list(raw.index)}")
    if raw.shape[1] != 10 or not np.isfinite(raw.to_numpy()).all():
        raise ValueError("raw_metrics.csv must contain ten finite metrics per method")
    oriented = raw.to_numpy(dtype=float) * SIGNS
    span = np.ptp(oriented, axis=0)
    constant_metrics = raw.columns[span <= 0].tolist()
    normalized = np.empty_like(oriented)
    varying = span > 0
    normalized[:, varying] = (
        (oriented[:, varying] - oriented[:, varying].min(axis=0))
        / span[varying]
    )
    normalized[:, ~varying] = 0.5
    framework_scores = np.column_stack([
        normalized[:, group].mean(axis=1) for group in GROUPS
    ])
    score = framework_scores.mean(axis=1)
    ranks = average_rank(score)
    metric_ranks = np.column_stack([average_rank(normalized[:, j])
                                    for j in range(normalized.shape[1])])
    borda = np.column_stack([
        metric_ranks[:, group].mean(axis=1) for group in GROUPS
    ]).mean(axis=1)
    borda_rank = average_rank(-borda)
    order = np.argsort(-score, kind="stable")
    ranked_names = [METHODS[i] for i in order]
    normalized_df = pd.DataFrame(normalized, index=METHODS,
                                  columns=raw.columns)
    framework_df = pd.DataFrame(framework_scores, index=METHODS,
                                columns=FRAMEWORKS)
    ranking = framework_df.copy()
    ranking.insert(0, "score_6", score)
    ranking.insert(0, "rank_6", ranks)
    ranking["mean_rank"] = borda
    ranking["borda_rank"] = borda_rank
    raw_out = raw.copy()
    raw_out.index = METHODS
    RESULTS.mkdir(parents=True, exist_ok=True)
    raw_out.loc[ranked_names].to_csv(RESULTS / "raw_metrics.csv",
                                     encoding="utf-8-sig")
    normalized_df.loc[ranked_names].to_csv(RESULTS / "normalized.csv",
                                           encoding="utf-8-sig")
    framework_df.loc[ranked_names].to_csv(RESULTS / "framework_scores.csv",
                                          encoding="utf-8-sig")
    ranking.loc[ranked_names].to_csv(RESULTS / "ranking.csv",
                                     encoding="utf-8-sig")
    summary = {
        "methods": METHODS,
        "frames_per_method": 206019,
        "pool_frames": 1496575,
        "force_cutoff_eV_per_A": 20.0,
        "frameworks": FRAMEWORKS,
        "metric_directions": ["higher", "higher", "lower", "higher",
                              "lower", "higher", "higher", "lower",
                              "lower", "lower"],
        "constant_metrics_neutral_score": constant_metrics,
        "random_seeds": [20262003],
        "ranking": ranked_names,
        "score": {name: float(score[i]) for i, name in enumerate(METHODS)},
    }
    (RESULTS / "score_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(ranking.loc[ranked_names, ["score_6", *FRAMEWORKS]]
          .round(6).to_string())
    return ranking.loc[ranked_names]


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--measured",type=Path)
    compute(parser.parse_args().measured)
