#!/usr/bin/env python3
"""Recompute the 20 static + UniFFBench metrics and Borda/MinMax rankings."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
STATIC_COLS = ["E", "Er", "F", "Fr", "S6", "S6r"]
DYN_GROUPS = [
    ["pass_Eq", "pass_HTP", "pass_POcc", "pass_total"],
    [f"{s}_{v}" for s in ("Eq", "HTP", "POcc") for v in ("density", "lattice")],
    ["rho_bin", "RDF50", "RDF100"],
    ["Born"],
]
GROUP_NAMES = ["G0_static", "G1_MD_pass", "G2_MD_err", "G3_fine_struct", "G4_elastic"]


def load_metrics() -> pd.DataFrame:
    manifest = json.loads((ROOT / "data/models_manifest.json").read_text(encoding="utf-8"))
    rdf_models = json.loads((ROOT / "data/rdf/rdf_moesm7rel_summary.json").read_text(encoding="utf-8"))["models"]
    rows = []
    for m in manifest["models"]:
        mid = m["id"]
        st = json.loads((ROOT / m["static_summary"]).read_text(encoding="utf-8"))["checkpoints"]["accepted_2000"]
        assert st["sha256"] == m["sha256"], mid
        ub = json.loads((ROOT / m["uniffbench_dir"] / "summary.json").read_text(encoding="utf-8"))
        assert ub["model_sha256"] == m["sha256"], mid
        row = {
            "id": mid,
            "run": m["label"],
            "method": m["method"],
            "frames": m["frames"],
            "zbl_enabled": m["zbl_enabled"],
            "sha256": m["sha256"],
        }
        th = st["subsets"]["test_heldout"]
        for key, col in (
            ("E", "e_mae_new"),
            ("Er", "e_rmse_new"),
            ("F", "f_mae_orig"),
            ("Fr", "f_rmse_orig_comp"),
            ("S6", "s_mae_voigt6_gpa"),
            ("S6r", "s_rmse_voigt6_gpa"),
            ("S", "s_mae_orig_gpa"),
            ("Sr", "s_rmse_orig_gpa"),
        ):
            row[key] = float(th[col])
        for sub, expected_n in (("Eq", 1339), ("HTP", 68), ("POcc", 52)):
            x = ub[f"MinX-{sub}"]
            assert x["n_supported_84ele"] == expected_n, (mid, sub)
            t = x["thresholds"]["le_100pct"]
            row[f"pass_{sub}"] = int(t["n_passed"])
            row[f"{sub}_density"] = float(t["density_mape_pct"])
            row[f"{sub}_lattice"] = float(t["lattice_mape_pct"])
        row["pass_total"] = int(ub["global_eq9"]["n_passed"])
        assert row["pass_total"] == row["pass_Eq"] + row["pass_HTP"] + row["pass_POcc"]
        row["MD"] = 100.0 * row["pass_total"] / 1459.0
        row["rho_bin"] = int(ub["MinX-Eq"]["fig4a"]["final_50ps_signed_official_bins"][0])
        bins = rdf_models[mid]["MinX-Eq"]["moesm7_t50_bins"]
        row["RDF50"] = int(bins[0])
        row["RDF100"] = int(sum(bins[:2]))
        em = pd.read_csv(ROOT / m["uniffbench_dir"] / "MinX-EM_per_structure.csv")
        em = em[(~em["em_id"].isin([1000017, 1000234, 1000299, 1000300])) & (em["status"] != "unsupported_element")]
        assert len(em) == 96, (mid, len(em))
        row["Born"] = int(em["born_stable"].astype(str).isin(["True", "1", "1.0"]).sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("run")


def score(mat: pd.DataFrame, kind: str = "Borda") -> pd.DataFrame:
    out = pd.DataFrame(index=mat.index)
    for g, (gname, cols) in enumerate(zip(GROUP_NAMES, [STATIC_COLS] + DYN_GROUPS)):
        y = mat[cols].astype(float).copy()
        if g in (0, 2):
            y = -y
        if kind == "Borda":
            z = y.rank(ascending=False, method="average")
        else:
            span = y.max() - y.min()
            z = ((y - y.min()) / span.replace(0, np.nan)).fillna(0.5)
        out[gname] = z.mean(axis=1)
    out["static"] = out["G0_static"]
    out["UniFFBench"] = out[GROUP_NAMES[1:]].mean(axis=1)
    out["overall"] = 0.5 * (out["static"] + out["UniFFBench"])
    out["rank"] = out["overall"].round(10).rank(ascending=(kind == "Borda"), method="average")
    return out


def build_ranking(mat: pd.DataFrame) -> pd.DataFrame:
    b = score(mat, "Borda")
    mm = score(mat, "MinMax")
    res = pd.DataFrame(index=mat.index)
    res["rank"] = b["rank"]
    res["Borda"] = b["overall"]
    res["static_rank"] = b["static"].round(10).rank(ascending=True, method="average")
    res["UniFFBench_rank"] = b["UniFFBench"].round(10).rank(ascending=True, method="average")
    res["MinMax"] = mm["overall"]
    res["MinMax_rank"] = mm["rank"]
    for gname in GROUP_NAMES:
        res[gname] = b[gname]
    res = res.join(mat).sort_values(["rank", "Borda"], ascending=[True, True])
    return res


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics()
    metrics.to_csv(RESULTS / "metrics_20.csv", encoding="utf-8-sig")

    r8 = build_ranking(metrics)
    r8.to_csv(RESULTS / "ranking_8models.csv", encoding="utf-8-sig")

    r7 = build_ranking(metrics[metrics["method"] != "Full"])
    r7.to_csv(RESULTS / "ranking_7subset_models.csv", encoding="utf-8-sig")

    summary = {
        "weights": {"G0_static": 0.5, "G1_MD_pass": 0.125, "G2_MD_err": 0.125, "G3_fine_struct": 0.125, "G4_elastic": 0.125},
        "ranking_8models": r8.index.tolist(),
        "borda_8models": {k: float(v) for k, v in r8["Borda"].items()},
        "ranking_7subset_models": r7.index.tolist(),
        "borda_7subset_models": {k: float(v) for k, v in r7["Borda"].items()},
    }
    (RESULTS / "ranking_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    cols = ["rank", "Borda", "static_rank", "UniFFBench_rank", "MinMax_rank", "E", "F", "MD", "rho_bin", "RDF50", "Born"]
    print("=== 8 models (7 subset + Full) ===")
    print(r8[cols].round(4).to_string())
    print("\n=== 7 subset models (206,019 frames, ZBL) ===")
    print(r7[cols].round(4).to_string())


if __name__ == "__main__":
    main()
