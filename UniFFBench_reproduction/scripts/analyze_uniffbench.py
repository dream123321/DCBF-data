#!/usr/bin/env python3
"""Exact NCS 2026 UniFFBench aggregation script matching Part 1 (analyze_uniffbench_esl.py) 100%."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
import numpy as np


def analyze_md_subset(runs_root: Path, out_dir: Path, ds_name: str, official_denom: int):
    run_dir = runs_root / ds_name
    rfiles = sorted(run_dir.glob("*/result.json"))
    rows = [json.load(open(f, encoding="utf-8")) for f in rfiles]

    total_files = len(rows)
    unsup = [r for r in rows if r.get("status") == "unsupported_element"]
    supported = [r for r in rows if r.get("status") != "unsupported_element"]
    comp50 = [r for r in supported if r.get("completed_50ps")]
    reasons = Counter(r.get("stop_reason", r.get("status", "?")) for r in rows)

    def eval_thr(thr: float | None, window_key: str = "avg_50ps"):
        if thr is None:
            passed = [r for r in comp50 if math.isfinite(r[window_key]["max_ape"])]
        else:
            passed = [
                r for r in comp50
                if math.isfinite(r[window_key]["max_ape"]) and r[window_key]["max_ape"] <= thr
            ]
        d_apes = [r[window_key]["ape_density"] for r in passed]
        l_apes = [r[window_key][k] for r in passed for k in ("ape_a", "ape_b", "ape_c")]
        return {
            "n_passed": len(passed),
            "rate_supported_pct": (len(passed) / len(supported) * 100.0) if supported else 0.0,
            "rate_official_denom_pct": (len(passed) / official_denom * 100.0) if official_denom else 0.0,
            "rate_total_files_pct": (len(passed) / total_files * 100.0) if total_files else 0.0,
            "density_mape_pct": float(np.mean(d_apes)) if d_apes else float("nan"),
            "density_median_ape_pct": float(np.median(d_apes)) if d_apes else float("nan"),
            "lattice_mape_pct": float(np.mean(l_apes)) if l_apes else float("nan"),
            "lattice_median_ape_pct": float(np.median(l_apes)) if l_apes else float("nan"),
        }

    thresholds = {
        "unfiltered": eval_thr(None, "avg_50ps"),
        "le_50pct": eval_thr(50.0, "avg_50ps"),
        "le_100pct": eval_thr(100.0, "avg_50ps"),
        "le_150pct": eval_thr(150.0, "avg_50ps"),
        "le_250pct": eval_thr(250.0, "avg_50ps"),
        "le_500pct": eval_thr(500.0, "avg_50ps"),
        "le_100pct_15_50ps": eval_thr(100.0, "avg_15_50ps"),
    }

    over100_after_50ps = [
        {
            "system": r["system"],
            "ape_density": r["avg_50ps"]["ape_density"],
            "ape_lattice": r["avg_50ps"]["ape_lattice_mean"],
            "max_ape": r["avg_50ps"]["max_ape"],
        }
        for r in comp50
        if not (math.isfinite(r["avg_50ps"]["max_ape"]) and r["avg_50ps"]["max_ape"] <= 100.0)
    ]

    csv_path = out_dir / f"{ds_name}_per_structure.csv"
    cols = [
        "system", "formula_super", "n_atoms_unit", "n_atoms_super", "temperature_K", "pressure_bar",
        "status", "stop_reason", "steps_done", "completed_50ps", "ncs_passed_100pct",
        "exp_density", "sim_density_50ps", "ape_density_50ps", "ape_a_50ps", "ape_b_50ps", "ape_c_50ps",
        "ape_lattice_50ps", "ape_density_15_50ps", "ape_lattice_15_50ps",
        "final_signed_density_err_pct", "final_abs_density_err_pct", "ms_per_step", "wall_s",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            a50 = r.get("avg_50ps", {})
            aeq = r.get("avg_15_50ps", {})
            w.writerow({
                "system": r.get("system"),
                "formula_super": r.get("formula_super"),
                "n_atoms_unit": r.get("n_atoms_unit"),
                "n_atoms_super": r.get("n_atoms_super"),
                "temperature_K": r.get("temperature_K"),
                "pressure_bar": r.get("pressure_bar"),
                "status": r.get("status"),
                "stop_reason": r.get("stop_reason"),
                "steps_done": r.get("steps_done"),
                "completed_50ps": r.get("completed_50ps"),
                "ncs_passed_100pct": r.get("ncs_passed_100pct"),
                "exp_density": r.get("exp_density"),
                "sim_density_50ps": a50.get("sim_density"),
                "ape_density_50ps": a50.get("ape_density"),
                "ape_a_50ps": a50.get("ape_a"),
                "ape_b_50ps": a50.get("ape_b"),
                "ape_c_50ps": a50.get("ape_c"),
                "ape_lattice_50ps": a50.get("ape_lattice_mean"),
                "ape_density_15_50ps": aeq.get("ape_density"),
                "ape_lattice_15_50ps": aeq.get("ape_lattice_mean"),
                "final_signed_density_err_pct": r.get("final_signed_density_err_pct"),
                "final_abs_density_err_pct": r.get("final_abs_density_err_pct"),
                "ms_per_step": r.get("ms_per_step"),
                "wall_s": r.get("wall_s"),
            })

    fig4a = None
    if ds_name == "MinX-Eq" and len(comp50) > 0:
        n_frames = 5001
        abs_counts = np.zeros((4, n_frames), dtype=np.int32)
        signed_counts = np.zeros((4, n_frames), dtype=np.int32)
        signed_neg_lost = np.zeros(n_frames, dtype=np.int32)
        n_traj_used = 0
        for r in comp50:
            npz_p = run_dir / r["system"] / "thermo.npz"
            if not npz_p.exists():
                continue
            th = np.load(npz_p)["thermo"]
            if len(th) != n_frames:
                continue
            rho = th[:, 3]
            rho0 = rho[0]
            if not (math.isfinite(rho0) and rho0 > 0 and np.all(np.isfinite(rho))):
                continue
            n_traj_used += 1
            err_abs = np.abs((rho - rho0) / rho0) * 100.0
            err_sgn = ((rho0 - rho) / rho0) * 100.0

            b_abs = np.digitize(err_abs, [0.0, 2.0, 5.0, 10.0])
            for bi in range(4):
                abs_counts[bi] += (b_abs == bi + 1)

            b_sgn = np.digitize(err_sgn, [0.0, 2.0, 5.0, 10.0])
            signed_neg_lost += (b_sgn == 0)
            for bi in range(4):
                signed_counts[bi] += (b_sgn == bi + 1)

        np.savez_compressed(
            out_dir / "MinX-Eq_fig4a_evolution.npz",
            time_ps=np.arange(n_frames, dtype=np.float64) * 0.01,
            abs_counts=abs_counts,
            signed_counts=signed_counts,
            signed_neg_lost=signed_neg_lost,
            n_traj_used=n_traj_used,
        )
        passed100 = [r for r in comp50 if r.get("ncs_passed_100pct")]

        def avg_bins(sub):
            vals = np.array([r["avg_50ps"]["ape_density"] for r in sub])
            return [int(np.sum((vals >= lo) & (vals < hi))) for lo, hi in [(0, 2), (2, 5), (5, 10), (10, np.inf)]]

        fig4a = {
            "n_traj_used": n_traj_used,
            "final_50ps_abs_bins": [int(abs_counts[i, -1]) for i in range(4)],
            "final_50ps_abs_sum": int(abs_counts[:, -1].sum()),
            "final_50ps_signed_official_bins": [int(signed_counts[i, -1]) for i in range(4)],
            "final_50ps_signed_neg_compressed": int(signed_neg_lost[-1]),
            "traj_avg_abs_bins_comp50": avg_bins(comp50),
            "traj_avg_abs_bins_ncs100": avg_bins(passed100),
        }

    ms_list = [r["ms_per_step"] for r in comp50 if math.isfinite(r.get("ms_per_step", float("nan")))]
    wall_list = [r["wall_s"] for r in comp50 if math.isfinite(r.get("wall_s", float("nan")))]

    return {
        "dataset": ds_name,
        "total_files": total_files,
        "official_denom": official_denom,
        "n_supported_84ele": len(supported),
        "n_unsupported": len(unsup),
        "unsupported_systems": [{"system": r["system"], "elements": r.get("unsupported_elements")} for r in unsup],
        "n_completed_50ps": len(comp50),
        "completed_50ps_rate_supported_pct": len(comp50) / len(supported) * 100.0 if supported else 0.0,
        "stop_reasons": dict(reasons),
        "over100_after_50ps": over100_after_50ps,
        "thresholds": thresholds,
        "fig4a": fig4a,
        "speed_median_ms_per_step": float(np.median(ms_list)) if ms_list else float("nan"),
        "speed_mean_ms_per_step": float(np.mean(ms_list)) if ms_list else float("nan"),
        "wall_median_s": float(np.median(wall_list)) if wall_list else float("nan"),
    }


def analyze_em(runs_root: Path, out_dir: Path):
    em_dir = runs_root / "MinX-EM"
    em_rows = [json.load(open(f, encoding="utf-8")) for f in sorted(em_dir.glob("*/result.json"))]
    em_comp = [r for r in em_rows if r.get("status") == "completed"]
    em_born = [r for r in em_comp if r.get("moduli", {}).get("born_stable")]

    cols = [
        "em_id", "system", "formula_unit", "n_atoms_super", "status",
        "C11_GPa", "C12_GPa", "C13_GPa", "C44_GPa", "C66_GPa",
        "K_vrh_GPa", "G_vrh_GPa", "E_vrh_GPa", "born_stable", "wall_s",
    ]
    out_csv = out_dir / "MinX-EM_per_structure.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in sorted(em_rows, key=lambda x: x.get("em_id", "")):
            m = r.get("moduli", {})
            w.writerow({
                "em_id": r.get("em_id"),
                "system": r.get("system"),
                "formula_unit": r.get("formula_unit"),
                "n_atoms_super": r.get("n_atoms_super"),
                "status": r.get("status"),
                "C11_GPa": r.get("C11_GPa"),
                "C12_GPa": r.get("C12_GPa"),
                "C13_GPa": r.get("C13_GPa"),
                "C44_GPa": r.get("C44_GPa"),
                "C66_GPa": r.get("C66_GPa"),
                "K_vrh_GPa": m.get("K_vrh_GPa"),
                "G_vrh_GPa": m.get("G_vrh_GPa"),
                "E_vrh_GPa": m.get("E_vrh_GPa"),
                "born_stable": m.get("born_stable"),
                "wall_s": r.get("wall_s"),
            })

    return {
        "total_files": len(em_rows),
        "n_completed": len(em_comp),
        "n_unsupported": len(em_rows) - len(em_comp),
        "n_born_stable": len(em_born),
        "born_stable_pct": len(em_born) / len(em_comp) * 100.0 if em_comp else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--model-sha256", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eq = analyze_md_subset(args.runs_root, args.out_dir, "MinX-Eq", 1342)
    htp = analyze_md_subset(args.runs_root, args.out_dir, "MinX-HTP", 70)
    pocc = analyze_md_subset(args.runs_root, args.out_dir, "MinX-POcc", 52)
    em = analyze_em(args.runs_root, args.out_dir)

    n_pass_tot = (
        eq["thresholds"]["le_100pct"]["n_passed"]
        + htp["thresholds"]["le_100pct"]["n_passed"]
        + pocc["thresholds"]["le_100pct"]["n_passed"]
    )
    n_sup_tot = eq["n_supported_84ele"] + htp["n_supported_84ele"] + pocc["n_supported_84ele"]
    n_off_tot = 1342 + 70 + 52

    summary = {
        "model": args.model_name,
        "model_sha256": args.model_sha256,
        "protocol": {
            "max_atoms": 200,
            "minimize": "FIRE(fmax=0.05, steps=1000)",
            "md": "NPTBerendsen(dt=1.0fs, steps=50000, compressibility=4.57e-5/bar)",
            "melt_trip": "10 consecutive steps > max(3000K, 2*T_target) or 10x jump + per-step cell/density blowup guard",
            "sampling": "equal-step 5,001 frames (0..50 ps, every 10 fs)",
        },
        "global_eq9": {
            "n_passed": n_pass_tot,
            "n_supported_84ele": n_sup_tot,
            "rate_supported_pct": (n_pass_tot / n_sup_tot * 100.0) if n_sup_tot else 0.0,
            "n_official_denom": n_off_tot,
            "rate_official_denom_pct": n_pass_tot / n_off_tot * 100.0,
        },
        "MinX-Eq": eq,
        "MinX-HTP": htp,
        "MinX-POcc": pocc,
        "MinX-EM": em,
    }
    out_json = args.out_dir / f"uniffbench_{args.tag}_ncs2026_summary.json"
    with out_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
