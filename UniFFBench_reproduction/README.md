# UniFFBench & Held-Out Static Evaluation Archive

This standalone repository archives the **UniFFBench** (MinX-Eq, MinX-HTP, MinX-POcc, MinX-EM) and held-out F20 static test evaluations for the seven 206,019-frame ZBL-enabled SUS²-SH potentials plus the full 1,496,575-frame `Full.sus2` reference (trained without ZBL).

Every `.sus2` model, static evaluation JSON, UniFFBench summary JSON, per-structure CSV, evolution NPZ, and RDF artifact is cross-checked by SHA-256 against the exact evaluated checkpoint.

## Quick reproduction (no external data required)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run_quick.sh
```

This command verifies all 8 models and archived outputs (`scripts/verify.py`), recomputes the 20 static + UniFFBench metrics and Borda/Min–max rankings (`scripts/rank.py`), and generates the ranking figure (`scripts/plot.py`) under `results/`.

## Models included (`models/`)

| Model file | Training subset | Frames | ZBL | MPI ranks | Step milestone | SHA-256 prefix |
|---|---|---:|---|---:|---:|---|
| `DCBF.sus2` | DCBF 12-23 | 206,019 | yes | 800 | 2000 | `7d54d650a094` |
| `DIRECT.sus2` | DIRECT | 206,019 | yes | 400 | 2000 | `cb807ff116f4` |
| `Full.sus2` | Full F20 pool | 1,496,575 | **no** | 336 | 2000 | `0fad82463b79` |
| `CALM.sus2` | CALM | 206,019 | yes | 400 | 2000 | `2054cba309bc` |
| `FPS.sus2` | M3GNet-FPS | 206,019 | yes | 400 | 2000 | `5420ad828d4a` |
| `Random.sus2` | Random | 206,019 | yes | 400 | 2000 | `9138089b8d70` |
| `QUESTS.sus2` | QUESTS | 206,019 | yes | 600 | 2000 | `c7243521490b` |
| `MaxVol.sus2` | MaxVol | 206,019 | yes | 400 | 2000 | `920c26a796d4` |

> **Important:** `Full.sus2` is the full 1,496,575-frame pool trained without ZBL (`accepted_2000.sus2` from the 3,000-step `mlp-sus2-fast` run). It is included as a separate reference alongside the seven matched 206,019-frame ZBL subset models. `Random.sus2` uses the Random training subset (`20262011`), distinct from the `20262003` draw used in the separate six-framework selection figure.

## Evaluation protocol (20 metrics, 5 groups)

Average-rank Borda scoring weights the five groups as **50% static + 12.5% × 4 UniFFBench groups**:

- **G0 Static (50%)**: Held-out F20 test set (77,916 frames, 2,393,583 atoms): `E`, `Er` (meV/atom), `F`, `Fr` (meV/Å), `S6`, `S6r` (Voigt-6 GPa). Lower is better.
- **G1 MD pass counts (12.5%)**: `pass_Eq` (/1,339), `pass_HTP` (/68), `pass_POcc` (/52), `pass_total` (/1,459), requiring 50 ps completion and MAPE ≤ 100% on density and lattice constants. Higher is better.
- **G2 MD structural errors (12.5%)**: Mean density and lattice MAPE (%) across passed structures in `MinX-Eq`, `MinX-HTP`, and `MinX-POcc`. Lower is better.
- **G3 Fine structure preservation (12.5%)**: `rho_bin` (Eq structures with 50 ps signed density drop in `[0, 2%)`), `RDF50` and `RDF100` (last-1 ps RDF relative squared error `< 50%` and `< 100%` under the `moesm7_relaxed` protocol). Higher is better.
- **G4 Elasticity (12.5%)**: `Born` stability count out of 96 supported unique `MinX-EM` records (excluding unsupported elements and duplicate IDs `1000017`, `1000234`, `1000299`, `1000300`). Higher is better.

## Re-running raw MD / EM evaluations (external inputs required)

Raw UniFFBench mineral input structures (`inputs/MinX-{Eq,HTP,POcc,EM}`) and the `mlp-sus2` runtime environment (with ASE / SciPy bindings) are external and not bundled here. Once supplied, run a single model with:

```bash
export UNIFF_ROOT=/path/to/uniffbench_workspace
export MODEL_TAG=DCBF
export WORKERS=56
export SUS2_ENV_SCRIPT=/path/to/sus2/env.sh   # optional
bash scripts/run_model_uniffbench.sh
```

The underlying argparse scripts are:
- `scripts/run_uniff_md_safe.py` (50 ps NPT/NVT MD with safe worker isolation)
- `scripts/run_uniff_em.py` (MinX-EM elastic tensor and Born stability)
- `scripts/analyze_uniffbench.py` (Aggregates MD/EM outputs into per-structure CSVs and summary JSON)
- `scripts/compute_rdf_moesm7.py` (Recomputes `moesm7_relaxed` 50×1 ps RDF errors, `fig4b.npz`, per-model CSV, and summary JSON from `relaxed.xyz` and `coords_stride.npz`)
