# F20 selection, six-framework evaluation and figure

The shared training pool contains 1,496,575 frames. The validation set contains 77,916 frames. All methods use the same split with maximum force at most 20 eV/Å. Each subset consists of 206,019 sorted, unique, zero-based training frame IDs. The validation set never enters selection. DCBF denotes the optimized two-stage method. FPS uses M3GNet embeddings.

## What the compact archive contains

Use the archived metrics for scoring and plotting. The compact archive also includes selection indices, source code, eight fitted SUS²-SH models (the seven 206,019-frame subset models with ZBL plus the full 1,496,575-frame `Full.sus2` reference trained without ZBL) and their settings. Structure files and large feature caches are external inputs. Only run the full workflow below after supplying them as described in [the input guide](INSTALL_CN.md). See the [DIRECT symmetry test](DIRECT_symmetry.md).

The potentials correspond to the original selections. The potential benchmark uses the Random training draw (`20262011`), while the separate six-framework selection figure uses `20262003`. The same DIRECT model must not be attributed to a new selection.

### Cross-platform reproducibility notes (DIRECT and QUESTS)

Except for `DIRECT` and a single tie frame in `QUESTS`, fresh WSL runs reproduce `DCBF`, `CALM`, `MaxVol`, `FPS`, and `Random` (seed 20262003) exactly (206,019/206,019 frame IDs). In `QUESTS`, a fresh WSL run matched 206,018/206,019 IDs: frame `131574` vs `131570` in shard 293. Both frames have 22 atoms, the identical lattice string, identical species, and identical sorted atomic positions (max coordinate diff 0.0; only atom order and DFT energy/stress differ), so the difference is a floating-point tie. Because `src/subsets.py` checks exact equality in `fresh` mode, it will stop on `DIRECT` and on that single `QUESTS` tie unless using `reference` mode.

### DIRECT cross-platform reproducibility

The archived DIRECT selection is the xill reference result. A fresh run on xill reproduces all 206,019 frame IDs. A fresh WSL run can differ because PCA and Birch use floating-point BLAS reductions, and the upstream representative-center dictionary is sensitive to leaf order. In a controlled test, symmetrizing the Birch distance matrix gave 196,631/206,019 common IDs between xill and WSL (95.443%). The two runs had the same final partition, but 9,388 almost equidistant representatives differed. Relative to the archived paper selection, the xill and WSL symmetrized runs overlapped by 96.100% and 91.765%, respectively.

A separate deterministic tie rule made the two platforms identical, but changed 17,099 IDs relative to the paper result. That rule is diagnostic only and is not used in the paper score. Full details and hashes are in the DIRECT_symmetry.md file.

~~~bash
python -m pip install -r requirements-training.txt
python training/train.py verify
python training/train.py command --method DIRECT
~~~

The original initialization YAML, training options transcribed from the run scripts, ZBL seed model, model hashes, source CFG requirements and optional training instructions are in [training/](training/README.md). The command preview does not start training. To create the compact archive, install both the training and quick dependencies and run `python src/package.py`. The `--private` option additionally requires all source datasets and feature caches.

## Python and system packages

Use Bash on Linux or WSL2 with Python 3.12. Work in this directory. On Ubuntu install the compiler, OpenMP support and venv if needed.

~~~bash
sudo apt-get install build-essential python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-quick.txt
bash run_quick.sh
~~~

Quick mode checks the small index and metric tables, uses Random seed 20262003 (highest composite of three historical trials) and reproduces the paper ranking and figure. It skips reading large structures.

For fresh selections and raw measurements, add the scientific packages. Keep CALM separate because its TensorFlow stack has different requirements. The minimal sampling install below uses only the PCA and clustering modules of maml and avoids its unrelated deep-learning dependencies.

~~~bash
python -m pip install scipy ase 'scikit-learn>=1.5' fastcluster==1.3.0 quests==2026.2.22
python -m pip install --no-deps maml==2026.11.17
python3 -m venv .venv-calm
.venv-calm/bin/python -m pip install -r requirements-calm-cpu.txt
.venv-calm/bin/python -m pip install --no-deps tensorpotential==0.6.2.2
export CALM_PYTHON="$PWD/.venv-calm/bin/python"
python src/check_calm.py
~~~

Alternatively install the main environment via `python -m pip install -r requirements-full.txt`. This includes the full maml dependency tree. The CALM environment is still separate. Use local Linux storage for large files when possible. Python 3.12, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, Matplotlib 3.11.2, scikit-learn 1.10.0, ASE 3.30.0 and Numba 0.68.1 were present in the WSL main environment. Floating point ties and library versions can change selected frame IDs.

## 1. Select and export

~~~bash
bash run_full.sh select DCBF
bash run_full.sh select DIRECT
bash run_full.sh select FPS
bash run_full.sh select MaxVol
bash run_full.sh select Random
bash run_full.sh select QUESTS
bash run_full.sh select CALM
bash run_full.sh export fresh
~~~

Selectors write to `methods/output/`. Export checks each new array against the published frame IDs, verifies the shared datasets by SHA-256 and streams original EXTXYZ bytes into `results/fresh/structures/`. It replaces prior outputs rather than appending. A deviation stops the paper reproduction. To inspect the published structures independently use `bash run_full.sh export reference` with only quick dependencies. Its output goes to `results/reference/structures/`. These extra EXTXYZ files are derived products, excluded from distribution.

## 2. Compute the ten raw metrics

~~~bash
python src/evaluate.py fresh dcbf direct fps maxvol
python src/evaluate.py fresh quests
"$CALM_PYTHON" src/evaluate.py fresh calm
python src/evaluate.py fresh merge
~~~

The evaluators use the selected IDs to gather the same structures in the aligned feature arrays. Re-parsing exported text would lose the original frame identities. The QUESTS evaluator reads the shared EXTXYZ pair and recomputes descriptors. The merge requires every framework. Replace fresh with reference to independently audit the archived selections. The original metric CSV supplies column labels only during measurement.

## 3. Score and draw

~~~bash
python src/score.py --measured results/fresh/measured.csv
python src/plot.py results/fresh
~~~

The two commands write ranking.csv, normalized.csv, framework_scores.csv and the composite bar chart with its aligned heatmap. Run `bash run_full.sh all` for all three stages. The quick command uses archived metrics only. See [installation and inputs](INSTALL_CN.md) and [scoring](selection_protocol.md).
