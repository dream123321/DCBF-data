# DCBF-data

Datasets, selection indices, trained SUS²-SH potentials, and reproduction archives for DCBF.

## Contents

- [`MPtrj_sampling/`](MPtrj_sampling/README.md): F20 MPtrj selection indices, six-framework cross-evaluation code/metrics/figures, DIRECT cross-platform symmetry diagnostics, and 8 archived SUS²-SH potentials (`DCBF`, `DIRECT`, `FPS`, `CALM`, `MaxVol`, `QUESTS`, `Random`, and full-pool `Full`).
- [`UniFFBench_reproduction/`](UniFFBench_reproduction/README.md): Standalone UniFFBench (`MinX-Eq`, `MinX-HTP`, `MinX-POcc`, `MinX-EM`, `moesm7_relaxed` RDF) and held-out static evaluation archive, runner scripts, ranking/plotting code, and all 8 matched SUS²-SH potentials.
- `HEE/`: High-entropy electrolyte structures and trained SUS² model.
- `MPtraj_reduce/`: Historical reduced MPtrj SUS² model.

## Quick verification

```bash
# Six-framework selection scoring & figure
cd MPtrj_sampling && bash run_quick.sh

# UniFFBench 20-metric ranking & figure
cd UniFFBench_reproduction && bash run_quick.sh
```

See the [Releases](https://github.com/dream123321/DCBF-data/releases) page for standalone `.zip` archives.
