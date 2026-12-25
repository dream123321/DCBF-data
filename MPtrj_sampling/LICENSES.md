# Data and third-party software license record

This compact repository contains only original scripts, zero-based integer frame
indices, summary evaluation tables/figures, and fitted SUS²-SH parameter files.
It does **not** redistribute third-party structure datasets (`.extxyz` / `.cfg`)
or third-party pretrained model weights/feature caches.

External inputs and third-party packages referenced by the full reproduction
workflow retain their respective upstream licenses and terms of use:

- **Repository code and original artifacts**: MIT License (see top-level `LICENSE`).
- **MPtrj (Materials Project Trajectory) dataset**: Hosted on Figshare under the
  MIT License subject to Materials Project terms of use (Deng et al., *Nature
  Machine Intelligence* 5, 1031–1041, 2023). External input; not bundled here.
- **MAML / M3GNet (`maml`, DIRECT & M3GNet embeddings)**: BSD 3-Clause License
  (`materialsvirtuallab/maml`, `materialsvirtuallab/m3gnet`). Installed externally.
- **GRACE / TensorPotential (`tensorpotential`, CALM)**: Academic Software License
  (ASL / ADSL; `ICAMS/grace-tensorpotential`, non-commercial academic/research
  use). External dependency and external feature caches; not bundled here.
- **QUESTS (`quests`)**: Developed by Schwalbe-Koda et al. (`dskoda/quests`,
  LLNL/DOE). Please consult the upstream repository for current license terms.
  Installed externally.
- **DCBF l2k3 descriptor cache**: External precomputed cache generated from
  MPtrj; not bundled in the compact repository.
