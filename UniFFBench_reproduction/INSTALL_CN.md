# UniFFBench 独立复现包说明

本目录单独整理了论文中 **7 个精简子集势函数（206,019 帧、启用 ZBL）+ 1 个全量参照势函数 `Full.sus2`（1,496,575 帧、未启用 ZBL）** 的静态留出集与 **UniFFBench**（`MinX-Eq`、`MinX-HTP`、`MinX-POcc`、`MinX-EM` 及 `moesm7_relaxed` RDF）全部评测数据、权重与复算脚本。

## 快速复现评分与出图（无需外部大文件）

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run_quick.sh
```

运行后会依次执行：
1. `scripts/verify.py`：校验 8 个 `.sus2` 模型、8 份静态 `eval_summary.json`、8 组 UniFFBench 汇总与逐结构 CSV/NPZ 以及 RDF 文件的 SHA-256 与一致性。
2. `scripts/rank.py`：从原始 JSON/CSV 重算 20 项指标，输出 8 模型（含 `Full`）与 7 个精简子集模型的 Borda / Min–max 排名表至 `results/`。
3. `scripts/plot.py`：绘制 `results/uniffbench_ranking.png/.pdf/.svg`。

## 目录内容

- `models/`：8 个经过 SHA-256 核验的 SUS²-SH 势函数（其中 `Full.sus2` 为无 ZBL 全量参照）。
- `data/models_manifest.json`：模型元信息与全套 SHA-256 校验值。
- `data/static/`：8 份留出集（77,916 帧 / 2,393,583 原子）静态评测 JSON。
- `data/uniffbench/<MODEL>/`：各模型的 `summary.json`、四个子集逐结构 CSV 及 `MinX-Eq_fig4a_evolution.npz`。
- `data/rdf/`：合并后的 8 模型 `rdf_moesm7rel_summary.json` 以及各模型 RDF CSV 与 `fig4b.npz`。
- `scripts/`：核验、评分、绘图、打包脚本以及可参数化的 UniFFBench MD/EM/RDF 运行与汇总脚本（`run_uniff_md_safe.py`、`run_uniff_em.py`、`analyze_uniffbench.py`、`compute_rdf_moesm7.py`、`run_model_uniffbench.sh`）。

## 重跑原始 MD / EM（需外部输入）

原始 UniFFBench 矿物输入结构（`inputs/MinX-{Eq,HTP,POcc,EM}`）和 `mlp-sus2` 运行环境不随本包分发。准备好后可通过环境变量运行：

```bash
export UNIFF_ROOT=/path/to/uniffbench_workspace
export MODEL_TAG=DCBF
export WORKERS=56
export SUS2_ENV_SCRIPT=/path/to/sus2/env.sh   # 可选
bash scripts/run_model_uniffbench.sh
```

> 说明：`Full.sus2` 与 7 个子集模型在训练帧数与是否启用 ZBL 上不同，因此 `results/` 中同时给出 8 模型合并表与 7 子集模型独立表。`Random.sus2` 使用训练抽样 `20262011`，与六框架选帧图中的随机抽样（`20262003`）不同。
