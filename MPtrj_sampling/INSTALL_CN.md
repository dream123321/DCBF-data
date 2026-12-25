# F20 复现环境与输入说明

推荐 Linux 或 WSL2、Python 3.12。先进入解压后的复现目录。尽量把工作目录放在 Linux 文件系统，跨盘随机读写会影响速度。

## 轻量包的范围

轻量包保留论文图、原始指标、索引、选样和评价代码、八个归档势函数（七个 206,019 帧 ZBL 子集模型 + 全量 F20 `Full.sus2` 无 ZBL 参照模型）、训练配置与 [DIRECT 对称化试验](DIRECT_symmetry.md)。不含原始结构、派生子集或大型特征缓存。下文关于大型数据文件位置、内存和完整重算的说明适用于自行补齐外部输入后的目录。只复算评分和重绘论文图不需要这些大文件。DIRECT 的跨平台差异及其数值结果已在 README 和 DIRECT_symmetry.md 中公开说明，正式排名仍使用 xill 归档索引。此外，WSL 复跑中 `QUESTS` 与归档索引重合 206,018 / 206,019 帧（第 293 分片内 `131574` 与 `131570` 两帧原子数、晶格和排序后坐标完全重合，属于浮点并列）；其余 `DCBF`、`CALM`、`MaxVol`、`FPS`、`Random` 均逐帧 100% 一致。

核验归档模型时执行 `python -m pip install -r requirements-training.txt` 和 `python training/train.py verify`。逐个模型的训练步数、结构提取与 MPI 命令见 [训练说明](training/README.md)。打包需要同时安装此依赖和快速复现依赖。

## 先运行论文图

~~~bash
sudo apt-get install build-essential python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-quick.txt
bash run_quick.sh
~~~

这一步从十项指标重算综合分和图，运行时无需读取大文件。WSL 可用本机 Times New Roman，缺少时回退到 DejaVu Serif。

## 独立选样与评测

~~~bash
python -m pip install -r requirements-full.txt
python3 -m venv .venv-calm
.venv-calm/bin/python -m pip install -r requirements-calm-cpu.txt
.venv-calm/bin/python -m pip install --no-deps tensorpotential==0.6.2.2
export CALM_PYTHON="$PWD/.venv-calm/bin/python"
python src/check_calm.py
bash run_full.sh all
~~~

完整依赖会拉取 maml 的深度学习相关包。只用它的 PCA 和聚类模块时，README 中提供了本机采用的精简安装方法。CALM 需要独立环境，每次打开新终端都要重新设置 CALM_PYTHON。运行全流程前，需保证下表中的大文件已就位。仅下载 Git 中的小文件无法完成全流程。

| 方法 | 程序和依赖 | methods/data 中的必要文件 |
|---|---|---|
| DCBF | NumPy、SciPy MILP、g++ 17 标准支持，内含两个 C++ 求解器 | graph 内的 mp_offsets.npy、mp_states.npy、mp_rep.bin、mp_C.bin、mp_dist.bin 和评测用 offsets.csv |
| DIRECT | scikit-learn、maml 2026.11.17、fastcluster 1.3.0 | m3gnet_128d_pool.npy、f20_split_index.npz |
| FPS | scikit-learn、g++、OpenMP，内含距离剪枝内核 | 同 DIRECT，评测另需 m3gnet_test.npy |
| MaxVol | NumPy、g++、OpenMP | descriptor_store_f20 和 test_store 各有 84 个元素的 indices、two、three 文件和 manifest.json |
| QUESTS | ASE、Numba、quests 2026.2.22，评测需 g++ 和 OpenMP | 根据共享 EXTXYZ 生成特征，使用原始顺序和长度索引 |
| CALM | tensorpotential 0.6.2.2、TensorFlow、PyYAML、g++、OpenMP | GRACE-1L-OMAT-large-ft-E 的 model.yaml、gmm_artifacts.npz、train_pool_calm_scores.npz、grace_shards 下 144 组 meta、elems、feats，评测另需 grace_130d_test_heldout_* 和 grace_130d_amcsd_* |
| Random | NumPy | 固定种子 20262003，无放回采样。原三次试验分别与六种方法评分，取综合分最高的一次 |

通用索引为 index_and_split.npz、f20_split_index.npz。训练池和验证集位于 data/datasets。所有特征必须按原始帧顺序对齐。包内的图和特征缓存是模型编码的结果，重选从这些缓存开始。如需替换数据集，应先用对应版本的 DCBF l2k3 编码器、M3GNet 和 GRACE 重新编码，不能复用这批缓存。安装 DCBF CLI 仅对重新编码有帮助，运行本包的覆盖求解器无需安装 CLI。

CALM 全池特征原始数组约 24.22 GB（22.56 GiB），选样会加载整块数组。重算原始指标时逐片读取，只保留入选且初始 γ > 1 的帧用于更新。评测还要处理留出集、外推原子和中间数组，建议使用 64 GB 以上内存并顺序运行。该建议没有经过峰值测量。QUESTS 评测临时描述符约 12.34 GB。仅导出结构使用原始文件的字节流，每种方法会产生约 0.8 GB 的结构文件。建议给特征、结果和临时文件留出 100 GB 以上空间。

## 分步检查

~~~bash
bash run_full.sh select DCBF
bash run_full.sh select DIRECT
bash run_full.sh select FPS
bash run_full.sh select MaxVol
bash run_full.sh select Random
bash run_full.sh select QUESTS
bash run_full.sh select CALM
bash run_full.sh export fresh
python src/evaluate.py fresh dcbf direct fps maxvol
python src/evaluate.py fresh quests
"$CALM_PYTHON" src/evaluate.py fresh calm
python src/evaluate.py fresh merge
python src/score.py --measured results/fresh/measured.csv
python src/plot.py results/fresh
~~~

新选帧保存在 methods/output。fresh 模式要求所有方法都已重新选帧并逐帧匹配论文索引。QUESTS 保存分片进度，若要清空进度重新计算，可先把 methods/output/quests/shards 改名。reference 模式用于独立复核原始论文选帧。用 bash run_full.sh export reference 即可导出它们。每个框架的评测用同一组帧号访问原子和结构特征，无需重复读取导出的结构。六个框架缺少任意一项时，merge 不会补入旧指标。
## 本机内存较小时

用 `CALM_DISK=1 bash run_full.sh select CALM` 让特征临时数组使用磁盘映射，需在 TMPDIR 所在磁盘额外保留至少 25 GB 空间。默认 CALM_THREADS 为 8。该选项不改变选样预算。可用 `python src/audit_results.py` 查看已完成的选样和评测与原表的差异。用 `python src/package.py` 生成轻量包，或用 `python src/package.py --private` 在上一级目录重新生成包含大文件的私有 ZIP64，写完并校验通过后才替换旧压缩包。发布前需核对各数据和模型的再分发许可。
