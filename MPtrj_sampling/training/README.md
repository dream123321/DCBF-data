# F20 势函数与训练配置

这里保存论文势函数对照中七个精简训练集（各 206,019 帧，启用 ZBL）以及全量 F20 训练池（1,496,575 帧，未启用 ZBL）对应的共 8 个 SUS²-SH 势函数。所有模型都使用原始选样。DIRECT 的对称化试验没有训练新模型。

| 文件名 | 训练帧数 | ZBL | 当时 MPI 进程数 | 原训练步数上限 | 评测读取的文件 |
|---|---:|---|---:|---:|---|
| DCBF.sus2 | 206,019 | 是 | 800 | 2000 | accepted_2000.sus2 |
| DIRECT.sus2 | 206,019 | 是 | 400 | 2000 | best.sus2，运行日志到 step=1999 |
| FPS.sus2 | 206,019 | 是 | 400 | 3000 | accepted_2000.sus2 |
| CALM.sus2 | 206,019 | 是 | 400 | 2000 | accepted_2000.sus2 |
| MaxVol.sus2 | 206,019 | 是 | 400 | 3000 | accepted_2000.sus2 |
| QUESTS.sus2 | 206,019 | 是 | 600 | 2000 | accepted_2000.sus2 |
| Random.sus2 | 206,019 | 是 | 400 | 3000 | accepted_2000.sus2 |
| Full.sus2 | 1,496,575 | 否 | 336 | 3000 | accepted_2000.sus2 |

**关于全量模型 `Full.sus2`。** `Full.sus2`（SHA-256 `0fad82463b79603af0708829a4aadeff85a5792fbd2089367a07f9554fcb7cbe`）为完整 1,496,575 帧 F20 训练池、336 MPI 进程、无 ZBL、第 2,000 步检查点（原任务上限 3,000 步，引擎为 `mlp-sus2-fast` 配 `train.yaml`），与 UniFFBench 汇总表中的 `Full` 完全一致，仅作单独参照。

**随机对照说明。** 势函数 `Random.sus2` 使用选帧种子 `20262011`；六框架结构评分图中的 `Random` 使用选帧种子 `20262003`。请勿将两者视为同一训练集。

## 文件和环境

- `models/` 保存实际评测的八个权重文件（七个 206,019 帧子集模型 + 全量 `Full.sus2`）。用 `train.yaml` 中的 SHA-256 核对。
- `init_scratch.yaml` 是原始架构文件。它描述 84 元素、l_max=4、6 个径向通道、6 Å 截断和四体模型。仅运行初始化会产生原始模板。请使用随包的 `seed_scratch_zbl.sus2` 作为训练起点，其中保留了按元素类型设置的 ZBL 及原始类型顺序，元素顺序见 `zbl_atomic_numbers`。
- 原始训练通过命令行传参。`train.yaml` 将作业参数整理成 `train.py` 可读取的配置，不能直接传给 mlp-sus2。能量、力和应力权重分别为 1、0.01、0.001，使用 BFGS 和随机初始化。
- 核验与提取使用 Python 3.10–3.12、NumPy 和 PyYAML。训练另需已配置的 MPI、支持该 SUS²-SH 模型和 ZBL 的 `mlp-sus2`。启明 DCBF 任务记录的版本为 e7e41ca。软件二进制文件、原始结构、训练子集和中间检查点均不随此包提供。

## 核对与按需提取

从复现包根目录执行。前两条命令无需任何结构文件。

~~~bash
python -m pip install -r requirements-training.txt
python training/train.py verify
python training/train.py command --method DIRECT
~~~

若需要重新训练，准备原始 1,578,002 帧文件 `MPtraj_by_ele_84_1578002.cfg`，SHA-256 见 `train.yaml` 中的 `source_sha256`。脚本从原始顺序剔除 `f20_excluded.npy` 标记的帧，得到 1,496,575 帧训练池，再用各方法的零基局部索引取帧。旧目录中的 `train_pool_f20.cfg` 首帧和论文索引不匹配。不要直接使用该文件，也不要把 EXTXYZ 重命名为 CFG。

~~~bash
POOL=/path/to/MPtraj_by_ele_84_1578002.cfg
python training/train.py audit --pool "$POOL"
python training/train.py extract --method DIRECT --pool "$POOL" --out work/direct_input
~~~

`audit` 只计算摘要。七个子集的字节流均与历史训练输入的哈希一致，记录见 [cfg_audit.txt](cfg_audit.txt)。`extract` 仅按需写一个方法，要求全新的目录，校验通过后才生成 .cfg 文件。

## 可选训练

在已分配 MPI 资源的环境中执行。以下命令会开始计算。

~~~bash
python training/train.py train --method DIRECT --cfg work/direct_input/direct_official_f20.cfg --out work/direct_fit --ranks 400
~~~

训练入口将上限设为用于评测的 2,000 步，写出 current、best、final 势函数和优化日志。原实验里有三个方法继续训练至 3,000 步，脚本不会回放后 1,000 步或模拟当时的检查点复制时刻。MPI 数值归约、软件构建和运行环境会影响拟合轨迹。复核论文指标时请读取归档模型。本次核验限于文件、索引、命令和训练输入，未重训模型。
