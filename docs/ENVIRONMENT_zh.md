# 环境配置与运行

以下命令从仓库根目录执行。优先完成 CPU 流程，再为需要的仿真任务建立独立环境。Linux/Python 3.10 是本次本地检查使用的环境；项目声明的 Python 下限为 3.10。

## 一、CPU：配对数据训练、权重推理与结果重算

在新克隆的仓库中安装：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[train,test,plot]'
CUDA_VISIBLE_DEVICES='' python scripts/check_environment.py --profile cpu
```

若已经在使用本地整理好的 `.venv`，直接激活后执行检查即可。该本地环境复用了已安装的只读研究依赖；Git 不包含这个环境目录。`configs/local_cpu_runtime.json` 记录本地实际版本，不应将它理解为所有平台都能安装的历史 wheel 锁定文件。

安装后运行：

```bash
python scripts/predict_example.py
python -m pairs.train_pusht \
  --collection data/pusht/repeat_0/collection \
  --output outputs/paired_seed0.pt \
  --variant paired --seed 0 --drop-incomplete-groups
python -m pairs.evaluation --output outputs/recount.json
python scripts/plot_figure_s1.py
python -m pytest -q
python scripts/validate_release.py --repository-only
```

这条流程使用 Git 仓库内的真实特征/结果数据，不要求完整 RGB 训练集或仿真器。训练得到的适配器离线指标与新的闭环成功率评测是两个步骤。

## 二、独立的数据与权重目录

将 `PAIRS_release_data` 放在代码仓库的同级目录：

```text
parent/
  PAIRS_open_source/
  PAIRS_release_data/
```

也可以通过 `--assets` 指定其他位置：

```bash
python -m pairs.evaluation \
  --assets ../PAIRS_release_data --output outputs/all_archived_results.json
python scripts/validate_release.py --assets ../PAIRS_release_data
```

该目录提供大权重、Door/MetaWorld 原始记录和轨迹等，独立于 Git 中的紧凑评测数组。没有设置虚假的在线下载地址。

## 三、PushT 世界模型闭环运行

单独建立仿真环境后，获取固定版本源码：

```bash
python scripts/setup_external.py
```

随后在该仿真环境中安装框架与依赖：

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e './external/stable-worldmodel[format,train]'
python -m pip install -r requirements/pusht.txt
```

固定版本的 `le-wm` 不提供 `pyproject.toml` 或 `setup.py`，不对它执行 `pip install -e`。准备好的运行脚本会将其源码目录加入 Python 搜索路径。

准备真实基座及原始数据路径：

```bash
python scripts/prepare_runtime.py \
  --assets ../PAIRS_release_data \
  --checkpoint /path/to/lewm_object.ckpt \
  --dataset /path/to/pusht_expert_train.h5
python scripts/check_environment.py --profile pusht
```

`/path/to/...` 是需要替换的文件路径。检查点类型、来源及摘要见 `configs/base_assets.json`；现代 weights-only 文件不能直接冒充历史 object checkpoint。

依赖和路径检查完成后，才执行需要 GPU 的新采集/评测：

```bash
RUN_NAME=release_new_run GPU_COUNT=1 PYTHON=python \
  bash artifacts/runtime/run_pusht_heterogeneous_closed_loop_6gpu.sh
```

本次开源整理已检查源码获取、运行目录准备和采集入口导入；没有新运行完整 GPU 闭环。受控预测器的原 latent 采集缓存缺失，不能用紧凑 policy-head 数据池替代。

## 四、Door、MetaWorld、PushCube 分开配置

| 环境 | 安装清单 | 记录的关键版本 |
|---|---|---|
| Door | `requirements/door.txt` | RoboSuite 1.4.1 / MuJoCo 3.1.5 / NumPy 1.26.0 |
| Drawer、Button | `requirements/metaworld.txt` | 固定 MetaWorld commit / MuJoCo 2.3.7 / NumPy 1.24.4 |
| PushCube | `requirements/pushcube.txt` | 固定 ManiSkill commit / SAPIEN 3.0.0b1 / NumPy 1.24.4 |

例如，为 MetaWorld 建立单独环境：

```bash
python3.10 -m venv .venv-metaworld
source .venv-metaworld/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements/metaworld.txt
```

任务原生脚本还需要 PyTorch。历史任务环境记录的是 `2.6.0.dev20241112`，不能假定这个开发版 wheel 当前可直接下载；按原构建来源恢复，或为新的运行选择并记录可用的兼容构建。`configs/simulator_runtime_versions.json` 保存了实际版本与安装来源。此安装清单来自这些记录，尚未作为全新 GPU 环境逐个安装、跑通。

不要将离线核心包的 NumPy 依赖与旧 MetaWorld 的 NumPy 1.24.4 强行合并：任务原生脚本可以在各自环境直接执行，离线分析在 `.venv` 中进行。各环境安装完成后检查：

```bash
python scripts/check_environment.py --profile metaworld
# 或 --profile door / --profile pushcube
# 加 --strict-versions 可检查是否与记录的版本完全一致。
```

检查器只做导入/版本检查，不创建环境、不执行 reset、不验证渲染。PushCube 的 GPU/Vulkan 驱动挂载，及 MuJoCo 的 EGL/OSMesa 等系统渲染依赖，仍需在实际执行机器上确认。

## 常见问题

- 找不到 `pairs`：确认已激活正确环境，并从仓库运行 `python -m pip install -e '.[train,test]'`。
- 找不到独立数据目录：使用 `--assets` 显式传入实际目录；只运行紧凑数组重算时不需要它。
- 仿真环境安装后导入失败：分别核对该任务的源码 commit、MuJoCo/SAPIEN 版本和 Python 环境，不将不同任务的依赖混装。
- 提示 `artifacts/runtime` 已存在：准备器会保留已有目录，使用新的 `--workspace` 路径，并在源码设置阶段传入一致的 `--workspace`。
