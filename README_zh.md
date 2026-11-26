# PAIRS 开源材料

这份仓库把方法核心、实际任务接口、数据、权重和逐回合结果整理在一起。原实验文件没有修改。

## 配置环境与快速开始

详细步骤见 [环境配置指南](docs/ENVIRONMENT_zh.md)。在新克隆的仓库根目录执行：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[train,test,plot]'
CUDA_VISIBLE_DEVICES='' python scripts/check_environment.py --profile cpu
python scripts/predict_example.py
python -m pairs.evaluation --output outputs/recount.json
python -m pytest -q
```

GPU 仿真依赖按任务分开配置：PushT 的固定上游版本见 `third_party/dependencies.json`，Door／MetaWorld／PushCube 的清单见 `requirements/`，实际历史版本与源码 commit 见 `configs/simulator_runtime_versions.json`。CPU 流程已验证；仿真清单与全新环境闭环验证的范围在指南中分别说明。

## 可以直接运行的部分

按英文 README 安装后，可以在 CPU 上读取三次真实 PushT 配对采集、训练 paired／unpaired／shuffled 适配器、加载示例权重、重算已保存评测结果。无需先下载完整 RGB 训练集或安装仿真器。

`data/evaluation/` 包含完整的对应评测数组，保留失败回合。大权重及 Door／MetaWorld 轨迹位于独立的 `PAIRS_release_data` 数据目录，Git 默认忽略该目录。

## 名称与实验范围

- PushT 核心比较使用视觉 LE-WM 与动作适配器。
- 受控 PushT 的 factual／paired-effect 预测器实验包含源代码、权重和评测结果；原 latent 训练缓存缺失，不能宣称从该缓存重训已经验证。
- PushCube、Door、Drawer、Button 保留实际的固定控制器／状态 BC 接口及相应评分器，不将其重命名为视觉 AWM。
- Factual 策略／评分器、Factual 预测器和 Unpaired／Shuffled 对照分别记录。
- 论文印刷数字与从真实回合重算的数字分开存储。数值相同不代表方法身份相同；未匹配的来源保持未核实。

详细命令见英文 README；数据字段、复现状态和论文结果对应关系见 `docs/`。安装和测试不会自动启动 GPU 实验。原始实验记录保持不变。

附录各节、图表与实际代码和数据的对应关系见 [补充材料代码映射](docs/SUPPLEMENT.md)。运行 `python scripts/check_supplement.py` 可重算偏好上下文计数、Figure S1 和搜索对照；该检查不代表主表全部来源已经核实。
