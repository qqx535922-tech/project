# 复现实验操作说明

## 1. 实验设置

完整模型在 T-Drive、GeoLife-GPS、Porto-GPS 上分别执行非 DP、ε=0.5、ε=1.0 实验；w/o GAT 和 w/o Attention 分别执行两种隐私预算；每个设置运行 42、43、44 三次独立实验。共 63 次模型训练。Hard Mask 敏感性分析复用完整模型 ε=0.5 的三个 checkpoint。

所有实验固定参数位于 config.py；具体 HMM、路网、嵌入、样本数量等详见英文 README 与 protocol.md。

## 2. 数据准备

原始数据放到 data/raw/tdrive、data/raw/geolife 和 data/raw/porto；如有 OSM 快照，将对应 GraphML 放在 data/数据集名/osm.graphml。

```bash
python -m pip install -r requirements.txt
python run_experiments.py --stages prepare --execute
```

预处理、路网和地图匹配后自动保存统计、训练/测试划分和文件校验值。训练数固定为 32000、6400、64000，样本不足时停止。

## 3. 正式训练

```bash
python run_experiments.py --stages train evaluate sensitivity report --execute
```

仅运行 T-Drive：
```bash
python run_experiments.py --datasets tdrive --stages train evaluate sensitivity report --execute
```

不加 --execute 时，仅打印实验命令，不执行实验。

## 4. 检查实验输出

- runs/orchestration：阶段状态、执行时间与标准输出日志。
- training_log.csv：逐轮训练损失（生成器与合成样本判别损失）、成功率、累计隐私预算、耗时。
- run_config.json：实际运行环境和配置。
- privacy.json：训练完成后的隐私核算结果。
- generator.pt / discriminator.pt：训练完成后的模型权重。
- eval/metrics.csv：本次实验指标。
- summary.csv：三次实验均值、样本标准差及置信区间。
- runs/report：论文对应的统计表、图与实验完成情况。

## 5. 源码及实验产物

本仓库提供源码和固定实验协议，真实实验日志、模型权重和结果指标由运行命令生成，不随源码分发。六个外部基线通过统一评估接口接入实际预测。公开仓库不包含原始轨迹、测试配对 ID 或私有评估产物；本版本尚未执行完整训练与单元测试。
