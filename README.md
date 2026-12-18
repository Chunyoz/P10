# P10 — Compositional Fault Diagnosis

P10 是一套面向 CS-5 轴承与电机复合故障的半监督组成识别方法，基于冻结源端模型、B0 原树的精确置信传播（BP）和四位学生蒸馏。最终输入为一个 2048 点、10 通道的原始信号窗口，输出四个故障位及其 logit。

## 1. 方法

```mermaid
flowchart LR
  S["合法训练源（公开组 L、匿名组 U）"] --> B["B01 左证据"]
  S --> A["D31-A 原生四位 logits"]
  S --> R["R00 冻结 192-D 特征"]
  B --> G["E0 源目录 + B0 原树 BP"]
  A --> G
  G --> T["相反奇偶视图四位软标签"]
  T --> H["Linear(192, 4) 学生"]
  R --> H
  L["公开组四位真值"] --> H
  H --> M["独立单窗 Direct16"]
```

- **B01** 从完整窗口提取四个传感器族的 16 频带 log-power，学习公开采集组的匹配关系和四位证据。
- **D31-A** 使用长 FFT、短 STFT、增益参考和双塔时频残差编码器。A 的原生四位 logits 作为教师右证据。
- **B0 原树** 由 B01 的训练源几何最小生成树与冻结的边权确定。E0 仅用匿名源的左证据选出三个候选码，BP 对合法源组执行一次上行与一次下行消息传播。
- **相反视图蒸馏** 将每个采集组的窗口按奇偶位置分成两份。每个匿名窗使用另一份视图的组后验乘以码本所得的四位软标签。
- **R00 学生** 使用机械和电气各 96 维的冻结特征，拼接成 192 维。只训练零初始化的 `Linear(192, 4)`，共 772 个参数。损失为公开窗 BCE 与匿名窗软标签 BCE 的等权和。
- **部署** 仅使用 R00 特征提取器、训练源归一化参数及学生线性头。每个窗口独立产生四位判决，正 logit 对应 1。

四位顺序与物理码权重如下。

| 位 | 故障 | 权重 |
|---|---|---:|
| 第 1 位 | RSAGE | 8 |
| 第 2 位 | ASAGE | 4 |
| 第 3 位 | RISC | 2 |
| 第 4 位 | SISC | 1 |

例如，`1100` 的整数码为 12。Direct16 使用四位完全正确率，所有 16 种码均可输出。

## 2. 安装

推荐 Python 3.10 或 3.11，使用与 PyTorch 2.2 及以上兼容的 NumPy 1.x 和 SciPy。支持 CUDA，亦可使用 CPU 或 macOS MPS。正式冷训优先使用 CUDA，学生拟合固定在 CPU。

在仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

使用 Windows 时，激活命令为 `.venv\Scripts\activate`。

如果使用 NVIDIA GPU，请先按 [PyTorch 安装页面](https://pytorch.org/get-started/locally/) 的设备与 CUDA 版本选择对应的 PyTorch 安装命令，再安装本仓库。检查 PyTorch 是否能识别 CUDA：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 快速检查

无需下载真实数据即可运行一次合成输入的端到端检查。它会训练极少的步数，并验证训练、BP、保存权重以及独立单窗推理流程。

```bash
python -m p10 smoke
```

成功时输出 `PASS`。此检查的目标是工程验收。

## 3. 数据准备

需要自行取得有权使用的 CS-5/H1 原始数据及固定划分。将训练和查询数据放在仓库外的 `../P10-data/`，将训练结果写入仓库外的 `../P10-runs/`。仓库只保存 P10 的程序与说明，并通过 `.gitignore` 屏蔽本地数据、权重及运行产物。

### 3.1 信号格式

- 采样率为 5 kHz，每窗 2048 个采样点，10 通道，`float32`，全部有限。
- 通道顺序为 `Ia, Ib, Ic, Ua, Ub, Uc, V1, V2, V3, V4`。
- 应在每条录波内独立切窗，划分依据为采集组，训练组、验证组和测试组互斥。
- 公开采集组提供可用的真实单故障类别，匿名训练组仅提供组编号，标签为 `-1`。

### 3.2 训练源 `source.npz`

压缩包仅需包含以下三个数组。

| 数组 | 形状 | 类型 | 含义 |
|---|---|---|---|
| `raw` | `[N, 2048, 10]` | float32 | 合法训练窗 |
| `group` | `[N]` | int64 | 每窗对应采集组 ID |
| `label` | `[G]` | int64 | 每个采集组的公开类索引，匿名组为 -1 |

组 ID 必须依照原锁定次序连续编号为 `0..G-1`，同组窗口连续排列且保留原窗顺序。奇偶分折依赖该顺序。每个组至少有两个窗口，每个公开类别至少两个采集组，匿名采集组至少 32 个。

公开**类索引**依配置确定。

| `--profile` | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| `cs5` | 0000 | 1000 | 0100 | 0010 | 0001 |
| `h1` | 1000 | 0100 | 0010 | 0001 | — |

训练文件中的 `label` 使用上述类索引，`0000` 等物理码只用于说明。示例：

```python
import numpy as np
from pathlib import Path

Path("../P10-data").mkdir(exist_ok=True)
# raw, group, label 从已固定的合法训练源取得。
# label 的匿名组取 -1，绝对不能填入真实 Novel 码。
np.savez(
    "../P10-data/source.npz",
    raw=raw.astype(np.float32),
    group=group.astype(np.int64),
    label=label.astype(np.int64),
)
```

对于已经保存为 `raw, g, y` 且采用相同类索引的训练源，可在仓库外核验锁定划分后，把 `g`、`y` 分别保存为 `group`、`label`。H1 的原验证组必须在此之前排除。

### 3.3 查询输入与隔离评分

`query.npy` 是按固定评测顺序排列的 `float32 [Q,2048,10]` 原始信号数组。也接受仅有 `raw` 字段的 `.npz` 文件。训练入口只接收训练源文件，推理入口只接收冻结模型和查询窗。

评分时单独准备 `truth.npz`，包含 `codes[Q]`，类型为整数，取值 0–15，使用四位物理码而非训练类索引。所有标签必须与原查询窗一一对齐。

## 4. 训练 P10

### CS-5 S2–S5

每个固定划分分别训练各自的合法源，示例：

```bash
python -m p10 train \
  --source ../P10-data/S2/source.npz \
  --profile cs5 --seed 2026121201 \
  --device auto --out ../P10-runs/S2/2026121201
```

正式预算固定为：

| 部件 | 优化步数 |
|---|---:|
| B01 冷训 | 7000 |
| R00 冷训 | 9000 |
| D31-A 冷训 | 4096 |
| B0 固定原树 BP | 0 |
| P10 学生 | 2000 |

完整 S2–S5 五种子复核使用 `2026121201`、`2026121202`、`2026121203`、`2026121204`、`2026121205`。先在每个种子内平均 S2–S5 的 Novel 宏准确率，再汇总五种子均值及样本标准差。每个方法共享数据划分与种子。

`--device` 可选 `auto`、`cuda`、`mps` 或 `cpu`。设备、软件版本、浮点运算内核可能影响随机优化轨迹；跨设备从零重训应按同协议重新报告。

### H1 v1（独立的固定本域划分）

```bash
python -m p10 train \
  --source ../P10-data/H1/source.npz \
  --profile h1 --seed 26121301 \
  --device auto --out ../P10-runs/H1/26121301
```

H1 无公开健康锚，使用四个公开类及三个匿名候选槽，因而采用七态均匀先验。每个训练步取 20 个公开窗和 32 个匿名窗。CS-5 配置取 25 个公开窗和 32 个匿名窗。

H1 完整五种子为 `26121301` 至 `26121305`。主测与同台复测分别推理、评分。本域父模型须在 H1 拟合数据上冷训。

### 训练输出与复用

```text
../P10-runs/S2/2026121201/
├── parents/
│   ├── b01.pt
│   ├── r00.pt
│   └── a.pt
├── teacher.npz
├── model.pt
└── training.json
```

`parents/` 保存完整父模型和来源摘要。重新运行同一个目录时会复用已经完成、源摘要和训练预算一致的父阶段。未完成的父阶段从头训练。

也可以通过 `--parents ../P10-runs/S2/2026121201/parents` 复用相同训练源、配置、种子及完整预算的三个父模型，单独重建 P10 教师和学生。

`teacher.npz` 包含源端目录、两折后验、软目标及固定树，供本地审查。`model.pt` 是精简部署权重，`training.json` 是训练配置与成本记录。

## 5. 独立单窗推理

```bash
python -m p10 predict \
  --model ../P10-runs/S2/2026121201/model.pt \
  --query ../P10-data/S2/query.npy \
  --out ../P10-runs/S2/2026121201/predictions.npz
```

`predictions.npz` 由三个数组组成：

- `uid[Q]`：从 0 到 Q−1 的原输入行位置。
- `logits[Q,4]`：四个故障位的原始分数。
- `codes[Q]`：四位整数码，按照权重 `[8,4,2,1]` 编码。

默认在 CPU 部署。单个窗口也按 `[1,2048,10]` 输入。

## 6. 评分

全部查询答卷固定后，单独执行：

```bash
python -m p10 evaluate \
  --predictions ../P10-runs/S2/2026121201/predictions.npz \
  --truth ../P10-data/S2/truth.npz --profile cs5 \
  --out ../P10-runs/S2/2026121201/metrics.json
```

报告 Known 宏、最弱 Known、Novel 宏以及逐物理码的窗口准确率，单位为百分数。

H1 的正式官方指标采用窗口→录波→采集组→程度格→类别的层级等权。为了复现该口径，请在 H1 的 `truth.npz` 中额外加入三个与原查询窗对齐的一维数组，使用真实录波标识、真实采集组标识和真实程度格标识：

- `recording_id`
- `capture_id`
- `severity_cell`

例如程度格采用统一的四位程度字符串 `"1,3,0,0"`。评分入口会另外输出 `hierarchical_direct16`。分别为 H1 主测和复测执行推理及评分命令，并在评分时指定 `--profile h1`。

## 7. 代码组织

```text
P10/
├── README.md
├── pyproject.toml
└── src/
    ├── cli.py                       # 命令行入口
    ├── protocol.py                  # 位序、配置、训练预算
    ├── inputs/
    │   ├── schema.py                # 数据接口与格式校验
    │   └── sampling.py              # 源端采集组抽样
    ├── features/
    │   ├── spectra.py               # B01、R00、A 特征
    │   └── scaling.py               # 源端归一化
    ├── models/
    │   ├── b01.py                   # B01 左支
    │   ├── a.py                     # D31-A 时频残差右证据
    │   ├── r00.py                   # R00 冻结特征骨干
    │   └── student.py               # 192 → 4 部署学生
    ├── teacher/
    │   ├── catalog.py               # E0 自主目录与局部证据
    │   ├── belief_propagation.py    # 原树与精确 BP
    │   └── targets.py               # 相反视图软标签
    ├── training/
    │   ├── parents.py               # 三个父模型冷训
    │   ├── student.py               # 学生蒸馏
    │   ├── pipeline.py              # P10 完整训练流程
    │   └── runtime.py               # 设备与模型保存
    ├── deployment/
    │   └── predict.py               # 独立单窗推理
    ├── evaluation/
    │   └── metrics.py               # Direct16 隔离评分
    └── validation/
        └── smoke.py                 # 临时合成输入工程检查
```

在完成第 2 节的安装后，可通过 `python -m p10 --help`、`python -m p10 train --help` 查看命令帮助。
