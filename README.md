# P10 — Compositional Fault Diagnosis

P10 使用 B01 左证据与 D31-A 原生四位 logits，经固定 B0 原树的精确 BP 生成软标签，蒸馏到冻结 R00 的 192 维特征与四位线性学生。部署按单窗独立输出四位故障码（Direct16）。

预训练权重：[ModelScope · chunyo/P10](https://modelscope.cn/models/chunyo/P10)

## 1. 安装

Python 3.10+，推荐 CUDA，亦支持 CPU 和 macOS MPS。

```bash
pip install -e .
python -m p10 smoke
```

## 2. 数据格式

将数据放在仓库外。原始信号采样率 5 kHz，输入窗为 `float32 [N, 2048, 10]`，通道顺序为 `Ia, Ib, Ic, Ua, Ub, Uc, V1, V2, V3, V4`。

训练源 `source.npz` 包含：

| 数组 | 含义 |
|---|---|
| `raw[N,2048,10]` | 训练波形 |
| `group[N]` | 连续采集组 ID，同组窗口连续排列 |
| `label[G]` | 公开类索引，匿名组为 -1 |

`cs5` 公开类索引对应物理码 `[0,8,4,2,1]`，`h1` 对应 `[8,4,2,1]`。每个公开类至少两个组，每组至少两个窗口，匿名组至少 32 个。训练仅使用固定划分的合法源。

查询文件为原顺序的 `query.npy`（或仅含 `raw` 的 NPZ）。评分标签另存 `truth.npz`，字段 `codes[Q]` 为 0–15 的四位物理码，位序 RSAGE、ASAGE、RISC、SISC。

## 3. 训练、推理与评分

```bash
python -m p10 train \
  --source ../P10-data/S2/source.npz \
  --profile cs5 --seed 2026121201 --device auto \
  --out ../P10-runs/S2

python -m p10 predict \
  --model ../P10-runs/S2/model.pt \
  --query ../P10-data/S2/query.npy \
  --out ../P10-runs/S2/predictions.npz

python -m p10 evaluate \
  --predictions ../P10-runs/S2/predictions.npz \
  --truth ../P10-data/S2/truth.npz --profile cs5
```

默认训练步数为 B01 7000、R00 9000、A 4096、BP 0、学生 2000。输出包含独立部署模型 `model.pt`、父权重与源端教师记录。

CS-5 五种子为 2026121201–2026121205，在 S2–S5 分别运行。H1 使用 `--profile h1` 和种子 26121301–26121305，本域冷训并排除原验证组。H1 层级评分需在评分标签中额外提供逐窗对齐的 `recording_id`、`capture_id`、`severity_cell`。

推理输出 `uid`、`logits[Q,4]` 和 `codes[Q]`，评分报告 Known、最弱 Known 和 Novel Direct16 宏准确率。

## 4. 项目结构

```text
src/
├── inputs/       数据接口与采样
├── features/     时频特征与归一化
├── models/       B01、R00、A 和 P10 学生
├── teacher/      E0 目录与原树 BP
├── training/     训练流程
├── deployment/   独立推理
├── evaluation/   评价指标
└── validation/   工程检查
```
