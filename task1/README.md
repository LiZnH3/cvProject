# Task 1 · SAM 3 在 FSC-147 上的文本提示计数

在 `task1` 目录用 PowerShell 运行。本机 `.venv` 复用 `cv` 环境中的 GPU PyTorch。

## 与 Task 2 共用的数据划分（正式对比）

保留同级 `../Task2_all/` 中的清单和图片，以及本地 `data/FSC147/` 官方点标注和类别文件。使用原始英文 label，按 SHA-256 校验原图。模型只接收图片和类别。GT 由官方点数计算，未读取 VLM 预测作为模型输入。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py task1.py dev40
& $py task1.py dev30
& $py task1.py test200
& $py verify_shared.py
```

在 dev40 上按 MAE 选阈值。dev30 是其中 30 张的子集，复用 dev40 推理和阈值，不能与 dev40 相加。test200 仅评估固定阈值。输出在 `runs/1008/task2_all/`，`summary.csv` 汇总固定阈值成绩。每个子目录的 `fixed.csv` 包含逐图 GT 和误差，`*_predictions.csv` 与队友的表格同格式，`density.csv` 按 7–20、21–50、51–100、101–200 分组。默认各保存前 5 张可视化，附加 `--vis -1` 可从缓存生成全部图片。

## 旧版随机抽样实验（独立保留）

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py task1.py single --image data/FSC147/images_384_VarV2/4559.jpg --prompt flamingos
& $py task1.py dev --vis -1
& $py task1.py test --vis 5
```

`single` 也可指定自己的图片和英文类别（多词加引号），图示阈值固定 0.5。开发集默认保存前 5 张图，`--vis -1` 保存全部，`--vis 0` 关闭。`dev --limit 1` 快速验证单张，输出单独存放，不改变正式阈值。`test` 要求先完成同一分辨率的完整开发集实验。

## 重建环境和数据

已有兼容 CUDA 的 torch、torchvision 时，从对应 Python 创建虚拟环境。本机基于 Python 3.14、torch 2.15.0+cu132、torchvision 0.29.2+cu132。

```powershell
& ~/miniconda3/envs/cv/python.exe -m venv --system-site-packages .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py prepare.py model
& $py prepare.py data
& $py -m unittest -v
```

- 模型从 ModelScope `facebook/sam3` 下载，仅取 Transformers 所需文件与许可证，跳过重复的 `sam3.pt`。请遵守 `models/sam3/LICENSE`。
- 数据默认从 Hugging Face `isentropic/FSC147` 下载三个标注文件和选中图片。若有相同目录结构的 ModelScope 仓库，可改用 `prepare.py data --ms-data 用户名/仓库名`。本地已有原始数据可用 `prepare.py data --offline`。默认不下载密度图或训练集。
- `prepare.py data --seed 42 --dev 30 --test 200` 先对文件名排序再分别打乱官方 val 和 test，生成 `data/FSC147/dev.json` 与 `test.json`。`--dev 0 --test 0` 取完整验证集和测试集，会重写清单。不同实验建议设置独立 `--out`。不要把子集成绩当作完整 FSC-147 成绩。
- 类别来自 `ImageClasses_FSC147.txt`，原样保留多词提示。GT 取 `annotation_FSC147_384.json` 中点标注长度。模型只接收图片和类别，不使用点坐标、框或真实数量。

## 实验与文件

默认按单图 BF16 推理，输入 1008×1008。显存不足时给 dev 和 test 都加 `--size 840` 或 `--size 560`。输出位于 `runs/<分辨率>/<split>/`。

| 文件 | 内容 |
|---|---|
| predictions.csv | 文件名、提示词、真实数、阈值、预测数、有符号误差（预测减真实）、候选上限、耗时、显存、缓存名 |
| metrics.csv | 各阈值的 MAE、RMSE、完全正确率和 MAPE（后两项为百分数），平均有符号误差、少计与多计张数等 |
| thresholds.png、selected.json | 开发集曲线与选定阈值。依次按 MAE 最低、RMSE 最低、接近 0.5 选择。测试集只用该阈值 |
| density.csv | 按 GT 分为 0–9、10–99、100–200、201 及以上，跳过空组 |
| JPG、*_scores.csv | 彩色实例、编号与编号对应的置信度。超过 30 个时图内只写编号。空掩码无可绘制像素，仍按通过置信度的实例计数 |

实例分数为分类与存在性两个 sigmoid 值的乘积。严格大于阈值才计数。一次前向计算覆盖 0.1 至 0.9，像素概率经双线性插值后固定以 0.5 二值化。整图推理最多 200 个候选，保留超过上限的样本并报告 `above_capacity`。不做切片、去重或按真实数量截断。MAPE 排除 GT 为 0 的图，`MAPE_n` 给出有效张数。少计和多计是图级统计，无法据此认定具体误检、漏检数。

`runs/<分辨率>/cache/` 按图片内容和提示词缓存分数大于 0.1 的实例，降序排列。每张图完成就保存，重跑自动续算。更换权重、精度或预处理时请使用新 `--out` 避免误用缓存。时间包含预处理、模型、CPU 分批还原和位打包，不含模型加载、读图、文件写入与画图。首图含冷启动开销。缓存复用原测量值。显存取 PyTorch 峰值 allocated MiB，不等于整卡占用。

```python
import numpy as np
# file 为 predictions.csv 的 cache 列对应的完整路径，width 为原图宽度
with np.load(file) as data:
    keep = data['scores'] > 0.5
    masks = np.unpackbits(data['masks'][keep], axis=-1, count=width)
```
