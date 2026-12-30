# Task 2 · Qwen3.8-Flash 直接计数

使用小组给定的 FSC-147 Dev30 开发集。模型每次只收到一张原始 JPEG 和对应的英文类别问题，不使用历史对话、SAM 3、裁剪、放大、点标注或真实数量。

## 实验结果

| 真实数量 | 样本数 | MAE ↓ | RMSE ↓ | 完全正确 |
|---|---:|---:|---:|---:|
| 7–20 | 8 | 1.00 | 1.66 | 4/8 |
| 21–50 | 7 | 14.57 | 21.67 | 1/7 |
| 51–100 | 7 | 44.43 | 48.81 | 0/7 |
| 101–200 | 8 | 75.38 | 93.09 | 0/8 |
| **全部** | **30** | **34.13** | **54.56** | **5/30（16.67%）** |

本次低估 20 张、高估 5 张。真实数量在 101–200 的 8 张图全部低估。每组只有 7–8 张图，结果仅代表本次开发集。首图曾返回 HTTP 403，重试成功后保留首次有效预测。30 次成功请求平均耗时 857.8 毫秒，共使用 7,912 tokens。

[预测 CSV](results/dev30_predictions.csv) · [模型配置和提示词](results/config.json) · [原始评分输出](results/score.txt) · [分组统计](results/summary.json)

**跨方法比较前请先核对图片 ID。** 本次沿用组员提供的 `Task2_dev30_with_scoring.zip` 中的清单，文件名为预测表里的 `id` 加上 `.jpg`。在提交 `82eca3f` 的 Task 1 准备脚本中，默认参数为 `--seed 42 --dev 30`。用仓库对应的 FSC-147 验证集按该脚本生成的 30 个 ID 与本次清单重合 0 个。若使用自定义的 SAM 3 清单，请以实际 ID 和类别为准。

## 复核结果

在仓库根目录使用 Python 3.10 或更高版本。把小组原始数据包解压到 `data/dev30/`，保留 `input/` 和 `scoring/` 两个子目录。不要修改清单、图片和评分文件的字节内容。原始图片、真实答案和本地请求日志均未随代码发布。

以下命令不调用模型，无需 API Key。第一条使用组员的原始评分脚本，第二条独立计算总分和分组指标，写入本地 `results/task2/rescore/`。

```sh
python3 data/dev30/scoring/score.py dev30 task2/results/dev30_predictions.csv
python3 task2/dev30_summary.py data/dev30 task2/results/dev30_predictions.csv results/task2/rescore --currency CNY
```

MAE 为每张图绝对误差的平均值。RMSE 为误差平方的平均值再开平方，对少数严重计数错误更敏感。完全正确率统计预测恰好等于真实数量的图像比例。

## 运行推理

安装依赖后即可运行离线测试。测试使用临时数据和模拟响应，不需要下载数据或配置凭证。

```sh
python3 -m pip install -r task2/requirements.txt
python3 -m unittest discover -s task2 -v
```

使用百炼北京地域的 `qwen3.8-flash`，关闭思考，温度 0，最大输出 64 tokens。类别词形和提示词均来自小组清单及说明。

```text
Count the visible instances of the category "{label}" in this image. Count each instance once. Return only a non-negative integer.
```

在本机配置环境变量 `DASHSCOPE_API_KEY`，或在仓库根目录的私有 `.env` 中设置同名变量。`--run` 会产生实际请求，可能按量计费。先执行第一条检查数据，第二条才会调用 API。

```sh
python3 task2/run_qwen_dev30.py
python3 task2/run_qwen_dev30.py --run
```

输出保存在 `results/task2/dev30_qwen/`。脚本跳过成功记录，失败留空。检查失败原因后可加 `--retry-failed` 重试。需要独立新实验时用 `--out` 指定新目录。获得全部 30 条有效预测后自动评分并对照组员脚本。若保留了完整的本地 responses 日志，还可以逐条核对原始整数回答、图片哈希、耗时、用量和评分。

```sh
python3 task2/verify_qwen.py results/task2/dev30_qwen data/dev30
```

`latency_ms` 为成功 HTTP 请求的耗时。`cost` 为按北京地域标价估算的人民币费用，未计入免费额度和优惠。实际扣费以账单为准。模型参数与费率见[百炼模型说明](https://help.aliyun.com/zh/model-studio/qwen3-8-flash)。

数据来自 [FSC-147](https://huggingface.co/datasets/isentropic/FSC147)。组员提供实验清单与原始评分脚本，推理、测试和复核代码由 Codex 辅助编写。
