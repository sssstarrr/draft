# exp-draft-v2 下载取舍建议

生成日期：2026-06-28

## 总体结论

原项目总大小约 `518G`。如果目标是本地查看最终结果、写论文、复现最终 rule-router，**不建议下载全量项目**。

推荐下载：

```text
download/exp-draft-v2-D3-final-release/
```

该目录约 `4.6M`，包含最终结果、论文框架、实验矩阵、最终报告、预测 CSV、复现脚本和复现所需最小候选预测输入。

如果你想下载“较完整项目，但排除明显不需要的大 checkpoint”，下载：

```text
download/exp-draft-v2-light-no-heavy-checkpoints.tar.gz
```

该压缩包约 `139M`，解压后约 `272M`，保留代码、文档、final、小型结果 CSV 和 D2/recon，排除了最主要的重训练输出，也避免了把下载用压缩包再次打进压缩包。

当前 `final/` 已补入 GPT 提到的论文证据材料：

- `final/reports/evidence_gap_response_20260628.md`
- `final/artifacts/evidence_ablation_summary.csv`
- `final/artifacts/best_target_val_image_bootstrap_ci.json`
- `final/artifacts/best_target_test_image_bootstrap_ci.json`
- `final/scripts/bootstrap_ci_from_predictions.py`

## 大小来源

| Path | Size | 下载建议 | 原因 |
| --- | ---: | --- | --- |
| `final/` | `656K` | 必须下载 | 最终结果、报告、论文框架、实验矩阵都在这里。 |
| `download/exp-draft-v2-D3-final-release/` | `4.6M` | 推荐下载 | 最小自包含 release 包。 |
| `D3/experiments/` | `497G` | 不建议下载 | 大量 GPU 训练 run 和 epoch checkpoints；不需要复现最终 CSV 级 rule-router。 |
| `D3/t5/` | `3.4G` | 一般不下载 | 中间 checkpoint 输出；最终结果已由 CSV 固化。 |
| `D3/archive/` | `1.7G` | 一般不下载 | 历史归档，非最终链路必需。 |
| `D1/` | `12G` | 一般不下载 | 早期阶段训练输出，不支撑当前 final 包的复现。 |
| `D2/` | `5.2G` | 可选 | 若要追溯 D2 或查看重构图像可下载；最终 rule-router 不需要图像文件。 |
| `D2/recon/` | `99M` | 可选 | 只在需要查看重构图像或样本路径时下载。 |
| `D3` 中各 `prob_blend/stack/candidate_router` 小目录 | 多数 KB-MB 级 | 已纳入 release 的只保留必要 CSV | 复现 final 只需要候选预测 CSV，不需要完整训练输出。 |

## 明确不需要下载的内容

这些对最终结果查看、论文写作、final 复现都不是必要项：

- `D3/experiments/`
- `D3/t5/checkpoints/`
- `D3/archive/`
- `D1/a2/`
- `D1/a4/`
- `D1/a5/`
- `D2/c2/`
- `D2/c4/`
- 所有 `__pycache__/`
- 所有 `*.pyc`

## 如果仍想下载“较完整但不含大 checkpoint”的项目

建议使用 rsync exclude：

```bash
rsync -a --info=progress2 \
  --exclude 'D3/experiments/' \
  --exclude 'D3/t5/checkpoints/' \
  --exclude 'D3/archive/' \
  --exclude 'D1/a2/' \
  --exclude 'D1/a4/' \
  --exclude 'D1/a5/' \
  --exclude 'D2/c2/' \
  --exclude 'D2/c4/' \
  --exclude '**/__pycache__/' \
  --exclude '*.pyc' \
  /data/home/panxing/pythonProject/exp-draft-v2/ \
  ./exp-draft-v2-light/
```

## 如果只下载最终可发包

下载这个目录即可：

```text
/data/home/panxing/pythonProject/exp-draft-v2/download/exp-draft-v2-D3-final-release
```

或者下载压缩包，如果已生成：

```text
/data/home/panxing/pythonProject/exp-draft-v2/download/exp-draft-v2-D3-final-release.tar.gz
```

如果想下载较完整轻量项目：

```text
/data/home/panxing/pythonProject/exp-draft-v2/download/exp-draft-v2-light-no-heavy-checkpoints.tar.gz
```

如果只想补齐 D2 数据链路、划分审计、NCBT/IDSP-AE/recon 定义与少量样例图证据：

```text
/data/home/panxing/pythonProject/exp-draft-v2/download/d2_protocol_evidence_small.tar.gz
```

该包约 `1.0M`，包含 D2 audit/split/stage_summary/script/config/README/JSON/CSV、final 新增证据文件，以及每个 KL 类别各 5 张 `source_B_ncbt_idspae_recon_images` 样例图；不包含模型权重或全量图像。

## 风险提示

- 不建议直接删除原始 `D3/experiments/`，除非你确认以后不需要恢复每一轮 GPU 训练 checkpoint。
- 最终论文和结果复现不依赖这些 checkpoint；但如果要做“全训练过程审计”或重新导出某个候选模型预测，才需要保留它们。
