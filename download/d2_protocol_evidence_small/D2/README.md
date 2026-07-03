# D2 Digital Knee Target Experiments

- 目标域：`Digital Knee X-ray Images`（当前以 `source_B` 本地目录为准）。
- 当前协议：先按 `image_hash` 去重，再做分层图像级 `train/val/test`，不声称病例级无泄漏。
- 原始 split：`/data/home/panxing/pythonProject/exp-draft-v2/D2/digital_knee_target_raw_split.csv`
- raw->IDSP-AE recon split：`/data/home/panxing/pythonProject/exp-draft-v2/D2/digital_knee_target_idspae_recon_split.csv`
- raw->NCBT->IDSP-AE recon split：`/data/home/panxing/pythonProject/exp-draft-v2/D2/digital_knee_target_ncbt_idspae_recon_split.csv`

## Protocol A / B 主结果

| 阶段 | 分组 | QWK | Macro-F1 | MAE | Adj.Err | AUC | ECE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | Protocol A | `0.5122` | `0.2581` | `1.0204` | `0.4939` | `0.7454` | `0.4055` |
| M2 | Protocol A | `0.6817` | `0.3993` | `0.7714` | `0.4082` | `0.7735` | `0.1947` |
| M3 | Protocol A | `0.5796` | `0.3550` | `0.9143` | `0.4122` | `0.7526` | `0.2720` |
| M4 | Protocol A | `0.6535` | `0.3901` | `0.8122` | `0.4082` | `0.7676` | `0.2297` |
| M5 | Protocol B | `0.5549` | `0.3104` | `0.9469` | `0.4735` | `0.6815` | `0.5451` |
| M6 | Protocol B | `0.6283` | `0.3323` | `0.8490` | `0.4612` | `0.7108` | `0.4421` |
| M7 | Protocol B | `0.6261` | `0.3290` | `0.8612` | `0.4939` | `0.7115` | `0.4561` |
| M8 | Protocol B | `0.5604` | `0.3302` | `0.9469` | `0.4408` | `0.7134` | `0.5180` |
| M9 | Protocol B | `0.5663` | `0.3213` | `0.9388` | `0.4571` | `0.7209` | `0.5422` |

## Protocol C 均值结果

| 阶段 | shot/class | QWK mean | QWK std | Macro-F1 mean | MAE mean | support efficiency | overfit gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | `5` | `0.5779` | `0.0019` | `0.3292` | `0.9306` | `0.0005` | `0.1469` |
| C2 | `5` | `0.6008` | `0.0100` | `0.3151` | `0.8803` | `0.0014` | `0.1321` |
| C3 | `5` | `0.6265` | `0.0277` | `0.3525` | `0.8463` | `0.0024` | `0.2150` |
| C4 | `5` | `0.5996` | `0.0162` | `0.3127` | `0.8830` | `0.0013` | `0.1587` |
| C1 | `10` | `0.5742` | `0.0089` | `0.3252` | `0.9333` | `0.0002` | `0.0992` |
| C2 | `10` | `0.6021` | `0.0117` | `0.3151` | `0.8789` | `0.0007` | `0.0834` |
| C3 | `10` | `0.6568` | `0.0215` | `0.3744` | `0.7687` | `0.0018` | `0.1484` |
| C4 | `10` | `0.6054` | `0.0180` | `0.3138` | `0.8762` | `0.0008` | `0.1037` |

## 当前结论

- `Protocol A/B` 当前 `QWK` 最优是 `M2`，`QWK=0.6817`，`MAE=0.7714`。
- 创新 1：`M4` 相比 `M1` 明显更好（`QWK +0.1412`，`MAE -0.2082`），但没有超过 `M2`。
- 创新 2：`M7` 高于 `M5`，但没有超过 `M6`；`M9` 也没有超过当前最强零样本对照。
- 创新 3：当前均值最优是 `C3` `shot=10`，`QWK=0.6568`，相对 `C0=M9` 提升 `+0.0905`。
- `C3` 是当前最值得保留的目标域少样本版本，但 `overfit gap` 也明显高于 `C1`，写作时要同时报告收益和风险。

## 结果口径

- `M4 > M1` 用于判断创新 1 是否成立。
- `M7 > M5/M6`、`M9 > M4/M7/M8` 用于判断创新 2 是否成立及是否与创新 1 互补。
- `C1/C3` 相对 `C0` 的提升用于判断创新 3 是否值得保留为主线。
- `support efficiency` 定义为 `Delta-QWK / support_count`。
- `overfit gap` 定义为 `support_qwk - test_qwk`。

- Protocol A/B 主表：`/data/home/panxing/pythonProject/exp-draft-v2/D2/protocol_ab_main_table.csv`
- Protocol C 主表：`/data/home/panxing/pythonProject/exp-draft-v2/D2/protocol_c_main_table.csv`
- Protocol C 均值表：`/data/home/panxing/pythonProject/exp-draft-v2/D2/protocol_c_mean_table.csv`
- 汇总 JSON：`/data/home/panxing/pythonProject/exp-draft-v2/D2/d2_experiment_summary.json`
- 审计：`/data/home/panxing/pythonProject/exp-draft-v2/D2/d2_protocol_audit.json`
