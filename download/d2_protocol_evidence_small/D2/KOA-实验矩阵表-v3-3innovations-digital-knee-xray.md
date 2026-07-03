# KOA 跨域泛化实验矩阵表 v3（三创新正式版，Digital Knee X-ray Images 版）

适用版本：本表对应 [koa-thesis-framework-package-v3-3innovations-digital-knee-xray.md](C:\Users\Administrator\Documents\Codex\2026-06-17\skill-creator-c-users-administrator-codex\outputs\koa-thesis-framework-package-v3-3innovations-digital-knee-xray.md)。

## 命名说明

- 本版继续按正式 `3` 个创新组织。
- 创新 1：`NCBT + IDSP-AE` 结构保留中间域表征。
- 创新 2：面向 KL 邻近等级混淆的有序原型校准与定向阈值细化。
- 创新 3：少样本目标域选择性有序校准微调。
- 与上一版相比，本版唯一结构性变化是目标域数据集切换为已验证存在的本地目录 `F:\MedImage\KOA\Digital Knee X-ray Images`，并同步收紧数据切分假设。

## 1. 固定协议

### 数据与任务

- 源域逻辑名：`KneeXrayData-kneeKL224`
- 目标域逻辑名：`DigitalKneeXrayImages-F`
- 目标域本地路径：`F:\MedImage\KOA\Digital Knee X-ray Images`
- 目标域标签逻辑名：`DigitalKneeXrayImages-folder-labels`
- 任务：膝关节 X 线 `KL` 五级分类
- 默认底座：`KL-FuseNet`
- 目标域标签来源：文件夹名映射
  - `0Normal -> KL0`
  - `1Doubtful -> KL1`
  - `2Mild -> KL2`
  - `3Moderate -> KL3`
  - `4Severe -> KL4`

### 目标域已验证摘要

| Class folder | KL label | Count |
| --- | --- | --- |
| `0Normal` | `KL0` | `514` |
| `1Doubtful` | `KL1` | `477` |
| `2Mild` | `KL2` | `232` |
| `3Moderate` | `KL3` | `221` |
| `4Severe` | `KL4` | `206` |

- 总图像数：`1650`
- 文件类型：当前仅发现 `png`
- 元数据状态：当前未发现 `csv/xlsx/json/txt` 等患者级索引文件

### 协议命名

- `Protocol A`：`zero-shot external generalization`
  - 对应实验：`M0-M4`
  - 规则：训练后直接测目标域，不允许目标域参数更新
- `Protocol B`：`ordinal-aware zero-shot refinement`
  - 对应实验：`M5-M9`
  - 规则：仍然只在源域训练，但分类头和判别机制显式建模 KL 序关系
- `Protocol C`：`few-shot target-domain selective calibration`
  - 对应实验：`C0-C4`
  - 规则：允许访问极少量带标签 `target-support`，但 `target-test` 严格隔离

### 目标域切分规则

- 优先协议：若后续补到 patient ID 元数据，则采用病例级分层切分
- 当前协议：在缺少 patient ID 元数据的前提下，暂采用分层图像级切分
- `target-support` 与 `target-test` 必须在导入后一次性固定，不能边看结果边重划
- 切分前先做精确重名检查和文件哈希去重；若发现重复图像，先去重再切分
- 主报告固定两档：`5-shot/class` 与 `10-shot/class`
- 以当前类样本量看，`5-shot/class` 与 `10-shot/class` 都可执行
- 如资源允许，可补 `20-shot/class` 作为附录扩展
- 每个 `support size` 至少重复 `3` 次不同抽样；最终论文建议升到 `5` 次
- 同一轮 `support split` 必须在 `C0-C4` 之间共享，不能换样本再比

### 防泄漏与公平性规则

- `target-test` 标签不得用于 `model selection / hyperparameter tuning / early stopping`
- `support size`、训练轮数上限、优化器、学习率日程在看 `target-test` 前预注册
- `Protocol A` 与 `Protocol B` 的主结果只回答零样本问题，不与 `Protocol C` 混成同一张主表直接排序
- `C1-C4` 之间除“允许更新的参数集”外，其余训练预算保持一致
- `Protocol C` 必须统一从 `M9` 起跑，不能一会儿从 `M8` 起，一会儿从 `M9` 起
- 当前正文不得写“病例级严格无泄漏”作为既成事实；只能写“若补到 patient ID，则升级为病例级切分”
- 统计单位当前按图像级汇总；如果后续获得病例索引，主结果需要整体重跑并替换

### 推荐起步超参口径

| Item | Recommended default |
| --- | --- |
| `Protocol B` start point | `M4`，即 `Innovation 1 backbone` |
| `Protocol C` start point | `M9`，即 `Innovation 1 + Innovation 2` |
| Optimizer | `AdamW` |
| Max epochs | `20-30`，在看 `target-test` 前固定 |
| Batch rule | `Protocol C` 使用 `full-support batch` 或固定小批次，但 `C1-C4` 一致 |
| Augmentation | 确定性预处理，不在主结果里引入强随机增强 |
| Weight decay | `1e-4` 作为起步值 |
| Logging | 记录每轮 `support loss`、参数更新量、`target-test` 一次性指标 |

## 2. Protocol A：Innovation 1 主线

| ID | Group | Model / Protocol | Target support labels | Main comparison | Answer which question | Report metrics | Expected conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `M0` | Source sanity | `KL-FuseNet` 在源域 `val/test` 上训练与评估 | No | None | 检查源域训练流程是否正常 | `QWK`, `Macro-F1`, per-class recall | 源域内部结果稳定，可作为后续起点 |
| `M1` | Zero-shot baseline | `KL-FuseNet` source-only 直接测目标域 | No | `M0` | 建立目标域 `zero-shot` 起点 | `QWK`, `Grade MAE`, `Macro-F1`, `OVR Macro-AUC` | 明确目标域域偏移存在 |
| `M2` | Ablation-1 | `KL-FuseNet + NCBT only` | No | `M1` | 检查 `NCBT` 是否单独有效 | `QWK`, `Grade MAE` | 作为结构编码单部件消融 |
| `M3` | Ablation-2 | `KL-FuseNet + IDSP-AE only` | No | `M1` | 检查 `IDSP-AE` 是否单独有效 | `QWK`, `Grade MAE` | 作为中间域映射单部件消融 |
| `M4` | Innovation 1 | `KL-FuseNet + NCBT + IDSP-AE` | No | `M1`, `M2`, `M3` | 回答 `RQ1` | `QWK`, `Grade MAE`, `Macro-F1`, `OVR Macro-AUC` | 若整体优于 `M1/M2/M3`，则创新 1 成立 |

## 3. Protocol B：Innovation 2 主线

| ID | Group | Model / Protocol | Target support labels | Ordinal mechanism | Main comparison | Answer which question | Report metrics | Expected conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `M5` | Ordinal baseline-1 | `KL-FuseNet + ordinal head` | No | ordinal head only | `M1` | 检查纯有序判别是否有效 | `QWK`, `Grade MAE` | 提供最弱序关系对照 |
| `M6` | Ordinal baseline-2 | `KL-FuseNet + prototype calibration` | No | prototype-only | `M1`, `M5` | 检查原型约束是否有效 | `QWK`, `Grade MAE`, `adjacent confusion rate` | 提供原型约束对照 |
| `M7` | Innovation 2 only | `KL-FuseNet + ordinal prototype calibration + directed cutpoint refinement` | No | prototype + cutpoint | `M1`, `M5`, `M6` | 检查创新 2 单独是否成立 | `QWK`, `Grade MAE`, `Macro-F1`, `adjacent confusion rate` | 若优于 `M5/M6`，则创新 2 单独成立 |
| `M8` | Combined baseline | `Innovation 1 backbone + ordinal head` | No | stronger backbone + ordinal head | `M4`, `M5` | 检查强表征加普通有序头部的上界 | `QWK`, `Grade MAE`, `OVR Macro-AUC` | 为 `M9` 提供强对照 |
| `M9` | Innovation 1 + Innovation 2 | `Innovation 1 backbone + ordinal prototype calibration + directed cutpoint refinement` | No | full zero-shot ordinal model | `M4`, `M7`, `M8` | 回答 `RQ2` 并完成零样本总闭环 | `QWK`, `Grade MAE`, `Macro-F1`, `OVR Macro-AUC`, `adjacent confusion rate` | 若优于 `M4/M7/M8`，则创新 1 和创新 2 形成互补 |

## 4. Protocol C：Innovation 3 主线

说明：本线是正式第三创新。所有 `C0-C4` 必须以 `M9` 为统一起点。

| ID | Group | Model / Protocol | Support labels | Updated params | Main comparison | Answer which question | Report metrics | Expected conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `C0` | Few-shot start point | `M9` 直接评估，不做目标域更新 | `0` | None | `M9` | 建立创新 3 的起点 | `QWK`, `Grade MAE`, `Macro-F1`, `OVR Macro-AUC` | 作为少样本校准前基线 |
| `C1` | Cutpoint-only calibration | `M9 + target-support cutpoint tuning` | `5-shot/class`, `10-shot/class` | cutpoints only | `C0` | 检查最轻量目标域阈值校准是否有效 | `QWK`, `Grade MAE`, `support efficiency` | 预期最稳、成本最低 |
| `C2` | Head-only recalibration | `M9 + target-support ordinal head tuning` | same as `C1` | ordinal head only | `C0`, `C1` | 检查只调头部是否优于只调阈值 | `QWK`, `Grade MAE`, `Macro-F1` | 可能提升，但过拟合风险高于 `C1` |
| `C3` | Prototype recentering plus cutpoint | `M9 + target-support prototype centers + cutpoints` | same as `C1` | prototype centers + cutpoints | `C0`, `C1`, `C2` | 检查结构化目标域重校准是否更强 | `QWK`, `Grade MAE`, `adjacent confusion rate`, `support efficiency` | 预期作为创新 3 的主版本 |
| `C4` | Selective fine-tuning | `M9 + last block + ordinal head` | same as `C1` | last block + ordinal head | `C0-C3` | 检查更强微调是否值得额外风险 | `QWK`, `Grade MAE`, `Macro-F1`, `overfit gap` | 作为高风险扩展版本，不预设为主结果 |

## 5. 最小可执行闭环

如果你想先快速判断这版值不值得全部跑满，最小闭环只需要：

- `M1`
- `M4`
- `M7`
- `M9`
- `C0`
- `C1`
- `C3`

这 7 组已经足够回答：

- 创新 1 是否成立
- 创新 2 是否单独成立
- 创新 1 和创新 2 是否形成互补
- 创新 3 是否能在强零样本模型上继续提供低成本增量

只有当 `C1` 或 `C3` 已经看见稳定收益时，再去补 `C2/C4` 才划算。

## 6. 补充实验矩阵

| ID | Group | Purpose | Setup | Report metrics | Expected conclusion |
| --- | --- | --- | --- | --- | --- |
| `S1` | Seed robustness | 检查随机种子敏感性 | 对 `M1/M4/M7/M9/C1/C3` 跑 `3-5` seeds | mean, std, 95% CI | 关键结论不是偶然提升 |
| `S2` | Bootstrap CI | 给主指标提供置信区间 | 对 `M1/M4/M7/M9/C1/C3` 做 bootstrap | `QWK 95% CI` | 主结论统计上站得住 |
| `S3` | Per-class analysis | 防止只提升总体指标 | 对 `M1/M4/M7/M9/C1/C3` 报告各类 recall 和 confusion matrix | recall, confusion matrix | 不因总体提升而牺牲某些 KL 类别 |
| `S4` | Adjacent confusion audit | 检查邻近等级混淆是否下降 | 统计 `KL0/1`、`KL1/2`、`KL2/3`、`KL3/4` 的混淆率 | adjacent confusion rate | 创新 2 和创新 3 都应减少邻近等级错分 |
| `S5` | Support efficiency | 检查单位标注收益 | 统计 `Delta-QWK per labeled case`、`Delta-MAE per labeled case` | support efficiency | 证明创新 3 有真实部署价值 |
| `S6` | Support split sensitivity | 检查不同 support 抽样是否影响结论 | `5-shot/class`、`10-shot/class` 各重复 `3-5` 次 | mean, std, 95% CI | 结论不能只依赖某一次抽样运气 |
| `S7` | Overfit audit | 检查 support 过拟合风险 | 比较 `support` 与 `target-test` 的差距 | overfit gap | `C4` 若明显过拟合，不应作为主结果 |
| `S8` | Failure case audit | 检查典型失败样本 | 人工审查错例 | qualitative examples | 说明方法边界与失效模式 |

## 7. 主结果落表建议

### 主结果表 1：Protocol A

- `M1`
- `M2`
- `M3`
- `M4`

### 主结果表 2：Protocol B

- `M5`
- `M6`
- `M7`
- `M8`
- `M9`

### 主结果表 3：Protocol C

- `C0`
- `C1`
- `C2`
- `C3`
- `C4`

### 稳定性表

- `M1`
- `M4`
- `M7`
- `M9`
- `C1`
- `C3`

## 8. 研究完成标准

除 `QWK` 相对 `source-only` 基线提升至少 `0.03` 且 `95% CI > 0` 外，建议再加 6 条：

- `M4` 必须稳定优于 `M1`，否则创新 1 不成立
- `M7` 必须优于 `M5/M6`，否则创新 2 不成立
- `M9` 必须优于 `M4/M7/M8`，否则创新 1 和创新 2 没有形成互补
- `C1` 必须优于 `C0`，否则“目标域轻量阈值校准”不成立
- `C3` 若不能优于 `C1/C2`，则创新 3 更像简单校准补丁而非结构化第三创新
- `support efficiency` 不能过低，且 `overfit gap` 不能失控，否则这条线不具备真实部署价值

## 9. 推荐执行顺序

1. 先跑 `M0` 和 `M1`。
2. 再跑 `M2/M3/M4`，先把创新 1 立住。
3. 再跑 `M5/M6/M7/M8/M9`，把创新 2 单独立住并与创新 1 装配闭环。
4. 然后跑 `C0/C1/C3`，先判断创新 3 是否值得深入。
5. 只有在 `C1/C3` 已经看到稳定收益时，再补 `C2` 和 `C4`。
6. 最后收尾 `S1-S8`。

## 10. 当前最稳的判断口径

- 当前目录结构支持把这份数据当成“带类目录标签的私有目标域”使用。
- 但在没有 patient ID 元数据之前，主结果应写成“分层图像级协议下的目标域泛化与校准结果”，不要直接拔高成病例级结论。
- 如果后续拿到患者级索引表，最应该优先重跑的是 `M1/M4/M7/M9/C1/C3` 这几组主结论实验。
