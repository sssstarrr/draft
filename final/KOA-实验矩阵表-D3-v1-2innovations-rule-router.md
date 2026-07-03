# KOA 跨域泛化实验矩阵表 D3 v1（两创新定稿版，Rule Router 版）

适用版本：本表对应 [thesis_framework_lock_d3_koa_cross_domain.md](thesis_framework_lock_d3_koa_cross_domain.md)。

对应最佳结果：`rule_router_round1_goal085_acc070`

整理日期：2026-06-28

## 命名说明

- 本版按正式 `2` 个创新组织，不再包装第三创新。
- 创新 1：面向跨域 KOA KL 分级的概率融合与序等级校准框架。
- 创新 2：相邻等级约束的分歧规则路由器。
- Protocol A 对应创新 1，目标是得到稳定默认预测器 `best13`。
- Protocol B 对应创新 2，目标是在 `best13` 上做受限、可审计、相邻等级 rule routing。
- Protocol C 仅作为补充审计与稳健性验证，不作为第三创新写入正文主张。
- 本版的核心写法是“验证集目标达成，target-test 相对上一最佳小幅改善，但 test 绝对泛化仍有限”。

## 1. 固定协议

### 数据与任务

- 源域逻辑名：`OAI/source`
- 源域输入链：`m4/source_A_ncbt_idspae_recon.csv`（固定 NCBT + IDSP-AE 重建源域）
- 目标域逻辑名：`Digital Knee X-ray/target`
- 目标域输入链：`D2/recon/source_B_ncbt_idspae_recon_images` + `D2/digital_knee_target_ncbt_idspae_recon_split.csv`
- 任务：膝关节 X-ray `KL` 五级分类
- 标签空间：`KL0`, `KL1`, `KL2`, `KL3`, `KL4`
- 目标域标签来源：文件夹名映射
- 当前最佳整理路径：`final/`
- 当前最佳原始路径：`D3/rule_router_round1_goal085_acc070`

### 目标域标签映射

| Class folder | KL label |
| --- | --- |
| `0Normal` | `KL0` |
| `1Doubtful` | `KL1` |
| `2Mild` | `KL2` |
| `3Moderate` | `KL3` |
| `4Severe` | `KL4` |

### 当前 D3 预测工件中的目标域切分统计

| Split | KL0 | KL1 | KL2 | KL3 | KL4 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `target-train` | 359 | 332 | 159 | 149 | 144 | 1143 |
| `target-val` | 77 | 71 | 34 | 32 | 31 | 245 |
| `target-test` | 77 | 71 | 34 | 32 | 31 | 245 |
| Total in current prediction artifacts | 513 | 474 | 227 | 213 | 206 | 1633 |

说明：

- 上表来自 `final/artifacts/best_target_*_predictions.csv` 的 `y_true` 字段。
- 当前统计是 D3 预测工件口径，不直接等同于原始数据集全部文件数。
- 当前文件中存在 `patient_id` 字段，但仍不把本结果表述为已完成严格病例级切分。
- 若后续补齐真实 patient ID 或 study ID，应优先重做切分审计，并重跑主结果。

### 协议命名

| Protocol | Name | Corresponding experiments | Target labels used for fitting | Target validation used for selection | Target test role |
| --- | --- | --- | --- | --- | --- |
| `Protocol A` | Cross-domain probability fusion and ordinal calibration | `A0-A6` | `target-train` 可用于拟合二级融合或校准器 | `target-val` 可用于模型选择 | 只做最终观察 |
| `Protocol B` | Adjacent-grade constrained disagreement rule routing | `B0-B6` | `target-train` 可用于统计候选规则与稳定性 | `target-val` 可用于规则选择 | 只做最终报告 |
| `Protocol C` | Supplementary audit and robustness checks | `S1-S9` | 视审计类型而定，但不得触碰 `target-test` 选择 | 只用于预注册审计 | 不参与任何选择 |

### 防泄漏与公平性规则

- `target-test` 标签不得用于训练、调参、规则搜索、阈值选择或模型选择。
- 最终模型选择依据是 `target-val` 是否达到预注册目标，而不是 `target-test` 表现。
- `target-train`、`target-val`、`target-test` 一旦固定，不允许边看 test 边重划。
- 所有 probability blend、stacking、cutpoint 和 rule router 的选择过程必须记录候选池、搜索空间和选择标准。
- Protocol A 与 Protocol B 可以进入正文主表；Protocol C 只能作为补充审计，不应被写成第三创新。
- 对外表述必须区分“验证目标达成”和“测试集全面泛化达成”。
- 当前 `patient_id` 来自 image-level fallback，不足以支撑严格病例级无泄漏切分表述。
- target-test bootstrap CI 仅按图像级重采样解释，不作为病例级置信区间。

### 当前目标门槛

| Item | Target threshold | Current final validation | Status |
| --- | ---: | ---: | --- |
| `QWK` | `>= 0.85` | 0.859822 | Pass |
| `Accuracy` | `>= 0.70` | 0.722449 | Pass |
| `Macro-F1` | `>= 0.70` | 0.718428 | Pass |

`target-test` 结果只作为泛化观察：`QWK=0.835946`、`Accuracy=0.600000`、`Macro-F1=0.578310`。

### 推荐起步超参口径

| Item | Recommended default |
| --- | --- |
| Default predictor | `best13 = D3/prob_blend_round13_randomlocal_goal085_acc070` |
| Final promoted router | `D3/rule_router_round1_goal085_acc070` |
| Candidate pool | `frontier6`, `routeaug6`, `formal4`, `blend1`, `blend2`, `blend3`, `cut6`, `softldcal`, `teacher11`, `subset18` |
| Maximum rule count | `3` |
| Candidate rule pool | `24` |
| Max thresholds per feature | `32` |
| Maximum class jump | `1`，即只允许相邻 KL 等级切换 |
| Selection split | `target-val` |
| Final report split | `target-test`，只报告一次，不参与选择 |
| Reproduction script | `final/scripts/search_rule_router_public_target.py` |

## 2. Protocol A：Innovation 1 主线

| ID | Group | Model / Protocol | Target-train labels | Main comparison | Answer which question | Report metrics | Expected conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `A0` | Data audit | 固定 D3 `target-train/val/test`，导出类别统计和路径审计 | No fitting | None | 数据链路是否清楚、目标域是否可评估 | class count, duplicate audit, split count | 建立后续实验的协议边界 |
| `A1` | Source-only baseline | 单一 source-trained 图像模型直接测 target（source 侧同样采用固定重建输入链） | No | `A0` | 跨域落差是否存在 | `QWK`, `Accuracy`, `Macro-F1`, `MAE` | 作为所有改进的零点 |
| `A2` | Candidate pool | 多个候选图像模型、teacher、TTA 或重构链路导出预测 | Optional fitting in allowed split | `A1` | 哪些候选模型有局部互补性 | same metrics, per-class recall | 候选不一定全局最优，但可提供局部信号 |
| `A3` | Static blend | 概率级 blend 与权重搜索 | Yes | `A1`, `A2` | 全局概率融合是否优于单模型 | `QWK`, `Accuracy`, `Macro-F1`, `MAE` | 若稳定提升，则支持跨域融合路线 |
| `A4` | Ordinal calibration | cutpoint、expected KL、stack/ordfeat 等序等级校准 | Yes | `A3` | KL 序关系特征是否改善边界错误 | `QWK`, `MAE`, adjacent confusion rate | 提供创新 1 的序关系证据 |
| `A5` | Innovation 1 anchor | `prob_blend_round13_randomlocal_goal085_acc070` 作为默认预测器 `best13` | Yes | `A1-A4` | 是否形成稳定默认预测器 | `QWK`, `Accuracy`, `Macro-F1`, `MAE` | 当前作为 Protocol B 的默认起点 |
| `A6` | Failure analysis | 分析 `best13` 剩余错误，重点看 KL0/1 与 KL1/2 | No new fitting | `A5` | 剩余错误是否集中在相邻等级 | confusion matrix, switch oracle, case audit | 为创新 2 提供动机 |

### Protocol A 当前已知锚点

| Run | Split | Accuracy | Macro-F1 | QWK | MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| `best13` | `target-val` | 0.697959 | 0.700144 | 0.849138 | 0.383673 |
| `best13` | `target-test` | 0.587755 | 0.570638 | 0.827875 | 0.485714 |

解释：

- `best13` 已经非常接近 D3 验证目标，但 `QWK` 和 `Accuracy` 仍略低于门槛。
- 继续做全局 blend 的边际收益已经下降，因此需要进入 Protocol B 的局部相邻等级修正。
- Innovation 1 的模块级拆解、`best13` 的真实组成和 AUC 口径已补充到：
  - `final/artifacts/innovation1_module_breakdown.csv`
  - `final/artifacts/d3_auc_summary.csv`
  - `final/reports/model_method_supplement_20260628.md`

## 3. Protocol B：Innovation 2 主线

| ID | Group | Model / Protocol | Target-train labels | Rule constraint | Main comparison | Answer which question | Report metrics | Expected conclusion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `B0` | Router baseline | 固定 `best13`，不做任何路由 | Yes, inherited from Protocol A | None | `A5` | 默认预测器的待修正缺口是多少 | `QWK`, `Accuracy`, `Macro-F1`, `MAE` | 提供创新 2 的直接对照 |
| `B1` | Single-rule conservative | 单条 `frontier6 1->0` 规则 | Yes | class diff `<=1` | `B0` | 一个低风险规则能否越过 QWK 门槛 | metrics, switch count | 可作为保守版本，但 Accuracy/Macro-F1 仍有限 |
| `B2` | Candidate disagreement pool | 从候选模型与 `best13` 的相邻分歧中生成单条规则 | Yes | class diff `<=1` | `B0`, `B1` | 哪些局部边界最有价值 | candidate rule metrics | 确定 KL0/1 与 KL1/2 是主要收益来源 |
| `B3` | Learned router controls | candidate router、residual router、selector、meta-router 等对照 | Yes | 可加或不加相邻约束 | `B0`, `B2` | 学习型路由是否比显式规则更稳 | metrics, overfit gap | 若不稳，则不作为最终主结果 |
| `B4` | Innovation 2 final | `rule_router_round1_goal085_acc070` 三条规则组合 | Yes | class diff `<=1`, max rules `3` | `B0-B3` | 受限规则路由是否能达成验证目标 | metrics, switch audit | 当前最终推荐结果 |
| `B5` | Rule-count ablation | `1-rule`, `2-rule`, `3-rule` 对照 | Yes | same as `B4` | `B4` | 最小规则数是否足够 | metrics, switch count | 证明最终规则不是无约束堆叠 |
| `B6` | Constraint ablation | 去掉相邻等级约束或放宽 `max_rules` 的对照 | Yes | relaxed | `B4` | 约束是否防止过拟合和不可解释跳变 | val-test gap, non-adjacent switch count | 若 test 不稳，不进入主结论 |

### Protocol B 当前最终规则

| Rule | Candidate | Switch | Feature | Condition | Validation role |
| --- | --- | --- | --- | --- | --- |
| `frontier6__1to0__ref_margin_ge_0p388644` | `frontier6` | `1 -> 0` | `best13 margin` | `>= 0.388644` | 修正一部分 KL0/KL1 低级别边界过预测 |
| `frontier6__2to1__ref_conf_le_0p394121` | `frontier6` | `2 -> 1` | `best13 confidence` | `<= 0.394121` | 修正低置信度 KL2/KL1 边界过预测 |
| `routeaug6__2to1__ref_conf_ge_0p530801` | `routeaug6` | `2 -> 1` | `best13 confidence` | `>= 0.530801` | 修正另一组高置信度 KL2/KL1 过预测 |

### Protocol B 当前已知锚点

| Run | Split | Accuracy | Macro-F1 | QWK | MAE | Switched samples |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `best13` | `target-val` | 0.697959 | 0.700144 | 0.849138 | 0.383673 | 0 |
| `rule_router_round1_goal085_acc070` | `target-val` | 0.722449 | 0.718428 | 0.859822 | 0.355102 | 7 |
| `best13` | `target-test` | 0.587755 | 0.570638 | 0.827875 | 0.485714 | 0 |
| `rule_router_round1_goal085_acc070` | `target-test` | 0.600000 | 0.578310 | 0.835946 | 0.469388 | 8 |

解释：

- 验证集相对 `best13`：`QWK +0.010684`、`Accuracy +0.024490`、`Macro-F1 +0.018283`。
- 测试集相对 `best13`：`QWK +0.008071`、`Accuracy +0.012245`、`Macro-F1 +0.007672`。
- 测试集有小幅正向改善，但绝对值仍不能支撑“全面解决跨域泛化”的结论。

### Protocol B 当前控制实验结论

| Control | Split | Accuracy | Macro-F1 | QWK | MAE | Conclusion |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `one-rule promoted` | `target-val` | 0.710204 | 0.707747 | 0.853346 | 0.371429 | 最强的正式 1-rule 结果已能跨过验证门槛，但整体仍弱于最终 3-rule |
| `one-rule promoted` | `target-test` | 0.591837 | 0.572247 | 0.830691 | 0.481633 | 相比 `best13` 小幅改善，但不如 2/3-rule |
| `single-rule conservative` | `target-val` | 0.702041 | 0.701535 | 0.851795 | 0.379592 | 只靠 1 条保守规则可以越过 QWK 门槛，但仍不满足完整验证门槛 |
| `single-rule conservative` | `target-test` | 0.583673 | 0.566164 | 0.829273 | 0.489796 | test 不优于三规则最终版 |
| `two-rule middle` | `target-val` | 0.718367 | 0.714514 | 0.855497 | 0.363265 | 更简洁的中间版本，也已正式跨过验证门槛 |
| `two-rule middle` | `target-test` | 0.595918 | 0.575346 | 0.834900 | 0.473469 | 比 1-rule 更稳，但仍略弱于最终 3-rule |
| `unconstrained max_class_diff=4` | `target-val` | 0.722449 | 0.718428 | 0.859822 | 0.355102 | 与最终 promoted router 完全一致 |
| `unconstrained max_class_diff=4` | `target-test` | 0.600000 | 0.578310 | 0.835946 | 0.469388 | 与最终 promoted router 完全一致 |

说明：

- `B5` 已正式完成，结果目录为：
  - `final/controls/rule_router_one_rule_max1/`
  - `final/controls/rule_router_two_rule_max2/`
- `B6` 已正式完成，结果目录为 `final/controls/rule_router_unconstrained_maxclassdiff4/`。
- 当前已经具备完整的 `1-rule -> 2-rule -> 3-rule -> relaxed` 证据链，而不是只剩单条保守规则与最终结果两端。
- 放宽到 `max_class_diff=4` 后，最佳规则仍然是当前 3 条相邻等级规则，没有额外非相邻跳级修正进入 promoted best result。
- 因此，当前最终结果不是因为“强行加相邻等级限制才碰巧成立”；更合理的解释是，真正有价值的修正本身就集中在相邻 KL 边界。

## 4. Protocol C：补充审计与稳健性验证

说明：本线不是第三创新，只用于让论文证据更稳。

| ID | Group | Purpose | Setup | Main comparison | Report metrics | Expected conclusion |
| --- | --- | --- | --- | --- | --- | --- |
| `S1` | Reproduction audit | 检查最终结果能否复现 | 运行 `final/scripts/search_rule_router_public_target.py` | `final/artifacts/` | exact metrics match | 证明整理结果可复现 |
| `S2` | Switch audit | 检查每个被规则修改的样本 | 查看 train/val/test `*_switch_audit.csv` | `B0`, `B4` | switch count, from-to distribution | 证明规则是局部、可审计修改 |
| `S3` | Per-class analysis | 防止只提升总体指标 | 对 `B0/B4` 输出 per-class recall 与 confusion matrix | `B0`, `B4` | recall, confusion matrix | 观察 KL1/KL2 是否仍是瓶颈 |
| `S4` | Adjacent confusion audit | 检查相邻等级混淆是否下降 | 统计 `KL0/1`, `KL1/2`, `KL2/3`, `KL3/4` | `B0`, `B4` | adjacent confusion rate | 支撑创新 2 的序关系主张 |
| `S5` | Bootstrap CI | 给主指标提供置信区间 | 对 `target-val/test` 做 bootstrap | `B0`, `B4` | `QWK 95% CI`, `Accuracy 95% CI` | 判断小幅 test 提升是否稳定 |
| `S6` | Rule-count sensitivity | 检查规则数量敏感性 | `1-rule`, `2-rule`, `3-rule` | `B4` | metrics, switch count | 证明 `max_rules=3` 是合理折中 |
| `S7` | Constraint sensitivity | 检查相邻约束必要性 | 放宽或移除 `max_class_diff=1` | `B4` | val-test gap, non-adjacent errors | 若放宽后过拟合，则支持受限设计 |
| `S8` | Leakage audit | 检查 test 未参与选择 | 复核脚本参数、输出时间线、候选选择记录 | all main runs | audit checklist | 保障论文协议安全 |
| `S9` | Patient-level sensitivity | 如果后续拿到真实 patient ID，则重做切分 | patient-level split rerun | current image-level split | all main metrics | 决定是否升级为病例级结论 |

## 5. 最小可执行闭环

如果只想保留一条论文主线，最小闭环建议固定以下实验：

| ID | Why keep it |
| --- | --- |
| `A0` | 固定数据链路和防泄漏边界 |
| `A1` | 证明跨域 baseline 和域偏移存在 |
| `A5` | 固定创新 1 的默认预测器 `best13` |
| `A6` | 证明剩余错误集中在相邻 KL 等级 |
| `B0` | 提供创新 2 的直接对照 |
| `B4` | 最终达到验证目标的主结果 |
| `S1` | 保证结果可复现 |
| `S2` | 保证路由修改可审计 |
| `S3` | 提供类别级错误证据 |
| `S5` | 给主要指标加置信区间 |

这 10 组足够回答：

- 跨域偏移是否真实存在。
- 创新 1 是否提供稳定默认预测器。
- 创新 2 是否能在不碰 `target-test` 的情况下补上验证目标缺口。
- 最终 test 结果是否只是验证过拟合，还是至少有小幅同向改善。

## 6. 主结果落表建议

### 主结果表 1：数据集与协议统计

- `target-train/val/test` 样本数
- 每个 KL 类别样本数
- 是否有真实 patient ID
- 是否做重复图像和路径审计

### 主结果表 2：Protocol A，创新 1

- `A1`: source-only baseline
- `A2`: strongest single candidates
- `A3`: probability blend
- `A4`: ordinal calibration / cutpoint / stack variants
- `A5`: `best13`

### 主结果表 3：Protocol B，创新 2

- `B0`: `best13`
- `B1`: one-rule conservative router
- `B3`: learned router controls
- `B4`: final constrained rule router
- `B5`: rule-count ablation
- `B6`: constraint ablation

### 主结果表 4：最终对照摘要

| Run | Val QWK | Val Acc | Val Macro-F1 | Test QWK | Test Acc | Test Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `best13` | 0.849138 | 0.697959 | 0.700144 | 0.827875 | 0.587755 | 0.570638 |
| `rule_router_round1_goal085_acc070` | 0.859822 | 0.722449 | 0.718428 | 0.835946 | 0.600000 | 0.578310 |
| Delta | +0.010684 | +0.024490 | +0.018283 | +0.008071 | +0.012245 | +0.007672 |

### 稳定性与审计表

- `S1`: reproduction exact match
- `S2`: switch audit
- `S3`: per-class recall / confusion matrix
- `S4`: adjacent confusion audit
- `S5`: bootstrap CI
- `S8`: no-test-leakage audit

当前已补充文件：

- `final/artifacts/evidence_ablation_summary.csv`
- `final/artifacts/best_target_val_image_bootstrap_ci.json`
- `final/artifacts/best_target_test_image_bootstrap_ci.json`
- `final/artifacts/innovation1_module_breakdown.csv`
- `final/artifacts/d3_auc_summary.csv`
- `final/artifacts/rule_switch_case_examples.csv`
- `final/reports/evidence_gap_response_20260628.md`
- `final/reports/model_method_supplement_20260628.md`
- `final/controls/rule_router_one_rule_max1/`
- `final/controls/rule_router_two_rule_max2/`
- `final/controls/rule_router_unconstrained_maxclassdiff4/`
- `final/reports/final_evidence_resolution_summary_20260628.md`

## 7. 研究完成标准

### 创新 1 成立标准

- `A5` 必须优于或至少稳定强于 source-only 与单候选模型。
- `A5` 应能显著缩小跨域验证性能缺口，并接近 D3 验证目标。
- `A5` 的失败样本应显示出可解释的相邻 KL 等级边界问题，而不是随机崩溃。

### 创新 2 成立标准

- `B4` 必须在 `target-val` 上超过 `B0`。
- `B4` 必须达到当前 D3 验证目标：`QWK >= 0.85`、`Accuracy >= 0.70`、`Macro-F1 >= 0.70`。
- `B4` 的规则必须只做相邻等级切换，且有 switch audit。
- `B4` 在 `target-test` 上不应出现明显负迁移；当前结果为小幅正向改善。

### 论文主张边界

- 可以写：当前 D3 public-target 协议下，验证目标已由受限相邻等级 rule router 达成。
- 可以写：`target-test` 相对上一最佳有小幅提升。
- 不应写：模型已经全面达到 `QWK>=0.85 / Accuracy>=0.70 / Macro-F1>=0.70` 的 test 泛化目标。
- 不应写：已经完成严格 patient-level 无泄漏结论，除非后续补齐真实 patient ID 并重跑。

## 8. 推荐执行顺序

1. 固定 `A0` 数据切分、类别统计和防泄漏边界。
2. 汇总 `A1-A4`，说明从 source-only 到融合/序校准的演进。
3. 固定 `A5=best13`，作为创新 1 的最终默认预测器。
4. 基于 `A6` 错误分析，说明为什么进入相邻等级分歧路由。
5. 跑 `B1-B3`，证明单规则和学习型 router 的优缺点。
6. 固定 `B4=rule_router_round1_goal085_acc070`，只用 `target-val` 做最终选择。
7. 对 `B4` 做 `S1-S5` 审计。
8. 最后一次性报告 `target-test`，并在论文中保守解释。
9. 若后续拿到真实 patient ID，再执行 `S9`，不要直接沿用当前图像级结论。

## 9. 当前最稳的判断口径

- D3 最终结果可以作为“验证目标达成”的主结果使用。
- 论文创新点应锁定为两个：概率融合与序等级校准、相邻等级约束分歧路由。
- 规则路由器是二级预测选择器，不是更强的一阶图像 backbone。
- `target-test` 指标显示方法方向有效但泛化仍有限，所以最稳写法是“验证达标 + test 同向小幅改善 + 泛化风险仍存在”。
- 如果要进一步增强论文说服力，优先补 `S3-S5`，而不是继续无边界新增模型实验。
