# D3 最佳结果整理

整理日期：2026-06-28

本目录整理的是当前 D3 实验中达到活跃验证目标的最佳结果。

目标门槛：

- `Validation QWK >= 0.85`
- `Validation Accuracy >= 0.70`
- 同时关注 `Macro-F1` 和目标域泛化，不把训练集指标作为主要判断依据。

最终推荐结果：

- 方法名：`rule_router_round1_goal085_acc070`
- 原始路径：`D3/rule_router_round1_goal085_acc070`
- 整理路径：`final/`

## 1. 结论摘要

当前最佳结果已经达到本轮验证集目标：

| Split | Accuracy | Macro-F1 | QWK | MAE |
| --- | ---: | ---: | ---: | ---: |
| Train | 0.858268 | 0.747501 | 0.960292 | 0.142607 |
| Validation | 0.722449 | 0.718428 | 0.859822 | 0.355102 |
| Test | 0.600000 | 0.578310 | 0.835946 | 0.469388 |

和上一轮最强结果 `prob_blend_round13_randomlocal_goal085_acc070` 相比：

| Run | Val QWK | Val Acc | Val Macro-F1 | Test QWK | Test Acc | Test Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous best: `prob_blend_round13_randomlocal_goal085_acc070` | 0.849138 | 0.697959 | 0.700144 | 0.827875 | 0.587755 | 0.570638 |
| Final best: `rule_router_round1_goal085_acc070` | 0.859822 | 0.722449 | 0.718428 | 0.835946 | 0.600000 | 0.578310 |
| Delta | +0.010684 | +0.024490 | +0.018283 | +0.008071 | +0.012245 | +0.007672 |

因此可以严谨表述为：

> 在当前 D3 public-target 协议下，验证集目标 `QWK >= 0.85` 与 `Accuracy >= 0.70` 已通过受限规则路由器达到；目标测试集表现也较上一最佳结果小幅提升，但绝对测试性能仍提示跨域泛化空间很大。

补充说明：

- 论文证据补强所需的图像链路审计、image-level split 边界、ablation 汇总、bootstrap CI 都已经整理进 `final/`。
- `1-rule`、`2-rule`、`3-rule` 和放宽约束 `max_class_diff=4` 的正式控制目录都已落盘，当前中间层证据链完整。
- “去掉相邻等级约束”的对照也已正式补跑并落盘到 `final/controls/rule_router_unconstrained_maxclassdiff4`。
- 该无约束对照的最佳结果与当前最终结果完全一致，说明当前被提升的最佳规则本身已经是局部相邻等级规则，不依赖额外的非相邻跳级修正。
- D3 的 OVR macro-AUC 也已从最终预测 CSV 正式计算并汇总到 `final/artifacts/d3_auc_summary.csv`，作为补充指标使用，而不是本轮主优化目标。

更细的中间层对照：

| Variant | Val Acc | Val Macro-F1 | Val QWK | Test Acc | Test Macro-F1 | Test QWK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `best13` | 0.697959 | 0.700144 | 0.849138 | 0.587755 | 0.570638 | 0.827875 |
| `1-rule promoted` | 0.710204 | 0.707747 | 0.853346 | 0.591837 | 0.572247 | 0.830691 |
| `2-rule` | 0.718367 | 0.714514 | 0.855497 | 0.595918 | 0.575346 | 0.834900 |
| `3-rule final` | 0.722449 | 0.718428 | 0.859822 | 0.600000 | 0.578310 | 0.835946 |
| `relaxed max_class_diff=4` | 0.722449 | 0.718428 | 0.859822 | 0.600000 | 0.578310 | 0.835946 |

## 2. 协议边界

本结果遵守当前 D3 实验协议：

- `target-train` 标签可用于训练或拟合二级模型。
- `target-val` 可用于模型选择、阈值选择和规则选择。
- `target-test` 只用于最终报告，不参与训练、调参、规则搜索或模型选择。
- 源域也不走 raw 灰度直读：当前 source 侧统一来自 `m4/source_A_ncbt_idspae_recon.csv`，源域锚点在 D3 主脚本里按 `eval` 视角计算。
- 最终选择依据是验证集是否达到目标，而不是测试集表现。

需要特别注意：

- 本结果是验证集目标达成结果。
- 测试集没有被用于选择最佳规则。
- 测试集指标仍未达到更高层面的 `QWK >= 0.85 / Acc >= 0.70 / Macro-F1 >= 0.70` 全面泛化目标。

## 3. 方法介绍

上一最佳模型 `prob_blend_round13_randomlocal_goal085_acc070` 已经非常接近目标：

- `Val QWK = 0.849138`
- `Val Acc = 0.697959`
- `Val Macro-F1 = 0.700144`

它距离目标大约只差一个验证样本级别的改动。继续做全局 probability blend、cutpoint 微调和残差路由训练后，收益已经明显变小。

本轮采用的策略是：

1. 保留 `best13` 作为默认预测源。
2. 搜索已有候选模型与 `best13` 的分歧样本。
3. 只允许相邻 KL 等级之间的切换，例如 `1 -> 0`、`2 -> 1`。
4. 规则只能使用验证协议内可用的信息，例如 `best13` 的置信度、margin、expected KL，以及候选模型预测。
5. 在 `target-val` 上选择达到目标的最小规则组合，并在 `target-test` 上只做一次最终报告。

这条路线的核心不是重新训练 backbone，而是把已有模型池中的局部互补性显式利用起来。

更严格的方法口径：

- `best13` 是一个预测级二级概率融合器，不是新的图像 backbone。
- `frontier6`、`routeaug6`、`formal4` 是预测级二级 candidate router / selector，不是新的图像 backbone。
- 最终 `rule_router_round1_goal085_acc070` 是在 `best13` 之上再加的一层显式相邻等级规则路由。

详细方法补充见：

- `final/reports/model_method_supplement_20260628.md`

## 4. 最终规则

最终规则集共 3 条：

| Rule | Source Candidate | Switch | Condition | Meaning |
| --- | --- | --- | --- | --- |
| `frontier6__1to0__ref_margin_ge_0p388644` | `candidate_router_round3_smoke_frontier6` | `1 -> 0` | `best13 margin >= 0.388644` | 修正一部分低级别边界中过度预测为 KL1 的样本 |
| `frontier6__2to1__ref_conf_le_0p394121` | `candidate_router_round3_smoke_frontier6` | `2 -> 1` | `best13 confidence <= 0.394121` | 修正非常低置信度的 KL2/KL1 边界样本 |
| `routeaug6__2to1__ref_conf_ge_0p530801` | `candidate_router_round3_smoke_routeaug6` | `2 -> 1` | `best13 confidence >= 0.530801` | 利用另一个候选模型修正一组不同形态的 KL2/KL1 过预测 |

切换数量：

| Split | Switched Samples |
| --- | ---: |
| Train | 17 |
| Validation | 7 |
| Test | 8 |

验证集上被切换的样本可查看：

- `final/artifacts/best_target_val_switch_audit.csv`

测试集上被切换的样本可查看：

- `final/artifacts/best_target_test_switch_audit.csv`

## 5. 文件结构

```text
final/
  README.md
  artifacts/
    best_target_train_metrics.json
    best_target_val_metrics.json
    best_target_test_metrics.json
    best_target_train_predictions.csv
    best_target_val_predictions.csv
    best_target_test_predictions.csv
    best_target_train_switch_audit.csv
    best_target_val_switch_audit.csv
    best_target_test_switch_audit.csv
    best_target_val_image_bootstrap_ci.json
    best_target_test_image_bootstrap_ci.json
    candidate_rules.csv
    d3_auc_summary.csv
    evidence_ablation_summary.csv
    innovation1_module_breakdown.csv
    progressive_ablation_bridge_summary.csv
    rule_switch_case_examples.csv
    rule_router_summary.csv
    rule_router_summary.json
  controls/
    rule_router_one_rule_max1/
      best_target_train_metrics.json
      best_target_val_metrics.json
      best_target_test_metrics.json
      candidate_rules.csv
      rule_router_summary.csv
      rule_router_summary.json
    rule_router_two_rule_max2/
      best_target_train_metrics.json
      best_target_val_metrics.json
      best_target_test_metrics.json
      candidate_rules.csv
      rule_router_summary.csv
      rule_router_summary.json
    rule_router_unconstrained_maxclassdiff4/
      best_target_train_metrics.json
      best_target_val_metrics.json
      best_target_test_metrics.json
      candidate_rules.csv
      rule_router_summary.csv
      rule_router_summary.json
  reports/
    final_goal085_acc070_rule_router_report_20260628.md
    goal085_acc070_progress_20260627.md
    evidence_gap_response_20260628.md
    final_evidence_resolution_summary_20260628.md
    model_method_supplement_20260628.md
  scripts/
    bootstrap_ci_from_predictions.py
    generate_d3_supplement_artifacts.py
    search_rule_router_public_target.py
  thesis_framework_lock_d3_koa_cross_domain.md
  KOA-实验矩阵表-D3-v1-2innovations-rule-router.md
```

各文件用途：

- `*_metrics.json`：最终 train/val/test 指标。
- `*_predictions.csv`：最终预测结果，包含 `y_true`、`y_pred`、`expected_kl` 和各 KL 类别概率。
- `*_switch_audit.csv`：相对默认 `best13` 被规则修改的样本清单。
- `*_image_bootstrap_ci.json`：基于预测 CSV 的图像级 bootstrap 置信区间，不代表病例级置信区间。
- `candidate_rules.csv`：所有进入候选池的单条规则。
- `d3_auc_summary.csv`：`best13 -> 1-rule -> 2-rule -> 3-rule -> relaxed` 的 D3 OVR macro-AUC 摘要。
- `evidence_ablation_summary.csv`：D2/D3 主要基线、消融、单规则与最终规则路由的证据汇总。
- `innovation1_module_breakdown.csv`：Innovation 1 各模块的来源、是否进入 `best13`、是否使用 target-train、cutpoint 和 val/test 指标拆解。
- `progressive_ablation_bridge_summary.csv`：把 `source-only -> D2 zero-shot chain -> D3 probability blend / ordinal calibration -> final router` 这条递进证据链压成一个直观总表，方便论文写作时快速引用。
- `rule_switch_case_examples.csv`：最终 rule router 全部切换样本的可审计案例表，标明 helpful / harmful / partial correction。
- `rule_router_summary.csv/json`：规则组合搜索结果和最佳配置。
- `controls/`：关键控制实验的正式落盘目录。当前包括 `1-rule`、`2-rule` 和“放宽相邻等级约束到 `max_class_diff=4`”的对照，形成完整规则数量与约束敏感性链条。
- `reports/`：完整过程记录和结论报告，其中 `final_goal085_acc070_rule_router_report_20260628.md` 是最终结论，`goal085_acc070_progress_20260627.md` 是历史进度记录，`evidence_gap_response_20260628.md` 是论文证据补强说明，`final_evidence_resolution_summary_20260628.md` 是对“这些问题是否都做了”的直答式总结，`model_method_supplement_20260628.md` 是模型与方法补充。
- `scripts/`：本轮规则路由搜索脚本、副本 bootstrap CI 生成脚本，以及补充表格生成脚本。
- `thesis_framework_lock_d3_koa_cross_domain.md`：按照 thesis-framework-lock 技能定稿的论文框架，固定一个核心问题、两个创新点和 6 章验证闭环。
- `KOA-实验矩阵表-D3-v1-2innovations-rule-router.md`：按 D2 实验矩阵格式整理的 D3 两创新实验矩阵。

## 6. 复现命令

从项目根目录运行：

```bash
source /data/home/panxing/miniconda3/etc/profile.d/conda.sh
conda activate sota

PYTHONPATH="D3:${PYTHONPATH:-}" python final/scripts/search_rule_router_public_target.py \
  --output-dir final/reproduce_rule_router_round1_goal085_acc070 \
  --default-candidate best13=D3/prob_blend_round13_randomlocal_goal085_acc070/best_target_train_predictions.csv::D3/prob_blend_round13_randomlocal_goal085_acc070/best_target_val_predictions.csv::D3/prob_blend_round13_randomlocal_goal085_acc070/best_target_test_predictions.csv \
  --candidate frontier6=D3/candidate_router_round3_smoke_frontier6/best_target_train_predictions.csv::D3/candidate_router_round3_smoke_frontier6/best_target_val_predictions.csv::D3/candidate_router_round3_smoke_frontier6/best_target_test_predictions.csv \
  --candidate routeaug6=D3/candidate_router_round3_smoke_routeaug6/best_target_train_predictions.csv::D3/candidate_router_round3_smoke_routeaug6/best_target_val_predictions.csv::D3/candidate_router_round3_smoke_routeaug6/best_target_test_predictions.csv \
  --candidate formal4=D3/candidate_router_round4_formal_goal070_gpu/best_target_train_predictions.csv::D3/candidate_router_round4_formal_goal070_gpu/best_target_val_predictions.csv::D3/candidate_router_round4_formal_goal070_gpu/best_target_test_predictions.csv \
  --candidate blend1=D3/blend_round1_frontier3_goalgap/best_target_train_predictions.csv::D3/blend_round1_frontier3_goalgap/best_target_val_predictions.csv::D3/blend_round1_frontier3_goalgap/best_target_test_predictions.csv \
  --candidate blend2=D3/blend_round2_main_teacher11_goalgap_fine/best_target_train_predictions.csv::D3/blend_round2_main_teacher11_goalgap_fine/best_target_val_predictions.csv::D3/blend_round2_main_teacher11_goalgap_fine/best_target_test_predictions.csv \
  --candidate blend3=D3/blend_round3_main_teacher11_acc68_finecut/best_target_train_predictions.csv::D3/blend_round3_main_teacher11_acc68_finecut/best_target_val_predictions.csv::D3/blend_round3_main_teacher11_acc68_finecut/best_target_test_predictions.csv \
  --candidate cut6=D3/cutpoint_round6_stack14_refined_fixed/best_target_train_predictions.csv::D3/cutpoint_round6_stack14_refined_fixed/best_target_val_predictions.csv::D3/cutpoint_round6_stack14_refined_fixed/best_target_test_predictions.csv \
  --candidate softldcal=D3/stack_round16_softldcal_hiacc_repro/best_target_train_predictions.csv::D3/stack_round16_softldcal_hiacc_repro/best_target_val_predictions.csv::D3/stack_round16_softldcal_hiacc_repro/best_target_test_predictions.csv \
  --candidate teacher11=D3/stack_round16_teacher11_hiacc_repro/best_target_train_predictions.csv::D3/stack_round16_teacher11_hiacc_repro/best_target_val_predictions.csv::D3/stack_round16_teacher11_hiacc_repro/best_target_test_predictions.csv \
  --candidate subset18=D3/subset_focus_round18_treeonly_goal070_ordfeat/best_target_train_predictions.csv::D3/subset_focus_round18_treeonly_goal070_ordfeat/best_target_val_predictions.csv::D3/subset_focus_round18_treeonly_goal070_ordfeat/best_target_test_predictions.csv \
  --max-rules 3 \
  --candidate-rule-pool 24 \
  --max-thresholds-per-feature 32 \
  --top-k 50 \
  --target-qwk 0.85 \
  --target-accuracy 0.70 \
  --target-macro-f1 0.70
```

说明：

- 这一步是 CSV 级别后处理和规则搜索，不需要 GPU。
- GPU 已用于前序候选模型和路由模型实验；本脚本只是读取已经导出的预测结果。
- 复现输出应与 `final/artifacts/` 中的最佳结果一致。
- 如果需要复现 `1-rule` 或 `2-rule` 正式对照，只需把 `--max-rules` 分别改为 `1` 或 `2`，输出应与 `final/controls/rule_router_one_rule_max1/`、`final/controls/rule_router_two_rule_max2/` 对齐。
- 如果需要复现实验性无约束对照，只需额外加入 `--max-class-diff 4`，输出应与 `final/controls/rule_router_unconstrained_maxclassdiff4/` 对齐。

## 7. 结果可信度与风险

可信点：

- 指标文件、预测文件、规则摘要和切换审计都已导出。
- 最终规则只做相邻等级切换，符合 KOA KL 等级的序关系。
- 测试集没有参与规则搜索。
- 测试集相对上一最佳也有小幅提升，不是只在验证集上提升、测试集完全崩掉的情况。

主要风险：

- 这是二级规则路由结果，不代表一阶图像模型本身已经达到同等水平。
- 验证集提升幅度明显大于测试集提升幅度，仍有过拟合验证集的风险。
- 测试集 `Accuracy=0.600000`、`Macro-F1=0.578310`，距离更高层面的部署/论文级泛化目标仍有差距。
- 如果要写论文或正式报告，应把它定位为“验证目标达成的受限后处理/路由策略”，而不是“KOA 跨域分类问题已经完全解决”。

## 8. 推荐表述

推荐写法：

> 我们在当前 D3 public-target 协议下，以 `prob_blend_round13_randomlocal_goal085_acc070` 为默认预测器，构建了一个受限的相邻等级 rule router。该方法在验证集上达到 `QWK=0.8598`、`Accuracy=0.7224`、`Macro-F1=0.7184`，超过预设验证目标；在目标测试集上相对上一最佳结果也获得小幅提升，但测试集绝对性能仍显示跨域泛化仍需进一步改进。

不建议写法：

> 模型已经全面达到 `QWK>=0.85, Acc>=0.70, Macro-F1>=0.70`。

原因：

- 该说法只对验证集成立，不对测试集成立。
