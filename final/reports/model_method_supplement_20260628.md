# D3 模型与方法补充说明

日期：2026-06-28

用途：补充说明 `best13`、`frontier6`、`routeaug6`、`formal4` 和最终 rule router 的真实结构、训练边界与选择协议，避免把它们误读为新的一级图像 backbone。

## 1. 一句话结论

- `best13` 不是新的图像 backbone，而是基于已导出目标域预测 CSV 的二级概率融合器。
- `frontier6`、`routeaug6`、`formal4` 也不是新的图像 backbone，而是建立在候选预测之上的二级候选路由器或 selector。
- 最终 `rule_router_round1_goal085_acc070` 是三级里的最后一层显式规则路由：默认使用 `best13`，只在少量分歧样本上切换到辅助候选预测。
- `target-test` 只用于最后报告，从未进入这些模型或规则的选择过程。

## 2. `best13` 的完整构成

`best13` 对应目录：

```text
D3/prob_blend_round13_randomlocal_goal085_acc070
```

它来自 3 个二级候选输出的概率融合：

| Component | Source directory | Role in `best13` | Weight |
| --- | --- | --- | ---: |
| `meta6` | `D3/meta_fusion_gpu_round6_main_teacher11_pair_bestexport` | 主导融合分量 | 0.8865387774 |
| `stack18` | `D3/stack_round18_top5train_goal070_ordfeat` | 次级序特征分量 | 0.1076257045 |
| `softldcal` | `D3/stack_round16_softldcal_hiacc_repro` | 微量校准分量 | 0.0058355181 |

融合模式：

- decode mode: `expected_cut`
- cutpoints: `[0.799921, 1.730146, 2.665860, 2.843760]`

这意味着 `best13` 的最终离散 KL 预测不是简单 `argmax`，而是先取融合后的期望等级分数，再用验证协议下确定的 cutpoints 做切分。

`best13` 的验证/测试结果：

| Split | Accuracy | Macro-F1 | QWK | MAE |
| --- | ---: | ---: | ---: | ---: |
| `target-val` | 0.697959 | 0.700144 | 0.849138 | 0.383673 |
| `target-test` | 0.587755 | 0.570638 | 0.827875 | 0.485714 |

## 3. `best13` 上游模块各自是什么

### 3.1 `meta6`

目录：

```text
D3/meta_fusion_gpu_round6_main_teacher11_pair_bestexport
```

本质：

- 线性 meta fusion
- 输入是 `main` 与 `teacher11` 两个候选预测
- loss 为带 soft-target / soft-QWK 成分的二级监督损失
- 最终同样使用 `expected_cut`

它是 `best13` 的主导成分，但单独还不足以跨过最终验证门槛。

### 3.2 `stack18`

目录：

```text
D3/stack_round18_top5train_goal070_ordfeat
```

本质：

- 多候选 stacking
- `feature_mode = with_ordinal_logits`
- 使用目标域 `target-train` / `target-val` 监督协议做二级学习与 cutpoint 选择

候选池包含：

- `blend_qwk`
- `blend_goal`
- `c011`
- `softldcal`
- `teacher11`

### 3.3 `softldcal`

目录：

```text
D3/stack_round16_softldcal_hiacc_repro
```

本质：

- 基于 `distill_cal` 与 `softld_cal` 的二级序校准 stack
- `feature_mode = with_ordinal_logits`
- 最优解码为 `score_cut`

它在 `best13` 中权重很小，更接近“轻量校准补偿项”。

### 3.4 `teacher11`、`c011`、`cut6`

这些模块没有被直接写入 `best13` 的最终 3 分量，但都属于 Innovation 1 的候选模块库：

- `teacher11`：teacher-focused ordinal stack
- `c011`：goal-fixed calibration family candidate
- `cut6`：single-main cutpoint control

它们的重要性在于：

- 一部分为 `best13` 的上游候选池提供互补信号
- 一部分直接进入最终 rule router 的候选搜索池

详细字段见：

```text
final/artifacts/innovation1_module_breakdown.csv
```

## 4. `frontier6`、`routeaug6`、`formal4` 到底是什么

### 4.1 `frontier6`

目录：

```text
D3/candidate_router_round3_smoke_frontier6
```

本质：

- 二级 candidate router
- 不是图像 backbone
- `feature_mode = with_ordinal_logits`
- `model_kind = linear`
- `target_mode = hard_best`
- `route_train_scope = disagree_only`

候选池：

- `main14`
- `blend_goal`
- `c011`
- `softldcal`
- `teacher11`
- `route_dup`

它单独作为完整 selector 时，验证不够强，但内部导出的某些局部分歧预测很有价值，因此最终被 rule router 当作局部替代候选使用。

### 4.2 `routeaug6`

目录：

```text
D3/candidate_router_round3_smoke_routeaug6
```

本质：

- 也是二级 candidate router
- 不是图像 backbone
- 与 `frontier6` 同类，但候选池中加入了 `route_orientavg`

候选池：

- `blend_goal`
- `c011`
- `softldcal`
- `teacher11`
- `route_dup`
- `route_orientavg`

它的完整 selector 结果仍未达到最终主结果水平，但在 `2 -> 1` 这一局部边界上提供了稳定的增益信号。

### 4.3 `formal4`

目录：

```text
D3/candidate_router_round4_formal_goal070_gpu
```

本质：

- 更正式的二级 candidate router 搜索
- 同样不是图像 backbone
- `feature_mode = with_ordinal_logits`
- `num_trials = 192`
- 最佳 trial 为线性 `hybrid` target mode

候选池：

- `main14`
- `blend_qwk`
- `blend_goal`
- `c011`
- `softldcal`
- `teacher11`
- `route_dup`
- `route_orientavg`

`formal4` 的整体表现仍没有超过最终显式 rule router，因此被保留为对照和局部候选，而非最终 promoted model。

## 5. 最终 `rule_router_round1_goal085_acc070` 是怎么用这些模块的

最终目录：

```text
final/
```

默认预测器：

- `best13`

候选搜索池：

- `frontier6`
- `routeaug6`
- `formal4`
- `blend1`
- `blend2`
- `blend3`
- `cut6`
- `softldcal`
- `teacher11`
- `subset18`

最终提升的 3 条规则：

1. `frontier6__1to0__ref_margin_ge_0p388644`
2. `frontier6__2to1__ref_conf_le_0p394121`
3. `routeaug6__2to1__ref_conf_ge_0p530801`

它们都只在满足以下条件时触发：

- `best13` 当前预测属于被定义的 `pair_from`
- 对应候选预测属于 `pair_to`
- 参考特征满足阈值条件

因此最终系统不是“重新训练一个统一大模型”，而是同一条固定重建输入链上的预测级组合：

```text
source / target fixed reconstructed-image chain
  -> exported candidate predictions
  -> best13 default predictor
  -> small explicit adjacent-grade rule router
  -> final report-only target-test evaluation
```

这里的 `source` 端同样来自固定重建后的 `m4/source_A_ncbt_idspae_recon.csv`，并且源域锚点在 D3 主脚本里按 `eval` 视角计算，避免训练增强噪声混入二级路由信号。

## 6. `1-rule / 2-rule / 3-rule / relaxed` 对照层级

当前正式落盘目录：

- `final/controls/rule_router_one_rule_max1/`
- `final/controls/rule_router_two_rule_max2/`
- `final/controls/rule_router_unconstrained_maxclassdiff4/`

关键结果：

| Variant | Validation Acc | Validation Macro-F1 | Validation QWK | Test Acc | Test Macro-F1 | Test QWK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `best13` | 0.697959 | 0.700144 | 0.849138 | 0.587755 | 0.570638 | 0.827875 |
| `1-rule promoted` | 0.710204 | 0.707747 | 0.853346 | 0.591837 | 0.572247 | 0.830691 |
| `2-rule` | 0.718367 | 0.714514 | 0.855497 | 0.595918 | 0.575346 | 0.834900 |
| `3-rule final` | 0.722449 | 0.718428 | 0.859822 | 0.600000 | 0.578310 | 0.835946 |
| `relaxed max_class_diff=4` | 0.722449 | 0.718428 | 0.859822 | 0.600000 | 0.578310 | 0.835946 |

解释：

- `1-rule promoted` 已可跨过验证门槛，但幅度较小。
- `2-rule` 是一个更简洁的中间版本，也已跨过验证门槛。
- `3-rule final` 在当前搜索空间下给出最佳验证表现。
- 放宽 `max_class_diff=4` 后结果不变，说明最终 promoted result 不是靠强行限制相邻切换“碰巧成立”的。

## 7. `target-train / val / test` 到底各自怎么用

对上述所有二级模块和最终 rule router，都应使用同一套解释：

- `target-train`：允许用于二级学习器、stack、meta fusion、candidate router 或候选规则统计
- `target-val`：允许用于模型选择、cutpoint 选择、融合权重选择、规则阈值选择
- `target-test`：只做最后一次报告

因此可安全表述为：

- target-test 未参与训练
- target-test 未参与调参
- target-test 未参与规则搜索
- target-test 未参与模型选择

但不能夸大为：

- authoritative patient-level no-leakage protocol

因为当前协议仍是 image-level。

## 8. 对外建议写法

建议写法：

> The final D3 result is a hierarchical prediction-level system rather than a new single image backbone. A validation-safe probability-fusion predictor (`best13`) is first constructed from target-protocol secondary modules, and a compact adjacent-grade disagreement router is then applied only on a few validation-selected disagreement cases. The held-out target-test split is used for report-only evaluation.

不建议写法：

> frontier6 / routeaug6 / formal4 are stronger image encoders than the original backbone.

原因：

- 这会误导读者把它们理解成一级视觉模型，而事实并非如此。
