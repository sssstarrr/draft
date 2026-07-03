# D3 KOA 跨域 KL 分级论文框架定稿

定稿日期：2026-06-28

对应最佳实验结果：`rule_router_round1_goal085_acc070`

适用范围：本文件用于固定论文框架与创新点边界，不展开正文写作。

## 1. One-Sentence Core Problem

针对膝关节 X-ray KOA KL 0-4 分级在 OAI/source 到 Digital Knee X-ray/target 跨域应用中的成像域偏移与相邻 KL 等级混淆问题，本文聚焦如何在 `target-test` 不参与训练、调参或模型选择的前提下，构建一个可复现的跨域 KL 五分类与序关系校正系统，并以当前 D3 public-target 验证集 `QWK >= 0.85`、`Accuracy >= 0.70`、`Macro-F1 >= 0.70` 作为研究完成标准，同时将 `target-test` 仅作为最终泛化观察。

## 2. Operating-Condition Box

| Item | Locked Decision | Why This Boundary Exists |
| --- | --- | --- |
| Research object and version | 膝关节 X-ray KOA KL Grade 0-4 五分类；当前锁定 D3 最佳结果 `rule_router_round1_goal085_acc070`。 | 防止论文主题扩展到 MRI、分割、二分类筛查或其他疾病任务。 |
| Scenario boundary | OAI/source 到 Mendeley Digital Knee X-ray/target 的跨域 KL 分级；采用 D3 public-target 协议。 | 研究痛点是跨域成像差异与 KL 相邻等级混淆，不是单中心内部分类。 |
| Method and toolchain | PyTorch 图像模型候选池、预测级概率融合、序等级校准、相邻等级约束 rule router；运行环境以 `conda` 的 `sota` 环境为准。 | 当前最佳结果来自已有候选模型预测导出后的受限路由，不应被写成单一 backbone 的直接性能。 |
| Data chain | `target-train` 可用于训练或拟合二级模型，`target-val` 可用于选择阈值和规则，`target-test` 只用于最终报告；最终整理文件位于 `final/artifacts/`。 | 明确避免 test set 参与训练、调参、规则搜索或模型选择。 |
| Primary metric or decision criterion | 验证集主判据为 `QWK >= 0.85`、`Accuracy >= 0.70`、`Macro-F1 >= 0.70`；当前验证结果为 `QWK=0.859822`、`Accuracy=0.722449`、`Macro-F1=0.718428`。 | 与当前实验目标一致，并保留 QWK 对序等级错误的敏感性。 |
| Resource constraints | 前序候选模型允许 GPU 训练；最终 rule router 是 CSV 级别后处理，不需要 GPU；论文复现优先使用已导出的预测和审计文件。 | 保证论文结果可复现，不把不可控的大规模重训作为唯一证据。 |
| Estimated time horizon | 以约两年硕士论文工作量收束：一个主分类系统、两个固定创新点、一个集中验证章节。 | 防止继续追加扩散模型、SAM、CLIP、全新大模型预训练等不可控支线。 |
| Explicitly not doing | 不使用 `target-test` 标签训练或选规则；不宣称 test 全面达到 `QWK>=0.85 / Acc>=0.70 / Macro-F1>=0.70`；不新增第三创新点；不把本结果包装成临床部署完成。 | 当前 test 结果为 `QWK=0.835946`、`Accuracy=0.600000`、`Macro-F1=0.578310`，只能支持“验证目标达成且 test 小幅改善”的保守结论。 |

## 3. Innovation 1 Card

创新点 1 名称：面向跨域 KOA KL 分级的概率融合与序等级校准框架。

| Field | Content |
| --- | --- |
| Target scenario | OAI/source 训练得到的膝关节 X-ray KL 五分类模型迁移到 Digital Knee X-ray/target 后出现整体分布偏移和 KL 低等级边界不稳定的场景。 |
| Defect in existing methods | Source-only、单一 backbone 或静态域适应方法容易在目标域上出现概率校准不足；普通分类头忽略 KL 0-4 的序关系，导致 KL1/KL2 等相邻等级误差被同等看待。 |
| Proposed mechanism or method | 构建候选预测池，以最佳概率融合模型 `prob_blend_round13_randomlocal_goal085_acc070` 作为默认预测器，并引入 expected KL、类别概率、置信度、margin 和 cutpoint/stack 级序特征进行目标协议内校准。 |
| Validation evidence | 对比 source-only、单候选模型、静态 blend、cutpoint/stack 版本与 `best13`；报告 Accuracy、Macro-F1、QWK、MAE、混淆矩阵和低等级 KL 边界错误。 |
| Concrete problem solved | 提供一个稳定的跨域默认预测器，把全局跨域性能推进到接近验证目标的位置，并为后续局部分歧路由提供可靠参考基线。 |

## 4. Innovation 2 Card

创新点 2 名称：相邻等级约束的分歧规则路由器。

| Field | Content |
| --- | --- |
| Target scenario | 默认预测器已接近验证目标，但剩余错误集中在 KL0/KL1 和 KL1/KL2 等相邻等级边界，继续做全局概率融合收益变小的场景。 |
| Defect in existing methods | 全局 ensemble 会平均掉候选模型的局部互补性；无约束 residual router 容易过拟合或产生非序关系跳变；单纯阈值调节难以解释每个被修改样本。 |
| Proposed mechanism or method | 固定 `best13` 为默认预测源，只在候选模型与默认预测器发生相邻等级分歧时允许切换，并用默认预测器的 confidence、margin、expected KL 等协议内特征搜索最小规则组合。最终规则为 3 条：`1 -> 0` 一条、`2 -> 1` 两条。 |
| Validation evidence | 与 `best13` 对照：验证集 `QWK +0.010684`、`Accuracy +0.024490`、`Macro-F1 +0.018283`；测试集 `QWK +0.008071`、`Accuracy +0.012245`、`Macro-F1 +0.007672`；同时提供 train/val/test switch audit。 |
| Concrete problem solved | 在不触碰 `target-test` 的前提下，把剩余的一小段验证目标缺口转化为可审计的相邻等级边界校正问题，并达到 D3 验证集目标。 |

## 5. Body Structure Statement

采用 6 章体例，因为本文有两个机制上不同但前后衔接的创新点，第 5 章需要集中呈现跨域对照、消融、测试集最终观察与失败分析，第 6 章需要单独回到研究问题并保守界定结论边界。

## 6. Chapter / Innovation / Validation Mapping Table

| Item | Carrier chapter | Validation chapter | Control group or baseline | Primary metric | Expected evidence |
| --- | --- | --- | --- | --- | --- |
| Innovation 1 | Chapter 3：跨域概率融合与序等级校准框架 | Chapter 5 | Source-only、单候选模型、静态概率 blend、无序等级校准版本、`best13` 前后对照 | QWK、Accuracy、Macro-F1、MAE | 证明概率融合与序等级校准能形成稳定默认预测器，并使验证性能接近目标门槛。 |
| Innovation 2 | Chapter 4：相邻等级约束分歧规则路由器 | Chapter 5 | `best13` 默认预测器、无相邻约束 router、单条规则 ablation、不同候选池路由规则 | QWK、Accuracy、Macro-F1、switch count、边界错误变化 | 证明受限规则路由在验证集达到目标，并在测试集相对上一最佳有小幅正向改善，同时暴露泛化上限。 |

## 7. Section-Level Outline

### Chapter 1. 绪论

- 1.1 膝骨关节炎 KL 分级的研究背景与临床意义
- 1.2 跨域膝关节 X-ray 分级中的成像差异与等级边界问题
- 1.3 研究对象、协议边界与评价指标
- 1.4 本文核心问题与两个创新点
- 1.5 论文结构安排

### Chapter 2. 相关工作、问题定义与实验基础

- 2.1 KOA KL 分级与膝关节 X-ray 分类方法
- 2.2 医学图像跨域分类与域泛化方法
- 2.3 序等级学习、概率校准与 QWK 优化
- 2.4 模型融合、后处理与可审计路由策略
- 2.5 数据集、划分协议与防泄漏定义

### Chapter 3. 跨域概率融合与序等级校准框架

- 3.1 OAI/source 与 Digital Knee X-ray/target 的数据链路
- 3.2 Source-only 基线与候选模型池构建
- 3.3 目标协议内概率融合策略
- 3.4 KL 序关系特征与概率校准
- 3.5 默认预测器选择与局部错误分析

### Chapter 4. 相邻等级约束分歧规则路由器

- 4.1 默认预测器的剩余误差与 KL 边界混淆
- 4.2 候选模型分歧样本池构建
- 4.3 相邻等级切换约束与规则生成
- 4.4 验证集安全的最小规则组合选择
- 4.5 切换审计、解释性与协议安全性

### Chapter 5. 实验验证与对比分析

- 5.1 实验设置、数据划分与防泄漏检查
- 5.2 主结果对比：source-only、融合模型与最终 rule router
- 5.3 创新点 1 消融：概率融合与序等级校准
- 5.4 创新点 2 消融：相邻约束、规则数量与候选池
- 5.5 类别不平衡、KL1/KL2 混淆与错误案例分析
- 5.6 `target-test` 最终观察与泛化风险
- 5.7 复现性、审计文件与结果可信度

### Chapter 6. 总结与展望

- 6.1 对核心研究问题的回答
- 6.2 两个创新点的证据总结
- 6.3 方法局限与失败风险
- 6.4 后续工作：更强基础模型、稳健路由与外部验证

## 8. Framework Acceptance Checklist

| Check | Pass / Fail | Evidence or rework note |
| --- | --- | --- |
| Only one core problem | Pass | 核心问题只聚焦 OAI/source 到 Digital Knee X-ray/target 的跨域 KL 五分类与序关系校正。 |
| Exactly two innovations | Pass | 创新点固定为概率融合与序等级校准、相邻等级约束分歧规则路由器。 |
| Innovation 1 has a carrier chapter | Pass | Chapter 3 独立承载创新点 1。 |
| Innovation 2 has a carrier chapter | Pass | Chapter 4 独立承载创新点 2。 |
| Innovation 1 has validation evidence | Pass | Chapter 5.3 对照 source-only、单候选、静态 blend、无序校准版本。 |
| Innovation 2 has validation evidence | Pass | Chapter 5.4 对照 `best13`、无相邻约束、单条规则和候选池变化。 |
| Validation chapter includes baselines or controls | Pass | Chapter 5 集中包含主对照、消融、test 观察和失败分析。 |
| Structure is 5 chapters or 6 chapters | Pass | 已锁定 6 章体例。 |
| Primary metric is measurable | Pass | 主判据为验证集 QWK、Accuracy、Macro-F1 的明确阈值。 |
| Scope is finishable in about two years | Pass | 仅保留一个主系统、两个创新点和一个集中验证章节，不扩展第三创新或新增大规模预训练任务。 |

## 9. Locked Thesis Positioning

建议论文主张：

> 本文在 D3 public-target 协议下，围绕 KOA KL 0-4 跨域分级构建了一个“跨域概率融合与序等级校准 + 相邻等级约束分歧路由”的两阶段系统。该系统在验证集上达到预设目标，并在 `target-test` 上相对上一最佳结果获得小幅提升，但测试集绝对性能仍提示跨域泛化问题尚未被完全解决。

不建议论文主张：

> 本文已经全面解决 KOA 跨域 KL 分级问题，且 test 同时达到 `QWK>=0.85 / Accuracy>=0.70 / Macro-F1>=0.70`。

原因：当前 test 指标为 `QWK=0.835946`、`Accuracy=0.600000`、`Macro-F1=0.578310`，该结论不成立。
