# 膝骨关节炎跨域泛化论文框架定稿包 v3（三创新正式版，Digital Knee X-ray Images 版）

## 使用说明

- 本版延续“三个正式创新点”结构，不改论文主线，只替换并重写目标域数据集定义。
- 目标域已改为实际存在的本地路径：`F:\MedImage\KOA\Digital Knee X-ray Images`。
- 已验证该目录顶层为 `0Normal / 1Doubtful / 2Mild / 3Moderate / 4Severe` 五个类别文件夹，共 `1650` 张 `png` 图像。
- 当前未在该目录下发现 `csv/xlsx/json/txt` 等患者级元数据文件，因此本版不再无条件写“病例级无泄漏”。
- 本版默认将目标域标签来源写为“文件夹名映射到 `KL0-4`”；若后续补到 patient ID 元数据，主结果切分协议应整体升级为病例级重跑。

## 1. 一句话核心问题

针对成人膝关节 X 线 ROI 在公开源域训练后迁移到私有目标域数据集 `F:\MedImage\KOA\Digital Knee X-ray Images` 时因成像风格差异、KL 等级序关系建模不足和目标域部署边界偏移导致五级分类性能下降的问题，本文聚焦“如何通过结构保留中间域表征、有序原型判别建模以及极少样本目标域选择性校准三阶段机制，稳定提升 KOA KL 分级模型从公开源域到该私有目标域的部署性能”这一单一核心问题，并以目标域测试集 `QWK` 相对 `source-only` 基线提升至少 `0.03`、`Grade MAE` 下降、`adjacent confusion rate` 下降且少样本校准 `support efficiency` 可解释作为研究完成标准。

## 2. 目标域数据摘要

| Item | Value |
| --- | --- |
| Target-domain local path | `F:\MedImage\KOA\Digital Knee X-ray Images` |
| Target-domain logical name | `DigitalKneeXrayImages-F` |
| Label source | 文件夹名映射标签 |
| Folder-to-KL mapping | `0Normal -> KL0`, `1Doubtful -> KL1`, `2Mild -> KL2`, `3Moderate -> KL3`, `4Severe -> KL4` |
| Class counts | `KL0=514`, `KL1=477`, `KL2=232`, `KL3=221`, `KL4=206` |
| Metadata status | 未发现患者级元数据文件 |
| Current split assumption | 暂按分层图像级切分；若后续补到 patient ID，则切换为病例级切分 |

## 3. 协议声明

- `Protocol A`：`zero-shot external generalization`。训练后模型直接部署到目标域，不做任何目标域参数更新，用于回答 `RQ1`。
- `Protocol B`：`ordinal-aware zero-shot refinement`。训练后模型仍然只在源域学习，但分类头与判别机制显式建模 KL 等级序关系，用于回答 `RQ2`。
- `Protocol C`：`few-shot target-domain selective calibration`。在 `Protocol B` 的最强零样本模型基础上，允许访问极少量带标签目标域 `support set`，但 `target-test` 严格隔离，用于回答 `RQ3`。

## 4. 研究子问题

- `RQ1`：在 `source-only` 条件下，`NCBT + IDSP-AE` 这条结构保留的中间域表征线能否提升公开源域到私有目标域数据集 `F:\MedImage\KOA\Digital Knee X-ray Images` 的 `zero-shot` 泛化？
- `RQ2`：在仍不使用目标域标签做参数更新的条件下，有序原型校准与定向阈值细化能否减少 KL 邻近等级混淆，并在 `zero-shot` 条件下进一步提升目标域判别性能？
- `RQ3`：在极少量目标域标注可用的条件下，基于前两条创新得到的强零样本模型做选择性有序校准微调，能否以较低参数更新成本进一步提升部署性能？

## 5. 工况盒

| Item | Locked decision | Why this boundary exists |
| --- | --- | --- |
| Research object and version | 成人膝关节 X 线 ROI，`KL` 五级分类 | 把问题锁成一个可复现、可验证的单任务 |
| Scenario boundary | 公开源域到私有目标域数据集 `F:\MedImage\KOA\Digital Knee X-ray Images`；阶段一与阶段二为 `zero-shot`，阶段三允许极少量目标域标注 | 保留三创新主线，同时避免无依据声称多中心或单医院来源 |
| Method and toolchain | `KL-FuseNet` 底座 + `NCBT/IDSP-AE` + 有序原型校准 / 定向阈值细化 + 目标域选择性有序校准微调，`PyTorch` | 三条创新在同一技术主线上可串联验证 |
| Data chain | `KneeXrayData` 作为源域；`F:\MedImage\KOA\Digital Knee X-ray Images` 作为目标域图像根目录；文件夹名提供 `KL0-4` 标签；导入后划分 `target-support` 与 `target-test`；若暂无 patient ID，则暂按分层图像级切分 | 让数据链描述与当前真实目录结构一致 |
| Primary metric or decision criterion | 目标域 `QWK` | KL 分级本质是有序分类，`QWK` 最贴切 |
| Secondary metrics | `Grade MAE`、`Macro-F1`、`OVR Macro-AUC`、`adjacent confusion rate`、`support efficiency`、`overfit gap` | 分别覆盖等级距离、整体分类、序关系和部署成本证据 |
| Resource constraints | 1-2 张 GPU，主实验 6-8 个月可完成，全文工作量控制在 2 年内 | 三创新版比双创新更重，必须保留分阶段推进空间 |
| Estimated time horizon | 创新 1 和创新 2 先立住，创新 3 在 `M9` 稳定后再增量推进 2-3 个月 | 降低整体返工风险 |
| Explicitly not doing | 不做 MRI，不做预后预测，不做多医院多站点扩展，不做多模态融合，不把全模型大规模目标域微调设为主线，不在无患者元数据前提下把主结果表述成病例级无泄漏 | 锁住论文边界，避免把不具备证据的前提写进正式文本 |

## 6. 创新 1 卡片

| Field | Content |
| --- | --- |
| Target scenario | 公开源域训练后直接部署到私有目标域数据集 `F:\MedImage\KOA\Digital Knee X-ray Images` 时的成像风格偏移 |
| Defect in existing methods | 原始灰度图容易保留设备特定纹理，`source-only` 模型容易学到源域外观偏置 |
| Proposed mechanism or method | `NCBT` 将灰度图转换为保留拓扑关系的高维二值张量，`IDSP-AE` 重建中间域并解耦结构信息与域特定风格 |
| Validation evidence | 与原始灰度 `KL-FuseNet`、`NCBT-only`、`IDSP-AE-only` 比较目标域 `QWK/Grade MAE/Macro-F1/AUC`，并做消融和特征可视化 |
| Concrete problem solved | 在不破坏解剖结构的前提下削弱源域到目标域的纹理偏置，提升 `zero-shot` 泛化 |

## 7. 创新 2 卡片

| Field | Content |
| --- | --- |
| Target scenario | 不使用目标域标签做参数更新时，KL 五级分级在跨域部署中的邻近等级混淆与边界错位问题 |
| Defect in existing methods | 普通 `softmax` 将 `KL0-4` 当成独立类别，忽略等级序关系和错误距离约束，导致跨域时容易出现不符合临床逻辑的错分 |
| Proposed mechanism or method | 基于 KL 序关系构建有序原型校准与定向阈值细化机制：先学习等级原型与相邻等级一致性约束，再利用 `source-val` 对易混邻近等级做定向 `cutpoint` 细化 |
| Validation evidence | 与 `softmax baseline`、`ordinal head baseline`、`prototype-only`、`cutpoint-only` 比较目标域 `QWK/Grade MAE/Macro-F1/adjacent confusion rate`，并检验创新 2 单独成立与和创新 1 组合后的增益 |
| Concrete problem solved | 在 `zero-shot` 条件下减少跨域邻近等级混淆，让错误模式更符合 KL 有序严重度逻辑 |

## 8. 创新 3 卡片

| Field | Content |
| --- | --- |
| Target scenario | 私有目标域数据集已带类标签目录，但训练协议只允许抽取极少量 `target-support` 用于上线前校准 |
| Defect in existing methods | 即使创新 1 和创新 2 已经得到较强 `zero-shot` 模型，目标域仍可能存在等级边界偏移；全模型微调又容易过拟合且部署成本高 |
| Proposed mechanism or method | 以 `Innovation 1 + Innovation 2` 得到的最强零样本模型为起点，优先进行 `cutpoint-only` 校准，再逐步开放 `ordinal head`、目标域原型中心等小参数集做选择性有序微调，以最小更新代价修正目标域等级边界 |
| Validation evidence | 在相同 `target-support` 划分下比较 `C0` 零样本起点、`C1` 阈值校准、`C2` 头部校准、`C3` 原型重校准加阈值细化、`C4` 选择性微调，报告 `QWK/Grade MAE/Macro-F1/AUC/support efficiency/overfit gap` |
| Concrete problem solved | 在极少量目标域标注条件下，以较低部署成本进一步提升目标域性能，并验证“低成本目标域校准”能否作为正式第三创新成立 |

## 9. 体例声明

采用 `7` 章体例，因为正文需要分别承载“源侧结构保留中间域表征”“零样本条件下的有序原型判别建模”“少样本目标域选择性校准微调”三条正式创新主线，第 6 章还必须统一完成 `Protocol A / B / C` 的对照、消融和成本分析，第 7 章再单独回扣闭环与边界。

## 10. 章 / 创新 / 验证映射表

| Item | Carrier chapter | Validation chapter | Control group or baseline | Primary metric | Expected evidence |
| --- | --- | --- | --- | --- | --- |
| Innovation 1 | 第 3 章 | 第 6 章 | `KL-FuseNet` 原始灰度基线、`NCBT-only`、`IDSP-AE-only` | `QWK` | 目标域性能提升，且中间域表征优于局部部件消融 |
| Innovation 2 | 第 4 章 | 第 6 章 | `softmax baseline`、`ordinal head baseline`、`prototype-only`、`cutpoint-only` | `QWK`、`Grade MAE`、`adjacent confusion rate` | 在 `zero-shot` 条件下减少邻近等级混淆，并优于普通有序头部替代方案 |
| Innovation 3 | 第 5 章 | 第 6 章 | `C0`、`C1`、`C2`、`C3`、`C4` | `QWK`、`Grade MAE`、`support efficiency` | 少样本目标域校准带来额外收益，且单位标注成本可解释 |

## 11. 总装配闭环

| Stage | Model | Purpose |
| --- | --- | --- |
| 0 | `KL-FuseNet` source-only | 建立最强公共基线 |
| 1 | `KL-FuseNet + Innovation 1` | 验证结构保留中间域表征是否先把 `zero-shot` 泛化做稳 |
| 2 | `KL-FuseNet + Innovation 2` | 验证有序原型校准与定向阈值细化是否单独成立 |
| 3 | `Innovation 1 + Innovation 2` | 验证两条零样本方法线是否形成互补 |
| 4 | `Innovation 1 + Innovation 2 + Innovation 3` | 验证在强零样本模型之上，低成本少样本目标域校准是否仍然值得写成正式第三创新 |

## 12. 节级提纲

### 第 1 章 绪论

- 1.1 膝骨关节炎 KL 分级的临床背景与自动评估价值
- 1.2 公开源域到私有目标域数据集的部署偏移问题
- 1.3 核心问题、研究边界与主判据
- 1.4 三个正式创新与论文结构

### 第 2 章 相关工作、问题定义与设计依据

- 2.1 KOA X 线自动 KL 分级研究现状
- 2.2 医学影像跨域泛化与中间域表征研究
- 2.3 有序分类、原型学习与阈值校准研究
- 2.4 少样本目标域微调与部署校准研究
- 2.5 `KL-FuseNet` 基线复现、数据协议与评价标准

### 第 3 章 创新 1：结构保留的中间域表征方法

- 3.1 `NCBT` 的邻域一致二值化表示
- 3.2 `IDSP-AE` 的中间域重建与结构-风格解耦
- 3.3 与 `KL-FuseNet` 的融合方式与训练目标
- 3.4 创新 1 的局部消融与机制分析

### 第 4 章 创新 2：面向 KL 邻近等级混淆的有序原型校准与定向阈值细化方法

- 4.1 KL 等级序关系与邻近混淆问题建模
- 4.2 等级原型空间与相邻等级一致性约束
- 4.3 定向 `cutpoint` 细化与序判别头设计
- 4.4 创新 2 的局部消融与错误结构分析

### 第 5 章 创新 3：少样本目标域选择性有序校准微调方法

- 5.1 基于目录标签的 `target-support / target-test` 协议构建
- 5.2 `cutpoint-only` 目标域阈值校准
- 5.3 `ordinal head / prototype centers` 的选择性开放策略
- 5.4 参数开放范围、过拟合风险与成本控制

### 第 6 章 实验验证与对比分析

- 6.1 数据集与 `source / source-val / target-support / target-test` 划分
- 6.2 `Protocol A`：`M0-M4` 的 `zero-shot` 外部泛化结果
- 6.3 `Protocol B`：`M5-M9` 的有序零样本判别结果
- 6.4 `Protocol C`：`C0-C4` 的少样本目标域校准结果
- 6.5 统计显著性、`support efficiency`、过拟合审计与失败案例分析

### 第 7 章 结论与展望

- 7.1 研究结论与主问题回答
- 7.2 三个正式创新的证据回扣
- 7.3 研究边界、不足与后续工作

## 13. 框架验收清单

| Check | Pass / Fail | Evidence or rework note |
| --- | --- | --- |
| Only one core problem | Pass | 核心问题已锁定为“公开源域到私有目标域数据集的三阶段部署泛化与校准” |
| Exactly three innovations | Pass | 正式写法明确为创新 1、创新 2、创新 3 |
| Innovation 1 has a carrier chapter | Pass | 第 3 章 |
| Innovation 2 has a carrier chapter | Pass | 第 4 章 |
| Innovation 3 has a carrier chapter | Pass | 第 5 章 |
| Innovation 1 has validation evidence | Pass | 第 6 章 `Protocol A` |
| Innovation 2 has validation evidence | Pass | 第 6 章 `Protocol B` |
| Innovation 3 has validation evidence | Pass | 第 6 章 `Protocol C` |
| Validation chapter includes baselines or controls | Pass | `M0-M9` 与 `C0-C4` 构成完整对照链 |
| Structure is internally coherent | Pass | 采用 7 章体例，三创新各有承载章、统一验证章与独立结论章 |
| Primary metric is measurable | Pass | 目标域 `QWK` |
| Scope is finishable in about two years | Pass | 创新 3 以前两条创新的强模型为起点，采用增量推进策略 |

## 14. 闭环判断

这套三创新 `v3` 框架能形成完整闭环：

- 问题：公开源域训练的 KOA KL 分级模型部署到目标域数据集 `F:\MedImage\KOA\Digital Knee X-ray Images` 后，既有成像风格偏移，也有等级边界与邻近混淆问题。
- 方法：先用 `NCBT + IDSP-AE` 稳住结构保留跨域表征，再用有序原型校准与定向阈值细化稳住零样本有序判别，最后用少样本目标域选择性校准微调修正部署边界。
- 结果：在目标域上分别通过 `Protocol A`、`Protocol B`、`Protocol C` 给出 `QWK`、`Grade MAE`、`Macro-F1`、`AUC`、`adjacent confusion rate`、`support efficiency` 等完整证据。
- 结论：回答“哪些源侧表示机制能稳住泛化”“哪些有序判别机制能减少邻近错分”“哪些低成本目标域校准机制值得真实部署”。

## 15. 当前最稳的使用建议

- 当前这套目录结构足以支撑 `5-shot/class` 和 `10-shot/class`，因为最小类 `KL4` 也有 `206` 张图像。
- 但你不能把这份数据直接写成“病例级严格无泄漏目标域”，因为当前目录下没有可验证的 patient ID 元数据。
- 正式写作时，建议把这版表述成“基于类目录标签的私有目标域协议”；如果后续拿到患者级索引表，再把主结果升级为病例级切分版。
