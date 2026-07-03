# KOA KL Cross-Domain Experiment Artifacts

本仓库用于保存膝骨关节炎（KOA）X-ray KL 分级跨域实验相关材料，主要包含 `final/` 和 `download/` 两部分内容。

## 内容说明

`final/` 是当前整理后的最终实验结果目录，包含：

- `artifacts/`：最终预测结果、指标文件、bootstrap 置信区间、AUC 摘要、规则切换审计等结构化结果。
- `reports/`：最终实验报告、证据补充说明和方法补充材料。
- `controls/`：单规则、双规则和放宽相邻等级约束等对照实验结果。
- `scripts/`：用于生成 bootstrap CI、规则路由搜索和补充结果文件的脚本。

`download/` 是从实验环境导出的实验材料包，包含：

- D2 图像前置处理与目标域协议相关证据。
- D3 概率融合、序等级校准和规则路由相关实验输出。
- 可复核用的压缩归档、CSV、JSON、Markdown 报告和少量示例重建图像。

## 大文件说明

仓库使用 Git LFS 管理 `.tar.gz` 归档文件，包括：

- `download/d2_protocol_evidence_small.tar.gz`
- `download/exp-draft-v2-D3-final-release.tar.gz`
- `download/exp-draft-v2-light-no-heavy-checkpoints.tar.gz`

首次克隆后建议执行：

```bash
git lfs install
git lfs pull
```

## 实验口径

当前材料围绕 OAI 源域到目标域膝关节 X-ray 数据的 KL0-KL4 五分类跨域实验展开。目标域采用训练集、验证集和测试集三划分协议；测试集仅用于最终评价，不参与训练、调参、阈值选择或规则搜索。

最终结果的核心整理入口建议从以下文件开始：

- `final/README.md`
- `final/reports/final_evidence_resolution_summary_20260628.md`
- `final/reports/final_goal085_acc070_rule_router_report_20260628.md`
- `final/artifacts/evidence_ablation_summary.csv`

## 注意事项

本仓库保存的是实验材料和结果证据，不是临床部署系统。目标域结果应按当前图像级划分协议解释，不能扩大表述为严格病例级或多中心临床外部验证。
