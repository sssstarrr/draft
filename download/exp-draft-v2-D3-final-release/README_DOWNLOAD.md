# exp-draft-v2 D3 final release download package

This is the lightweight, self-contained package for the D3 final result.

Package date: 2026-06-28

Original project root:

```text
/data/home/panxing/pythonProject/exp-draft-v2
```

## What This Package Contains

```text
final/
  README.md
  artifacts/
  reports/
  scripts/search_rule_router_public_target.py
  thesis_framework_lock_d3_koa_cross_domain.md
  KOA-实验矩阵表-D3-v1-2innovations-rule-router.md

D3/
  stack_public_target_supervised.py
  prob_blend_round13_randomlocal_goal085_acc070/
  candidate_router_round3_smoke_frontier6/
  candidate_router_round3_smoke_routeaug6/
  candidate_router_round4_formal_goal070_gpu/
  blend_round1_frontier3_goalgap/
  blend_round2_main_teacher11_goalgap_fine/
  blend_round3_main_teacher11_acc68_finecut/
  cutpoint_round6_stack14_refined_fixed/
  stack_round16_softldcal_hiacc_repro/
  stack_round16_teacher11_hiacc_repro/
  subset_focus_round18_treeonly_goal070_ordfeat/
```

The `D3/*` folders only contain the prediction CSVs and metric JSONs needed to reproduce the final rule-router output. They do not include heavy image-model checkpoints.

## Why This Is Much Smaller Than The Original Project

The original project is about `518G`. Most of that size comes from full training runs and epoch checkpoints under:

```text
D3/experiments/
```

Those files are useful only if you want to resume or audit every GPU training run. They are not needed to inspect the final result, write the thesis framework, or reproduce the final CSV-level rule-router result.

This package is about `4.6M`.

## Reproduce Final Rule Router

From this package root:

```bash
source /data/home/panxing/miniconda3/etc/profile.d/conda.sh
conda activate sota

bash reproduce_rule_router.sh
```

Expected output is written to:

```text
reproduce_rule_router_round1_goal085_acc070/
```

The generated key files should match:

```text
final/artifacts/best_target_train_metrics.json
final/artifacts/best_target_val_metrics.json
final/artifacts/best_target_test_metrics.json
final/artifacts/rule_router_summary.csv
final/artifacts/candidate_rules.csv
```

## Main Result

Final method:

```text
rule_router_round1_goal085_acc070
```

Validation:

| Split | Accuracy | Macro-F1 | QWK | MAE |
| --- | ---: | ---: | ---: | ---: |
| Validation | 0.722449 | 0.718428 | 0.859822 | 0.355102 |
| Test | 0.600000 | 0.578310 | 0.835946 | 0.469388 |

Conservative interpretation:

The validation objective was reached. The target-test result improved slightly over the previous best but does not fully meet `QWK>=0.85 / Accuracy>=0.70 / Macro-F1>=0.70`.
