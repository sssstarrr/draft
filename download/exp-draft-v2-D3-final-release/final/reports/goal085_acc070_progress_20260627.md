# D3 Goal 0.85/0.70 Progress Report - 2026-06-27

## Objective

- Validation target: `QWK >= 0.85`, `Accuracy >= 0.70`.
- Protocol: target train labels may be used for training; target val may be used for selection/calibration; target test is reported only after selecting by target val.
- Current split is the existing D3 public-target image-level split from `D3/public_target_protocol_audit.json`.

## Previous Best Before This Round

| Run | Val QWK | Val Acc | Val Macro-F1 | Val MAE | Test QWK | Test Acc | Test Macro-F1 | Test MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `meta_fusion_gpu_round6_main_teacher11_pair_bestexport` | 0.844789 | 0.681633 | 0.681643 | 0.400000 | 0.822136 | 0.579592 | 0.559821 | 0.497959 |

Gap to active validation target: `QWK +0.005211`, `Acc +0.018367`.

## New Experiments

| Run | Change | Reason | Val QWK | Val Acc | Val Macro-F1 | Val MAE | Test QWK | Test Acc | Test Macro-F1 | Test MAE | Verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `prob_blend_round10_twostage_goal085_acc070_top8_max3_step005_fast150` | Two-stage probability blend over top-8 candidates, max 3 active, weight step `0.05`, rank by QWK/Acc only | Re-aim blend search at active goal instead of including Macro-F1 as a hard target | 0.845127 | 0.693878 | 0.695754 | 0.391837 | 0.828982 | 0.579592 | 0.564144 | 0.489796 | Improved over previous best, not target |
| `prob_blend_round11_local_meta6_stack18_softld_step001_goal085_acc070` | Local fine search on `meta6 + stack18 + softldcal`, weight step `0.01` | Top rows from round10 were dominated by this triad | 0.848830 | 0.697959 | 0.699866 | 0.383673 | 0.830395 | 0.575510 | 0.558170 | 0.489796 | New best validation gap, still not target |
| `prob_blend_round12_fixedweight_exactcuts_goal085_acc070` | Fixed best round11 weights, local exact cutpoint enumeration around validation score boundaries | Test whether thresholding alone can cross the remaining one-sample gap | 0.848830 | 0.697959 | 0.699866 | 0.383673 | 0.832925 | 0.583673 | 0.569435 | 0.481633 | Same val, slightly better test, threshold-only route saturated |
| `prob_blend_round13_randomlocal_goal085_acc070` | 120k random local perturbations around best triad weights/cutpoints | Check for a simple nearby blend/cutpoint rule that reaches target | 0.849138 | 0.697959 | 0.700144 | 0.383673 | 0.827875 | 0.587755 | 0.570638 | 0.485714 | Best QWK so far, still below both gates |
| `meta_fusion_gpu_round9_goal085_acc070_nof1_local32` | GPU meta-fusion targeted at QWK/Acc only; interrupted after 18 completed low-yield trials | Test whether a learned small meta-model can improve beyond probability blending | 0.838437 | 0.697959 | 0.702428 | 0.391837 | n/a | n/a | n/a | n/a | Negative; stopped to save GPU time |

## Current Best After This Round

| Run | Val QWK | Val Acc | Val Macro-F1 | Val MAE | Test QWK | Test Acc | Test Macro-F1 | Test MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prob_blend_round13_randomlocal_goal085_acc070` | 0.849138 | 0.697959 | 0.700144 | 0.383673 | 0.827875 | 0.587755 | 0.570638 | 0.485714 |

Gap to validation target: `QWK +0.000862`, `Acc +0.002041`.

Interpretation: the best model is one validation sample short of `Accuracy >= 0.70` and slightly short of `QWK >= 0.85`. It should not be reported as meeting the target.

## Best Configuration

- Candidates:
  - `meta6`: `D3/meta_fusion_gpu_round6_main_teacher11_pair_bestexport`
  - `stack18`: `D3/stack_round18_top5train_goal070_ordfeat`
  - `softldcal`: `D3/stack_round16_softldcal_hiacc_repro`
- Weights:
  - `meta6 = 0.8865387774`
  - `stack18 = 0.1076257045`
  - `softldcal = 0.0058355181`
- Cutpoints:
  - `[0.7999210356, 1.7301456320, 2.6658601450, 2.8437600698]`

## Decision

- This round materially improved validation metrics from `0.844789/0.681633` to `0.849138/0.697959`.
- The active target is still not achieved.
- Additional second-level fusion over the same candidate family is now low ROI: exact cutpoint enumeration and random local search both failed to cross the final gap.
- The next high-ROI path is adding a genuinely different base candidate or improving the image-level model, not further tuning the same probability blend.

## Follow-up After Round13

### Completed negative follow-ups

| Run | Change | Val QWK | Val Acc | Val Macro-F1 | Test QWK | Test Acc | Test Macro-F1 | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `residual_router_round3a_best13_conservative_probs_goal085_acc070_gpu` | Default-preserving residual router on `best13 + meta6 + routechange` with probability-only features | 0.838461 | 0.685714 | 0.683992 | 0.836753 | 0.595918 | 0.575598 | Negative; did not learn useful switching |
| `residual_router_round3b_best13_conservative_ord_goal085_acc070_gpu` | Same residual router with ordinal-logit features | 0.838461 | 0.685714 | 0.683992 | 0.836753 | 0.595918 | 0.575598 | Negative; same failure mode |

Notes:

- `D3/train_residual_router.py` was added to formalize the conservative residual-router idea.
- The corrected initialization keeps adaptation close to `best13`, but both runs converged to `alpha_switch_rate = 0.0`, so no validation-safe gain was realized.

### Additional search tooling

- Added `D3/search_prob_blend_randomlocal.py`.
- A 200-trial smoke run around the round13 triad reproduced the current best exactly, which validated the new search/export pipeline.

### Stopped low-yield follow-ups

- `prob_blend_round16_randomlocal_triad_routeaug_goal085_acc070`
- `prob_blend_round17_randomlocal_best13_routeaug_goal085_acc070`

These route-aug local searches were allowed to run for an extended window and never emitted a validation best above `round13`; they were stopped as low-ROI once the signal was clear. No promotable artifact from those searches surpassed the current best.

## Final Status

- Final validation leader remains `D3/prob_blend_round13_randomlocal_goal085_acc070`.
- Final validation metrics remain:
  - `QWK = 0.849138`
  - `Accuracy = 0.697959`
  - `Macro-F1 = 0.700144`
- Final test metrics remain:
  - `QWK = 0.827875`
  - `Accuracy = 0.587755`
  - `Macro-F1 = 0.570638`
- Therefore the active validation goal `QWK >= 0.85` and `Accuracy >= 0.70` is still not met.

## 2026-06-28 Rule-Router Follow-up

### New experiment

| Run | Change | Reason | Val QWK | Val Acc | Val Macro-F1 | Val MAE | Test QWK | Test Acc | Test Macro-F1 | Test MAE | Verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `rule_router_round1_goal085_acc070` | Searched protocol-safe rule routing on top of `best13`, switching only on adjacent-grade disagreements using existing val-safe candidates | Convert the remaining one-sample-style validation gap into a constrained, auditable selector instead of more global blending | 0.859822 | 0.722449 | 0.718428 | 0.355102 | 0.835946 | 0.600000 | 0.578310 | 0.469388 | Validation target reached; test improved modestly over `best13` |

### Best rule set

- Directory:
  - `D3/rule_router_round1_goal085_acc070`
- Default candidate:
  - `best13 = D3/prob_blend_round13_randomlocal_goal085_acc070`
- Selected rules:
  - `frontier6__1to0__ref_margin_ge_0p388644`
  - `frontier6__2to1__ref_conf_le_0p394121`
  - `routeaug6__2to1__ref_conf_ge_0p530801`

Interpretation:

- The final gain came from a narrow disagreement-aware router, not from retraining the image model.
- All three promoted rules are local adjacent-grade corrections:
  - confident `1 -> 0` reversals on the `best13` low-grade boundary
  - very low-confidence `2 -> 1` reversals
  - high-confidence `2 -> 1` reversals from a different auxiliary candidate family
- The promoted rule set switches:
  - train: `17` samples
  - val: `7` samples
  - test: `8` samples

### Comparison to previous best

| Run | Val QWK | Val Acc | Val Macro-F1 | Test QWK | Test Acc | Test Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prob_blend_round13_randomlocal_goal085_acc070` | 0.849138 | 0.697959 | 0.700144 | 0.827875 | 0.587755 | 0.570638 |
| `rule_router_round1_goal085_acc070` | 0.859822 | 0.722449 | 0.718428 | 0.835946 | 0.600000 | 0.578310 |
| Delta | +0.010684 | +0.024490 | +0.018283 | +0.008071 | +0.012245 | +0.007672 |

### Conservative note

- This run does satisfy the active validation goal.
- However, it remains a post-hoc selector over existing prediction pools rather than a stronger first-level image model.
- Test metrics improved versus `best13`, but the test gap to the long-run KOA target remains large enough that this should be presented as a validation-goal-reaching routing result, not as a solved generalization result.
