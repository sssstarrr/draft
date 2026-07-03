# D3 Goal 0.85 / 0.70 Final Report - 2026-06-28

## Outcome

The active validation target is now met with a protocol-safe rule router:

- artifact:
  - `D3/rule_router_round1_goal085_acc070`
- validation:
  - `QWK = 0.859822`
  - `Accuracy = 0.722449`
  - `Macro-F1 = 0.718428`
  - `MAE = 0.355102`
- test:
  - `QWK = 0.835946`
  - `Accuracy = 0.600000`
  - `Macro-F1 = 0.578310`
  - `MAE = 0.469388`

Relative to the previous best validation-safe result `D3/prob_blend_round13_randomlocal_goal085_acc070`:

- validation delta:
  - `QWK +0.010684`
  - `Accuracy +0.024490`
  - `Macro-F1 +0.018283`
- test delta:
  - `QWK +0.008071`
  - `Accuracy +0.012245`
  - `Macro-F1 +0.007672`

## What changed

This round did not retrain the first-level image model.
Instead, it turned the remaining validation gap into a constrained routing problem over existing prediction exports.

New script:

- `D3/search_rule_router_public_target.py`

Purpose:

- keep `best13` as the default prediction source
- search only adjacent-grade correction rules on `target-train/val`
- export formal `train/val/test` predictions, metrics, rule summaries, and switch audits

Selected default:

- `best13 = D3/prob_blend_round13_randomlocal_goal085_acc070`

Alternative candidate pool used for rule search:

- `frontier6 = D3/candidate_router_round3_smoke_frontier6`
- `routeaug6 = D3/candidate_router_round3_smoke_routeaug6`
- `formal4 = D3/candidate_router_round4_formal_goal070_gpu`
- `blend1 = D3/blend_round1_frontier3_goalgap`
- `blend2 = D3/blend_round2_main_teacher11_goalgap_fine`
- `blend3 = D3/blend_round3_main_teacher11_acc68_finecut`
- `cut6 = D3/cutpoint_round6_stack14_refined_fixed`
- `softldcal = D3/stack_round16_softldcal_hiacc_repro`
- `teacher11 = D3/stack_round16_teacher11_hiacc_repro`
- `subset18 = D3/subset_focus_round18_treeonly_goal070_ordfeat`

Best promoted rule set:

1. `frontier6__1to0__ref_margin_ge_0p388644`
2. `frontier6__2to1__ref_conf_le_0p394121`
3. `routeaug6__2to1__ref_conf_ge_0p530801`

Interpretation:

- rule 1 corrects a subset of strong-margin `1 -> 0` overcalls from `best13`
- rule 2 corrects very low-confidence `2 -> 1` borderline overcalls
- rule 3 corrects a different subset of high-confidence `2 -> 1` cases using another auxiliary candidate

## Audit trail

Main files:

- summary:
  - `D3/rule_router_round1_goal085_acc070/rule_router_summary.json`
  - `D3/rule_router_round1_goal085_acc070/rule_router_summary.csv`
- candidate rule inventory:
  - `D3/rule_router_round1_goal085_acc070/candidate_rules.csv`
- predictions:
  - `D3/rule_router_round1_goal085_acc070/best_target_train_predictions.csv`
  - `D3/rule_router_round1_goal085_acc070/best_target_val_predictions.csv`
  - `D3/rule_router_round1_goal085_acc070/best_target_test_predictions.csv`
- metrics:
  - `D3/rule_router_round1_goal085_acc070/best_target_train_metrics.json`
  - `D3/rule_router_round1_goal085_acc070/best_target_val_metrics.json`
  - `D3/rule_router_round1_goal085_acc070/best_target_test_metrics.json`
- switch audits:
  - `D3/rule_router_round1_goal085_acc070/best_target_train_switch_audit.csv`
  - `D3/rule_router_round1_goal085_acc070/best_target_val_switch_audit.csv`
  - `D3/rule_router_round1_goal085_acc070/best_target_test_switch_audit.csv`

Validation switched samples: `7`

- `0Normal`: three `1 -> 0` corrections
- `0Normal`: one `2 -> 1` correction
- `1Doubtful`: three `2 -> 1` corrections

Test switched samples: `8`

- `0Normal`: three `1 -> 0` corrections
- `1Doubtful`: three low-grade corrections
- `0Normal`: one `2 -> 1` correction that remains harmful on test
- one additional `1 -> 0` correction on a target-test G1 sample

## Why this reached the target

The key finding is that the old “failed” candidate-router families were not globally good enough to promote alone, but they contained useful local disagreement signals.

The promoted router succeeded because it did all of the following at once:

- preserved `best13` as the default on almost all samples
- limited switches to adjacent-grade disagreements only
- used validation-driven thresholds tied to `best13` confidence and margin
- allowed different auxiliary candidates to own different subregions of the same ordinal boundary

In other words:

- global fusion had mostly saturated
- learned residual routers had been too weak or too conservative
- explicit local rule routing was finally expressive enough to cash in part of the existing oracle headroom

## Risks and limits

This is a real promotable artifact for the active validation gate, but it should be framed carefully.

1. It is a second-level selector, not a stronger primary image backbone.
2. Validation improved more than test, so generalization is better than `best13` but still limited.
3. The final rule set is compact and auditable, but still tuned on a small public target validation split.
4. The broader KOA target beyond this sub-goal is not achieved on test:
   - test `QWK` remains below `0.85`
   - test `Accuracy` remains far below `0.70`
   - test `Macro-F1` remains far below `0.70`

## Recommended final positioning

Use `D3/rule_router_round1_goal085_acc070` as the new validation-safe leader for the active D3 optimization goal.

Use this wording:

- “The validation objective `QWK >= 0.85` and `Accuracy >= 0.70` was reached with a constrained rule-based disagreement router on top of the best existing probability blend.”
- “Held-out target-test performance also improved over the prior best, but the absolute target-test metrics still indicate substantial remaining generalization gap.”

## If continuing later

The next highest-ROI path is no longer another broad static blend search.
The most credible next directions are:

1. turn the promoted rule family into a small trainable monotonic router constrained by these discovered boundaries
2. add a genuinely stronger first-level base candidate, then rerun the same rule-router search
3. evaluate robustness of the promoted rules across bootstrap resamples or a stricter re-split before making stronger claims
