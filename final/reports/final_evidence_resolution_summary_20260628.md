# D3 Evidence Resolution Summary

Date: 2026-06-28

Purpose: answer directly whether the previously raised evidence gaps were actually completed, and where the final evidence now lives.

## Short Verdict

The requested evidence items are now in three states:

1. Done:
   - target-domain image chain audit
   - ablation / rule-router evidence inventory
   - target validation/test bootstrap confidence intervals
   - relaxed-constraint control rerun
2. Done with an explicit boundary:
   - leakage statement can be supported only at image level, not authoritative patient level
3. Not honestly promotable:
   - strict patient-level leakage-free target splitting is still not established in the current artifact set

## Issue-by-Issue Resolution

| Item | Status | Final verdict | Main evidence |
| --- | --- | --- | --- |
| Target-domain image chain | Done | D3 final predictions are traceable to the D2 `raw -> NCBT -> IDSP-AE -> recon` chain | `D2/d2_protocol_audit.json`, `D2/target_split_audit.json`, `D2/digital_knee_target_ncbt_idspae_recon_split.csv`, `D2/m4/stage_summary.json`, `final/reports/evidence_gap_response_20260628.md` |
| Source-domain image chain | Done | Source-side inputs also use the fixed reconstructed source CSV, and source-anchor estimation runs in eval view | `m4/source_A_ncbt_idspae_recon.csv`, `D3/run_d3_public_target_full_train.py`, `D3/experiments/*/public_target_protocol_audit.json`, `final/reports/evidence_gap_response_20260628.md` |
| Patient-level leakage claim | Boundary clarified | Current protocol is only image-level, deduplicated, stratified, and test-isolated | `D2/d2_protocol_audit.json`, `D2/target_split_audit.json`, `D2/digital_knee_target_ncbt_idspae_recon_split.csv`, `final/reports/evidence_gap_response_20260628.md` |
| Ablation and control evidence | Done | `best13 -> 1-rule promoted -> 2-rule -> final three-rule -> relaxed-constraint control` chain is now formally documented | `final/artifacts/evidence_ablation_summary.csv`, `final/KOA-实验矩阵表-D3-v1-2innovations-rule-router.md` |
| Progressive source-only to final bridge | Done | A direct bridge table now links `source-only`, D2 zero-shot chain, D3 probability-fusion / ordinal-calibration controls, and the final router | `final/artifacts/progressive_ablation_bridge_summary.csv` |
| Bootstrap confidence intervals | Done | Validation and test image-level 95% CI have been exported from final prediction CSVs | `final/artifacts/best_target_val_image_bootstrap_ci.json`, `final/artifacts/best_target_test_image_bootstrap_ci.json`, `final/scripts/bootstrap_ci_from_predictions.py` |
| Remove-adjacent-constraint control | Done | Formal rerun with `max_class_diff=4` gives the same promoted best rules and same val/test metrics as the final constrained result | `final/controls/rule_router_unconstrained_maxclassdiff4/`, `final/artifacts/evidence_ablation_summary.csv` |
| Method-level documentation | Done | Innovation 1 modules, `best13` composition, and second-level router provenance are now explicitly documented | `final/reports/model_method_supplement_20260628.md`, `final/artifacts/innovation1_module_breakdown.csv` |
| Rule switch exemplars | Done | All final switched cases are now exported with helpful / harmful / partial-correction labels | `final/artifacts/rule_switch_case_examples.csv` |
| D3 AUC wording | Done | D3 OVR macro-AUC has been computed from the final prediction CSVs for the main controls | `final/artifacts/d3_auc_summary.csv` |

## What Can Now Be Claimed Safely

- The final promoted D3 result is traceable to an audited D2 reconstructed-image chain.
- The final promoted D3 result is selected on `target-val`, not on `target-test`.
- The final promoted D3 result improves over `best13` on both validation and held-out target-test.
- There is now a formal `1-rule -> 2-rule -> 3-rule` ladder rather than only a single conservative one-rule reference.
- The promoted three-rule router is not an artifact of a narrow adjacent-grade search restriction, because a relaxed `max_class_diff=4` control reproduces the same promoted best solution.
- The uncertainty summary is available at image level through bootstrap CIs.
- There is now a direct progression table that supports wording such as “source-only -> probability fusion -> ordinal calibration controls -> final router”.
- There is now a method supplement that makes it explicit that `best13`, `frontier6`, `routeaug6`, and `formal4` are prediction-level second-stage modules rather than new raw-image backbones.

## What Still Must Be Claimed Conservatively

- Do not call the target split patient-level leakage-free.
- Do not describe the bootstrap intervals as patient-level intervals.
- Do not say the final method fully reaches `QWK>=0.85 / Accuracy>=0.70 / Macro-F1>=0.70` on target-test.
- Do not say the reconstruction chain itself is independently proven beneficial unless a direct chain ablation is being cited.

## Recommended One-Paragraph External Summary

The final D3 package now includes an audited target-image chain, a consolidated ablation inventory, image-level bootstrap confidence intervals, and a formal relaxed-constraint control rerun. These additions are sufficient to support a careful manuscript-ready statement that the promoted adjacent-grade disagreement router reaches the predefined validation target and slightly improves held-out target-test performance over the previous best predictor, while all current target-domain claims must still remain image-level rather than authoritative patient-level.
