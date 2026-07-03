# D3 Final Evidence Gap Response

Date: 2026-06-28

Purpose: respond to the additional evidence items requested before turning the final D3 result into a stronger thesis/manuscript package.

## 1. Target-Domain Image Chain

Current final D3 predictions use the target-domain reconstructed image chain inherited from D2:

```text
Digital Knee X-ray raw target image
  -> NCBT preprocessing
  -> IDSP-AE reconstruction
  -> D2/recon/source_B_ncbt_idspae_recon_images
  -> D2/digital_knee_target_ncbt_idspae_recon_split.csv
  -> D3 candidate predictions
  -> D3 rule-router final result
```

Evidence files:

- `D2/d2_protocol_audit.json`
- `D2/target_split_audit.json`
- `D2/digital_knee_target_ncbt_idspae_recon_split.csv`
- `D2/m4/stage_summary.json`

Key audit facts:

- The correct target CSV for the NCBT + IDSP-AE route is `D2/digital_knee_target_ncbt_idspae_recon_split.csv`.
- `D2/d2_protocol_audit.json` records that `M4/M8/M9` and Protocol C use the target raw -> NCBT -> IDSP-AE -> recon input chain.
- The reconstructed target images are referenced by absolute paths under `D2/recon/source_B_ncbt_idspae_recon_images`.
- The D3 final prediction files preserve these paths in the `image_path` column.

Recommended manuscript wording:

> The target-domain images were evaluated through a fixed reconstructed-image chain. Raw Digital Knee X-ray images were first mapped through the D2 NCBT + IDSP-AE reconstruction route, and all D3 candidate predictors used the resulting split file `digital_knee_target_ncbt_idspae_recon_split.csv`.

Do not overclaim:

> The reconstruction chain is independently proven to improve all target-domain metrics.

Reason: the final D3 result is based on candidate prediction fusion and rule routing; reconstruction-chain benefit should be described as part of the fixed data chain unless a direct ablation is being discussed.

## 1.1 Source-Domain Image Chain

The source side uses the same fixed reconstructed-image principle instead of a separate raw-image path:

```text
OAI raw source image
  -> NCBT preprocessing
  -> IDSP-AE reconstruction
  -> m4/source_A_ncbt_idspae_recon.csv
  -> source-train / source-val inference
  -> source anchor prototype estimation
```

Evidence files:

- `m4/source_A_ncbt_idspae_recon.csv`
- `D3/run_d3_public_target_full_train.py`
- `D3/experiments/*/public_target_protocol_audit.json`

Recommended manuscript wording:

> The source-domain side was standardized through the same fixed reconstructed-image chain. Source-domain training and validation used the reconstructed source CSV `m4/source_A_ncbt_idspae_recon.csv`, and source-anchor statistics were computed in eval mode to keep the source and target inference views aligned.

## 2. Patient-ID and Leakage Boundary

Current status:

- The target dataset does not provide authoritative patient-level metadata in the current local artifact set.
- `patient_id` exists in the D2/D3 CSV files, but it is an image-level fallback generated from folder and filename information.
- `D2/digital_knee_target_ncbt_idspae_recon_split.csv` records `patient_id_source=image_level_fallback`.
- `D2/d2_protocol_audit.json` sets `image_level_only=true`.
- `D2/target_split_audit.json` sets `image_level_split_only=true`.

Therefore, the current protocol supports:

- fixed stratified image-level splitting
- hash-based duplicate removal before splitting
- target-test exclusion from training, tuning, rule search, and model selection

The current protocol does not support:

- strict patient-level no-leakage claims
- patient-level bootstrap uncertainty
- patient-level stratified train/val/test claims

Recommended manuscript wording:

> Because authoritative patient identifiers were not available for the Digital Knee X-ray target set, all target-domain results are interpreted under a deduplicated, stratified image-level protocol. The `target-test` split was kept isolated from training, threshold selection, rule search, and model selection.

Do not write:

> All target-domain results are guaranteed patient-level leakage-free.

Reason: the current `patient_id` is not authoritative patient metadata.

## 3. Ablation and Rule-Router Evidence Inventory

A consolidated ablation inventory has been exported to:

```text
final/artifacts/evidence_ablation_summary.csv
```

It contains:

- D2 Protocol A/B baselines and ablations: `M1-M9`
- D2 Protocol C supplementary few-shot calibration means: `C1-C4`
- D3 default prediction anchor: `best13`
- D3 final result: `rule_router_round1_goal085_acc070`
- D3 conservative single-rule control
- D3 final three-rule control
- D3 relaxed-constraint control with `max_class_diff=4`

Important D3 anchors:

| Run | Split | Accuracy | Macro-F1 | QWK | MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| `best13` | `target-val` | 0.697959 | 0.700144 | 0.849138 | 0.383673 |
| `rule_router_round1_goal085_acc070` | `target-val` | 0.722449 | 0.718428 | 0.859822 | 0.355102 |
| `best13` | `target-test` | 0.587755 | 0.570638 | 0.827875 | 0.485714 |
| `rule_router_round1_goal085_acc070` | `target-test` | 0.600000 | 0.578310 | 0.835946 | 0.469388 |

D3 single-rule conservative control:

| Run | Split | Accuracy | Macro-F1 | QWK | MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| `frontier6 1->0 single-rule` | `target-val` | 0.702041 | 0.701535 | 0.851795 | 0.379592 |
| `frontier6 1->0 single-rule` | `target-test` | 0.583673 | 0.566164 | 0.829273 | 0.489796 |

Interpretation:

- The single conservative rule crosses the validation QWK threshold but does not fully meet the full validation gate.
- The three-rule final router is the smallest promoted result that satisfies the validation gate used in `final/README.md`.
- The final test result is better than `best13`, but still below a deployment-grade target-test threshold.

Constraint-removal control:

```text
final/controls/rule_router_unconstrained_maxclassdiff4/
```

Formal rerun setting:

- `max_class_diff=4`
- same default predictor
- same alternative candidate pool
- same `max_rules=3`
- same validation gate

Observed result:

| Run | Split | Accuracy | Macro-F1 | QWK | MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| `unconstrained max_class_diff=4` | `target-val` | 0.722449 | 0.718428 | 0.859822 | 0.355102 |
| `unconstrained max_class_diff=4` | `target-test` | 0.600000 | 0.578310 | 0.835946 | 0.469388 |

Key facts from the formal control rerun:

- the promoted best rule set is still `frontier6__1to0__ref_margin_ge_0p388644 + frontier6__2to1__ref_conf_le_0p394121 + routeaug6__2to1__ref_conf_ge_0p530801`
- validation and test switch counts remain `7` and `8`
- no extra non-adjacent jump is needed for the promoted best solution

Interpretation:

- Removing the adjacent-grade constraint does not change the best promoted result in the current search space.
- This strengthens the claim that the final promoted router is not an artifact of an overly narrow hand-crafted restriction.
- At the same time, the promoted result still remains an adjacent-grade rule set, which is more interpretable for KL grading.

## 4. Target-Test Bootstrap Confidence Interval

Image-level bootstrap CI has been added for both validation and test predictions:

```text
final/artifacts/best_target_val_image_bootstrap_ci.json
final/artifacts/best_target_test_image_bootstrap_ci.json
```

Bootstrap configuration:

- bootstrap unit: image
- bootstrap iterations: `10000`
- random seed: `20260628`
- source predictions: `final/artifacts/best_target_*_predictions.csv`

Target-test image-level bootstrap summary:

| Metric | Point estimate | 95% CI low | 95% CI high |
| --- | ---: | ---: | ---: |
| Accuracy | 0.600000 | 0.538776 | 0.661224 |
| Macro-F1 | 0.578310 | 0.508689 | 0.639829 |
| QWK | 0.835946 | 0.785149 | 0.877640 |
| MAE | 0.469388 | 0.391837 | 0.551020 |

Validation image-level bootstrap summary:

| Metric | Point estimate | 95% CI low | 95% CI high |
| --- | ---: | ---: | ---: |
| Accuracy | 0.722449 | 0.665306 | 0.775510 |
| Macro-F1 | 0.718428 | 0.656361 | 0.774400 |
| QWK | 0.859822 | 0.809196 | 0.901630 |
| MAE | 0.355102 | 0.277551 | 0.436735 |

Interpretation:

- The validation point estimate satisfies the predefined validation gate.
- The target-test QWK CI overlaps `0.85`, but the point estimate is below `0.85`.
- The target-test Accuracy and Macro-F1 point estimates remain well below `0.70`.
- These are image-level intervals only and must not be presented as patient-level uncertainty.

## 5. Terminology Cleanup

For manuscript-facing text, avoid internal run jargon such as:

- `D3 public-target`
- `best13`
- `rule_router_round1_goal085_acc070`
- `frontier6`
- `routeaug6`

Recommended external terminology:

| Internal term | External manuscript term |
| --- | --- |
| `D3 public-target` | fixed target-domain validation protocol |
| `best13` | default probability-fusion predictor |
| `rule_router_round1_goal085_acc070` | adjacent-grade constrained disagreement router |
| `frontier6`, `routeaug6` | auxiliary candidate predictors |

Internal terms can remain in audit files, scripts, artifact IDs, and reproducibility notes.

## 6. Final Recommendation

The final package is sufficient for:

- result reporting
- thesis framework drafting
- experiment-matrix handoff
- CSV-level reproducibility of the final rule router

For a stronger formal paper draft, the missing items are not new GPU training runs. The useful additions are:

- include the image-chain audit as protocol evidence
- explicitly state the image-level, not patient-level, split boundary
- report `evidence_ablation_summary.csv` as the ablation inventory
- report image-level bootstrap CIs with the patient-level caveat
- report that the relaxed-constraint control was formally rerun and yielded the same promoted best result
