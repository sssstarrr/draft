#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHONPATH="$ROOT/D3:${PYTHONPATH:-}" python final/scripts/search_rule_router_public_target.py \
  --output-dir reproduce_rule_router_round1_goal085_acc070 \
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
