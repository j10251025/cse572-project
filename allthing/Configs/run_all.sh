#!/usr/bin/env bash
set -euo pipefail
bash -lc "python3 'check point3/01_ablation/code/build_ablation_from_cp2.py' || true"
bash -lc "python3 'check point3/02_validation_cv/code/run_cv_comparison.py' || true"
bash -lc "python3 'check point3/03_hpo_tscv/code/run_hpo_tscv.py' || true"
bash -lc "python3 'check point3/04_ensemble/code/run_ensemble.py' || true"
bash -lc "python3 'check point3/05_uncertainty/code/run_quantile_intervals.py' || true"
bash -lc "python3 'check point3/06_explainability/code/run_explainability.py' || true"
bash -lc "python3 'check point3/07_clustering/code/run_kmeans_weather.py' || true"
bash -lc "python3 'check point3/08_association_rules/code/run_simple_apriori.py' || true"
bash -lc "python3 'check point3/09_anomaly_detection/code/run_isolation_forest.py' || true"
bash -lc "python3 'check point3/10_robustness/code/run_drift_checks.py' || true"
bash -lc "python3 'check point3/11_learning_curve/code/run_learning_curve.py' || true"
bash -lc "python3 'check point3/12_diagnostics/code/run_diagnostics.py' || true"
