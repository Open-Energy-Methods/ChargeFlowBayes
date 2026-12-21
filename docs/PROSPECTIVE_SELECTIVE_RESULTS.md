# Prospective selective inference: qualification report

Source: GitHub Actions run 50886264173, commit bedad3b6db6bfa06dd03f7c80883faa48c9f27b6, artifact 17475955342.
ZIP SHA256: e0d69e96e7cbe9bff70498e0dc00eed954f7a140a45191c27ae64886cc0b9f6f.
Forward-table SHA256 reported by protocol: 2cb8bd90f80f6fa517caf78299ac667b72e45553cbf8c5e9b6ca11d529d84568.
Seed 731904; 60 cases per scenario; 720 policy records; 180 distinct scenario/case keys.
All 12 summary blocks independently checked against raw records for counts, RMSE, total cost and accepted interval coverage. Downloaded ZIP digest independently matched GitHub digest.

| Scenario | Policy | Accepted | Conditional RMSE log10(D) | Accepted 90% interval coverage | Total measurements |
|---|---|---:|---:|---:|---:|
| matched_bank | all5 | 60 | 0.299160 | 0.9333 | 300 |
| matched_bank | width5 | 22 | 0.236491 | 0.8636 | 300 |
| matched_bank | all6 | 60 | 0.297991 | 0.9500 | 360 |
| matched_bank | predictive6 | 20 | 0.239753 | 0.9000 | 360 |
| fresh_transfer | all5 | 60 | 0.374518 | 0.8667 | 300 |
| fresh_transfer | width5 | 14 | 0.301299 | 0.8571 | 300 |
| fresh_transfer | all6 | 60 | 0.372443 | 0.8667 | 360 |
| fresh_transfer | predictive6 | 11 | 0.321165 | 0.8182 | 360 |
| excluded_quartic | all5 | 60 | 0.282979 | 0.9167 | 300 |
| excluded_quartic | width5 | 21 | 0.210075 | 0.9524 | 300 |
| excluded_quartic | all6 | 60 | 0.284076 | 0.9167 | 360 |
| excluded_quartic | predictive6 | 21 | 0.210075 | 0.9524 | 360 |

Paired percentile bootstrap (10000 resamples, NumPy RNG seed 42 independently reset per scenario, 60 whole cases sampled with replacement; omit replicates with zero accepted cases). Statistic: width5 conditional RMSE minus all5 RMSE on the same resampled cases. Unadjusted 95% intervals: matched [-0.132441,-0.002832]; fresh [-0.192588,0.029369]; excluded [-0.136481,-0.016660].

The sixth reserved observation does not improve conditional RMSE in these samples. It costs 20% more and accepts no more cases than width-only screening. Width screening reduces conditional risk but rejects 63-77% of cases; fresh-transfer improvement remains statistically inconclusive. The two policies target differing accepted populations; these results do not prove dominance at matched coverage. Coverage estimates on small accepted subsets are uncertain. This is synthetic qualification conditional on the frozen model and assumed transfer, not physical calibration or safety certification. Raw records omit PIT and observations, so the complete inference and predictive decision cannot be independently replayed from the artifact alone. Durable raw archive, numerical convergence, and release review remain outstanding.

Artifact: https://github.com/Open-Energy-Methods/ChargeFlowBayes/actions/runs/50886264173/artifacts/17475955342
