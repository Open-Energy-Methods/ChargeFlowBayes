# Radial DNS closure reconstruction

Research question: how closely do the three existing turbulent scalar closures reproduce the local apparent diffusivity obtained from independent published thermal DNS fields?

For stats_inn.dat, D_t/nu = -column14/(Pr * column15) at the face coordinate in column 1. The source defines molecular flux as (1/Pr)dTheta+/dr+, negative for ordinary downgradient transport. Momentum diffusivity is similarly -col9/col10. Signed ratios are diagnostic, not guaranteed physical transport coefficients; near-axis and gradient-reversal cases must not be forced into a positive closure.

We exclude the prescribed first molecular-flux row and gradients with magnitude below 1e-4 Pr, and score only positive downgradient points at y+>=1 and r/R>=0.1. All points remain in CSV, with NaN for unresolved ratios. The threshold is an analyst choice; pointwise log-RMSE is descriptive and cannot be treated as an independent-sample confidence interval. A near-wall slope is fitted over 0.2<=y+<=2 if at least four resolved points exist. UIH heat-flux balance is checked against r/R, CHF against integrated DNS mean velocity; momentum balance and centre-based integral Re_b and Nu are reported as data consistency diagnostics.

The 17-case selection follows the earlier scalar integral benchmark, using a separate current catalogue snapshot. See data/dns/README_profiles.md for provenance and corrections. No model is fitted to these radial profiles in this stage. No charge-transport experimental validation or high-Schmidt extrapolation is claimed.

Reproduce: python scripts/dns_profile_study.py --fetch once, then python scripts/dns_profile_study.py offline. CI acquisition is branch-scoped and guarded against overwriting a moved head. Results and raw files will be reviewed before merging. The local execution environment cannot access the DNS host directly; acquisition on the GitHub runner is not assumed to succeed until verified.
