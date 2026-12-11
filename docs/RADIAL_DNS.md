# Radial DNS closure reconstruction

Research question: how closely do the three existing turbulent scalar closures reproduce the local apparent diffusivity obtained from independent published thermal DNS fields?

For stats_inn.dat, D_t/nu = -column14/(Pr * column15) at the face coordinate in column 1. The source defines molecular flux as (1/Pr)dTheta+/dr+, negative for ordinary downgradient transport. Momentum diffusivity is similarly -col9/col10. Signed ratios are diagnostic, not guaranteed physical transport coefficients; near-axis and gradient-reversal cases must not be forced into a positive closure.

We exclude the prescribed first molecular-flux row and gradients with magnitude below 1e-4 Pr, and score only positive downgradient points at y+>=1 and r/R>=0.1. All points remain in CSV, with NaN for unresolved ratios. The threshold is an analyst choice; pointwise log-RMSE is descriptive and cannot be treated as an independent-sample confidence interval. A near-wall slope is fitted over 0.2<=y+<=2 if at least four resolved points exist. UIH heat-flux balance is checked against r/R, CHF against integrated DNS mean velocity; momentum balance and centre-based integral Re_b and Nu are reported as data consistency diagnostics.

The 17-case selection follows the earlier scalar integral benchmark, using a separate current catalogue snapshot. See data/dns/README_profiles.md for provenance and corrections. No model is fitted to these radial profiles in this stage. No charge-transport experimental validation or high-Schmidt extrapolation is claimed.

Reproduce: python scripts/dns_profile_study.py --fetch once, then python scripts/dns_profile_study.py offline. CI acquisition is branch-scoped and guarded against overwriting a moved head. Results and raw files will be reviewed before merging. The local execution environment cannot access the DNS host directly; acquisition on the GitHub runner is not assumed to succeed until verified.

## Completed acquisition and results (2026-12-11)

GitHub Actions run 48837842602 acquired 17 complete source files, saved their SHA-256 digests, executed 72 tests, reconstructed 3,705 face rows and reproduced summary.json byte-for-byte from cached data on the same runner. The resulting data commit is 9a02d97b202d46010a53f6000ac0bf7bd319c787. Source data are stored unmodified in data/dns/profiles/; derived CSVs and plots are in results/dns_profiles/. The first CI attempt failed a manufactured test which incorrectly expected a finite ratio in the unresolved-gradient region; the corrected test checks the mask, retaining the original cutoff.

| Forcing | Nominal | Cubic momentum | Scalar-specific |
|---|---:|---:|---:|
| UIH (11) | 0.163547 | 0.316505 | 0.375491 |
| CHF (6) | 0.111270 | 0.271556 | 0.250656 |

Scores are arithmetic means of per-case pointwise log10-RMSE over the declared positive-gradient mask. All 17 cases favour the nominal closure by this metric. Grid sampling is nonuniform, and the score is not a wall-layer-weighted, uniform physical-radius or log-distance integral. It does not imply the nominal closure is optimal for high-Schmidt-number transport. The local near-wall slope estimates are 3.03549–3.32848, consistent with approximately cubic scaling over the selected finite interval. The momentum-based cubic stress closure has the expected power but substantially overpredicts mixing at many near-wall points. Neither exponent nor coefficients are claimed to be universal.

There are 24 resolved countergradient rows and 93 unresolved rows (including the prescribed first flux row of each case). Some additional rows are excluded by the score's spatial and sign mask. Max absolute heat flux and momentum residuals, excluding first rows, are 0.021372 and 0.005591 respectively in wall units. Maximum absolute catalogue discrepancies after integrating the published centre profiles are 0.040705% for Nu and 0.047508% for Re_b. These are consistency checks, not independent physical validation. Gradient reversals near the axis and finite averaging time require caution when interpreting signed local ratios. The alternative current catalogue values are preserved in profile_manifest.csv; the earlier integral study remains frozen for reproducibility.

The archived files support offline replay without network access. The temporary acquisition workflow is now read-only/manual and cannot push changes. Routine CI replays the profile study and verifies the stored data/metrics through regression tests. Next research: region-aware probabilistic closure calibration with held-out entire DNS cases, followed by explicit extrapolation uncertainty for charge transport.
