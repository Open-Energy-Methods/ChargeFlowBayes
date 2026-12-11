# Probabilistic radial scalar closure

We model log10(D_t / D_base) by a shared Gaussian process and independent, radially correlated case residuals, plus a nugget. D_base is the existing positive scalar-specific cubic law. The radial coordinate log10(1+y+(1-y+/(2Re_tau))) is bounded at the wall and has zero derivative at the axis; the smooth median correction preserves cubic wall scaling and axis symmetry. The posterior is over positive downgradient diffusivity only. It cannot represent the signed countergradient rows.

Fixed prior standard deviation 0.4 log10 units, length scales (0.65, 0.85, 0.65) in radial, log10 Pr and log10 Re_tau coordinates, cross-forcing correlation 0.7, case-specific standard deviation 0.10 and nugget 0.025. These are exploratory assumptions, not estimated DNS measurement errors. Narrow/wide sensitivity variants change shared and case amplitudes to (0.25,0.05) and (0.65,0.20). No held-out hyperparameter tuning. Case residual is independent between cases and correlated along radius. For a new case we add the fresh case covariance and nugget to pointwise prediction intervals. A GP covariance over a single new profile is available; independent pointwise draws would not represent a coherent closure function.

Training uses up to 40 distinct nearest DNS rows per case, approximately uniform in log wall distance, no interpolation across gaps. Include positive resolved downgradient rows with y+>=0.2 and y+/Re_tau<=0.9. Evaluation uses the original radial mask (y+>=1), a near-wall subset (0.2<=y+<=2), and approximately equal log-distance points. Scores average cases equally; they are descriptive and not binomial confidence intervals over correlated radial points.

Validation: 17 leave-one-entire-case-out folds, plus blocks holding out all UIH, all CHF, and all Pr=1 cases. The Pr=1 block addresses overlap in Pr across forcing families; LOCO is not an independent experiment across the shared DNS campaign. No test cases enter the corresponding fit. Compare the three existing closures on identical evaluation rows. Nusselt error uses median learned closure in the existing energy-balance solver (not DNS velocity). Fixed priors are assessed in all LOCO folds; block tests use baseline only.

Default deployment rejects queries beyond same-forcing rectangular training bounds in log Pr and log Re_tau. This is not a convex-hull or calibrated out-of-distribution detector. Cross-validation explicitly permits extrapolation for evaluation. The oil Schmidt number exceeds the thermal Pr range by orders of magnitude, so there is no validated electrical prediction and no transfer to the charge solver in this stage. Neither pointwise coverage nor fitted coefficients can be treated as evidence of high-Schmidt-number validity.

Run python scripts/probabilistic_closure_study.py with archived data. The completed results are stored in results/probabilistic_closure/.

## Results — whole-case and blocked cross-validation

The branch-scoped acquisition workflow ran successfully (GitHub Actions 48839396722), committing 75 held-out case evaluations and the baseline LOCO predicted profiles in 718c465baff47c31c90dc543dea046d41884e36d. Three priors x 17 LOCO evaluations plus 11 UIH, 6 CHF and 7 Pr=1 block evaluations give 75 records; these are not 75 independent DNS experiments. Five baseline LOCO cases lie outside the same-forcing rectangular parameter bounds. The retrospective validation explicitly evaluates these points rather than accepting them for deployment.

| Method | Radial log10 RMSE | Near-wall log10 RMSE | Log-distance sampled RMSE |
|---|---:|---:|---:|
| Nominal | 0.14510 | 0.58346 | 0.32131 |
| Cubic momentum | 0.30064 | 1.07027 | 0.65736 |
| Scalar-specific | 0.33143 | 0.36794 | 0.28148 |
| Baseline GP | 0.04801 | 0.06495 | 0.05075 |

The baseline GP reduces radial error by 66.9% and near-wall error by 82.3% relative to the strongest deterministic baseline for each region. These are arithmetic averages of case-level RMSE, not pooled RMSE. The GP predicts the median Nusselt number via the existing integral model (mean absolute relative error 3.68%); no improvement over a Nusselt baseline is established here.

| Prior | Radial coverage (90% intervals) | Near-wall coverage | Mean radial interval width (log10) | Radial mean log score |
|---|---:|---:|---:|---:|
| Narrow | 0.9412 | 0.9052 | 0.2795 | 1.3563 |
| Baseline | 0.9947 | 0.9412 | 0.5051 | 0.8999 |
| Wide | 1.0000 | 1.0000 | 0.9488 | 0.3154 |

Baseline and wide priors are conservative on these cases. Narrow gives a better descriptive predictive log score but is not selected as a final calibrated model; doing so on these same validation cases would be a posteriori model selection. No IID-point confidence intervals are computed. Cross-validation among related simulations from the same DNS campaign cannot demonstrate independent external generalization.

| Held-out group | Baseline GP radial RMSE | Nominal radial RMSE | GP radial coverage | GP near-wall coverage | Nusselt MAE (%) |
|---|---:|---:|---:|---:|---:|
| UIH | 0.27802 | 0.16355 | 0.8922 | 0.8182 | 15.13 |
| CHF | 0.10761 | 0.11127 | 1.0000 | 1.0000 | 5.82 |
| Pr=1 | 0.09299 | 0.10816 | 1.0000 | 1.0000 | 5.66 |

The UIH block illustrates a genuine failure of transfer relative to the nominal closure. High coverage in other blocks is partly attributable to very broad assumed predictive intervals. The positive GP cannot model countergradient points, and the domain gate checks parameter ranges, not radial support or convex hull. In particular, its unrestricted prior reverting outside the thermal Pr range is not a justified model of electrical charge transport. To draw smooth joint functions, use the full covariance with include_nugget=False; the nugget belongs to pointwise prediction and must not be sampled as a spatially white physical diffusivity field.

The temporary workflow write permissions have been removed. Ordinary CI verifies the stored evaluation partitions, DNS source hashes, case-level scores and summaries. The full numerical study is manually reproducible using the read-only workflow and pinned dependencies. Further work should treat high-Schmidt-number transfer as a sensitivity/identifiability problem rather than an empirically validated extrapolation.
