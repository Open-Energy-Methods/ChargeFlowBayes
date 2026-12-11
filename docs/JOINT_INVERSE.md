# Joint Bayesian inversion of wall charge, ionic diffusivity and closure uncertainty

Finite-grid Bayesian posterior for log10 wall charge and molecular D, marginalized over a shared discrete bank of coherent radial closure functions and transfer beta. The transfer model is inherited from HIGH_SCHMIDT.md and remains unvalidated. Prior physical ranges match the previous Stokes-Einstein/log-wall-charge assumptions; electrical conductivity is fixed. Six sites: five previously optimized fixed current measurements [24,4,19,23,3] and reserved predictive site 18, never used in inference. Equal synthetic noise: 1 pA absolute plus 5% relative in quadrature. Conditional on closure and parameters, noise is independent. The same closure index is shared across the full campaign (not redrawn per measurement).

Four arms: nominal quartic deterministic; fixed reference-mean transferred cubic with beta=-0.1; shape-only 16 archived reference draws at beta=-0.1; joint 16 draws x five Gauss-Hermite nodes for assumed beta ~ N(-0.1,0.1^2). Quadrature weights normalized; the discrete bank approximates the assumed distribution, not an electrical posterior. Continuous physical parameters use 121x61 cell-centred quadrature; equal-tail intervals interpolate within physical grid cells. Beta intervals are discrete. Forward table uses 13 log-D nodes, 240 radial nodes and axial steps, log-current cubic spline. Truth generated with a direct 480/480 solver, not the same interpolation.

60 independent physical truths per scenario: matched discrete bank (closure and beta sampled from inverse prior); fresh transfer (new GP reference functions and continuous beta sampled independently, same assumed population); excluded quartic nominal closure (not in joint cubic model family). All four arms receive identical measurements. Truth D and wall charge drawn continuously from declared priors. Matched-bank is a synthetic near-matched numerical check, not exact SBC because of resolution and interpolation differences. Fresh transfer tests finite-bank approximation, not physical generalization. Excluded quartic is a stress case rather than representative true oil physics. Nominal baseline has the correct closure there. Report physical parameter RMSE, marginal interval coverage and widths, posterior correlations, held-out predictive PIT and log score (density in pA), beta diagnostics for joint model, paired bootstrap MSE and score differences. Coverage percentages describe 60 independent truths within each scenario; no claims about real-world calibration.

Five off-grid interpolation and resolution checks. Replay 12 preselected cases at 181x81 physical grid and with half the reference bank. These are subset sensitivity checks, not a full closure quadrature convergence analysis. No risk-aware design or abstention yet. The code, data and numerical results are archived for offline reproduction. Run python scripts/joint_inverse_study.py offline.

## Computed results — 2026-12-11

Full study run 48850915945 completed successfully and archived the forward tables, 180 synthetic truth records and 720 matched inference evaluations in commit 39a01e3c55799685c0c43062d0762d41e3c2b65d. There are 590,480 joint states (16 curves x 5 transfer nodes x 121 x 61 physical cells). No electrical observations are involved.

| Scenario | Arm | Wall-charge RMSE | D RMSE | Wall coverage | D coverage |
|---|---|---:|---:|---:|---:|
| Matched bank | nominal | 0.2173 | 0.4622 | 71.7% | 45.0% |
| Matched bank | fixed transfer | 0.2255 | 0.4779 | 63.3% | 48.3% |
| Matched bank | shape only | 0.2197 | 0.4587 | 71.7% | 55.0% |
| Matched bank | joint | 0.1945 | 0.3587 | 91.7% | 90.0% |
| Fresh transfer | nominal | 0.2172 | 0.4424 | 61.7% | 48.3% |
| Fresh transfer | fixed transfer | 0.2224 | 0.4381 | 63.3% | 51.7% |
| Fresh transfer | shape only | 0.2136 | 0.4215 | 68.3% | 55.0% |
| Fresh transfer | joint | 0.1983 | 0.3518 | 95.0% | 91.7% |
| Excluded quartic | nominal | 0.1769 | 0.2281 | 95.0% | 93.3% |
| Excluded quartic | fixed transfer | 0.1780 | 0.2666 | 78.3% | 83.3% |
| Excluded quartic | shape only | 0.1752 | 0.2647 | 85.0% | 86.7% |
| Excluded quartic | joint | 0.1840 | 0.3100 | 85.0% | 93.3% |

RMSEs in log10 units. Coverage refers to nominal 90% marginal intervals. The paired pointwise 95% bootstrap intervals for joint minus each comparator D MSE are negative in both transfer scenarios, positive in the excluded quartic scenario. These intervals are exploratory, not multiplicity adjusted. The fresh-transfer log-score differences all include zero. Wider intervals can improve coverage without improving point estimates, as the excluded-quartic case illustrates.

Fresh-transfer mean D interval width increases from 0.5808 (fixed) to 1.0310 (joint); mean posterior wall-charge/D correlation changes from -0.9570 to -0.8451. Joint beta coverage is 100% in matched discrete-bank truths and 70% on fresh continuous truths. This contrast must not be interpreted as calibrated continuous-beta inference: five quadrature nodes and discrete quantiles are coarse, and beta is confounded with the physical parameters. Mean posterior beta SD 0.0689 versus assumed prior SD 0.1 in fresh transfer. Held-out current coverage is 85% for joint fresh transfer; predictive accuracy and parameter recovery remain different questions. No general robustness is established.

## Numerical sensitivity

Five selected off-grid direct comparisons give maximum interpolation relative error 5.363e-7 and maximum combined radial/axial refinement difference 0.001963. Twelve selected posterior replays at 181x81 show maximum mean shifts 0.0006084 and 0.0024493 log10 units for wall charge and D. Halving the reference bank yields shifts 0.006638 and 0.016266. Neither subset establishes full physical grid or closure-quadrature convergence; five beta nodes remain unrefined. Truth simulation uses finer direct numerical solves, not the table used for inference. The fresh GP truth draws are reproducible from the archived script/seed and DNS profiles, not separately stored as full curves. Results contain the actual synthetic currents and observations. Prior choices and noise are assumptions, not instrument characterization.

The temporary workflow write permissions have been removed. Ordinary CI verifies source hashes, pairing, prior weights, stored scores and selected posterior replay. The full numerical study is manually reproducible using the read-only workflow. Next: physical-parameter-targeted rather than joint-latent information gain, stronger fixed comparators, and out-of-family trust diagnostics. Expand the quadrature and design space before making any claim about adaptive superiority.
