# Parameter-targeted experimental design (pilot)

For the discrete joint posterior over closure k (including beta), wall charge R and molecular diffusivity D, compute information about (k,R,D), (R,D), and D using the same quantized Gaussian observation channel. Group posterior-weighted channel probabilities over nuisance parameters before computing conditional entropy. The data-processing inequality implies I(D;Y) <= I(R,D;Y) <= I(k,R,D;Y). Continuous Gaussian likelihoods are used for posterior updates. Channel edges use the inherited sinh-spaced bins; information is about the quantized observation, not exact continuous EIG.

Expand forward tables from six sites to the original 25 velocity/length conditions, reserving site 18 from all designs. Compare all three adaptive objectives against separately trained greedy fixed plans for each target, plus the inherited five-measurement legacy optimized plan [24,4,19,23,3]. All measurements have equal assumed cost. Fixed plans maximize expected conditional one-step information over 24 independent prior predictive training campaigns (not a globally optimized schedule). Training and test seeds differ. All test policies see the same pre-generated noisy candidate observations but can only update on selected measurements; no repeats.

Pilot size: 30 independent synthetic physical truths each in matched design-bank, fresh transfer (new GP curves and continuous beta), and excluded nominal quartic scenarios. Direct finer forward truth uses 480 radial/axial resolution. All seven policies use a common assessment posterior (16 curves, five beta nodes, 81x41 grid), regardless of acquisition utility. Acquisition uses a cheaper 8-curve, 25x21 grid and 98 bins; compare selected decisions on four histories when individually refining bins, physical grid or bank. These coarse acquisition approximations may change decisions. This is not a full policy convergence study. Five-node transfer quadrature remains unrefined. Equal-budget comparison only, not a cost-aware or robust optimality claim. Paired bootstrap over 30 independent truth cases per scenario; exploratory pointwise intervals, not multiplicity adjusted. No electrical data or validation.

Run python scripts/targeted_design_study.py. Results archived in results/targeted_design/.

## Pilot results (2026-12-12)

GitHub Actions 48952376186 completed 630 strategy evaluations and archived them in 9b7ad1d28697f8bb816266bf196a99942b1404bb. The full 25-site table agrees with the prior six-site table to a maximum relative difference of 4.389e-5 across common sites (axial marching depends on output requests). The greedy fixed plans trained on 24 separate campaigns were joint [24,4,20,19,9], physical [24,4,20,15,23], D [24,4,1,23,5]. These are approximate greedy plans, not globally optimal schedules.

| Strategy | Matched D RMSE | Fresh D RMSE | Excluded quartic D RMSE |
|---|---:|---:|---:|
| Joint adaptive | .28192 | .33183 | .24694 |
| Joint fixed | .33095 | .35675 | .27974 |
| Physical adaptive | .28647 | .34626 | .26082 |
| Physical fixed | .31672 | .33919 | .29401 |
| D adaptive | .29462 | .32132 | .25774 |
| D fixed | .32164 | .34802 | .24044 |
| Legacy fixed | .30555 | .34417 | .27446 |

All 18 paired pointwise 95% bootstrap intervals for D MSE (adaptive minus corresponding fixed or legacy fixed) include zero. Two of the 18 wall-charge comparisons exclude zero in favour of adaptive (matched joint vs joint fixed and excluded quartic physical vs physical fixed); these are exploratory and not multiplicity adjusted. Neither adaptive superiority nor equivalence is established. D-targeted adaptive has the lowest point estimate in fresh transfer, not consistently across scenarios. In that scenario its D interval coverage is 90%, versus 86.7% joint adaptive and 86.7% legacy fixed, with 30 cases per group. These are synthetic results conditional on assumed priors/noise, not oil validation.

The original four-history decision audit changes 0/0/2 of four joint/physical/D choices when refining bins, 0/1/2 for physical grid refinement and 0/1/1 for bank refinement. Maximum D utility regret evaluated on each refined configuration is 0.01135, 0.00244 and 0.00263 nats respectively. Near-ties and score shifts both matter; changed argmax alone does not establish substantive performance degradation.

The new audit script independently checks record integrity and computes paired target-versus-joint comparisons. It also examines seven predeclared fixed histories (prior, two per scenario at seeds 5 and 20), jointly refining closure bank, physical grid and observation bins, then further doubling bins. These histories reuse the existing test cases only for numerical sensitivity, not policy training. Refined utility regret is measured against the discrete refined score, not a continuous-EIG oracle. The transfer quadrature remains at five nodes. This is not a full adaptive-policy replay. No result from this audit is used to retrospectively select the pilot winner.

## Completed combined-refinement audit

Run 48954226912 completed and archived refinement_audit.json in 8be5383967004911617ae157ecb5e5ae2e620402. Comparing base to combined 16-curve, 41x31, 386-bin configuration on seven fixed histories gives:

| Objective | Changed choices | Max refined regret (nats) | Max absolute score shift (nats) |
|---|---:|---:|---:|
| Joint | 2/7 | 0.055072 | 0.298708 |
| Physical | 2/7 | 0.009088 | 0.202858 |
| Diffusivity | 0/7 | 0 | 0.085830 |

Further bin refinement from 194 to 386 bins with bank and physical grid held constant changes 1/7 joint and 2/7 physical choices, no D choices. Maximum corresponding regrets 0.011586 and 0.009088 nats. The refined prior D-choice gap is only 0.000108 nats. This is not numerical convergence: the earlier four histories showed D-choice sensitivity, the new seven do not, and scores can change substantially even when choices agree. No whole-policy replay at refined resolution or beta-quadrature refinement was performed. No acceptable regret tolerance has been established for a real experiment.

Six additional paired target-vs-joint adaptive D-MSE comparisons show five 95% bootstrap intervals containing zero; physical-targeted minus joint on fresh transfer has mean +0.009784 and interval [+0.000994,+0.021075] log10 squared, favouring joint. Exploratory, not adjusted for multiplicity, and not a definitive policy ranking. Across 90 campaigns per adaptive arm, site 24 (6 m/s, 30 m) is chosen 90 times by each and site 4 (1.5 m/s, 30 m) is chosen 83/84/80 times. The common initial measurement backbone motivates a hybrid design, but its performance is not yet tested. Equal costs remain assumed. Routine CI checks the archived scores, grouping and comparisons; both full workflows are now read-only and manually dispatched. The next step is a converged, independently evaluated design study or a transparent cost-aware pilot, not a superiority claim.
