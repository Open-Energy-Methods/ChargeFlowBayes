# High-Schmidt-number transfer sensitivity

The oil property model uses an assumed 4 nm ion diameter (not measured ionic diffusivity). Its Sc is millions, well outside the archived thermal DNS Pr range. The existing GP gate remains unchanged. This study does not query the GP at oil Sc.

Fit the previously specified baseline GP to all 17 thermal cases and draw 64 coherent reference log-correction curves at the UIH16 reference condition using the shared posterior plus one new reference-case discrepancy, without the white nugget. Smooth interpolation in z=y+(1-y+/(2Re_tau)) mapped to log10(1+z) preserves the cubic wall limit and centreline symmetry. Transfer the same draw to all oil velocities (wall-coordinate similarity hypothesis); reference Reynolds/forcing transfer is not independently validated. Reject queries beyond the reference radial extent. All scenarios share the same 64 draws; they are not independent experiments.

For the oil closure multiply the reference-corrected cubic law by 10^(beta log10(Sc/16) exp(-z/10)). Four explicit hypotheses: frozen beta=0; suppressed beta=-0.15; amplified beta=+0.15 (deliberate stress case); uncertain beta~N(-0.10,0.10^2). These coefficients and the 10-wall-unit localization are analyst-chosen sensitivity assumptions, not estimated from oil observations. The amplification case is not a literature prediction. Literature reports that near-wall transport coefficients can depend on molecular Sc, motivating sensitivity rather than a universal coefficient: https://doi.org/10.1103/PhysRevE.79.067302; https://www.sciencedirect.com/science/article/abs/pii/S0142727X09000290; https://lab.vanreeuwijk.net/publications/10-1016-j-ijheatfluidflow-2014-10-025.

For D_t/nu ~ a y+^3, equating molecular and turbulent terms gives delta+=(a Sc)^(-1/3). The idealized planar constant-flux resistance integrated to infinity is (2 pi/(3 sqrt(3))) Sc delta+. It is a scaling diagnostic, not the current solution: actual current includes pipe geometry, axial development and relaxation. Compare asymptotic delta with numerical crossover and the training floor. Compute current per unit prescribed wall charge for three velocities and four lengths, with the old solver defaults unchanged. Quantiles describe conditional scenario ensembles only, not coverage-guaranteed electrical credible intervals. Refine four draws per scenario at double radial and axial resolution. Assess local sensitivity using the singular values of a 12x3 log-current Jacobian (wall-charge, molecular D at fixed conductivity, uniform closure multiplier). This is an unweighted local diagnostic, not a full Bayesian identifiability analysis.

Run python scripts/high_schmidt_study.py offline. Full results are archived in results/high_schmidt/. No new electrical data, no calibration of transfer assumptions, no full coupled electrohydrodynamic validation.

## Computed results — 2026-12-11

GitHub Actions run 48845590996 executed 84 tests and completed the study. Results commit: 3cae21355091dbd26729fc4ebc686c36b60386de. At 3 m/s and 30 m:

| Scenario | Current 5th percentile | Median | 95th percentile | Median crossover y+ |
|---|---:|---:|---:|---:|
| Frozen | 2.5968 | 3.0411 | 3.6604 | 0.09009 |
| Suppressed | 1.2800 | 1.5249 | 1.8681 | 0.16326 |
| Amplified | 5.0025 | 5.7871 | 6.9069 | 0.04898 |
| Uncertain | 0.7617 | 1.9002 | 4.4368 | 0.13718 |

Current units are 1e-6 m^3/s per unit prescribed wall charge; the nominal deterministic comparison is 1.4793, the cubic momentum stress test 8.2204 and scalar-specific cubic 4.7146. The four ensembles reuse the same 64 reference samples; the 256 records and 3,072 current values are not independent simulations of physical truth. Suppression to amplification changes the median by a factor 3.795. The uncertain scenario's 95th/5th ratio is 5.825, compared to 1.410 under frozen transfer. This is sensitivity to the declared assumptions, not an uncertainty decomposition or demonstrated coverage.

Oil Sc=3,926,643.3, D=5.60275e-12 m^2/s, tau=159.666 s. Target Re_tau values: 191.681, 340.530, 616.108. At 3 m/s, 249/256 crossover locations are below the first reference training location (y+=0.2215173). The archived field reference.first_training_y actually stores the transformed z coordinate (0.2214958), not y; the runner retains that historical field for byte-level provenance. The corresponding y is obtained by the inverse transform, and the conclusion/count is unchanged. The earlier threshold 0.2 is an analyst selection threshold, not the exact first sampled location. The idealized cubic crossover estimate differs from the numerical crossover by up to 3.69%, 7.49%, 1.72%, and 16.80% respectively by scenario; the cubic law is only an asymptotic approximation. No inference about the actual oil boundary layer is possible from these assumptions alone.

Sixteen selected scenario-draws were replayed with 800 radial nodes and 800 axial steps instead of 400/400; maximum relative current change over all 192 operating-condition outputs was 0.1647%. This is combined-resolution sensitivity on a subset, not a complete discretization-error or sample-convergence analysis. Monte Carlo quantiles use 64 matched draws and their tail sampling error has not been assessed.

## Local identifiability diagnostic

At the reference median, frozen-transfer closure, the unweighted 12x3 log-current sensitivity matrix has singular values 4.39365, 0.24914, 0.05827 and condition number 75.40. The log-D and log-uniform-closure-amplitude columns have cosine 0.97914. This is a local coordinate-dependent diagnostic; rank is three but the directions are strongly aligned. It is not a Fisher information calculation with measured noise and does not establish global non-identifiability. The closure multiplier in this diagnostic applies to the whole profile, unlike the localized transfer beta; subsequent inverse studies should explicitly distinguish both. Wall charge, D, conductivity and transfer assumptions are not independently validated.

The archived data and study summaries are checked in routine CI. A selected draw per scenario is re-solved from stored reference curves and the current quantiles are recalculated. The full workflow is read-only and manually dispatched; it cannot overwrite results. Next step: construct a joint inverse problem with closure uncertainty and a held-out synthetic truth not drawn from the fitted model family, with identifiability and calibration tests.
