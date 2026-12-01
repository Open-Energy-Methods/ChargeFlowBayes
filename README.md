# ChargeFlowBayes — v0.1.0 research prototype

Bayesian inference and sequential experimental design for a reduced-order model of dielectric-liquid flow electrification. Motivated by KTH vacancy PA-2026-3646. Independent AI-assisted methodological demonstration; synthetic observations, not experimental validation. Not affiliated with KTH or Hitachi Energy.

## Reproduce

Python 3.10+; from repository root:

```sh
python -m pip install -r requirements.txt
python -m pytest -q
OPENBLAS_NUM_THREADS=1 python run.py
python audit_grid.py
```

On Windows PowerShell, set `$env:OPENBLAS_NUM_THREADS="1"` separately. Outputs: `results/summary.json`, `results/trials.json`, `results/grid_audit.json`. Source register: `docs/LITERATURE_AUDIT.md`.

## Model and experiment

- Synthetic pipe diameter 80 mm, U=1.5–6 m/s, five lengths 0.5–30 m. Oil 1 viscosity, permittivity and conductivity from Zdanowski Table 1; synthetic Re 5,455–21,818 and relaxation time 159.666 s. The axial closure does not resolve turbulence and is not the Abedian–Sonin model.
- Wall equilibrium charge and exchange velocity are two positive unknowns, with uniform discrete priors on log10(qw) in [-8.5,-6.5] and log10(k0) in [-4.3,-2.3]. Priors are synthetic and not empirically justified. 41 × 41 grid. k=k0(U/3)^0.8. Observations are outlet current with independent Gaussian noise, 100 pA SD, an assumed value not instrument data.
- Bayesian updates enumerate the finite grid and normalize in log space. No MCMC/NUTS, no R-hat or ESS claims. The grid is a reference implementation suitable for a later continuous inference comparison.
- EIG is discretized mutual information H(Y)-E[H(Y|theta)] computed with exact Gaussian bin probabilities (including both tails); bins are 0.5 noise SD wide. All strategies update using the continuous Gaussian likelihood. Five distinct measurements per strategy, drawn from the same 25 candidates. Fixed baseline is a predefined space-spanning sequence; random is without replacement. Truth and candidate noise are paired across methods and 60 seeds. The baselines are not optimized offline designs.
- Misspecification stress test generates synthetic truth with exponent 0.3 instead of 0.8. This is a closure-parameter discrepancy, not an independent high-fidelity simulation. Randomized marginal posterior PIT checks use the discrete prior and exact mass for ties. KS p-values are exploratory, not proof of calibration. No coverage certification.

## Numerical results and gates

See `results/summary.json` for exact values, per-seed results and paired bootstrap intervals. At 100 pA, adaptive design has mean entropy reduction 1.938 nats compared with 1.555 fixed and 1.178 random. Matched-case mean log10-parameter RMSE is 0.398 vs 0.399 fixed and 0.427 random; mean *squared* RMSE is slightly worse than fixed (0.220 vs 0.217). More information does not guarantee better point estimates in a finite ensemble. Misspecification produces different calibration behavior, with a low fixed-design PIT p-value for wall charge. Adaptive PIT tests do not reject at 5% in this noisy scenario, which is not evidence that the closure is correct.

The initial 10 pA exploratory run exposed insufficient grid resolution for off-grid truths. The main demonstrator uses 100 pA to reduce this numerical issue, not as a claimed instrument accuracy; both noise levels are retained in the grid audit. Results across the noise levels should not be pooled. More comprehensive grid convergence and independent EIG checking remain necessary.

| Gate | State |
|---|---|
| G0 literature/equations | PARTIAL: text provenance and dimensions audited; original PDF visual equation audit pending |
| G1 analytical limits / numerics | PARTIAL: unit tests, axial ODE and resting weak-charge limit pass; broader closure and convergence pending |
| G2 published turbulent benchmark | NOT PASSED: resting-layer scalar only, discrepancy 0.547%; no turbulent reproduction |
| G3 Bayesian calibration | PARTIAL: finite-grid matched synthetic PIT, no continuous NUTS/SBC |
| G4 identifiability/model discrepancy | PARTIAL: two-parameter stress test; posterior ridge and structural identifiability investigation pending |
| G5 experimental design | PARTIAL: equal-budget synthetic comparisons, positive paired entropy result; more baselines and independent estimator needed |

## Next

Acquire original typeset papers and extract published turbulent case with uncertainties. Implement radial turbulent transport with explicit electric-potential and wall conditions; compare rival closures. Add continuous NUTS (four chains, convergence diagnostics) against grid reference, prior sensitivity, predictive checks and higher-replicate calibration. Compare EIG with optimized nonadaptive and space-filling baselines, and eventually use wall-current measurements for model discrimination. No physical performance or safety claims until benchmark evidence exists.

AI-assisted code and analysis; human review and independent scientific verification are required before application or publication claims.
