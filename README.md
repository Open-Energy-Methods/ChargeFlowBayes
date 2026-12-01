# ChargeFlowBayes

**Bayesian inference and sequential experimental design for flow electrification of dielectric liquids in turbulent pipe flow.**

When a low-conductivity liquid such as transformer oil flows past a wall, the
diffuse part of the electrical double layer is carried into the flow and a
streaming current appears. The physical parameters that control it (the wall
charge density, the ion diffusivity, the near-wall turbulent mixing) are hard to
measure directly. This repository asks two questions about that inverse problem:

1. How well can those parameters be recovered from a few noisy streaming-current
   measurements, and which combinations are not identifiable?
2. Which measurement should be made next, and does choosing it by expected
   information gain beat fixed or random test plans with the same budget?

It is a research prototype. **All observations are synthetic**; nothing here is
validated against experiments, and no transformer design or safety conclusion
should be drawn from it. Not affiliated with KTH or Hitachi Energy.

> I specified the research questions, the model structure and the verification
> gates, and checked the results; implementation was AI-assisted. Version 0.1 is
> kept unchanged in the history for provenance and was re-audited before v0.2 was
> built on it.

## Status (v0.2.0)

| Gate | Requirement | Status |
|---|---|---|
| G0 | Literature provenance and equation audit | **Partial.** Governing equation, closure form and every property value checked against the full texts of Calero et al. (2022, 2024) and Zdanowski (2020). Abedian & Sonin (1982) and Cabaleiro et al. (2019) not yet audited. See [`docs/LITERATURE_AUDIT.md`](docs/LITERATURE_AUDIT.md) |
| G1 | Exact solutions, conservation, convergence | **Passed.** 38 tests; see [Verification](#1-verification-g1) |
| G2 | Reproduce a published turbulent electrification benchmark | **Not passed.** Only textbook checks of the mean flow and of wall mass transfer. No published streaming-current curve reproduced yet |
| G3 | Calibrated inference (simulation-based calibration) | **Passed for the matched model** |
| G4 | Identifiability and model misspecification | **Done; one negative result.** Near-wall closure error makes posteriors confidently wrong; a χ² misfit test flags it in about half of 5-run data sets |
| G5 | Experimental design vs equal-budget baselines | **Done.** Adaptive design wins clearly for the matched model and is the most confidently wrong under closure error; see [Design](#5-sequential-experimental-design-g5) |

## Model

Mean-field charge balance for fully developed turbulent pipe flow (Calero et al.
2022, eq. 12, with the turbulent flux in the gradient-diffusion form of Calero et
al. 2024, eq. 10-11):

    U(r) ∂ρ/∂x = (1/r) ∂/∂r [ r (D + ν_t/Sc_t) ∂ρ/∂r ] − ρ/τ,      τ = ε/σ

* **Mean flow:** Nikuradse mixing length with van Driest damping (A⁺ = 26).
* **Charge eddy diffusivity:** ν_t/Sc_t with Sc_t = 1.
* **Boundary and inlet conditions:** constant wall charge ρ_w (as in Calero et al. 2024), symmetry on the axis, uncharged inlet.
* **Output:** streaming current I = 2π∫Uρr dr. Because the problem is linear, I = ρ_w·G(U, L; D).
* **Numerics:** finite volumes on a wall-clustered radial grid (first node at 1 % of the Debye length), with implicit marching along the pipe.
* **Case:** fresh mineral oil from Zdanowski (2020), Table 1 (ε_r 2.20, σ 1.22×10⁻¹³ S/m, ν 2.2×10⁻⁵ m²/s, τ = 159.7 s).
* **Ion diffusivity:** not reported by Zdanowski. Its nominal value comes from Stokes–Einstein with a 4 nm ion, the procedure of Calero et al. (2024), giving D = 5.6×10⁻¹² m²/s and Sc ≈ 3.9×10⁶. D is one of the two unknowns.
* **Synthetic test space:** the v0.1 space, an 80 mm pipe with U = 1.5–6 m/s (Re 5,455–21,818) and L = 0.5–30 m, i.e. 25 candidate runs.
* **Noise:** a declared assumption of 5 % relative plus 1 pA absolute.
* **Unknowns and priors:** log₁₀ρ_w ∈ [−6, −3] C/m³; log₁₀D over Stokes–Einstein ion diameters 0.5–20 nm. Both priors are uniform.
* **Inference:** an exact grid posterior, 121 × 81 cells. Against a 241 × 161 grid, posterior means shift by at most 2.2×10⁻⁴ decades and standard deviations by at most 0.04 %.
* **Information gain:** nested Monte Carlo with the exact grid marginal.

## Results

All numbers below are produced by the scripts in [`scripts/`](scripts) and stored in [`results/v02/`](results/v02).

### 1. Verification (G1)

![verification](results/v02/figures/verification.png)

| Check | Result |
|---|---|
| Published property values reproduced | Benzene D = 1.798×10⁻¹⁰ (published 1.8×10⁻¹⁰), λ_D = 5.735×10⁻⁵ m (5.73×10⁻⁵), σ = 1.099×10⁻¹² S/m (1.1×10⁻¹²), λ_D = 2.025×10⁻⁴ m (2.02×10⁻⁴); all within 0.3 % |
| Exact solution, constant diffusivity (ρ = I₀(r/ℓ)/I₀(R/ℓ)) | observed order 2.01 (R/ℓ = 5) and 1.99 (R/ℓ = 50) |
| Discrete charge conservation | wall flux = Σ volume sinks to 1.3×10⁻¹¹ |
| Independent quadrature of the sink | 0.13 % |
| Long pipe recovers the fully developed state | 2×10⁻⁸ |
| Axial step, radial grid, spline table errors in log G | 1.3×10⁻³, 1.2×10⁻⁴, 5×10⁻⁷ (all far below the 0.05 noise) |
| Friction factor vs Prandtl smooth-pipe law | +8.3 % at Re 5,455; within 3.8 % for Re 10⁴–10⁵ |
| Wall mass transfer vs Chilton–Colburn, inside its stated range (Sc ≤ 3000) | k_model/k_CC = 0.82–1.25 |

The last row is the important caveat. Mineral oil has Sc ≈ 4×10⁶, more than three
orders of magnitude beyond any wall-transfer correlation, so the near-wall closure
is an extrapolation there. Section 4 tests what that does to inference.

### 2. Model hierarchy: what the v0.1 surrogate misses

The v0.1 model treated the cross-section as plug flow with one bulk charge and an
assumed exchange velocity k = k₀(U/3)^0.8, with a prior k₀ ∈ [5×10⁻⁵, 5×10⁻³] m/s.

* **Prior range:** the turbulent model gives the exchange velocity directly, k = 0.9–21×10⁻⁷ m/s over the prior range of D and U. That is 1.4–4.8 orders of magnitude below the v0.1 range.
* **Structural error:** even with k taken from the physics, the plug-flow current differs from the radial solution by factors of 0.17–1.30 (figure). The reason is that much of the mean charge sits in the slow near-wall layer. In the fully developed limit, the full/reduced ratio equals the ratio of axis to mean charge, to within 0.01 (absolute).

![hierarchy](results/v02/figures/model_hierarchy.png)

### 3. Identifiability (G4)

Because the noise is mostly relative, each run measures roughly log₁₀ρ_w + s·log₁₀D,
where the sensitivity s, averaged over the prior range of D, is 0.70 to 0.96 across
the 25 runs. Posterior
correlations between the two unknowns are −0.996 to −0.998 (medians) for every
design family. What separates them is the pipe-length dependence, because charge
development along the pipe is slow and depends on D:

| Runs used (200 synthetic truths each) | RMSE log₁₀ρ_w | RMSE log₁₀D | 90 % coverage |
|---|---|---|---|
| Prior only | 0.87 | 0.46 | — |
| 10 short pipes (L ≤ 2 m) | 0.287 | 0.380 | 0.900 / 0.920 |
| 5 runs at L = 5 m | 0.243 | 0.321 | 0.925 / 0.920 |
| 10 long pipes (L ≥ 12 m) | 0.169 | 0.212 | 0.890 / 0.900 |
| all 25 runs | 0.155 | 0.196 | 0.915 / 0.905 |

Short pipes barely learn D (RMSE 0.38 against a prior spread of 0.46); long pipes do.

![identifiability](results/v02/figures/identifiability.png)

### 4. Calibration and misspecification (G3, G4)

* **Matched model (G3)**, fixed 5-run plan, 400 off-grid truths:
  * 90 % intervals cover 91.5 % for both parameters.
  * KS p = 0.048 for ρ_w and 0.50 for D.
  * Three further independent batches of 400 give p = 0.08–0.59 and coverage 89.5–92.8 %. Pooled, those 1,200 give p = 0.48 and 0.45 and coverage 91.0 % and 91.6 %. The 0.048 is consistent with chance.
* **Turbulent Schmidt number wrong** (truth Sc_t = 0.7, inference assumes 1): mild under-coverage, 85 % and 83.5 %.
* **Near-wall closure wrong** (truth has ν_t ∝ y³ at the wall, inference assumes van Driest's y⁴):
  * Coverage collapses to 34.5 % and 55.5 %.
  * Bias is +0.38 decades in both parameters.
  * The posteriors are, if anything, narrower: the entropy reduction is 4.98 nats against 3.91 for the matched model, so the posterior width gives no warning.
  * The goodness of fit does give one. A best-fit χ² test at a 5 % false-alarm rate (1,000 data sets per case) flags the closure error in 49 % of data sets from the fixed 5-run plan, 45 % from the 10 long pipes and 70 % with all 25 runs.
  * The Sc_t error stays at the false-alarm level (5–7 %), so the data cannot reveal it.

![sbc](results/v02/figures/sbc.png)

### 5. Sequential experimental design (G5)

Each trial draws a truth from the prior and spends a budget of five runs, chosen
without repeats from the 25 candidates. The three strategies see the same truth and
the same noise draw for each candidate run (common random numbers), so the
comparison is paired:

* **Adaptive (EIG):** before each run, take the candidate with the largest expected information gain under the current posterior (nested Monte Carlo, M = 1000; against M = 8000 the largest difference is 0.037 nats and the best run is the same).
* **Fixed:** the v0.1 plan, (U, L) = (1.5 m/s, 0.5 m), (6.0, 30), (2.5, 5), (4.5, 5), (3.5, 5).
* **Random:** five distinct candidates in random order.

There are 60 trials per scenario. Intervals in brackets are 95 % paired-bootstrap
intervals (4,000 resamples).

**Matched model**

| Strategy | Entropy reduction (nats) | RMSE log₁₀ρ_w | RMSE log₁₀D | 90 % coverage (ρ_w / D) |
|---|---|---|---|---|
| Adaptive (EIG) | **4.92** | **0.164** | **0.202** | 0.883 / 0.883 |
| Fixed | 3.96 | 0.242 | 0.311 | 0.900 / 0.883 |
| Random | 3.99 | 0.235 | 0.283 | 0.867 / 0.900 |

* **Information:** adaptive gains 0.96 nats over fixed [0.84, 1.08] and 0.93 over random [0.80, 1.07], and is ahead of each in 59 of 60 trials.
* **Error:** it lowers the mean squared error of log₁₀ρ_w by 0.032 [0.012, 0.053] and of log₁₀D by 0.056 [0.023, 0.092] against fixed, and by 0.029 [0.010, 0.047] and 0.039 [0.012, 0.068] against random.
* **Budget:** five adaptive runs come close to all 25 runs together (RMSE 0.155 / 0.196, section 3).
* **Calibration:** coverage stays near 90 % for all three strategies; with 60 trials one standard error is about 4 percentage points.
* **What it picks:** the first run is always (6.0 m/s, 30 m), and the second is usually (1.5 m/s, 30 m), in 46 of 60 trials. Of the 300 adaptive runs, 197 are at L = 30 m and 59 at 12 m. The most common plan (14 of 60) is all five velocities at 30 m. This matches section 3: long pipes at contrasting velocities are what separate ρ_w from D.

**Misspecified truth** (near-wall ν_t ∝ y³; inference assumes y⁴)

| Strategy | Entropy reduction (nats) | RMSE log₁₀ρ_w | RMSE log₁₀D | 90 % coverage (ρ_w / D) |
|---|---|---|---|---|
| Adaptive (EIG) | 6.45 | **0.333** | 0.781 | 0.150 / 0.133 |
| Fixed | 5.20 | 0.499 | **0.610** | 0.267 / 0.467 |
| Random | 5.57 | 0.404 | 0.680 | 0.250 / 0.317 |

* **Wall charge:** adaptive is still the most accurate, with squared error 0.137 [0.080, 0.199] lower than fixed and 0.052 [0.022, 0.090] lower than random.
* **Ion diffusivity:** adaptive is the least accurate, with squared error 0.238 [0.161, 0.322] higher than fixed and 0.148 [0.082, 0.224] higher than random. It beats fixed on D in only 8 of 60 trials.
* **Confidence:** it also reports the narrowest posteriors and the lowest coverage (15 % and 13 %). Under this closure error, adaptive design makes the inference more confident and, for D, more wrong.
* **Detection:** the same runs make the error easier to see. A best-fit χ² misfit test at a 5 % false-alarm rate ([`scripts/misfit_check.py`](scripts/misfit_check.py)) flags the adaptive data sets in 49 of 60 misspecified trials (82 %). For comparison it flags 49 % of fixed-plan data sets and 70 % with all 25 runs, and 3 of 60 adaptive data sets under the matched model, which is the nominal 5 %.
* **Interpretation (a hypothesis, to be tested):** the adaptive plan concentrates on long pipes. Their information on D comes through the development of charge along the pipe, which is set by near-wall transfer, and near-wall transfer is exactly what the wrong closure changes. That would explain both the larger bias in D and the higher detection rate.

The practical reading: pair adaptive design with a goodness-of-fit check. The
natural next step is to carry the closure uncertainty in the model itself, for
example as a third unknown that spans the y³ to y⁴ near-wall behaviour.

![design](results/v02/figures/design.png)

## Limitations

* Synthetic data only; the noise model and priors are declared assumptions.
* The near-wall eddy diffusivity at Sc ~ 10⁶ is unconstrained by any correlation, and section 4 shows this is the dominant model-form risk.
* The ion diffusivity rests on Stokes–Einstein with an assumed ion size.
* Constant wall charge: no wall physicochemistry (for example corrosion-type double-layer kinetics).
* The space-charge field is kept only through the relaxation term; there is no Lorentz force in the momentum balance.
* The mixing-length closure is 8 % high in friction factor at the lowest Reynolds number.
* An 80 mm pipe at 1.5–6 m/s is a synthetic test space, not a transformer duct; many transformer ducts are laminar.
* The misfit test is a best-fit χ² on the posterior grid. For adaptive plans, its reference distribution treats the chosen plan as fixed; the observed false-alarm rate under the matched model (3 of 60) is consistent with the nominal 5 %.
* The design study uses 60 paired trials per scenario and a greedy one-step-ahead policy.
* The published turbulent benchmark (G2) is still open.

## Reproduce

Python 3.11+.

```sh
python -m pip install -r requirements.txt
python -m pytest -q                              # 38 tests, ~5 s
python scripts/build_forward_tables.py           # ~40 s, forward tables + error checks
python scripts/run_v02_verification.py           # ~1 min, results/v02/verification.json
python scripts/run_v02_study.py                  # ~45 min (or --quick), results/v02/study.json
python scripts/sbc_repeat.py                     # ~2 min, results/v02/sbc_repeat.json
python scripts/misfit_check.py                   # ~10 s, results/v02/misfit_check.json
python scripts/make_figures.py
```

Version 0.1 is still runnable (`python run.py`, `python audit_grid.py`) and its results are kept in `results/`.

## Repository layout

```
chargeflow/
  properties.py   published property sets and derived electrical scales
  hydro.py        mixing-length turbulent pipe flow
  transport.py    radial charge transport, fully developed and marched
  bayes.py        grid posterior and expected information gain (v0.2)
  physics.py      v0.1 axial surrogate and resting-layer check
  inference.py    v0.1 finite-grid inference and binned EIG
scripts/          v0.2 tables, verification, study, figures
tests/            v0.1 tests and v0.2 physics and inference tests
results/          v0.1 outputs; results/v02/ for v0.2
docs/LITERATURE_AUDIT.md
```

## Audit of v0.1 (summary)

* **Reproducibility:** v0.1 reproduces exactly, including its tests and committed results.
* **Information-gain estimator:** its binned estimator agrees with an independent nested Monte Carlo estimate to within 0.011 nats.
* **Calibration:** its posteriors stay calibrated for off-grid truths.
* **Noise:** its change of the assumed noise from 10 to 100 pA was not needed. At 10 pA the entropy reduction is grid-dependent (3.86 nats on 41×41 against 4.11 converged), and a finer grid fixes that.
* **Physics:** its exchange-velocity prior and plug-flow structure are physically inconsistent with turbulent wall transfer at this Schmidt number (section 2). Fixing that is what v0.2 does.

## References

* Calero, M., Grosshans, H., Papalexandris, M.V. (2022). A computational framework for electrification of liquid flows. *J. Loss Prev. Process Ind.* 74, 104637. [Open access](https://research.dial.uclouvain.be/bitstreams/03e5312e-d93a-4cf6-85db-8cbecde14e52/download)
* Calero, M., Grosshans, H., Papalexandris, M.V. (2023). Electrification in turbulent channel flows of liquid dielectrics. *Phys. Fluids* 35, 045119. https://doi.org/10.1063/5.0138425
* Calero, M., Grosshans, H., Papalexandris, M.V. (2024). Large eddy simulations of flow electrification of liquid dielectrics. *15th ISHPMIE*, Naples. [Open access](https://research.dial.uclouvain.be/bitstreams/b331474f-9749-4721-987d-2c130e37907e/download)
* Zdanowski, M. (2020). Streaming electrification phenomenon of electrical insulating oils for power transformers. *Energies* 13, 3225. https://doi.org/10.3390/en13123225
* Abedian, B., Sonin, A.A. (1982). Theory for electric charging in turbulent pipe flow. *J. Fluid Mech.* 120, 199–217 (context; not yet audited).
* Cabaleiro, J.M., Paillat, T., Artana, G., Touchard, G. (2019). Flow electrification in turbulent flows of liquids: comparison of two models for one specific case. *IEEE Trans. Ind. Appl.* 55, 5235–5238 (intended G2 benchmark; not yet audited).
* Talts, S., Betancourt, M., Simpson, D., Vehtari, A., Gelman, A. (2018). Validating Bayesian inference algorithms with simulation-based calibration. arXiv:1804.06788.

## Licence

BSD 3-Clause. Cite via [`CITATION.cff`](CITATION.cff).

### Follow-up: independent theoretical benchmark (development branch)

See [benchmark notes](docs/BENCHMARK.md) and [computed results](results/benchmark/cabaleiro.json). A separate nonlinear diffuse-layer solver approximately reproduces key profile features of the Cabaleiro et al. (2018/2019) Re=4000 theoretical example. The exact current curves, original Abedian–Sonin analytic solution, and experimental validation remain open. The v0.2 linear forward model and inference results are unchanged.
