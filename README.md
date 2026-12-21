# ChargeFlowBayes

**Bayesian calibration and sequential experimental design for turbulent liquid flow electrification**

Python · BSD-3-Clause · Research prototype

ChargeFlowBayes investigates how reliably wall-charge density and ionic diffusivity can be inferred from sparse streaming-current measurements, how to select informative experiments, and how incorrect turbulence closures can lead to overconfident predictions. The motivating application is electrical insulating liquids in power transformers.

**Scope:** Synthetic inference observations; partial published theoretical comparisons and external DNS bulk-flow / passive-scalar integral benchmarks. No experimental charge-current validation. This is independent, AI-assisted research software, not an official KTH or Hitachi Energy project.

## Main findings

The consolidated studies contain **3,360 strategy evaluations across 600 paired synthetic truth cases**. GitHub Actions regenerated 3,000 previously unpublished campaign records and passed all 50 historical summary comparisons and 68 tests (see [reproduction run](https://github.com/Open-Energy-Methods/ChargeFlowBayes/actions/runs/48823025523)). Two of the four checked result files were byte-identical to their archived counterparts; the other two passed numerical agreement checks. See [results audit](results/release/audit.json), [reconciliation report](results/release/reconciliation.json) and [reference metrics](data/reconciliation_reference.csv).

| Question | Historical reference result |
|---|---|
| Can adaptive measurements improve parameter estimates? | Five adaptive measurements reduce diffusivity RMSE from 0.311 to 0.202 log10 units versus a legacy fixed plan under the matched model. |
| What if the closure is wrong? | Adaptive single-model 90% diffusivity coverage collapses to 13.3%. |
| Does model averaging help? | In a fresh alternative-closure scenario, coverage improves from 10% to 90%; excluded Schmidt-number error remains undercovered. |
| Does adaptivity beat a strong baseline? | No statistically established parameter-error advantage over a greedy optimized fixed design. |
| Does discrepancy-aware inference help? | Structured-bias coverage improves from 31.7% to 61.7%; additional-scatter coverage improves from 56.7% to 78.3%. Neither establishes general robustness. |
| How credible is the mixing closure? | Corrected bulk-DNS mean friction-factor error 2.11%; scalar-specific closure gives 4.02% mean Nusselt error across six CHF cases. Large high-Schmidt-number extrapolation remains unvalidated. |

### Results at a glance

![Model-form uncertainty and interval coverage](results/release/figures/robust_coverage.png)

![Discrepancy-aware inference and interval coverage](results/release/figures/discrepancy_coverage.png)

[Single-closure coverage](results/release/figures/v02_coverage.png) · [Held-out predictive log score](results/release/figures/predictive_logscore.png) · [Bulk DNS friction factor](results/release/figures/dns_friction.png)

[Scalar Nusselt comparison](results/scalar_closure/nusselt.png) · [Charge-current extrapolation sensitivity](results/scalar_closure/charge_sensitivity.png)

### Radial DNS closure benchmark

The new [radial DNS study](docs/RADIAL_DNS.md) reconstructs signed apparent scalar diffusivity from 17 published pipe-flow profiles (3,705 radial rows; 3,308 scored). The nominal closure has the lowest descriptive pointwise log-RMSE in all 17 cases, despite near-wall slopes of 3.035–3.328 in the source data. The cubic momentum and scalar-specific closures have the correct cubic limiting exponent but higher overall radial errors. This is a distinction between global profile agreement and near-wall physics, not a validation of high-Schmidt-number electrical transport.

![Radial turbulent diffusivity comparison](results/dns_profiles/radial_closures.png)

[Case-by-case results](results/dns_profiles/summary.json) · [Closure error plot](results/dns_profiles/closure_error.png) · [Raw source provenance](data/dns/README_profiles.md)

### Probabilistic radial closure learning

A physics-constrained Gaussian process learns a log-diffusivity correction to the cubic scalar baseline. In 17 leave-one-entire-case-out folds, the baseline GP reduces mean radial log10 RMSE from 0.1451 (nominal closure) to 0.0480 and near-wall RMSE from 0.3679 (scalar-specific cubic) to 0.0649. The baseline prior gives 99.5% mean radial coverage for nominal 90% pointwise intervals; a narrower sensitivity prior gives 94.1%. This is descriptive cross-validation of correlated profiles, not independent experimental calibration.

![Held-out DNS profiles and GP uncertainty](results/probabilistic_closure/heldout_profiles.png)

Blocked validation is less favourable: withholding every UIH case increases GP radial RMSE to 0.2780 versus 0.1635 for the nominal closure, with 81.8% near-wall coverage. High-Schmidt-number queries outside training parameter bounds are rejected by default. No electrical prediction is claimed.

[Methods and limitations](docs/PROBABILISTIC_CLOSURE.md) · [75 held-out evaluations](results/probabilistic_closure/study.json) · [Coverage by case](results/probabilistic_closure/coverage.png)

### Conditional high-Schmidt-number transfer

The thermal-to-oil [transfer sensitivity study](docs/HIGH_SCHMIDT.md) uses 64 coherent reference GP draws under four explicit transfer hypotheses (256 matched scenario-draw records, 3,072 current predictions). At 3 m/s and 30 m, the suppression and amplification hypotheses give median current per unit wall charge of 1.525e-6 and 5.787e-6 m³/s. The uncertain-transfer scenario gives a conditional 5th–95th percentile range of 0.762e-6–4.437e-6 m³/s. These are assumption-dependent sensitivity results, not calibrated oil intervals. The GP is not evaluated at the oil Schmidt number.

![Conditional streaming-current sensitivity](results/high_schmidt/current.png)

The local three-column log-current Jacobian has condition number 75.4 in the chosen coordinates, and the molecular diffusivity and uniform turbulent-closure-amplitude columns have cosine similarity 0.979. This motivates joint inference with closure uncertainty rather than fitting ionic diffusivity under a fixed closure. [Results and diagnostics](results/high_schmidt/study.json) · [Crossover figure](results/high_schmidt/crossover.png).

### Joint Bayesian inversion with uncertain closures

The [joint inverse study](docs/JOINT_INVERSE.md) compares four inference methods on 180 synthetic truths (720 matched evaluations), with 16 reference closure functions and five weighted transfer-coefficient nodes. For fresh transfer truths, joint marginalization improves ionic diffusivity coverage from 51.7% (fixed transfer) to 91.7%, and reduces log10 RMSE from 0.4381 to 0.3518. The joint model still undercovers continuous transfer beta (70%), and the correctly specified nominal closure outperforms it on excluded quartic truth. These are conditional synthetic results, not experimental calibration.

![Joint inverse model comparison](results/joint_inverse/inverse_comparison.png)

[Campaign records and numerical audits](results/joint_inverse/study.json) · [Forward tables](results/joint_inverse/forward.npz)

### Parameter-targeted experimental design

The [targeted-design pilot](docs/TARGETED_DESIGN.md) compares joint, physical-parameter and diffusivity-only information gain against separately trained fixed plans and the historical fixed plan. Across 90 synthetic truths (630 paired strategy evaluations), none of the 18 adaptive-versus-fixed diffusivity MSE bootstrap intervals excludes zero. The lowest descriptive D RMSE depends on the truth scenario; there is no established adaptive superiority or equivalence. Acquisition decisions are resolution-sensitive in a history-dependent manner. A seven-history combined refinement changes 2/7 joint and 2/7 physical choices, with no D-choice changes; the earlier four-history one-factor audit did find D-choice changes. Full policy convergence remains open.

![Parameter-targeted design comparison](results/targeted_design/comparison.png)

[Campaign results](results/targeted_design/study.json) · [Expanded forward table](results/targeted_design/forward.npz) · [Combined refinement audit](results/targeted_design/refinement_audit.json)

## Physical model

The radial forward model solves the mean charge balance with axial advection, radial molecular and turbulent diffusion and electrical relaxation. A wall-clustered finite-volume scheme and implicit axial marching enforce fixed wall charge, axis symmetry and a neutral inlet.

Streaming current is the velocity-weighted radial integral of charge density. The original two-parameter inverse problem estimates wall charge and ionic diffusivity over log10 grids. The two-closure Bayesian model average and independent discrepancy-scale model extend the posterior to uncertain model identity and error magnitude. Experimental design maximizes expected information gain; the optimized nonadaptive design is a stronger comparator than the original space-filling schedule.

The new scalar-specific closure is optional and does not change the default solver. The independent nonlinear Cabaleiro comparison and the finite-length Abedian–Sonin core approximation are separate physical verification exercises; neither validates the Bayesian forward tables.

## Reproduce

Install dependencies and run the tests:

    python -m pip install -r requirements.txt
    python -m pytest -q

Fast physical and scalar checks:

    python scripts/run_v02_verification.py
    python scripts/run_cabaleiro_benchmark.py
    python scripts/audit_source_profiles.py
    python scripts/scalar_closure_study.py
    python scripts/dns_profile_study.py

Whole-case probabilistic closure cross-validation (archived thermal DNS, no network required):

    python scripts/probabilistic_closure_study.py
    python scripts/high_schmidt_study.py

Joint inverse study (rebuilds forward tables; more expensive):

    python scripts/joint_inverse_study.py

Targeted-design pilot and fixed-history numerical audit:

    python scripts/targeted_design_study.py
    python scripts/audit_targeted_design.py

Full synthetic studies and release audit (substantial computation):

    python scripts/model_aware_pilot.py
    python scripts/robust_design_study.py
    python scripts/discrepancy_study.py
    python scripts/robust_design_study.py --convergence-only
    python scripts/audit_robust_posteriors.py
    python scripts/audit_discrepancy.py
    python scripts/release_audit.py
    python scripts/release_figures.py
    python scripts/verify_reconciliation.py
    python -m pytest -q

The release audit checks 3,360 strategy records across 600 paired truth cases, including pairing, measurement uniqueness, holdout leakage and numerical summaries. The reference-agreement check additionally compares all 50 robust/discrepancy scenario-strategy RMSE and coverage summaries against the historical local records. The complete records are tracked in the repository. CI checks their presence and recomputes the stored-record audit and historical agreement gate. A fresh full reproduction can be requested via the read-only Full research reproduction workflow. For pinned dependency versions see `requirements-reproduction.txt` and [the recorded environment](results/release/reproduced_environment.json).

## Research record

- [Earlier v0.2 methods and verification](docs/V02_REPORT.md)
- [Literature audit](docs/LITERATURE_AUDIT.md)
- [Cabaleiro theoretical benchmark](docs/BENCHMARK.md)
- [Scalar closure study](docs/SCALAR_CLOSURE_STUDY.md)
- [DNS data provenance](data/dns/README.md)
- [GitHub reconciliation and reproduction protocol](docs/RECONCILIATION.md)

Key implementation modules: chargeflow/transport.py, chargeflow/bayes.py, chargeflow/model_average.py, chargeflow/binned_design.py, chargeflow/discrepancy.py, chargeflow/scalar_closure.py.

## Selective reporting pilot

[Trust audit](docs/TRUST_AUDIT.md): retrospective reporting rules applied to 720 archived inverse evaluations. The width-plus-PIT rule reports only 18–21 of 60 cases per joint-model scenario; conditional accuracy improves at the cost of substantial abstention. The PIT uses an additional reserved current measurement. No calibrated decision rule is claimed. [Road to v0.5.0](docs/V05_ROADMAP.md).

## Limitations and future work

The reduced-order charge equation uses a prescribed wall charge, constant electrical conductivity and an eddy-diffusivity approximation. Full turbulent current-curve reproduction and experimental validation are outstanding. Scalar DNS is thermal, not electrical; the reference Prandtl numbers stop at 16, far below the synthetic oil Schmidt number of about 3.93 million. Correlated structural discrepancy in charge observations, physically validated high-Schmidt-number transfer, higher-resolution joint closure quadrature, converged parameter-targeted and cost-aware design, and abstention policies remain future work.

Finite-grid inference is used; no NUTS or HMC implementation is claimed. Numerical refinement of selected design histories is not a full adaptive-policy convergence guarantee. Negative results, including the absence of general adaptive superiority and undercoverage under model misspecification, are retained.

## References

Abedian and Sonin (1982), Theory for electric charging in turbulent pipe flow, JFM, DOI: 10.1017/S0022112082002730.

Cabaleiro et al., Flow electrification in turbulent flows of liquids, ESA 2018 and 2019 journal version: https://hal.archives-ouvertes.fr/hal-02301143.

Pirozzoli et al. (2023), Prandtl number effects on passive scalars in turbulent pipe flow, JFM 965 A7, DOI: 10.1017/jfm.2023.387.

Passive scalar DNS database: https://newton.dma.uniroma1.it/pipe_prandtl/.

Zdanowski (2020), Streaming electrification phenomenon of electrical insulating oils for power transformers, Energies 13, 3225, DOI: 10.3390/en13123225.
