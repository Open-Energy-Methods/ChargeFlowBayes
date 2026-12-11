# Development reconciliation

This branch imports the unpublished development work from local commit 31a66aa0f437d538fbacb6cb08f2511830c0ad46, based on the published benchmark commit 960871767303ce8ec99291e67bfa9a465dc6de49. New commit identities are expected because the GitHub API cannot receive a Git bundle. The original bundle has not been rewritten.

The scalar-closure source, Bayesian model-averaging and discrepancy kernels, accompanying tests, reference Nusselt data and main study runners have been transferred. Historical campaign records, numerical audits, release plots and the final consolidated README have not yet been imported. Do not tag this branch as v0.3.0 or present it as the complete consolidated release.

To reproduce the main studies from the tracked v0.2 forward tables, install requirements, run the unit tests, then run scripts/robust_design_study.py, scripts/discrepancy_study.py and scripts/scalar_closure_study.py in that order. The first two generate 900 and 2,100 synthetic campaign records at their default settings. They can be computationally expensive. Regenerated outputs should be compared against the historical local records before a release. The scalar study uses published thermal DNS integral quantities, not experimental charge data.

No full turbulent physical validation is claimed. The discrepancy model represents independent residuals given a shared scale, not correlated structural discrepancy.
