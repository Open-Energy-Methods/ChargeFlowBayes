# Development reconciliation

Original local source commit: 31a66aa0f437d538fbacb6cb08f2511830c0ad46. Published base benchmark commit: 960871767303ce8ec99291e67bfa9a465dc6de49.

The GitHub API cannot import the binary Git bundle as Git objects. This branch transfers the original numerical source, study runners, tests and DNS reference values into new Git commits. The old bundle remains the archival source. The full-record tests explicitly skip when the large campaign files are absent.

The full-reproduction workflow is restricted to this repository's reconcile/development branch and triggered by a change to its workflow file. It regenerates the pilot, the 900 robust-design and 2,100 discrepancy campaign records, numerical audits and figures from tracked v0.2 forward tables using the historical NumPy/SciPy/Matplotlib/pytest versions.

The independently recorded reference metrics in data/reconciliation_reference.csv are transcribed from the local study JSON summaries. The gate requires all 50 scenario-strategy groups to reproduce RMSEs to within 5e-6 log10 units and both 90% coverage counts exactly. It also checks the fixed sequence, expected record counts, corrected scalar and bulk DNS metrics, and the full test suite. Original and regenerated SHA-256 digests are recorded separately. Summary agreement is not a claim of per-record identity; numerical library and platform differences may change file bytes.

The workflow uploads generated artifacts even if a gate fails. Only after successful tests and reference agreement can it commit regenerated files directly to this reconciliation branch, using a fast-forward push that refuses to proceed if the head has changed. It cannot change main or release tags. Generated records are not misrepresented as original historical commit objects.

The full historical documentation, archive-specific environment records and original Git identities remain in the local archive. No formal new version is tagged by this workflow. Full physical validation remains open; thermal scalar DNS and synthetic inference are not transformer-oil charge experiments.
