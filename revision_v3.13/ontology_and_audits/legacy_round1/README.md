# Archived Round-1 Local Audits (`legacy_round1/`)

These five files are preserved strictly for historical provenance from the earlier Round-1 revision:

- `audit_local_all.py`
- `me_coverage_audit.json`
- `span_length_audit.json`
- `mde_tost_audit.json`
- `geometry_ci_audit.json`

## Important Scope Warning

These archived Round-1 artifacts reflect:

1. The **legacy uncalibrated 10-seed suite** (`resubmission_2026/results/all_runs.json`, $n = 10$, $w_{\text{null}} = 0.1$, $\rho = 5$, $L_{\max} = 10$, $\text{max\_length} = 160$, 5 epochs, capped 300-sentence test pools).
2. The **legacy contaminated `18,400 / 2,300 / 2,300` CMeEE-V2 medical split** (which inadvertently pooled 3,000 unlabeled official hidden-test records).

They are **NOT** the source of Tables II, IV, VI, VII, S6b, S8, S9, S11, or S11b in the preregistered `v3.13` manuscript.

For the exact `v3.13` numbers matching all published tables (clean gold-only `15,000 / 2,500 / 2,500` medical split, calibrated $n = 24 / 12$ multi-seed runs, and `results_1392_runs/`), use the four clean audit JSONs and `audit_v313.py` in the parent directory (`revision_v3.13/ontology_and_audits/`).
