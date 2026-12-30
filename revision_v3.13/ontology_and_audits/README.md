# Signed Ontology Resources and `v3.13` Audit Artifacts

This directory contains the standalone CC-BY-4.0 ontology tables, Online Appendix A, and the four clean `v3.13` audit JSONs backing all corpus, coverage, statistical-power, equivalence, and geometry tables in the preregistered `v3.13` manuscript (OSF DOI: [`10.17605/OSF.IO/V6D2P`](https://doi.org/10.17605/OSF.IO/V6D2P)).

## 1. Clean `v3.13` Audit JSONs and Generator

| File | Manuscript / Supplement Tables | Source Inputs |
|---|---|---|
| `me_coverage_audit.json` | Main Table II, Table III | Clean gold-only corpus splits (`SHA256SUMS_24_FILES.txt`) + frozen `v16_core/build_datasets.py`: exact sentence/empty/gold/ME-mention counts (Law `4,198/525/524`, Medical `15,000/2,500/2,500`, TCM `5,579/619/1,517`), unique anchors present (`10/14, 7/14, 8/14` Med; `31/49, 23/49, 27/49` TCM), both-endpoints-present ME pairs (`4/8, 2/8, 3/8` Med; `17/63, 6/63, 10/63` TCM; `1/3` Law), and co-occurring sentences. |
| `span_length_audit.json` | Main Tables II & IV | Clean splits + observed MacBERT tokenizer reachability from `results_1392_runs/`: `>10`, `>15`, `>20`, `>25` char truncation counts, candidate reachability at $L_{\max}=25, \text{max\_length}=256$ (`99.03% / 99.10% / 99.62%` test), and flat-BIO nesting ceilings on clean Medical test (`82.66%` outer-span-wins / `86.69%` optimal interval packing). |
| `mde_tost_audit.json` | Main Table VI, Tables S6b, S8, S9 | `results_1392_runs/runs_stage2_macbert/` & `runs_stage3_roberta/`: calibrated $n = 24 / 12$ paired contrasts, 95% & 90% $t$-CIs and bootstrap CIs, empirical $\text{MDE}_{80}$ (`0.13–0.95` F1), exact `tost_p_raw` (`<= 7.38e-6` across all 10 strict cell-gated primary contrasts; `<= 6.41e-4` across 11 per-arm sensitivity contrasts), Holm-adjusted $p$-values, H4 TCM anchor-mention TOST endpoint, Medical (180) $n=11$ Seed-8 sensitivity, 4-slice sensitivity, and adapted SGCN 5-cell paired contrasts. |
| `geometry_ci_audit.json` | Main Table VII, Tables S11, S11b | `results_1392_runs/runs_stage2_macbert/` & `runs_stage3_roberta/`: Law (600) & Law (180) prototype geometry (`raw_cos`, `effective_cos` = `GAT cos`, `scorer_cos`), reachable test span centroid cosines, directional `suspect <-> victim` ME confusions, undiluted ME-pair F1/confusion deltas, and wrong-span false-positive shares (`(FP - br_tw) / FP`). |
| `audit_v313.py` | Zero-GPU reproduction script | Regenerates all four `v3.13` audit JSONs (use `--skip-corpora` if third-party JSONL corpora are not locally installed). |

### Regeneration Commands

```bash
# Regenerate MDE/TOST and geometry audits directly from archived results_1392_runs/ (no corpora required):
python3 revision_v3.13/ontology_and_audits/audit_v313.py --skip-corpora

# Regenerate all four audits after reconstructing the clean corpus splits matching SHA256SUMS_24_FILES.txt:
python3 revision_v3.13/ontology_and_audits/audit_v313.py --data-dir /path/to/clean_data
```

## 2. Standalone Ontology Edge Tables and Online Appendix A

- `ontology_edges.json` & `ontology_edges.csv`: Machine-readable lists of all 80 injected edges across Law (3 type-level ME + 2 attractive `related-to`), Medical (8 instance-level drug–drug ME + 2 `related-to`), and TCM (63 instance-level herb ME + 2 `related-to`).
- `Online_Appendix_A_63_TCM_Pairs.tex` & `Online_Appendix_A_63_TCM_Pairs.pdf`: Complete trilingual enumeration (Chinese, Pinyin, Latin pharmaceutical name) of all 63 TCM mutual-exclusion pairs (49 expanded *eighteen incompatibilities* + 14 of 19 *nineteen antagonisms*), including Section A4 (*Source Authority & Provenance Note*, noting the 1993 Pharmacopoeia removal of rhinoceros horn, `犀角`, in pairs 58–60).

## 3. Archived Legacy Round-1 Audits (`legacy_round1/`)

The subdirectory [`legacy_round1/`](legacy_round1/README.md) preserves the earlier Round-1 local audit script (`audit_local_all.py`) and its four legacy JSONs computed on the uncalibrated 10-seed suite (`resubmission_2026/results/all_runs.json`) and contaminated `18,400`-sentence medical split. They are retained solely for provenance and are **not** used for `v3.13` manuscript tables.
