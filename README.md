# OntoSpan

**Testing Signed Ontology Mutual-Exclusion Constraints for Low-Resource Domain-Specific Chinese Named Entity Recognition**

*(Formerly circulated under the working title "Mind the Mutex: Dual-Layer Signed Ontology Constraints for Low-Resource Domain-Specific Chinese Named Entity Recognition.")*

**Authors:** Dongdong Guo, Jiaxuan Li ([ORCID: 0009-0005-0494-5698](https://orcid.org/0009-0005-0494-5698)), and Pengyu Wu  
**Affiliation:** College of Information Engineering, Shanxi College of Applied Science and Technology, Taiyuan 030006, China  
**Preregistration (v3.13):** Open Science Framework — [https://osf.io/v6d2p/](https://osf.io/v6d2p/) | DOI: [`10.17605/OSF.IO/V6D2P`](https://doi.org/10.17605/OSF.IO/V6D2P) (registered 6 December 2026 UTC)

---

## Overview

OntoSpan is a span-based Chinese named entity recognition (NER) benchmark and diagnostic framework for testing whether encoding mutual-exclusion (ME) relations as negative edges on a two-layer signed ontology graph improves low-resource span recognition under calibrated training. It compares explicit signed graph attention (`SignedGAT`), implicit signed-Laplacian regularization ($L_{\text{onto}}$), and their joint combination across three specialized Chinese domains:

- **Legal NER (CAIL2021):** 3 type-level ME edges + 2 attractive type edges.
- **Clinical Medical NER (clean gold-only CMeEE-V2):** 8 instance-level drug-interaction ME edges + 2 attractive type edges.
- **Traditional Chinese Medicine NER (TCMNER):** 63 instance-level pharmacopoeial ME edges ("eighteen incompatibilities" and "nineteen antagonisms", enumerated in `Online_Appendix_A_63_TCM_Pairs.pdf`) + 2 attractive type edges.

The latest release (**`revision_v3.13/`**) archives the complete preregistered **1,392-run empirical boundary study**, all frozen scripts and manifests matching the OSF registration (`10.17605/OSF.IO/V6D2P`), machine-readable ontology edge lists and coverage audits, and figure-regeneration code. Earlier revision artifacts (`resubmission_2026/`, `v16/`, `result/`) are preserved intact for historical provenance. Third-party benchmark texts are **not** redistributed.

---

## Preregistered `revision_v3.13/` Study Summary (1,392 Runs)

All 1,392 individual runs completed after the 6 December 2026 UTC OSF freeze with zero skipped jobs and zero test-set tuning.

| Stage | Scope & Backbones | Runs | Key Finding |
|---|---|---:|---|
| **Stage 1** (`runs_stage1_cmeee/`) | Cumulative calibration ladder on full clean gold-only CMeEE-V2 (`MacBERT-base`, seeds 1–3) + low-resource dev gate (disjoint seeds 201–203) + full-corpus closure | 72 | Decontaminating CMeEE-V2 and calibrating span loss ($w_{\text{null}}=1.0$), convergence, width ($L_{\max}=25$), and $1/\sqrt{d}$ bilinear scaling raises the baseline from **32.32%** (legacy contaminated/uncalibrated) to **73.21 ± 0.28%** F1, matching same-split GlobalPointer (**73.39%**) and Biaffine NER (**72.63%**). |
| **Stage 2** (`runs_stage2_macbert/`) | Calibrated 12-seed and 24-seed primary grid across Law (600 & 180), Medical (600 & 180), and TCM (600) (`hfl/chinese-macbert-base`, rev `a986e004`) | 732 | Minimum detectable effects (MDEs) drop to **0.13–0.95** F1 points. All competence-gated mutual-exclusion contrasts fall within the preregistered **±2.0 F1** TOST practical equivalence band, including the TCM anchor-mention F1 endpoint (`-0.43`, 90% CI `[-0.79, -0.06]`, TOST $p = 4.24 \times 10^{-6}$). |
| **Stage 3** (`runs_stage3_roberta/`) | Cross-encoder replication on Law (600) and Medical (600) (`hfl/chinese-roberta-wwm-ext`, rev `5c58d0b8`, seeds 1–12) | 180 | Replicates practical equivalence across legal and medical cells. The sole small gain on Medical (600) Explicit vs. None (`+0.47` F1, 95% CI `[+0.08, +0.86]`) matches the edge-removed control (`-0.01` F1, 95% CI `[-0.34, +0.32]`), reflecting generic graph-layer capacity rather than exclusion signs. |
| **Stage 4** (`runs_stage4_posctrl/`) | Deterministic `SignedGAT` operator unit check + 12-seed synthetic antipodal positive control (free and identity $W_{\text{bi}}$, dense and sparse regimes) | 408 | Production codebase yields **+10.88** F1 (Implicit) and **+9.86** F1 (Combined) (`12/12` seeds, Holm-adjusted $p = 0.0044$) whenever span geometry matches antipodal exclusion, while isolated negative edges confirm sign-flip gauge invariance (`+0.24` F1, $p_{\text{Holm}}=1.0$). |
| **Total** | **Stages 1–4** | **1,392** | Complete per-run `result.json` + `COMPLETE.json` + stage summaries archived in `revision_v3.13/results_1392_runs/`. |

Representation audits resolve the divergence between synthetic positive controls and real Chinese NER corpora: real contextual span embeddings occupy an anisotropic positive cone, instance-level concept anchors lack inter-type leverage, and isolated negative graph edges exhibit sign-flip gauge invariance.

---

## Contents of `revision_v3.13/`

```text
revision_v3.13/
├── preregistration_freeze/        # Byte-exact unpack of OSF_PreRegistration_v3.13_Freeze.zip (DOI: 10.17605/OSF.IO/V6D2P)
│   ├── PREREG_revision_v3.13.md   # Complete preregistered protocol (hypotheses H1–H4, Holm families, seeds)
│   ├── PLAN_revision_v3.13.md     # Stage 1–4 execution plan
│   ├── SHA256SUMS_24_FILES.txt    # 24 SHA-256 hashes (15 bundled code/doc files + 9 upstream data splits)
│   ├── 04_GPU_Scripts_Ready/      # 7 frozen experiment, lock-gate, and split-builder scripts + GPU runbook
│   ├── v16_core/                  # 8 frozen core model, metric, data-policy, and baseline modules
│   └── data_manifests/            # SHA-256 manifest & clean gold-only CMeEE-V2 split manifest
├── results_1392_runs/             # Complete 1,392 per-run JSON logs, stage summaries, env & UTC timestamps
│   ├── env_pip_freeze.txt         # Exact Python/CUDA package versions from execution host
│   ├── stage{1,2,3}_start_utc.txt # UTC launch timestamps post-dating OSF registration (6 Dec 2026 UTC)
│   ├── runs_stage1_cmeee/         # 72 per-run JSONs + 5 Stage 1 summary & lock-decision JSONs
│   ├── runs_stage2_macbert/       # 732 per-run JSONs + exp2_analysis.json
│   ├── runs_stage3_roberta/       # 180 per-run JSONs + exp2_analysis.json
│   └── runs_stage4_posctrl/       # 408 per-run JSONs + exp3_prod_ontospan_summary.json
├── ontology_and_audits/           # CC-BY-4.0 ontology tables, Online Appendix A, and local audit scripts/JSONs
│   ├── ontology_edges.json        # Machine-readable signed ontology edges across Law, Medical, and TCM (80 edges)
│   ├── ontology_edges.csv         # Flat CSV table of all 80 type-layer and instance-layer edges
│   ├── Online_Appendix_A_63_TCM_Pairs.tex  # LaTeX source of all 63 TCM mutual-exclusion pairs (Chinese/Pinyin/Latin)
│   ├── Online_Appendix_A_63_TCM_Pairs.pdf  # Compiled companion PDF of Online Appendix A
│   ├── audit_local_all.py         # Zero-GPU span-length, ME-coverage, MDE/TOST, and geometry audit script
│   ├── me_coverage_audit.json     # Per-domain ME edge and mention coverage audit
│   ├── span_length_audit.json     # Mention width (>10/>15/>20 chars) and max_length=160 truncation audit
│   ├── mde_tost_audit.json        # MDE and TOST equivalence margin audit
│   └── geometry_ci_audit.json     # Prototype cosine separation summary
└── figures/
    └── generate_data_figures.py   # Data-driven regeneration script for manuscript Figures 4, 5, and 6
```

---

## Verification & Reproduction

### 1. Verify Preregistration Freeze Integrity (`SHA256SUMS_24_FILES.txt`)

`SHA256SUMS_24_FILES.txt` records 24 SHA-256 digests: **15 frozen scripts/docs** bundled verbatim in `revision_v3.13/preregistration_freeze/` plus **9 third-party corpus split files** (`data/{law,medical,tcm}/{train,dev,test}.jsonl`, excluded from GitHub due to upstream licenses).

To verify all 15 bundled frozen scripts/modules immediately upon cloning:

```bash
cd revision_v3.13/preregistration_freeze
shasum -a 256 --ignore-missing -c SHA256SUMS_24_FILES.txt
# On Linux coreutils: sha256sum --ignore-missing -c SHA256SUMS_24_FILES.txt
```

Once you obtain the upstream corpora and generate the 9 JSONL splits under `revision_v3.13/preregistration_freeze/data/` (using `04_GPU_Scripts_Ready/build_cmeee_v2_gold.py` for clean gold-only CMeEE-V2 and `v16_core/build_datasets.py`), run the full 24-file check:

```bash
cd revision_v3.13/preregistration_freeze
shasum -a 256 -c SHA256SUMS_24_FILES.txt
```

### 2. Regenerate Manuscript Data Figures (Figures 4–6)

Zero GPU required; reads directly from `revision_v3.13/results_1392_runs/`:

```bash
python3 revision_v3.13/figures/generate_data_figures.py
```

Outputs `Fig4_calibration_ladder.{pdf,png}`, `Fig5_paired_forest_tost.{pdf,png}`, and `Fig6_mechanism_posctrl_geometry.{pdf,png}`. Use `ONTOSPAN_FIG_OUT_DIR=/path/to/out` to redirect outputs.

### 3. Re-Run Full Preregistered GPU/CPU Experiments

Follow [`revision_v3.13/preregistration_freeze/04_GPU_Scripts_Ready/RUN_ON_GPU_README.md`](revision_v3.13/preregistration_freeze/04_GPU_Scripts_Ready/RUN_ON_GPU_README.md) from `revision_v3.13/preregistration_freeze/` after placing the prepared benchmark splits in `./data/`.

---

## Repository Layout (Current + Archived Provenance)

```text
revision_v3.13/           # Current preregistered v3.13 release (1,392 runs, OSF freeze, ontology audits, figures)
resubmission_2026/        # Archived earlier resubmission suite (10-seed replication, diagnostics, per-run JSONs)
v16/Windows/              # Archived earlier 174-configuration Windows suite
run_code/                 # Earlier core model, training, and dataset loader modules
result/                   # Archived earlier experiment summaries and figures
LICENSE                   # MIT License (code)
LICENSE-DATA-CC-BY-4.0.txt # CC-BY-4.0 License (ontology tables, Online Appendix A, audits, run logs)
```

---

## Licensing & Third-Party Datasets

This repository uses a **dual-license structure** matching the manuscript's *Data and Code Availability* statement:

- **Source code:** Released under the **MIT License** — see [`LICENSE`](LICENSE).
- **Ontology tables, Online Appendix A, coverage/span-length audits, and per-run result logs:** Released under **Creative Commons Attribution 4.0 International (CC BY 4.0)** — see [`LICENSE-DATA-CC-BY-4.0.txt`](LICENSE-DATA-CC-BY-4.0.txt).

The three benchmark corpora are **not redistributed** here and must be obtained directly from their official distributors under their respective licenses:

1. **CAIL2021 (Legal NER, Information Extraction Track `xxcq`):** China AI Law Challenge (2021), [https://github.com/china-ai-law-challenge/CAIL2021/tree/main/xxcq](https://github.com/china-ai-law-challenge/CAIL2021/tree/main/xxcq).
2. **CMeEE-V2 via CBLUE (Clinical Medical NER):** N. Zhang et al., "CBLUE: A Chinese Biomedical Language Understanding Evaluation Benchmark," *Proc. ACL*, pp. 7888–7915, 2022, [https://github.com/CBLUEbenchmark/CBLUE](https://github.com/CBLUEbenchmark/CBLUE).
3. **TCMNER via MC-TCMNER (Traditional Chinese Medicine NER):** S. Cao and Q. Wu, "MC-TCMNER: A Multi-Modal Fusion Model Combining Contrast Learning Method for Traditional Chinese Medicine NER," *Proc. 30th Int. Conf. MultiMedia Modeling (MMM)*, LNCS, Springer, pp. 341–354, 2024, DOI: [`10.1007/978-3-031-53311-2_25`](https://doi.org/10.1007/978-3-031-53311-2_25).

---

## Citation

If you use this codebase, ontology edge tables, or preregistered evaluation logs, please cite the OSF preregistration archive and manuscript:

```bibtex
@misc{Guo2026OSF,
  author       = {Guo, Dongdong and Li, Jiaxuan and Wu, Pengyu},
  title        = {Preregistration and frozen artifact bundle for calibrated signed-ontology {Chinese} {NER} evaluation (v3.13)},
  howpublished = {Open Science Framework},
  year         = {2026},
  month        = dec,
  doi          = {10.17605/OSF.IO/V6D2P},
  note         = {Registered Dec. 6, 2026, \url{https://osf.io/v6d2p/}}
}
```
