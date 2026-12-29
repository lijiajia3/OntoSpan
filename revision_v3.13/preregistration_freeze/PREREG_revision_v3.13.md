# OSF Pre-Registration Protocol (v3.13 — Final Freeze Edition)
## Testing Dual-Layer Signed Ontology Exclusion Constraints in Calibrated Low-Resource Chinese Named Entity Recognition (IEEE Access `Access-2026-53226` Revision)

- **Freeze Date**: `2026-12-05`
- **OSF Registration DOI**: `[Pending OSF Immediate Public Registration — backfill upon confirmation]`
- **Registration Status**: Frozen prior to executing ANY official target-server experiment (**Stages 1–4**).
  - *Transparency Disclosure 1 (Fresh-Seed & Disjoint Selection Isolation)*: Prior to OSF freeze, we ran (a) worst-case VRAM/speed benchmarks on the 200 longest clean `CMeEE-V2` sentences (`bs=4×2 / 8×1 / 12×1 / 16×1`, confirming `bs=8, accum=1` matches legacy `8×1`, peaks at `3.80 GB / 8 GB` VRAM, and is `19.3%` faster than `4×2`), (b) a 4-seed CPU development check of `exp3_synth_positive_control.py` on non-prospective seeds `101..104` (confirming large positive-control gains on `implicit_real` [`+14.51` to `+17.52` ME-F1, `4/4` wins] and `explicit_onto_real` [`+15.32` to `+19.01` ME-F1, `4/4` wins] vs. near-zero pure `explicit_real` [`+0.20 / -0.13` ME-F1] under `antipodal | free_Wbi`), and (c) a single-seed (`seed=42`) **baseline-only** diagnostic on `law:600` (`none_flat 83.47%`, `none_lrhead1e4 84.83%`, `none_scaled 86.19%`, `GlobalPointer 86.48%`; `centroid_cos(犯罪嫌疑人, 受害人) = +0.6281 (none_scaled) / +0.9848 (none_flat)`; `38` directional confusions → `+1.41 F1` overall / `+3.72 F1` ME-pair oracle ceiling). **Zero real-data ontology arms (`explicit / implicit / explicit_onto / removed / flipped_sign`) were run prior to OSF freeze**, all temporary diagnostic folders were deleted, **Stage 1 low-resource `dev` candidate selection uses strictly disjoint seeds `201, 202, 203`** (preventing any seed reuse into Stage 2 confirmatory paired tests), and **all prospective Stage 1–4 runs strictly exclude pre-freeze diagnostic seeds `42` and `101..104`** (note that historical legacy `v16` runs used numeric seed IDs `1..9` under the old uncalibrated recipe and old contaminated medical split, whereas `v3.13` runs entirely prospective calibrated training on reconstructed `CMeEE-V2`).
- **Timestamping Platform**: Open Science Framework (**OSF**, `https://osf.io/`, **Immediate Public** registration) — uploaded together with all frozen scripts (`04_GPU_Scripts_Ready/`), `v16_core/` modules (including `protocol.py`), and the SHA-256 manifest of `data/` (clean gold-only `CMeEE-V2` + `v16` `law` & `tcm`).
- **Authors**: Dongdong Guo, Jiaxuan Li, Pengyu Wu.
- **Hardware, Batch, Encoders & Precision Lock (C2/C3)**:
  - Single **NVIDIA GeForce RTX 4070 Laptop GPU (8 GB VRAM)**, strict IEEE-754 `fp32` (`allow_tf32=False`, `set_float32_matmul_precision("highest")`), uniform **`--batch-size 8 --accum 1`** (matching legacy `8×1`). `env_pip_freeze.txt` archived prior to Stage 1.
  - **MacBERT**: `hfl/chinese-macbert-base` pinned to commit `a986e004d2a7f2a1c2f5a3edef4e20604a974ed1` (hard error if pinned snapshot unavailable; zero silent fallback).
  - **RoBERTa**: `hfl/chinese-roberta-wwm-ext` pinned to commit `5c58d0b8ec1d9014354d691c538661bf00bfdb44`.

---

## 1. Study Motivation, Medical Data Provenance Fix & Scope
In the previous submission (`Access-2026-53226`), a 10-seed replication found no detectable F1 gain from signed mutual-exclusion (ME) ontology priors in low-resource Chinese span NER. Peer review (R1, R2, R3) and pre-freeze provenance audits identified four methodological gaps resolved here:
1. **Medical Data Provenance Fix (Pre-Freeze Audit)**: A pre-freeze audit revealed that the legacy `v16` medical split (`18,400 / 2,300 / 2,300 = 23,000`) inadvertently concatenated the **3,000 unlabeled official `CMeEE-V2_test.json` sentences** (`entities=[]` competition placeholders; `2,377` train / `309` dev / `314` test) and had 15 cross-split duplicate texts. Any predicted entity on those unlabeled sentences was falsely penalized as a false positive (FP). We retain the legacy `v16` medical split solely as a historical compatibility check for `32.9 F1` (Rung 0 legacy), and reconstruct our primary medical benchmark exclusively from official gold-labeled `CMeEE-V2_train.json` (`15,000`, incl. `68` genuine empty sentences) and `CMeEE-V2_dev.json` (`5,000`, incl. `18` genuine empty sentences) via `build_cmeee_v2_gold.py`: **`15,000 train / 2,500 dev / 2,500 test`** (text-grouped, strictly `0` cross-split overlap; prospective new training on reconstructed gold splits).
2. **Baseline Competence & Calibration (R1.1)**: On clean gold-only `CMeEE-V2`, we run a cumulative attribution ladder comparing the legacy recipe (`w_null=0.1, rho=5, ep=5, L_max=10`) against calibrated training (`w_null=1.0, rho=0`, early stopping, `L_max=25`, $1/\sqrt{d}$ scaling) alongside same-split external anchors (`GlobalPointer`, `Biaffine`, `BERT-CRF`). CBLUE's published MacBERT-base `60.7` F1 serves as external background; same-split anchors (with an absolute `dev_F1 >= 50.0` floor) plus `TP/FP/FN`, boundary-right/type-wrong, and directional live ME-pair confusion (`犯罪嫌疑人 ↔ 受害人`) provide direct competence evidence.
3. **Span Width Exclusions (R1.2)**: `L_max=10` excluded `9.56%` of clean `CMeEE-V2` test (`6.07%` legacy) and `21.59%` of CAIL test mentions. Raising to `L_max=25, max_length=256` achieves **actual MacBERT tokenizer candidate reachability of `99.03%` (`law` test), `99.10%` (`medical` gold test), and `99.62%` (`tcm` test)** (`law` dev char-length `<= 25` is `98.58%`; exact per-run reachability is logged in `test_coverage.reachable_pct`).
4. **Statistical Resolution, Matched Controls & Production-Code Positive Control (R1.3, R1-S3, R3.1–R3.6)**: The legacy 10-seed $p_{\min}=0.00195$ could not clear the legacy 32-comparison Holm threshold (`0.00156`); `law` `random_sign` left edges unflipped in 40% of seeds; `implicit` lacked LR-matched baselines and graph controls; ordinary `removed` on `tcm`/`medical` deleted anchors and `is-a` positive edges together with ME edges; and Table 8 lacked a positive control on the production `OntoSpan` implementation.

**Scope of Claims**: All empirical conclusions are explicitly scoped to **single-label span-based Chinese NER with linear/bilinear span-type scoring** under low-resource fine-tuning, and do not rule out benefits in multi-label/nested decoding constraints or non-bilinear architectures.

---

## 2. Pre-Specified Hypotheses & Diagnostic Framework
- **H1 (Baseline Calibration Attribution)**: On clean gold-only `CMeEE-V2`, removing the training/inference prior mismatch (`w_null=1.0, rho=0`), training to convergence with early stopping, raising span/length caps (`L_max=25, max_length=256`), and scaling bilinear logits ($1/\sqrt{d}$) will elevate `none` to same-split anchor competence (`dev_F1 >= best_anchor - 3.0`, `dev_F1 >= 50.0`, `P/R ∈ [0.80, 1.25]`).
- **H2 (Primary Task-Level & Undiluted ME-Pair Effect)**: Under a calibrated, converged recognizer passing both Stage 1 GO and per-cell low-resource competence gates, we test whether `explicit` (SignedGAT, vs. `none` at the Stage-1 locked head LR: `2e-5` or `1e-4`) or `implicit` (signed-Laplacian reg at `lr_type=1e-3`, vs. LR-matched `none_lrtype1e3`) produces a reproducible ME-specific F1 difference relative to realization-matched controls, or practical equivalence within $\pm \delta = 2.0$ F1 points (TOST). On both `law:600` (primary, `n=24`) and `law:180` (secondary lower-resource live-ME stress-test cell, `n=12`, excluded from the `m=8` primary Holm family), we additionally report **undiluted ME-pair micro-F1** (`{犯罪嫌疑人, 受害人}`, `1,023` mentions, `law:600` oracle ceiling `+3.72 F1` vs. `+1.41 F1` on overall F1) and **paired directional confusion count delta** (`犯罪嫌疑人 ↔ 受害人`, span-count unit without F1-unit TOST equivalence flags) at zero extra GPU cost.
- **H3 (Production-Code Positive Control, Operator Unit Verification & Structural Geometric Diagnostics, R1-S3 / R3.1 / R3.2 / R3.5)**:
  - **Production-Code Positive Control & Independent `SignedGAT` Operator Unit Check (Stage 4)**: Using `PlantedAntipodalEncoder` (antipodal class centers plus Gaussian noise) fed into the production `legacy.OntoSpan` + `calibrated_engine` stack (with explicitly disclosed overrides: `freeze_span_proj=True` bypassing `span_proj`'s `Linear -> LN -> GELU` + `width_emb` via `_IdentitySpanSlice(d_out)` so `GELU`'s `-0.17` lower bound does not collapse antipodal coordinates, plus `gnn_depth=1, lmax=1, lr=5e-2, lam=0.3`), we verify on `antipodal | free_Wbi` (`n=12`, 9-contrast Holm family) that BOTH `implicit_real` (`L_onto` + free `W_bi`) AND `explicit_onto_real` (`SignedGAT + L_onto` + free `W_bi`, Algorithm 1 joint realization) achieve large, statistically significant ME-specific gains (`mean_raw >= 1.5`, `p_Holm < 0.05`) over `none`, `removed`, and `flipped_sign` — demonstrating end-to-end ME-signal sensitivity of the scoring, signed-Laplacian, and joint `SignedGAT + L_onto` pipelines. Because `explicit_onto_real` includes `L_onto`, Stage 4 additionally runs an **independent deterministic analytical unit check (`verify_signedgat_operator_unit_check`)** directly on production `legacy.SignedGAT` with fixed weights to verify its negative-neighbor subtraction branch (`pos - neg` vs `removed` and `flipped`, max error `< 1e-6`) and component-level $W \mapsto -W$ gauge invariance on isolated 2-node negative-only components (exact `0.0` diff on isolated negative components vs. nonzero divergence on positive-edge components). In parallel, pure `explicit_real` (`SignedGAT` without `L_onto`) serves as a mechanism diagnostic on the synthetic benchmark.
  - **Empirical Real-Data Structural Diagnostics**: On real data, we log `test_span_centroids` ($\cos(\bar{h}_a, \bar{h}_b)$), `scorer_cos` ($\cos(W_{\text{bi}} h_a, W_{\text{bi}} h_b)$), and `live_me_confusion` (`a_to_b`, `b_to_a`, gold counts, FN) on every run to provide mechanism-consistent diagnostics across four structural bottlenecks: (i) low post-calibration ME-confusion ceiling (`law:600`), (ii) Transformer + `GELU` positive-cone anisotropy ($\cos(\bar{h}_a, \bar{h}_b) \gg 0$, conflicting with antipodal repulsion) combined with $W_{\text{bi}}$'s ability to rotate non-collinear partial repulsion back into the positive span cone (whereas linear $W_{\text{bi}}$ preserves exact antipodality $e_b = -e_a \Rightarrow W_{\text{bi}} e_b = -W_{\text{bi}} e_a$ for nonzero images in Stage 4), (iii) component-level unconstrained `SignedGAT` gauge invariance on isolated 2-node negative-only components (`犯罪嫌疑人 ⊥ 受害人` has zero positive edges), and (iv) same-parent instance granularity & sparsity.
- **H4 (Same-Type Instance-Level ME — Standalone Equivalence Endpoint, R3.1)**: On `tcm:600` (`359 / 9,298 = 3.86%` anchor-mention support on full test; `3` co-occurring sentences), we test `explicit_anchors - explicit_anchors_removed` (`score_anchors=True`, `anchors_only_no_me` keeping all 49 herb anchors and 51 positive edges intact while removing only the 63 ME negative edges) on **anchor-mention-level F1** as a standalone TOST equivalence endpoint (`tost_p_raw = max(p_lo, p_hi) < 0.05` at $\delta=2.0$, requiring full `n=12` seeds), plus `explicit_anchors - explicit` (R3.1 path ablation removing only $a(s,m)$).

---

## 3. Three-Regime Corpus Design, Evaluation Splits & Control-Arm Matrix
- **Training & Development Pools**: Low-resource budgets use deterministic seed-42 capped pools of `600` train and `100` dev sentences (`dev_cap=100`), with fresh per-run subsampling/init seeds `1..12` / `1..24`.
- **Primary Evaluation Pool (B2)**: **Full test splits** (`CAIL law`: `524` sentences; clean gold `CMeEE-V2 medical`: `2,500` sentences; `TCMNER tcm`: `1,517` sentences). Every run also logs (i) `test_capped300_raw` (continuity slice) and (ii) `test_dedup_raw` (sensitivity slice excluding exact train-test AND dev-test text overlaps: `5/524` train-test in `law:600`, `15/1,517` train-test + `2/1,517` capped dev-test in `tcm:600`, `0/2,500` in `medical` gold).
- **Signal Gradient**:
  1. **CMeEE-V2 Gold (Medical — Zero-ME Specificity Control)**: `0` type-level ME edges; `8` drug pairs (`14` unique anchors; `14 / 13,100 = 0.107%` exact drug-type mention coverage on clean test, `0` co-occurring sentences).
  2. **TCMNER (TCM — Same-Parent Instance ME)**: `0` type-level ME edges; `63` herb pairs (`49` unique anchors; `359 / 9,298 = 3.86%` anchor-mention support on full test, `3` co-occurring sentences).
  3. **CAIL2021 (Law — Direct Type-Level ME)**: `3` ontology-defined type-level ME edges (`原告⊥被告`, `上诉人⊥被上诉人`, `犯罪嫌疑人⊥受害人`), `1` of which (`犯罪嫌疑人 ⊥ 受害人`) connects gold-labeled classes (`1,023 / 2,691 = 38.0%` of test mentions).

### 3.1 Frozen Control-Arm Modification Matrix (What Each Arm Changes & Allowed Claim)
| Domain(s) | Comparison | What Changes Between Arms | What Stays Strictly Matched | Claim Permitted |
|---|---|---|---|---|
| All | `explicit - none` / `implicit - none_lrtype1e3` | Adds full ontology module (SignedGAT or Laplacian reg) | Encoder, loss, $L_{\max}$, **exact prototype/head LR (locked head LR `2e-5` or `1e-4` vs `1e-3`)**, early stopping, seed | Overall ontology effect (Step 1 gate) |
| `law` | `explicit - removed` / `implicit - implicit_removed` | Removes all 3 ontology-defined type-level ME edges (1 connects gold-labeled classes) | All positive `attract` edges, architecture, LR, seed | Type-level ME-specific effect (Step 2) |
| `law` | `explicit - flipped_sign` / `implicit - implicit_flipped` | Flips all 3 ontology-defined type-level ME edges from `-` to `+` | Edge topology, degree, architecture, LR, seed | Sign-polarity ME effect (Step 2) |
| `tcm`, `medical` | `explicit - removed` / `implicit - implicit_removed` | Uses `anchors_only_no_me`: removes ONLY negative ME edges (`63` / `8`) | **All concept anchors (`49` / `14`), all `is-a` & `attract` positive edges**, architecture, LR, seed | Instance-level ME-specific effect (Step 2) |
| `tcm`, `medical` | `explicit - randsign` | Randomly permutes edge signs across ontology edges | Edge count & topology, architecture, LR, seed | Sign-specificity control (Step 2) |
| `tcm`, `medical` | `explicit_anchors - explicit` | Adds ONLY the anchor-scoring path $a(s,m)$ (`score_anchors=True`) | Identical ontology graph, GNN, LR, seed | Causal path ablation for $a(s,m)$ (R3.1) |
| `tcm`, `medical` | `explicit_anchors - explicit_anchors_removed` | `score_anchors=True`; removes ONLY negative ME edges (`anchors_only_no_me`) | All anchors, `is-a` positive edges, anchor-scoring head, seed | Anchor-mention ME effect (H4 on `tcm:600`) |

---

## 4. Four-Stage Execution Order, Competence Gates & Locking Rules

**Strict Execution Order (v3.13 — Estimated ~30–36 hours total on RTX 4070 + CPU Stage 4)**: **Stage 1** (~12–14.5h total: ~9–11h ladder/anchors/lowres + ~3–3.5h LR-matched full-corpus closure) → **Unbiased Lock & H1 Gate** → **Stage 4 Production-Code Positive Control** (~4 min CPU) → **Stage 2 MacBERT** (`732` jobs: 4 primary core cells `624` incl. 36 Algorithm-1 `explicit_onto` bridge runs + secondary `law:180` `108`, ~14.5–17.5h) → **Stage 3 Headline-2 RoBERTa** (`180` jobs, ~4h).

### Stage 1: Clean `CMeEE-V2` Attribution Ladder & Same-Split SOTA Anchors (`exp1_cmeee_calibrated.py` + `stage1_lock_decision.py`)
- Strictly `none` and external anchors (`GlobalPointer`, `Biaffine`, `BERT-CRF`, seeds `1, 2, 3`) on clean gold-only `CMeEE-V2` (`15,000/2,500/2,500`), PLUS optional `--legacy-data-dir` Rung 0 historical compatibility check on legacy `v16` (expected `32.9 ± 3.0` F1) and `none`-only low-resource `dev` check (`law:600`, `medical:600`) on **strictly disjoint seeds `201, 202, 203`** (preventing any seed overlap with Stage 2 confirmatory seeds `1..24`).
- **Unbiased `dev`-Only Locking (`stage1_lock_decision.py`)**: Directly verifies per-seed `COMPLETE.json` + `result.json` (mandatory `result_sha256`, matching `data_digest` & `job_fingerprint`, non-stub, pinned MacBERT rev, expected hyperparameters, and `dev R > 0`) for exact seeds `{1, 2, 3}` on Full-CMeEE candidates/anchors and `{201, 202, 203}` on all 6 low-res `dev` variants (`lowres_dev_check/`); returns `H1_GATE="INCOMPLETE"` (exit 3) if anything is missing or invalid. Selects whichever of `{Rung 4, Rung 5a, Rung 5b}` achieves the **highest unweighted mean `dev_F1`** (unrounded raw floats) across `{Full-CMeEE, law:600, medical:600}`.
- **H1 Go/No-Go Gate (`dev_raw`)**: `GO` iff locked `none` CMeEE `dev_F1 >= best_anchor_dev_F1 - 3.0`, mean `dev` `P/R ∈ [0.80, 1.25]`, AND absolute floor `best_anchor_dev_F1 >= 50.0` & `locked_dev_F1 >= 50.0`. On `NO_GO`, halt Stage 2 immediately and file a timestamped OSF Amendment (if still below anchor after one `none`-only dev amendment, downgrade to a calibration-feasibility boundary report).
- **Post-Lock Full-Corpus Descriptive Closure (`--run-full-onto`)**: 3-seed LR-matched descriptive comparison (`none / none_lrtype1e3 / implicit / explicit`) on clean Full `CMeEE-V2` and Full `CAIL` (skips ladder loop; never overwrites `stage1_summary.json`).

### Stage 4 (Runs Immediately After Stage 1 GO, ~4 min CPU): Production-Code `OntoSpan` Synthetic Positive Control (`exp3_synth_positive_control.py`)
- Instantiates the production `legacy.OntoSpan` + `calibrated_engine` stack on 12 fresh unique seeds (`1..12`) via `PlantedAntipodalEncoder`, with explicitly disclosed overrides `freeze_span_proj=True` (bypasses `span_proj`'s `Linear -> LN -> GELU` + `width_emb` so `GELU` does not destroy antipodal symmetry), `gnn_depth=1`, `lmax=1`, `lr=5e-2`, `lam=0.3`:
  - **Independent `SignedGAT` Operator Unit Check**: Deterministic fixed-weight analytical check verifying production `legacy.SignedGAT`'s negative-neighbor subtraction branch (`pos - neg` vs `removed` and `flipped`, max error `< 1e-6`) and component-level $W \mapsto -W$ gauge invariance on isolated 2-node negative-only components.
  - **Primary Positive Controls (`antipodal | free_Wbi`, 9-contrast Holm family)**: Pass criteria (`pos_ctrl_pass = implicit_pos_ctrl_pass and explicit_onto_pos_ctrl_pass`): `implicit_real` (`L_onto` + free `W_bi`) and `explicit_onto_real` (`SignedGAT + L_onto` + free `W_bi`) each beat `none`, `removed`, and `flipped_sign` on ME-type F1 with `p_Holm < 0.05` and unrounded `mean_raw >= 1.5` (`n=12` unique seeds).
  - **Explicit-Operator Diagnostic & Companion Regimes**: Pure `explicit_real` (`SignedGAT` without `L_onto`), `antipodal | identity_Wbi` (`W_bi = I/sqrt(d)`), and `dense_k4` (`free_Wbi` & `identity_Wbi`, 6 pairwise ME edges; `random_sign` N/A on all-negative clique, all-edge sign flip omitted on this companion regime).

### Stage 2: Calibrated 12/24-Seed Paired Grid on MacBERT (`exp2_calibrated_tenseed.py --encoder macbert --arm-set full --priority P0`, 732 jobs)
- **4 Primary Core Cells (`624` jobs; `m=8` primary Holm family)**: `law:600` (8 core arms × **24 fresh seeds `1..24`** + 7 extra arms × 12 seeds `1..12` = `276` jobs), `medical:180` (`96` jobs), `medical:600` (`132` jobs), `tcm:600` (`120` jobs).
- **1 Secondary Lower-Resource Live-ME Stress-Test Cell (`108` jobs; excluded from `m=8` primary Holm family)**: `law:180` (12 fresh seeds `1..12` × 9 core arms = `108` jobs), addressing lower-resource saturation symmetry on the only live type-level ME domain without diluting primary familywise power.
- **Stage 4 ↔ Stage 2 Algorithm-1 Bridge (`law:600`, `36` jobs included above, secondary `SEC`, excluded from `m=8` primary Holm)**: `explicit_onto` (`SignedGAT + L_onto`, `lam=0.1, lr_type=1e-3`), `explicit_onto_removed`, and `explicit_onto_flipped` (12 fresh seeds `1..12`), paired against LR-matched `none_lrtype1e3` and both matched controls, directly testing on real `law:600` the exact joint Algorithm-1 realization that passes Stage 4 positive control (including undiluted `law_me_pair_F1` & `law_me_confusion_delta`).
- **Included Diagnostics & Operator Scope (R3.1, R3.10, R3.23)**: Task-adapted `sgcn` across all cells (because the primary live type-level ME domain `law` has zero signed triads [`0` triangles vs. `63` `++−` instance-parent triangles in `tcm` and `8` in `medical`], legacy 3-seed `SiGAT` is retained in the Supplement for historical comparison), low-res `GlobalPointer` anchors (`law:600`, `medical:600`), `law:600` $\lambda \in \{0.01, 1.0\}$ sensitivity (R3.23), `tcm:600 / medical:600` `explicit_anchors / explicit_anchors_removed` (R3.1 + H4), and zero-cost undiluted `law:600` & `law:180` ME-pair F1 & directional confusion count delta.
- **Per-Cell Low-Resource Competence Gate**: Requires full stage-expected unique seeds, mean `P/R ∈ [0.75, 1.33]`, and `0` collapsed seeds (`test_F1 < 20`) on **BOTH** LR-matched baselines (`none` AND `none_lrtype1e3`, evaluated on raw unrounded floats), PLUS (in Stage 2 MacBERT on `law:600` & `medical:600`, strictly requiring `GlobalPointer`) `none >= GlobalPointer - 5.0`. Failed cells cannot claim Practical Equivalence.

### Stage 3: Second-Encoder Replication (`exp2_calibrated_tenseed.py --encoder roberta --arm-set core --priority roberta --no-law24`, 180 jobs)
- `hfl/chinese-roberta-wwm-ext` (`5c58d0b8...`), 2 headline cells (`law:600`, `medical:600`) × 12 fresh unique seeds `1..12`, strictly LR-matched baselines & matched controls (`anchors_only_no_me` on `medical`). Competence gate checks full seeds, P/R, and zero collapse for both `none` and `none_lrtype1e3` (`GlobalPointer` anchoring is performed in Stage 2 MacBERT and exempted in Stage 3 `--arm-set core`, which tests cross-encoder replication).

---

## 5. Prospective MDE & TOST Feasibility (Matched-Control SD & Exact TOST Power)
Using historical 10-seed paired SDs (`mde_tost_audit.json`), for TOST at $\delta = 2.0$ (true difference $0$, normal paired diffs):
- **Zero-mean 90% CI half-width limit** ($t_{0.95,\text{df}}\cdot\text{SD}/\sqrt{n} < 2.0$): **`SD < 3.86` ($n=12$, true TOST power $\approx 13.2\%$)**, **`SD < 5.72` ($n=24$, true TOST power $\approx 8.6\%$)**.
- **~80% TOST power ceiling** ($(t_{0.95,\text{df}} + t_{0.90,\text{df}})\cdot\text{SD}/\sqrt{n} < 2.0$): **`SD < 2.19` ($n=12$, true power `81.1%`)**, **`SD < 3.23` ($n=24$, true power `80.6%`)**.
- *Note*: `MDE80` below is the **nominal per-contrast two-sided $t$-test MDE** (not Holm-adjusted familywise power).

| Core Cell | Hist. `exp − none` SD (def / typelr) | Hist. `exp − removed` SD (def / typelr) | Nominal MDE80 (`exp−rem`, $n=12$) | Nominal MDE80 (`exp−rem`, $n=24$) | 80%-Power TOST($\delta=2$) Feasibility |
|---|---:|---:|---:|---:|---|
| `law:600` | `6.79 / 4.34` | `6.89 / 4.82` | `6.1 / 4.3` | `4.1 / 2.9` | **Likely inconclusive unless calibration cuts SD below ~3.2–5.7** |
| `tcm:600` | `6.96 / 7.76` | `5.06 / 5.04` | `4.5 / 4.5` | — | **Likely inconclusive unless calibration cuts SD below ~2.2–3.9** |
| `medical:180` | `1.68 / 2.17` | `2.04 / 1.57` | `1.8 / 1.4` | — | **High power ($\ge 80\%$)** |
| `medical:600` | `2.70 / 3.89` | `4.63 / 4.13` | `4.1 / 3.7` | — | **Moderate (depends on clean-split variance reduction)** |

**Pre-Registered Expectation**: Even with 24 seeds on `law:600` and full-test evaluation, `law:600` and `tcm:600` may legitimately fall into **Inconclusive** at $\delta = 2.0$; reporting exact 95% CIs, $\delta_{\min}$, nominal MDE, and undiluted ME-pair F1 without overclaiming equivalence is an expected and scientifically valid outcome.

---

## 6. Statistical Inference, Dedicated Families & Result-to-Wording Lock
- **Tests**: Two-sided paired sign-flip test (exact for $n=12$, $p_{\min}=0.00049$; 10,000-replicate Monte Carlo for $n=24$), 10,000-replicate percentile bootstrap 95% CI, Student-$t$ 95% and 90% CIs, exact Student-$t$ TOST $p$-value $\max(p_{\text{lo}}, p_{\text{hi}})$ (strict `scipy.stats.t`, no normal fallback), nominal per-contrast 80%-power MDE, and $\delta_{\min} = \max(|L_{90}|, |U_{90}|)$. All pass/fail decisions evaluate **unrounded raw floats** (including `p_holm_raw`).
- **Dedicated Confirmatory Families (Each Gated by Exact Registered Seed Sets `1..12`/`1..24`, Registered Hyperparameters, Mandatory `result_sha256` + `data_digest` + Pinned Encoder/Revision Verification; Custom Seeds/Configs Marked `exploratory_only=True`)**:
  1. **Primary Family ($m = 8$ in Stage 2 MacBERT, `p_holm_primary`; $m = 4$ in Stage 3 RoBERTa headline replication)**: `explicit - none` and `implicit - none_lrtype1e3` (strictly LR-matched) on the 4 primary core cells (`law:600` uses all `n=24` seeds in Stage 2; `n=12` in Stage 3; secondary `law:180` is excluded from `p_holm_primary`).
  2. **Conditional Cell-Specific Matched Control Family (`p_holm_ctrl`, Step 2)**: Triggered for any arm/cell with `p_holm_primary < 0.05` (positive or negative), testing against ALL realization-matched controls (`law`: both `removed` AND `flipped_sign`; `tcm`/`medical`: `anchors_only_no_me` + `randsign` for `explicit`, `anchors_only_no_me` for `implicit`) — **all matched controls in the cell must agree in direction and clear `p_holm_ctrl < 0.05`**.
  3. **Undiluted `law` ME-Pair Endpoints (Zero Extra GPU Cost)**: Paired `law_me_pair_F1` (`{犯罪嫌疑人, 受害人}`, `law:600` oracle ceiling `+3.72 F1`) and `law_me_confusion_delta` (`a_to_b + b_to_a`, `unit="span_count"`, reported with mean, 95% CI, and sign-flip $p$, without F1-unit TOST equivalence flags) reported for all Step 1 and Step 2 contrasts on both `law:600` and `law:180`.
  4. **Standalone Pre-Specified Equivalence Endpoint (H4)**: `tcm:600` `explicit_anchors - explicit_anchors_removed` on **anchor-mention F1** via TOST at $\delta=2.0$ (`tost_p_raw < 0.05`, requiring full `n=12` seeds).
- **Decision Tree (Per Cell, Per Arm)**:
  1. **ME-Specific Gain / Degradation**: `p_holm_primary < 0.05` AND all matched controls in Step 2 clear `p_holm_ctrl < 0.05` in the **same direction** (`mean > 0` for gain, `mean < 0` for degradation). *(If simultaneously inside `(-2.0, +2.0)` 90% CI: classified as **"statistically detectable but practically negligible (< ±2.0 F1)"**.)*
  2. **Practical Equivalence ($\pm 2.0$ F1)**: Competence gate passed AND Step 1 + matched-control 90% paired $t$-CIs lie strictly inside `(-2.0, +2.0)` (`tost_p_raw < 0.05`).
  3. **Inconclusive**: Otherwise (report exact 95% CI, $\delta_{\min}$, nominal MDE, and undiluted ME-pair F1).

### 6.1 Pre-Registered Result-to-Wording Lock
| Outcome | Permitted Manuscript Claim |
|---|---|
| **Stage 4 Production Positive Controls + `SignedGAT` Unit Check Pass** (`antipodal \| free_Wbi`, 9-contrast Holm, `pos_ctrl_pass=True`, `signedgat_operator_unit_check.passed=True`) | Production `OntoSpan` scoring, signed-Laplacian (`L_onto`), and joint `SignedGAT + L_onto` pipelines detect large ME-specific gains when input features follow noisy antipodal centers (under disclosed `freeze_span_proj=True` bypassing `GELU`), and deterministic analytical unit checks independently verify `SignedGAT`'s negative-neighbor subtraction branch (R1-S3 / R3.5); pure `explicit_real` (without `L_onto`) is reported separately as a mechanism diagnostic alongside component-level isolated-edge gauge invariance. |
| **Stage 4 Positive Control or Unit Check Fails** | Downgrade corresponding real-data null findings to **"implementation sensitivity not established"** and diagnose before concluding. |
| **Real-Data `test_span_centroids` & `live_me_confusion`** | Report empirical positive-cone cosine ($\cos(\bar{h}_a, \bar{h}_b)$), `scorer_cos`, component-level isolated-edge `SignedGAT` gauge invariance, and oracle confusion ceiling (`law:600` & `law:180`) as mechanism-consistent structural diagnostics explaining the boundary between synthetic antipodal gains and real Transformer NER. |
| **H4 TOST Passes (`< ±2.0`) / Inconclusive** | If pass: removing ME negative edges while retaining the 49 herb anchors does not change anchor-mention F1 beyond `±2.0` (consistent with same-parent granularity); if inconclusive: report 90% CI and note `3` co-occurring sentence sparsity. |

---

## 7. Frozen Artifact Fingerprints (SHA-256, 24 Files — C1)

### 7.1 Revision Wrapper, Builder, Lock & Experiment Scripts (`04_GPU_Scripts_Ready/`)
| File | SHA-256 |
|---|---|
| `build_cmeee_v2_gold.py` | `f2000a029056a55b0c3338b2e4377c2cef02edced384b7ae4422ea4776fc000d` |
| `calibrated_engine.py` | `8471e0491be2ee7c79634b6b4bf7b4deed59d514bd99bd23512383fb3efcc9b1` |
| `exp1_cmeee_calibrated.py` | `12cbc7e9236bfac4b07dad58ef9ee13cb624e444ff65e8c6ab4692fe06e728be` |
| `stage1_lock_decision.py` | `c65c0a0d305511c3dfc8d5c676fddac6127a3e8bf6791e16aa71c7aa4793be56` |
| `exp2_calibrated_tenseed.py` | `9a7e6a0d7733e39bc9c115e1bf090d826da3985d4490aeade1c8e8d77be9e0ea` |
| `exp3_synth_positive_control.py` | `246b0a6c741c547d9099a192dd9a4f7ad59d06e00b9af2924ea5085ec863c717` |
| `RUN_ON_GPU_README.md` | `78e514212b4528d016626f519bb77803e8198d79557c1ca74e8ecf1fe9fe6fb3` |

### 7.2 Unmodified Underlying `v16_core/` Modules & ME Ontology Edge Tables (`02_Code_and_Data_Refs/v16_core/`)
| Module | SHA-256 |
|---|---|
| `adapter.py` | `345943ddcea3bdcc47502137012b4cf7a8599004920c280e0c9bd4832d526d15` |
| `data_policy.py` | `935c1616a387f3916ac48bfc74559f94d2f39a4dae100413c54dffbe2e5c9d20` |
| `metrics.py` | `df6b565d9f8781a0170659b3e414cd46b47c534344d20687b9e6567bb16d3218` |
| `protocol.py` | `a730aab03193818932018c665481f9d28c06536a913720aca0b863de1aa3b3b7` |
| `build_datasets.py` *(holds `MUTEX_TYPE`, `MUTEX_INST`, `ATTRACT`)* | `a00cbfc695360ad614d6a434af80a0c7529f994e6702c21ead12797fac3bca8f` |
| `signed_baselines.py` | `5cc50253417228288d5a32f8edc0f9a207a8613c01c115d4a812ba36999c2c2e` |
| `vendor/ontospan_experiment.py` | `a0fa317d3d8c7bd2615772c6f3a6710b10ae1ce6661f282c2f5f438ff531c7ca` |
| `vendor/baselines.py` | `214ae2da8fce8d1651bd7b99bfc6fa4b2791fbfb7ebb6f369b2dc69caa69d5be` |

### 7.3 Frozen Benchmark Data Splits (`data/` — Clean Gold-Only `CMeEE-V2` + `v16` `law` & `tcm`)
| Split File | Records (Empty) | SHA-256 |
|---|---:|---|
| `data/law/train.jsonl` | `4,198` (`146`) | `9aa4eba5514f4aa4ede21070cc900f0ac991d02b23497f4904a1fb682b9815b2` |
| `data/law/dev.jsonl` | `525` (`20`) | `a71883e42f7e82c0ae82840c95d15a633367222cfcb3574b28106ecc55614ff9` |
| `data/law/test.jsonl` | `524` (`20`) | `6434af6e06a721283c356aa9177531779d8ade8b821d51d1379bf9dbf2b2deb5` |
| `data/medical/train.jsonl` *(Clean Gold CMeEE-V2)* | `15,000` (`68`) | `8040cc4d6dca55607ad7965fef819228183debbb14dcbbba7b7810b71c4693de` |
| `data/medical/dev.jsonl` *(Clean Gold CMeEE-V2)* | `2,500` (`7`) | `4ccdbbaf2ea33ff763b250d2f4dd1cdca322659b725f4611cb95ba4cd7ef7262` |
| `data/medical/test.jsonl` *(Clean Gold CMeEE-V2)* | `2,500` (`11`) | `ea1349129dc09f2059c4ce2194c389c75a39543a28ca3927d0472c4aea0c78a1` |
| `data/tcm/train.jsonl` | `5,579` (`663`) | `f90fdd10c7e27ae0dbf3465c2700c0eaa0c7ca60f625d0dace0bea3f1c2d0341` |
| `data/tcm/dev.jsonl` | `619` (`70`) | `6e313db909681ce7f90dc473ae76712b2de5608144da89ad2d064f8a148b1231` |
| `data/tcm/test.jsonl` | `1,517` (`192`) | `be7b0cc81246215cc9aa1375753c6502a5dd97f0b346fdea8733445f5867de5b` |

*(Archived Legacy Provenance Only — `data_v16_legacy/medical/{train,dev,test}.jsonl`: `fb77be64...`, `0b52ee34...`, `e83cbd72...`; used strictly for `--legacy-data-dir` Rung 0 historical compatibility check.)*
