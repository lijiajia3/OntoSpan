# GPU Runbook (v3.13 Final Freeze — Single RTX 4070 Laptop GPU 8 GB, Access-2026-53226)

> **Working Directory**: Run **all commands below from the unzipped OSF archive root** (the directory containing `04_GPU_Scripts_Ready/`, `v16_core/`, `SHA256SUMS_24_FILES.txt`, and your `./data/` folder). No `PYTHONPATH` is required. When scripting multiple stages together, start with `set -euo pipefail` so any process failure immediately halts downstream stages.

GPU stages (**Stages 1–3**) execute on **one NVIDIA GeForce RTX 4070 Laptop GPU (`fp32`, 8 GB VRAM)** with strict IEEE-754 `fp32` (`allow_tf32=False`), **`--batch-size 8 --accum 1`** (matching legacy `8×1`, peak VRAM `3.80 GB / 8 GB` on worst-case 200 longest CMeEE sentences, `19.3%` faster than `4×2`), and **content-bound checkpoint resume** (`COMPLETE.json` verifying SHA-256 job + split-content `data_digest` + mandatory `result_sha256` + pinned encoder revision + exact registered job config). Lightweight synthetic **Stage 4** runs on **CPU** (~4 min).
Based on measured local probes on this GPU, total wall-clock runtime across all 4 stages is **estimated at ~30–36 hours (~1.4 days)** (`Stage 1` ~12–14.5h total: ~9–11h ladder/anchors/lowres + ~3–3.5h LR-matched full-corpus closure + `Stage 4` ~4 min CPU + `Stage 2 MacBERT` 732 jobs [4 primary core cells 624 incl. 36 Algorithm-1 `explicit_onto` bridge runs + secondary `law:180` 108] ~14.5–17.5h + `Stage 3 RoBERTa 2-cell` 180 jobs ~4h).
> **Fresh & Disjoint Seeds Lock (v3.13)**: Stage 1 Full-CMeEE uses `1..3`, Stage 1 low-resource `dev` selection uses **strictly disjoint** seeds **`201, 202, 203`**, and Stages 2–4 use exact registered seeds `1..12` / `1..24` (excluding pre-freeze diagnostic seeds `42` and `101..104`).
> **Shell Note**: Execute these commands in **`bash`** (not `zsh`, whose default disables word splitting on unquoted `$STAGE1_FLAGS` / `$STAGE1_CLOSURE_FLAGS`). Before launching: disable sleep/auto-updates on the laptop, verify `python3 -c "import torch, torchcrf, scipy; assert torch.cuda.is_available()"`, and archive `pip freeze > env_pip_freeze.txt`.

## 0. Data Preparation, Hash Verification & Pinned Encoder Pre-Cache

### 0.1 Data Layout & Gold `CMeEE-V2` Reconstruction
Third-party corpora (`CMeEE-V2`, `CAIL2021`, `TCMNER`) are obtained under their original public licenses and placed under `./data/` (verified byte-for-byte against `SHA256SUMS_24_FILES.txt`):
- **Medical (`CMeEE-V2`)**: Reconstruct clean gold-only `./data/medical/{train,dev,test}.jsonl` (`15,000 / 2,500 / 2,500`, zero cross-split overlap) from the official CBLUE `CMeEE-V2.zip` release:
```bash
python3 04_GPU_Scripts_Ready/build_cmeee_v2_gold.py \
  --zip-path /path/to/CMeEE-V2.zip \
  --out-dir ./data/medical
```
- **Law (`CAIL2021` information extraction) & TCM (`TCMNER`)**: Obtain the public `CAIL2021` and `TCMNER` benchmarks under their original licenses and convert to the frozen `v16` JSONL splits under `./data/law/` and `./data/tcm/` (matching the exact 6 SHA-256 digests in `SHA256SUMS_24_FILES.txt`; note that frozen `data/tcm/train.jsonl` contains `5,579` records after filtering 1 legacy record `tcm_train_003478` from the 5,580-record raw conversion). Complete split provenance and conversion notes are archived with the manuscript's reproduction release upon publication.
- **Legacy `v16` Medical (Optional Provenance Check)**: If verifying historical `~32.9 F1` Rung 0 compatibility, place the archived legacy split under `./data_v16_legacy/medical/` and pass `--legacy-data-dir ./data_v16_legacy` in Stage 1; otherwise omit that flag.
- Verify all 24 frozen code + data files match the OSF manifest before starting Stage 1:
```bash
shasum -a 256 -c SHA256SUMS_24_FILES.txt
```

### 0.2 Pre-Cache Pinned HuggingFace Encoders (`local_files_only=True`)
Training runs strictly enforce `local_files_only=True` at pinned revisions (hard error on cache miss, zero silent fallback). On a fresh machine, pre-cache both pinned snapshots once prior to Stage 1:
```bash
python3 -c '
from huggingface_hub import snapshot_download
snapshot_download("hfl/chinese-macbert-base", revision="a986e004d2a7f2a1c2f5a3edef4e20604a974ed1")
snapshot_download("hfl/chinese-roberta-wwm-ext", revision="5c58d0b8ec1d9014354d691c538661bf00bfdb44")
'
```

## 1. Stage 1 — Clean `CMeEE-V2` Attribution Ladder & Same-Split SOTA Anchors (~9–11h)
> Omit `--legacy-data-dir ./data_v16_legacy` if you did not stage the optional legacy v16 medical split.
```bash
python3 04_GPU_Scripts_Ready/exp1_cmeee_calibrated.py \
  --data-dir ./data \
  --legacy-data-dir ./data_v16_legacy \
  --out-dir ./runs_stage1_cmeee \
  --seeds 1 2 3 \
  --lowres-seeds 201 202 203 \
  --batch-size 8 --accum 1 \
  --include-lowres-dev-check \
  --device cuda
```

### 1.1 Automated Stage 1 Unbiased Lock & H1 Go/No-Go Gate (Zero Subjective Discretion)
```bash
if ! LOCK_ENV=$(python3 04_GPU_Scripts_Ready/stage1_lock_decision.py --stage1-dir ./runs_stage1_cmeee --seeds 1 2 3 --lowres-seeds 201 202 203); then
  echo "$LOCK_ENV" >&2
  exit 1
fi
eval "$LOCK_ENV"
[ "$H1_GATE" = "GO" ] || { echo "H1_GATE=$H1_GATE -> HALT Stage 2 and follow PREREG §4 NO_GO contingency" >&2; exit 1; }
```

### 1.2 Post-Lock Full-Corpus Descriptive Closure (~3–3.5h, Full Clean CMeEE-V2 & Full CAIL, 3 seeds, LR-matched `none / none_lrtype1e3 / implicit / explicit`)
> `--run-full-onto` skips the Stage 1 ladder loop and NEVER overwrites `stage1_summary.json`.
```bash
python3 04_GPU_Scripts_Ready/exp1_cmeee_calibrated.py \
  --data-dir ./data \
  --out-dir ./runs_stage1_cmeee \
  --seeds 1 2 3 \
  --batch-size 8 --accum 1 \
  --run-full-onto $STAGE1_CLOSURE_FLAGS \
  --device cuda
```

## 2. Stage 4 (Runs Immediately After Stage 1 GO, ~4 min CPU) — Production-Code `OntoSpan` Synthetic Positive Control
> Instantiates production `legacy.OntoSpan` + `calibrated_engine` (exact registered seeds `1..12`) via `PlantedAntipodalEncoder` with explicitly disclosed `freeze_span_proj=True` (bypasses `GELU` in `span_proj` to preserve planted antipodal coordinates), `gnn_depth=1, lmax=1, lr=5e-2, lam=0.3`, plus deterministic `SignedGAT` negative-branch operator unit check.
```bash
python3 04_GPU_Scripts_Ready/exp3_synth_positive_control.py \
  --out-dir ./runs_stage4_posctrl \
  --device cpu
```

## 3. Stage 2 — Calibrated 12/24-Seed Paired Grid on MacBERT (~14.5–17.5h, 732 jobs)
> 4 Primary Core Cells (`m=8` primary Holm family, 624 jobs): `law:600` (24 fresh seeds `1..24` on 8 core arms + 12 seeds on 7 extras incl. Algorithm-1 `explicit_onto / explicit_onto_removed / explicit_onto_flipped` = 276 jobs), `medical:180` (96 jobs), `medical:600` (132 jobs), `tcm:600` (120 jobs), PLUS 1 Secondary Lower-Resource Live-ME Stress-Test Cell (excluded from `m=8` primary Holm family): `law:180` (12 fresh seeds `1..12` × 9 arms = 108 jobs). Includes undiluted `law:600` & `law:180` ME-pair F1 (`{犯罪嫌疑人, 受害人}`) & directional confusion count delta (all F1 TOST fields stripped) at zero extra GPU cost.
```bash
python3 04_GPU_Scripts_Ready/exp2_calibrated_tenseed.py \
  --data-dir ./data \
  --out-dir ./runs_stage2_macbert \
  --encoder macbert \
  --arm-set full \
  --priority P0 \
  --lmax 25 --max-length 256 \
  --max-epochs 25 --patience 8 \
  --batch-size 8 --accum 1 $STAGE1_FLAGS \
  --device cuda
```

## 4. Stage 3 — Second-Encoder Replication on RoBERTa-wwm-ext (~4h, 180 jobs)
> 2 Headline Cells (`law:600`, `medical:600`, exact registered seeds `1..12`) on pinned rev `5c58d0b8...`.
```bash
python3 04_GPU_Scripts_Ready/exp2_calibrated_tenseed.py \
  --data-dir ./data \
  --out-dir ./runs_stage3_roberta \
  --encoder roberta \
  --arm-set core \
  --priority roberta \
  --no-law24 \
  --lmax 25 --max-length 256 \
  --max-epochs 25 --patience 8 \
  --batch-size 8 --accum 1 $STAGE1_FLAGS \
  --device cuda
```
