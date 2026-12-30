# Preregistered `v3.13` Experimental Run Archive (`1,392` Verified Runs)

This directory archives all **1,392** per-run `result.json` and `COMPLETE.json` files, stage-level statistical summaries, Python/CUDA package versions (`env_pip_freeze.txt`), and UTC launch timestamps (`stage{1,2,3}_start_utc.txt`) executed after the 6 December 2026 UTC OSF preregistration freeze (DOI: [`10.17605/OSF.IO/V6D2P`](https://doi.org/10.17605/OSF.IO/V6D2P)).

## Stage Breakdown

| Subdirectory | Scope | Runs | `is_stub` Flag | Summary JSON(s) |
|---|---|---:|---|---|
| `runs_stage1_cmeee/` | Calibration ladder (27) + legacy v16 check (3) + disjoint-seed low-resource dev gate (18) + full-corpus closure (24) | 72 | `false` (`72/72`) | `stage1_summary.json`, `stage1_lock_decision.json`, `lowres_dev_check_summary.json`, `full_onto_closure_summary.json`, `stage1_legacy_v16_provenance.json` |
| `runs_stage2_macbert/` | Calibrated `hfl/chinese-macbert-base` (rev `a986e004`) multi-seed grid ($n = 24$ Law 600; $n = 12$ Medical 600, Medical 180, TCM 600, Law 180) | 732 | `false` (`732/732`) | `exp2_analysis.json` |
| `runs_stage3_roberta/` | Cross-encoder replication `hfl/chinese-roberta-wwm-ext` (rev `5c58d0b8`, $n = 12$ Law 600 & Medical 600) | 180 | `false` (`180/180`) | `exp2_analysis.json` |
| `runs_stage4_posctrl/` | Synthetic antipodal & dense-$K_4$ positive controls (`OntoSpan` production class with SRM bypassed via `freeze_span_proj=True`, 4 regimes, $n = 12$ seeds, 35 epochs CPU) | 408 | `true` (`408/408` — see note below) | `exp3_prod_ontospan_summary.json` |
| **Total** | **Stages 1–4** | **1,392** | `984 false / 408 true` | 0 skipped jobs, 0 test-set tuning |

---

## Important Metadata Note: `is_stub: true` in Stage 4 (`runs_stage4_posctrl/`)

All **408** archived Stage-4 synthetic positive-control runs carry `"is_stub": true` in both `COMPLETE.json` (`is_stub`) and `result.json` (`runtime.is_stub`). This flag reflects a code-level encoder-loading convention in the frozen `v3.13` engine—**not** a skipped, dummy, or unexecuted run:

1. **Exact mechanism (`calibrated_engine.py`, line 935):** In [`../preregistration_freeze/04_GPU_Scripts_Ready/calibrated_engine.py`](../preregistration_freeze/04_GPU_Scripts_Ready/calibrated_engine.py), `run_single_job()` defines:
   ```python
   is_stub = encoder_factory is not None
   ```
   All 984 real-corpus GPU runs (Stages 1–3) pass `encoder_factory=None` to load pinned Hugging Face checkpoints and therefore record `"is_stub": false`. Stage 4 (`exp3_synth_positive_control.py`) passes a custom synthetic `encoder_factory` (`PlantedAntipodalEncoder`, logged as `"resolved_snapshot": "planted_antipodal_encoder"`) into the production `OntoSpan` class (with SRM bypassed via `freeze_span_proj=True`), which sets `is_stub = True` on all 408 runs.
2. **Independent execution verification:** Every Stage-4 `result.json` records top-level `"epochs_run": 35` and a full 35-epoch training/evaluation `history` array (`len(history) == 35`), every `COMPLETE.json` matches the exact SHA-256 of its sibling `result.json` (`result_sha256`), and all aggregated paired contrasts match Main Table V and Supplementary Table S10 (`+10.88` F1 Implicit, `+9.86` F1 Combined, `12/12` seeds, $p_{\text{Holm}} = 0.0044$).
3. **Do not hand-edit archived JSONs:** `is_stub` is hashed into `job_fingerprint` (`calibrated_engine.py`, lines 860–865), and the exact bytes of `result.json` are hashed into `result_sha256` (`calibrated_engine.py`, lines 1126–1140). Modifying `"is_stub"` in any archived file would invalidate both cryptographic digests.

---

## Integrity Verification

To verify all 1,392 archived runs (`result_sha256` parity, `job_fingerprint` parity, and Stage-4 35-epoch completion):

```bash
python3 -c '
import hashlib, json
from pathlib import Path
root = Path("revision_v3.13/results_1392_runs")
comps = sorted(root.rglob("COMPLETE.json"))
assert len(comps) == 1392, len(comps)
s4_epochs = set()
for cp in comps:
    c = json.loads(cp.read_text(encoding="utf-8"))
    rb = (cp.parent / "result.json").read_bytes()
    r = json.loads(rb.decode("utf-8"))
    assert hashlib.sha256(rb).hexdigest() == c["result_sha256"], cp
    assert r["runtime"]["job_fingerprint"] == c["job_fingerprint"], cp
    if "runs_stage4_posctrl" in cp.parts:
        assert c["is_stub"] is True and r["epochs_run"] == 35 and len(r["history"]) == 35
        s4_epochs.add(r["epochs_run"])
print(f"VERIFIED {len(comps)}/1392 runs: SHA-256 & job_fingerprint OK; Stage-4 epochs_run={s4_epochs}")
'
```
