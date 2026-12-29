#!/usr/bin/env python3
"""Deterministic Stage 1 -> Stage 2 Unbiased Locking & H1 Go/No-Go Gate (C4, C5, C6, C8).

Reads ONLY per-seed development-set (`dev_raw` at tau=0) outputs directly from
verified `COMPLETE.json` + `result.json` runs across exact `required_seeds`
(default: `{1, 2, 3}`) — NEVER inspects test-set F1 for locking or Go/No-Go.

Rules (pre-registered in PREREG v3.12):
  1. Completeness & Validity Gate: All 3 candidates (`rung4_lmax25`, `rung5a_lrhead1e4`,
     `rung5b_scaled_dot`), all 3 same-split external anchors (`anchor_global_pointer`,
     `anchor_biaffine`, `anchor_bert_crf`) on `required_seeds` (`{1, 2, 3}`), and all 6
     low-resource `dev` variants (`{law, medical}:600 x {flat_lr2e5, lrhead_1e4, scaled_dot}`)
     on disjoint `lowres_seeds` (`{201, 202, 203}`, strictly disjoint from Stage 2 seeds `1..24`)
     must pass `COMPLETE.json` + `result.json` integrity, `result_sha256`, `data_digest`,
     `job_fingerprint`, non-stub, and pinned MacBERT encoder/revision + expected hyperparameters
     verification with `dev_raw.R > 0`. Otherwise exit 3 with `H1_GATE="INCOMPLETE"`.
  2. Unbiased Candidate Selection: Select whichever candidate in
     `{rung4_lmax25, rung5a_lrhead1e4, rung5b_scaled_dot}` achieves the highest unweighted
     mean `none` `dev_F1` (unrounded raw floats) across `{Full-CMeEE, law:600, medical:600}`.
  3. H1 Go/No-Go Gate (strictly on Full-CMeEE `dev_raw` at tau=0, unrounded raw floats):
       - GO iff (a) locked `none` dev_F1 >= best_anchor_dev_F1 - 3.0,
         (b) mean dev P/R ratio lies in [0.80, 1.25], AND
         (c) absolute floor: both best_anchor_dev_F1 >= 50.0 and locked dev_F1 >= 50.0.
       - NO_GO otherwise (exit 2; halt Stage 2 and issue timestamped OSF Amendment).

Usage:
  python3 stage1_lock_decision.py --stage1-dir ./runs_stage1_cmeee --seeds 1 2 3 --lowres-seeds 201 202 203
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import calibrated_engine as ce

EXPECTED_ENCODER = "hfl/chinese-macbert-base"
EXPECTED_REVISION = "a986e004d2a7f2a1c2f5a3edef4e20604a974ed1"


def _load_completed_run(run_dir: Path, allow_stub: bool = False, expected_job_fields: dict | None = None) -> dict | None:
    return ce.verify_completed_run(
        run_dir,
        expected_encoder=None if allow_stub else EXPECTED_ENCODER,
        expected_revision=None if allow_stub else EXPECTED_REVISION,
        allow_stub=allow_stub,
        expected_job_fields=expected_job_fields,
    )


def decide(
    stage1_dir: Path,
    required_seeds: tuple[int, ...] = (1, 2, 3),
    lowres_seeds: tuple[int, ...] = (201, 202, 203),
    allow_stub: bool = False,
) -> dict:
    # Verify per-seed result.json + COMPLETE.json files directly for exact disjoint registered seeds
    unique_seeds = tuple(dict.fromkeys(required_seeds))
    unique_lr_seeds = tuple(dict.fromkeys(lowres_seeds))
    if (not allow_stub) and (set(unique_seeds) != {1, 2, 3} or set(unique_lr_seeds) != {201, 202, 203} or (set(unique_seeds) & set(unique_lr_seeds))):
        out = dict(
            locked_preset=None,
            stage1_flags="",
            stage1_closure_flags="",
            h1_gate="INCOMPLETE",
            missing=[f"invalid_seed_whitelist(seeds={list(unique_seeds)}, lowres_seeds={list(unique_lr_seeds)})"],
            lock_reason="Stage 1 requires exact disjoint registered seeds {1,2,3} and lowres_seeds {201,202,203}.",
        )
        (stage1_dir / "stage1_lock_decision.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        return out
    req_cands = ("rung4_lmax25", "rung5a_lrhead1e4", "rung5b_scaled_dot")
    req_anchors = ("anchor_global_pointer", "anchor_biaffine", "anchor_bert_crf")
    cmeee_expected = {
        "rung4_lmax25":          dict(domain="medical", mode="none",           w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=None, scale_logits=False),
        "rung5a_lrhead1e4":      dict(domain="medical", mode="none",           w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=1e-4, scale_logits=False),
        "rung5b_scaled_dot":     dict(domain="medical", mode="none",           w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=None, scale_logits=True),
        "anchor_global_pointer": dict(domain="medical", mode="global_pointer", w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=None, scale_logits=False),
        "anchor_biaffine":       dict(domain="medical", mode="biaffine",       w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=None, scale_logits=False),
        "anchor_bert_crf":       dict(domain="medical", mode="bert_crf",       w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=1e-3, scale_logits=False),
    }
    missing = []
    preset_dev_f1 = {}
    preset_dev_pr = {}
    for k in req_cands + req_anchors:
        f1s, prs = [], []
        for sd in unique_seeds:
            r = _load_completed_run(stage1_dir / f"stage1_{k}_s{sd}", allow_stub=allow_stub, expected_job_fields=None if allow_stub else cmeee_expected[k])
            if r is None:
                missing.append(f"stage1_{k}_s{sd}")
                continue
            f1s.append(r["dev_raw"]["F1"] * 100.0)
            p, rec = r["dev_raw"]["P"], r["dev_raw"]["R"]
            if rec <= 0:
                missing.append(f"stage1_{k}_s{sd}(dev_R=0)")
            else:
                prs.append(p / rec)
        if len(f1s) == len(unique_seeds) and len(prs) == len(unique_seeds):
            preset_dev_f1[k] = statistics.mean(f1s)
            preset_dev_pr[k] = statistics.mean(prs)

    lowres_expected = {
        "flat_lr2e5": dict(mode="none", w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=None, scale_logits=False),
        "lrhead_1e4": dict(mode="none", w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=1e-4, scale_logits=False),
        "scaled_dot": dict(mode="none", w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=None, scale_logits=True),
    }
    lowres = {}
    for d in ("law", "medical"):
        for v in ("flat_lr2e5", "lrhead_1e4", "scaled_dot"):
            vals = []
            for sd in unique_lr_seeds:
                p_sub = stage1_dir / "lowres_dev_check" / f"lowres_dev_{d}_600_{v}_s{sd}"
                p_root = stage1_dir / f"lowres_dev_{d}_600_{v}_s{sd}"
                exp_lr = None if allow_stub else dict(domain=d, **lowres_expected[v])
                r = _load_completed_run(p_sub, allow_stub=allow_stub, expected_job_fields=exp_lr) or _load_completed_run(p_root, allow_stub=allow_stub, expected_job_fields=exp_lr)
                if r is None:
                    missing.append(f"lowres_dev_{d}_600_{v}_s{sd}")
                elif r["dev_raw"]["R"] <= 0:
                    missing.append(f"lowres_dev_{d}_600_{v}_s{sd}(dev_R=0)")
                else:
                    vals.append(r["dev_raw"]["F1"] * 100.0)
            if len(vals) == len(unique_lr_seeds):
                lowres[(d, v)] = statistics.mean(vals)

    if missing:
        out = dict(
            locked_preset=None,
            stage1_flags="",
            stage1_closure_flags="",
            h1_gate="INCOMPLETE",
            missing=missing,
            lock_reason=f"Stage 1 incomplete ({len(missing)} missing/invalid per-seed items); cannot issue GO.",
        )
        (stage1_dir / "stage1_lock_decision.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    r4_cmeee = preset_dev_f1["rung4_lmax25"]
    r5a_cmeee = preset_dev_f1["rung5a_lrhead1e4"]
    r5b_cmeee = preset_dev_f1["rung5b_scaled_dot"]

    anchors = {k: preset_dev_f1[k] for k in req_anchors}
    best_anchor_name = max(anchors, key=anchors.get)
    best_anchor_dev = anchors[best_anchor_name]

    # Unbiased selection (v3.11): select whichever candidate in {rung4_lmax25, rung5a_lrhead1e4,
    # rung5b_scaled_dot} achieves the highest unweighted mean dev_F1 (raw unrounded floats)
    # across {Full-CMeEE, law:600, medical:600}.
    cand_scores_raw = {}
    for pname, cmeee_v, vkey in [
        ("rung4_lmax25",      r4_cmeee,  "flat_lr2e5"),
        ("rung5a_lrhead1e4",  r5a_cmeee, "lrhead_1e4"),
        ("rung5b_scaled_dot", r5b_cmeee, "scaled_dot"),
    ]:
        parts = [cmeee_v, lowres[("law", vkey)], lowres[("medical", vkey)]]
        cand_scores_raw[pname] = statistics.mean(parts)
    cand_scores = {k: round(v, 3) for k, v in cand_scores_raw.items()}
    locked = max(cand_scores_raw, key=cand_scores_raw.get)
    reason = f"Selected highest unweighted mean dev_F1 across {{Full-CMeEE, law:600, medical:600}}: {cand_scores}."

    flag_map = {
        "rung4_lmax25":      ("", ""),
        "rung5a_lrhead1e4":  ("--lr-head 1e-4", "--closure-lr-head 1e-4"),
        "rung5b_scaled_dot": ("--scale-logits", "--closure-scale-logits"),
    }
    stage1_flags, closure_flags = flag_map[locked]

    locked_cmeee_dev = preset_dev_f1[locked]
    pr_ratio = preset_dev_pr[locked]
    pr_ok = (0.80 <= pr_ratio <= 1.25)
    gap_ok = locked_cmeee_dev >= (best_anchor_dev - 3.0)
    # Absolute floor evaluated strictly on raw unrounded floats (prevents 49.99999 rounding to 50.0)
    abs_floor_ok = (best_anchor_dev >= 50.0) and (locked_cmeee_dev >= 50.0)
    gate = "GO" if (gap_ok and pr_ok and abs_floor_ok) else "NO_GO"

    # C8: Rung 0 historical 32.9 F1 reproduction check (reads legacy v16 provenance file if present)
    leg_path = stage1_dir / "stage1_legacy_v16_provenance.json"
    if leg_path.exists():
        leg_rows = json.loads(leg_path.read_text(encoding="utf-8"))
        r0_legacy_test = round(statistics.mean(r["test_F1"] for r in leg_rows), 2) if leg_rows else None
    else:
        r0_legacy_test = None
    r0_repro_ok = (r0_legacy_test is not None) and (abs(r0_legacy_test - 32.9) <= 3.0)
    r0_clean_runs = [_load_completed_run(stage1_dir / f"stage1_rung0_v16_exact_s{sd}", allow_stub=allow_stub) for sd in unique_seeds]
    r0_clean_runs = [r for r in r0_clean_runs if r is not None]
    r0_clean_test = round(statistics.mean(r["test_raw"]["F1"] * 100.0 for r in r0_clean_runs), 2) if r0_clean_runs else None

    out = dict(
        locked_preset=locked,
        stage1_flags=stage1_flags,
        stage1_closure_flags=closure_flags,
        lock_reason=reason,
        candidate_mean_dev_f1=cand_scores,
        locked_cmeee_dev_f1=round(locked_cmeee_dev, 4),
        best_anchor=best_anchor_name,
        best_anchor_dev_f1=round(best_anchor_dev, 4),
        locked_dev_pr_ratio=round(pr_ratio, 4),
        h1_gate=gate,
        h1_gate_checks=dict(within_3pt_of_best_anchor=gap_ok, dev_pr_ratio_in_0p8_1p25=pr_ok, abs_dev_f1_ge_50=abs_floor_ok),
        rung0_repro_audit=dict(
            legacy_v16_rung0_test_f1=r0_legacy_test,
            clean_v2_rung0_test_f1=r0_clean_test,
            within_32p9_pm3=r0_repro_ok,
        ),
    )
    (stage1_dir / "stage1_lock_decision.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage1-dir", type=Path, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--lowres-seeds", nargs="+", type=int, default=[201, 202, 203])
    args = ap.parse_args()
    out = decide(args.stage1_dir, required_seeds=tuple(args.seeds), lowres_seeds=tuple(args.lowres_seeds))
    print(f"# Stage 1 Lock Decision ({args.stage1_dir})")
    if out["h1_gate"] == "INCOMPLETE":
        print(f"# H1 Gate: INCOMPLETE | Missing: {', '.join(out['missing'])}")
        print('export H1_GATE="INCOMPLETE"')
        sys.exit(3)
    print(f"# Locked: {out['locked_preset']} | H1 Gate: {out['h1_gate']} | Dev P/R={out['locked_dev_pr_ratio']}")
    print(f"# Reason: {out['lock_reason']}")
    print(f'export STAGE1_FLAGS="{out["stage1_flags"]}"')
    print(f'export STAGE1_CLOSURE_FLAGS="{out["stage1_closure_flags"]}"')
    print(f'export H1_GATE="{out["h1_gate"]}"')
    if out["h1_gate"] != "GO":
        sys.exit(2)


if __name__ == "__main__":
    main()
