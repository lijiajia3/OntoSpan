#!/usr/bin/env python3
"""Stage 1 (R1-C1 + R1-C2): Full-CMeEE Single-Factor Attribution Ladder & Same-Split SOTA Anchors.

Strictly runs ONLY on the no-ontology baseline (`none`) and external SOTA anchors
(GlobalPointer, Biaffine, BERT-CRF) — zero ontology arms are touched in Stage 1.
Every rung changes exactly ONE factor so the jump from ~32.9 F1 to ~60 F1 is
100% attributed without hidden confounders:

  Rung 0 (`rung0_v16_exact`)    : Exact v16 protocol (w_null=0.1, rho=5, ep=5, L_max=10, len=160, flat lr=2e-5)
  Rung 1 (logged from Rung 0)   : + dev threshold tau* calibration ONLY (zero retraining)
  Rung 2 (`rung2_unbiased_loss`): + unbiased full-span MLE (w_null=1.0, rho=0; still ep=5, L_max=10, len=160, lr=2e-5)
  Rung 3 (`rung3_converged`)    : + early stopping to convergence (max_ep=15, pat=4; still L_max=10, len=160, lr=2e-5)
  Rung 4 (`rung4_lmax25`)       : + span & length cap (L_max=25, len=256; still flat lr=2e-5, zero optimizer tricks)
  Rung 5a (`rung5a_lrhead1e4`)  : Diagnostic: Rung 4 + head LR 1e-4
  Rung 5b (`rung5b_scaled_dot`) : Diagnostic: Rung 4 + 1/sqrt(d) bilinear logit scaling

  Same-Split External Anchors (exact same clean gold-only 15,000 / 2,500 / 2,500 CMeEE-V2 split):
    - `anchor_global_pointer`   : Vectorized GlobalPointerNER (L_max=25, len=256, w_null=1.0, rho=0, lr=2e-5)
    - `anchor_biaffine`         : Vectorized BiaffineNER (L_max=25, len=256, w_null=1.0, rho=0, lr=2e-5)
    - `anchor_bert_crf`         : BertCRF (len=256, lr=2e-5, lr_head=1e-3)

Optional `--include-lowres-dev-check` also checks `none` dev F1 on `law:600` &
`medical:600` (3 seeds) for `lr=2e-5` vs `lr_head=1e-4` vs `1/sqrt(d)` so we can
verify low-resource convergence purely on `none` dev BEFORE locking Stage 2.

Usage:
  python3 exp1_cmeee_calibrated.py --data-dir ./data --out-dir ./runs_stage1_cmeee
  python3 exp1_cmeee_calibrated.py --data-dir ./data --out-dir ./runs_stage1_dry --dry-run
"""
import argparse
import statistics
from pathlib import Path

import calibrated_engine as ce
import ontospan_experiment as legacy

ENCODER = "hfl/chinese-macbert-base"
REV = "a986e004d2a7f2a1c2f5a3edef4e20604a974ed1"
DEFAULT_SEEDS = [1, 2, 3]
DEFAULT_LOWRES_SEEDS = [201, 202, 203]  # Strictly disjoint from Stage 2 confirmatory seeds (1..24)

PRESETS = {
    # Single-factor cumulative ladder (strictly `none`, flat AdamW lr=2e-5, no warmup/clip)
    "rung0_v16_exact":       dict(mode="none",           w_null=0.1, rho=5, lmax=10, max_length=160, lr=2e-5, lr_head=None, scale_logits=False, max_epochs=5,  patience=0, warmup_ratio=0.0, grad_clip=0.0),
    "rung2_unbiased_loss":   dict(mode="none",           w_null=1.0, rho=0, lmax=10, max_length=160, lr=2e-5, lr_head=None, scale_logits=False, max_epochs=5,  patience=0, warmup_ratio=0.0, grad_clip=0.0),
    "rung3_converged":       dict(mode="none",           w_null=1.0, rho=0, lmax=10, max_length=160, lr=2e-5, lr_head=None, scale_logits=False, max_epochs=15, patience=4, warmup_ratio=0.0, grad_clip=0.0),
    "rung4_lmax25":          dict(mode="none",           w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=None, scale_logits=False, max_epochs=15, patience=4, warmup_ratio=0.0, grad_clip=0.0),
    # Diagnostic checks (isolated single factors on top of Rung 4)
    "rung5a_lrhead1e4":      dict(mode="none",           w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=1e-4, scale_logits=False, max_epochs=15, patience=4, warmup_ratio=0.0, grad_clip=0.0),
    "rung5b_scaled_dot":     dict(mode="none",           w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=None, scale_logits=True,  max_epochs=15, patience=4, warmup_ratio=0.0, grad_clip=0.0),
    # Same-split SOTA external anchors
    "anchor_global_pointer": dict(mode="global_pointer", w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=None, scale_logits=False, max_epochs=15, patience=4, warmup_ratio=0.0, grad_clip=0.0),
    "anchor_biaffine":       dict(mode="biaffine",       w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=None, scale_logits=False, max_epochs=15, patience=4, warmup_ratio=0.0, grad_clip=0.0),
    "anchor_bert_crf":       dict(mode="bert_crf",       w_null=1.0, rho=0, lmax=25, max_length=256, lr=2e-5, lr_head=1e-3, scale_logits=False, max_epochs=15, patience=4, warmup_ratio=0.0, grad_clip=0.0),
}

DEFAULT_PRESETS = [
    "rung0_v16_exact",
    "rung2_unbiased_loss",
    "rung3_converged",
    "rung4_lmax25",
    "rung5a_lrhead1e4",
    "rung5b_scaled_dot",
    "anchor_global_pointer",
    "anchor_biaffine",
    "anchor_bert_crf",
]


def _has_torchcrf() -> bool:
    try:
        import torchcrf  # noqa: F401
        return True
    except Exception:
        return False


def _mean_sd(vals):
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return round(m, 2), round(s, 2)


def run_lowres_dev_check(data_dir: Path, out_dir: Path, seeds: list[int], device: str, dry_run: bool, batch_size: int = 8, accum: int = 1):
    """Checks `none` dev F1 on law:600 & medical:600 (3 seeds) under flat lr=2e-5
    vs lr_head=1e-4 vs 1/sqrt(d) scaling, strictly without touching ontology arms."""
    variants = [
        ("flat_lr2e5",   dict(lr_head=None, scale_logits=False)),
        ("lrhead_1e4",   dict(lr_head=1e-4, scale_logits=False)),
        ("scaled_dot",   dict(lr_head=None, scale_logits=True)),
    ]
    rows = []
    for dom in ("law", "medical"):
        for vname, extra in variants:
            dev_f1s = []
            for sd in seeds:
                tr_cap, dv_cap, te_cap = (24, 12, 12) if dry_run else (600, 100, 300)
                data_tuple = ce.prepare_splits(data_dir, dom, tr_cap, dv_cap, te_cap, frac=1.0, seed=sd)
                jid = f"lowres_dev_{dom}_600_{vname}_s{sd}"
                job = dict(
                    id=jid,
                    family="stage1_lowres_dev_check",
                    domain=dom,
                    frac=1.0,
                    mode="none",
                    perturb="real",
                    seed=sd,
                    encoder=ENCODER,
                    encoder_revision=REV,
                    w_null=1.0,
                    rho=0,
                    lmax=10 if dry_run else 25,
                    max_length=128 if dry_run else 256,
                    lr=2e-5,
                    lr_type=None,
                    max_epochs=2 if dry_run else 25,
                    patience=2 if dry_run else 8,
                    warmup_ratio=0.0,
                    grad_clip=0.0,
                    gnn_depth=2,
                    lam=0.1,
                    gamma=1.0,
                    me_weight=1.0,
                    batch_size=4 if dry_run else batch_size,
                    accum=1 if dry_run else accum,
                    fast_spans=True,
                    type_mutex=False,
                    score_anchors=False,
                    identity_wbi=False,
                    fixed_tau=0.0,
                    tune_tau_during_es=False,
                    **extra,
                )
                enc_fac = (lambda: legacy.StubEncoder(hidden=32)) if dry_run else None
                res = ce.run_single_job(job, out_dir / "lowres_dev_check" / jid, device=device, data_tuple=data_tuple, encoder_factory=enc_fac)
                dev_f1s.append(res["dev_raw"]["F1"] * 100.0)
            m, s = _mean_sd(dev_f1s)
            rows.append(dict(domain=dom, variant=vname, n=len(dev_f1s), dev_f1_mean=m, dev_f1_sd=s))
    ce.dump_json(out_dir / "lowres_dev_check_summary.json", rows)
    print("\n=== STAGE 1 LOW-RESOURCE `none` DEV CHECK (600 train / 100 dev) ===")
    for r in rows:
        print(f"  {r['domain']:8s} {r['variant']:12s}: dev_F1 = {r['dev_f1_mean']:5.2f} ± {r['dev_f1_sd']:4.2f}")


def run_full_onto_closure(data_dir: Path, out_dir: Path, seeds: list[int], device: str, dry_run: bool, batch_size: int = 8, accum: int = 1, lr_head: float | None = None, scale_logits: bool = False):
    """Post-lock full-corpus closure (R1-C1c): runs LR-matched calibrated `none`,
    `none_lrtype1e3`, `implicit` (lr_type=1e-3), and `explicit` on clean gold-only
    full CMeEE-V2 (15,000/2,500/2,500) and full CAIL (4,198/525/524) AFTER Stage 1
    locks baseline hyperparameters."""
    rows = []
    closure_arms = [
        ("none",           "none",     {}),
        ("none_lrtype1e3", "none",     {"lr_type": 1e-3}),
        ("implicit",       "implicit", {"lam": 0.1, "lr_type": 1e-3}),
        ("explicit",       "explicit", {}),
    ]
    for dom in ("medical", "law"):
        for tag, mode, extra in closure_arms:
            f1s = []
            for sd in seeds:
                tr_cap, dv_cap, te_cap = (30, 12, 12) if dry_run else (0, 0, 0)
                data_tuple = ce.prepare_splits(data_dir, dom, tr_cap, dv_cap, te_cap, frac=1.0, seed=sd)
                jid = f"full_closure_{dom}_{tag}_s{sd}"
                job = dict(
                    id=jid,
                    family="stage1_full_onto_closure",
                    domain=dom,
                    frac=1.0,
                    mode=mode,
                    perturb="real",
                    seed=sd,
                    encoder=ENCODER,
                    encoder_revision=REV,
                    w_null=1.0,
                    rho=0,
                    lmax=10 if dry_run else 25,
                    max_length=128 if dry_run else 256,
                    lr=2e-5,
                    lr_head=lr_head,
                    lr_type=None,
                    scale_logits=scale_logits,
                    identity_wbi=False,
                    max_epochs=2 if dry_run else 15,
                    patience=2 if dry_run else 4,
                    warmup_ratio=0.0,
                    grad_clip=0.0,
                    gnn_depth=2,
                    lam=0.1,
                    gamma=1.0,
                    me_weight=1.0,
                    batch_size=4 if dry_run else batch_size,
                    accum=1 if dry_run else accum,
                    fast_spans=True,
                    type_mutex=False,
                    score_anchors=False,
                    fixed_tau=0.0,
                    tune_tau_during_es=False,
                )
                job.update(extra)
                enc_fac = (lambda: legacy.StubEncoder(hidden=32)) if dry_run else None
                res = ce.run_single_job(job, out_dir / "full_closure" / jid, device=device, data_tuple=data_tuple, encoder_factory=enc_fac)
                f1s.append(res["test_raw"]["F1"] * 100.0)
            m, s = _mean_sd(f1s)
            rows.append(dict(domain=dom, arm=tag, mode=mode, n=len(f1s), test_f1_mean=m, test_f1_sd=s))
    ce.dump_json(out_dir / "full_onto_closure_summary.json", rows)
    print("\n=== FULL-CORPUS ONTOLOGY CLOSURE (Full Clean CMeEE-V2 & Full CAIL) ===")
    for r in rows:
        print(f"  {r['domain']:8s} {r['arm']:15s}: test_F1 = {r['test_f1_mean']:5.2f} ± {r['test_f1_sd']:4.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--legacy-data-dir", type=Path, default=None, help="Optional legacy v16 data dir to run historical 32.9 F1 provenance check (rung0_legacy_v16)")
    ap.add_argument("--out-dir", type=Path, default=Path("./runs_stage1_cmeee"))
    ap.add_argument("--presets", nargs="+", default=DEFAULT_PRESETS, choices=list(PRESETS.keys()))
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--lowres-seeds", nargs="+", type=int, default=DEFAULT_LOWRES_SEEDS, help="Disjoint seeds for Stage 1 low-resource dev selection check (default: 201 202 203)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--include-lowres-dev-check", action="store_true", help="Also run `none`-only dev check on law:600 & medical:600")
    ap.add_argument("--run-full-onto", action="store_true", help="Post-lock full-corpus none/implicit/explicit closure on CMeEE & CAIL")
    ap.add_argument("--closure-lr-head", type=float, default=None)
    ap.add_argument("--closure-scale-logits", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Fast CPU smoke test with StubEncoder & 30 sentences")
    args = ap.parse_args()

    device = "cpu" if args.dry_run else args.device
    seeds = args.seeds[:2] if args.dry_run else args.seeds
    lowres_seeds = args.lowres_seeds[:2] if args.dry_run else args.lowres_seeds
    presets = list(args.presets)
    if "anchor_bert_crf" in presets and not _has_torchcrf():
        if args.dry_run:
            print("[WARN] pytorch-crf (torchcrf) is not installed; skipping anchor_bert_crf in --dry-run.", flush=True)
            presets = [p for p in presets if p != "anchor_bert_crf"]
        else:
            raise RuntimeError("pytorch-crf (torchcrf) is required for pre-registered anchor_bert_crf; install via `pip install pytorch-crf`.")

    if args.run_full_onto:
        # Post-lock full-corpus closure ONLY — never overwrite Stage 1's stage1_summary.json!
        run_full_onto_closure(
            args.data_dir,
            args.out_dir,
            seeds,
            device=device,
            dry_run=args.dry_run,
            batch_size=args.batch_size,
            accum=args.accum,
            lr_head=args.closure_lr_head,
            scale_logits=args.closure_scale_logits,
        )
        return

    per_run = []
    agg_summary = []

    for pname in presets:
        cfg = dict(PRESETS[pname])
        if args.dry_run:
            cfg["max_epochs"] = 2
            cfg["patience"] = 2 if cfg["patience"] else 0
            cfg["lmax"] = min(cfg["lmax"], 10)
            cfg["max_length"] = min(cfg["max_length"], 128)
        p_rows = []
        for seed in seeds:
            tr_cap, dv_cap, te_cap = (30, 12, 12) if args.dry_run else (0, 0, 0)
            data_tuple = ce.prepare_splits(args.data_dir, "medical", tr_cap, dv_cap, te_cap, frac=1.0, seed=seed)
            job = dict(
                id=f"stage1_{pname}_s{seed}",
                family="stage1_cmeee_ladder",
                domain="medical",
                frac=1.0,
                perturb="real",
                seed=seed,
                encoder=ENCODER,
                encoder_revision=REV,
                gnn_depth=2,
                lam=0.1,
                gamma=1.0,
                me_weight=1.0,
                lr_type=None,
                batch_size=4 if args.dry_run else args.batch_size,
                accum=args.accum,
                fast_spans=True,
                type_mutex=False,
                score_anchors=False,
                identity_wbi=False,
                fixed_tau=0.0,
                tune_tau_during_es=False,
                **cfg,
            )
            enc_fac = (lambda: legacy.StubEncoder(hidden=32)) if args.dry_run else None
            res = ce.run_single_job(job, args.out_dir / job["id"], device=device, data_tuple=data_tuple, encoder_factory=enc_fac)
            row = dict(
                preset=pname,
                seed=seed,
                best_epoch=res["best_epoch"],
                epochs_run=res["epochs_run"],
                stopped_early=res["stopped_early"],
                dev_F1=round(res["dev_raw"]["F1"] * 100, 2),
                test_F1=round(res["test_raw"]["F1"] * 100, 2),
                P=round(res["test_raw"]["P"] * 100, 2),
                R=round(res["test_raw"]["R"] * 100, 2),
                reach_F1=round(res["test_reach_raw"]["F1"] * 100, 2),
                reachable_pct=res["test_coverage"]["reachable_pct"],
                tau_star=res["tau_star"],
                cal_dev_F1=round(res["dev_calibrated"]["F1"] * 100, 2),
                cal_test_F1=round(res["test_calibrated"]["F1"] * 100, 2),
                cal_P=round(res["test_calibrated"]["P"] * 100, 2),
                cal_R=round(res["test_calibrated"]["R"] * 100, 2),
                fp=res.get("test_error_breakdown_raw", {}).get("fp"),
                br_tw=res.get("test_error_breakdown_raw", {}).get("boundary_right_type_wrong"),
            )
            per_run.append(row)
            p_rows.append(row)

        df1_m, df1_s = _mean_sd([r["dev_F1"] for r in p_rows])
        tf1_m, tf1_s = _mean_sd([r["test_F1"] for r in p_rows])
        p_m, _ = _mean_sd([r["P"] for r in p_rows])
        r_m, _ = _mean_sd([r["R"] for r in p_rows])
        rf1_m, _ = _mean_sd([r["reach_F1"] for r in p_rows])
        cf1_m, cf1_s = _mean_sd([r["cal_test_F1"] for r in p_rows])
        agg_summary.append(
            dict(
                preset=pname,
                n=len(p_rows),
                mean_best_ep=round(statistics.mean(r["best_epoch"] for r in p_rows), 1),
                dev_F1_mean=df1_m,
                dev_F1_sd=df1_s,
                test_F1_mean=tf1_m,
                test_F1_sd=tf1_s,
                P_mean=p_m,
                R_mean=r_m,
                reach_F1_mean=rf1_m,
                reachable_pct=p_rows[0]["reachable_pct"],
                cal_test_F1_mean=cf1_m,
                cal_test_F1_sd=cf1_s,
            )
        )

    ce.dump_json(args.out_dir / "stage1_summary.json", dict(aggregate=agg_summary, per_run=per_run))
    print("\n=== STAGE 1: FULL-CMeEE SINGLE-FACTOR ATTRIBUTION LADDER & SOTA ANCHORS ===")
    print(f"{'Preset':22s} {'N':>2s} {'Ep':>4s} {'DevF1':>11s} {'TestF1':>11s} {'P':>6s} {'R':>6s} {'ReachF1':>8s} {'Reach%':>7s} {'+tau*F1':>11s}")
    for r in agg_summary:
        print(
            f"{r['preset']:22s} {r['n']:2d} {r['mean_best_ep']:4.1f} "
            f"{r['dev_F1_mean']:5.2f}±{r['dev_F1_sd']:4.2f} "
            f"{r['test_F1_mean']:5.2f}±{r['test_F1_sd']:4.2f} "
            f"{r['P_mean']:6.2f} {r['R_mean']:6.2f} {r['reach_F1_mean']:8.2f} {r['reachable_pct']:6.2f}% "
            f"{r['cal_test_F1_mean']:5.2f}±{r['cal_test_F1_sd']:4.2f}"
        )

    if args.legacy_data_dir is not None:
        cfg_leg = dict(PRESETS["rung0_v16_exact"])
        if args.dry_run:
            cfg_leg["max_epochs"] = 2
            cfg_leg["lmax"] = 10
            cfg_leg["max_length"] = 128
        leg_rows = []
        for seed in seeds:
            tr_cap, dv_cap, te_cap = (30, 12, 12) if args.dry_run else (0, 0, 0)
            data_tuple = ce.prepare_splits(args.legacy_data_dir, "medical", tr_cap, dv_cap, te_cap, frac=1.0, seed=seed)
            job = dict(
                id=f"stage1_rung0_legacy_v16_s{seed}",
                family="stage1_legacy_v16_provenance",
                domain="medical",
                frac=1.0,
                perturb="real",
                seed=seed,
                encoder=ENCODER,
                encoder_revision=REV,
                gnn_depth=2,
                lam=0.1,
                gamma=1.0,
                me_weight=1.0,
                lr_type=None,
                batch_size=4 if args.dry_run else args.batch_size,
                accum=args.accum,
                fast_spans=True,
                type_mutex=False,
                score_anchors=False,
                identity_wbi=False,
                fixed_tau=0.0,
                tune_tau_during_es=False,
                **cfg_leg,
            )
            enc_fac = (lambda: legacy.StubEncoder(hidden=32)) if args.dry_run else None
            res = ce.run_single_job(job, args.out_dir / job["id"], device=device, data_tuple=data_tuple, encoder_factory=enc_fac)
            leg_rows.append(dict(seed=seed, test_F1=round(res["test_raw"]["F1"] * 100, 2), P=round(res["test_raw"]["P"] * 100, 2), R=round(res["test_raw"]["R"] * 100, 2)))
        ce.dump_json(args.out_dir / "stage1_legacy_v16_provenance.json", leg_rows)

    if args.include_lowres_dev_check:
        run_lowres_dev_check(args.data_dir, args.out_dir, lowres_seeds, device=device, dry_run=args.dry_run, batch_size=args.batch_size, accum=args.accum)


if __name__ == "__main__":
    main()
