#!/usr/bin/env python3
"""Stages 2 & 3 (v3.13 Final Freeze): Calibrated 12/24-Seed Paired Grid on MacBERT & RoBERTa.

Focused confirmatory design:
  - Fresh seeds ONLY: SEEDS_12 = 1..12, SEEDS_24 = 1..24 (excludes pre-freeze diag seed 42).
  - Stage 2 (MacBERT, --priority P0, 732 jobs):
      * 4 Primary Core Cells (m=8 primary Holm family, 624 jobs): `law:600` (24 seeds core /
        12 extra incl. Algorithm-1 `explicit_onto` real/removed/flipped = 276 jobs),
        `medical:180` (96 jobs), `medical:600` (132 jobs), `tcm:600` (120 jobs).
      * 1 Secondary Lower-Resource Live-ME Stress-Test Cell (NOT in m=8 primary Holm family):
        `law:180` (12 seeds x 9 core arms = 108 jobs).
  - Stage 3 (RoBERTa, --priority roberta --arm-set core --no-law24, 180 jobs): 2 Headline Cells
    (`law:600`, `medical:600`, 12 seeds).
  - Strict LR matching: `explicit` vs `none` (locked head LR: 2e-5 or 1e-4);
    `implicit` & `explicit_onto` vs `none_lrtype1e3` (lr_type=1e-3).
  - Strict ME-only edge removal: `anchors_only_no_me` on `tcm` & `medical` (keeps all anchors
    and `is-a` positive edges intact); `removed`/`flipped_sign` on `law` (all 3 ontology edges,
    1 of which connects gold-labeled `犯罪嫌疑人 ⊥ 受害人`).
  - Zero-cost undiluted `law` endpoints (`law:600` & `law:180`): ME-pair micro-F1
    (`{犯罪嫌疑人, 受害人}`) AND paired directional confusion delta (`犯罪嫌疑人 <-> 受害人`,
    span count unit — all F1 TOST keys stripped), alongside full-test F1.
  - Strict per-endpoint completeness & `COMPLETE.json` + encoder verification gates.
"""

import argparse
import json
import statistics
from pathlib import Path

import calibrated_engine as ce
import ontospan_experiment as legacy

SEEDS_12 = list(range(1, 13))
SEEDS_24 = list(range(1, 25))

ENCODERS = {
    "macbert": ("hfl/chinese-macbert-base", "a986e004d2a7f2a1c2f5a3edef4e20604a974ed1"),
    "roberta": ("hfl/chinese-roberta-wwm-ext", "5c58d0b8ec1d9014354d691c538661bf00bfdb44"),
}

CORE_CELL_SET = {"law_600", "medical_180", "medical_600", "tcm_600"}
PRIORITY_CELLS = {
    "P0": ["law:600", "law:180", "medical:180", "medical:600", "tcm:600"],
    "roberta": ["law:600", "medical:600"],
}

# Arms expanded to 24 seeds on law:600 (Step 1 LR-matched baselines + Step 2 matched controls)
LAW600_24_TAGS = {"none", "none_lrtype1e3", "implicit", "implicit_removed", "implicit_flipped", "explicit", "removed", "flipped_sign"}


def arms_for_cell(domain: str, n_train: int, arm_set: str, include_mechanistic: bool):
    me_rem_perturb = "removed" if domain == "law" else "anchors_only_no_me"

    if arm_set == "core":
        # Stage 3 RoBERTa headline arms (LR-matched baselines & matched controls)
        arms = [
            ("none",     "real",         "none",             {}),
            ("none",     "real",         "none_lrtype1e3",   {"lr_type": 1e-3}),
            ("implicit", "real",         "implicit",         {"lam": 0.1, "lr_type": 1e-3}),
            ("implicit", me_rem_perturb, "implicit_removed", {"lam": 0.1, "lr_type": 1e-3}),
            ("explicit", "real",         "explicit",         {}),
            ("explicit", me_rem_perturb, "removed",          {}),
        ]
        if domain == "law":
            arms.append(("explicit", "flipped_sign", "flipped_sign",     {}))
            arms.append(("implicit", "flipped_sign", "implicit_flipped", {"lam": 0.1, "lr_type": 1e-3}))
        else:
            arms.append(("explicit", "random_sign", "randsign", {}))
        return arms

    # Stage 2 MacBERT core-4 arms
    arms = [
        ("none",     "real",         "none",             {}),
        ("none",     "real",         "none_lrtype1e3",   {"lr_type": 1e-3}),
        ("implicit", "real",         "implicit",         {"lam": 0.1, "lr_type": 1e-3}),
        ("implicit", me_rem_perturb, "implicit_removed", {"lam": 0.1, "lr_type": 1e-3}),
        ("explicit", "real",         "explicit",         {}),
        ("explicit", me_rem_perturb, "removed",          {}),
        ("sgcn",     "real",         "sgcn",             {}),
    ]
    if domain == "law":
        arms.append(("explicit", "flipped_sign", "flipped_sign",     {}))
        arms.append(("implicit", "flipped_sign", "implicit_flipped", {"lam": 0.1, "lr_type": 1e-3}))
    else:
        arms.append(("explicit", "random_sign", "randsign", {}))

    if include_mechanistic and n_train == 600:
        if domain == "law":
            arms.append(("global_pointer", "real",         "global_pointer",        {}))  # C10 low-res anchor
            arms.append(("implicit",       "real",         "implicit_lam001",       {"lam": 0.01, "lr_type": 1e-3}))  # R3.23 sensitivity
            arms.append(("implicit",       "real",         "implicit_lam10",        {"lam": 1.0,  "lr_type": 1e-3}))  # R3.23 sensitivity
            arms.append(("explicit_onto",  "real",         "explicit_onto",         {"lam": 0.1,  "lr_type": 1e-3}))  # Stage4<->Stage2 Algorithm 1 bridge
            arms.append(("explicit_onto",  "removed",      "explicit_onto_removed", {"lam": 0.1,  "lr_type": 1e-3}))  # Algorithm 1 ME-removed control
            arms.append(("explicit_onto",  "flipped_sign", "explicit_onto_flipped", {"lam": 0.1,  "lr_type": 1e-3}))  # Algorithm 1 sign-flipped control
        elif domain == "medical":
            arms.append(("explicit",       "real",               "explicit_anchors",         {"score_anchors": True}))  # R3.1 path ablation
            arms.append(("explicit",       "anchors_only_no_me", "explicit_anchors_removed", {"score_anchors": True}))  # R3.1 ME-only removal
            arms.append(("global_pointer", "real",               "global_pointer",           {}))  # C10 low-res anchor
        elif domain == "tcm":
            arms.append(("explicit", "real",               "explicit_anchors",         {"score_anchors": True}))  # R3.1 + H4
            arms.append(("explicit", "anchors_only_no_me", "explicit_anchors_removed", {"score_anchors": True}))  # R3.1 + H4
    return arms


def parse_cells(cell_specs: list[str]):
    out = []
    for sp in cell_specs:
        dom, n_str = sp.split(":")
        n = int(n_str)
        out.append((dom, n, round(n / 600.0, 4)))
    return out


def _extract_live_law_cos(r: dict):
    pairs = r.get("geometry", {}).get("best", {}).get("type_pairs", [])
    for p in pairs:
        if set(p["pair"]) == {"犯罪嫌疑人", "受害人"}:
            return p.get("raw_cos"), p.get("effective_cos"), p.get("scorer_cos")
    return None, None, None


def _extract_law_me_pair_f1(r: dict) -> float | None:
    pt = r.get("test_per_type_raw")
    if not isinstance(pt, dict):
        return None
    tp = sum(pt.get(t, {}).get("tp", 0) for t in ("犯罪嫌疑人", "受害人"))
    fp = sum(pt.get(t, {}).get("fp", 0) for t in ("犯罪嫌疑人", "受害人"))
    fn = sum(pt.get(t, {}).get("fn", 0) for t in ("犯罪嫌疑人", "受害人"))
    return 200.0 * tp / max(1, 2 * tp + fp + fn)


def _extract_law_me_confusions(r: dict) -> int | None:
    lmc = r.get("test_error_breakdown_raw", {}).get("live_me_confusion", {})
    for v in lmc.values():
        if set(v.get("pair", [])) == {"犯罪嫌疑人", "受害人"}:
            return int(v["a_to_b"] + v["b_to_a"])
    return None


def analyze_runs(
    out_dir: Path,
    cells,
    seeds_12: list[int],
    seeds_24: list[int],
    arm_set: str,
    include_mechanistic: bool,
    tost_delta: float = 2.0,
    encoder: str = "macbert",
    expect_law24: bool = True,
    allow_stub: bool = False,
    expected_cfg: dict | None = None,
    data_dir: Path | None = None,
):
    runs = {}
    ep_hits_max = 0
    total_runs = 0
    # Deduplicate cells & seed lists so repeated CLI args can never inflate counts
    cells = list(dict.fromkeys(cells))
    seeds_12 = list(dict.fromkeys(seeds_12))
    seeds_24 = list(dict.fromkeys(seeds_24))
    all_seeds = sorted(set(seeds_12) | (set(seeds_24) if expect_law24 else set()))
    enc_name_expected, enc_rev_expected = ENCODERS[encoder]

    # Cache exact expected split data_digest per (domain, n_tr, seed) when data_dir is supplied
    split_digests = {}
    if data_dir is not None and not allow_stub:
        for dom, n_tr, frac in cells:
            cell_sds = seeds_24 if (dom == "law" and n_tr == 600 and expect_law24) else seeds_12
            for sd in cell_sds:
                tr_r, dv_r, ev_r, _, _ = ce.prepare_splits(data_dir, dom, 600, 100, 0, frac=frac, seed=sd)
                split_digests[(dom, n_tr, sd)] = ce._split_content_digest(tr_r, dv_r, ev_r)

    for dom, n_tr, frac in cells:
        arms = arms_for_cell(dom, n_tr, arm_set, include_mechanistic)
        for mode, perturb, tag, extra in arms:
            arm_sds = seeds_24 if (dom == "law" and n_tr == 600 and expect_law24 and tag in LAW600_24_TAGS) else seeds_12
            for sd in arm_sds:
                jid = f"exp2_{dom}_{n_tr}_{tag}_s{sd}"
                rdir = out_dir / jid
                exp_fields = None
                if expected_cfg is not None:
                    exp_fields = dict(expected_cfg)
                    exp_fields.update(domain=dom, mode=mode, perturb=perturb, seed=sd)
                    exp_fields.update(extra)
                r = ce.verify_completed_run(
                    rdir,
                    expected_encoder=enc_name_expected,
                    expected_revision=enc_rev_expected,
                    allow_stub=allow_stub,
                    expected_data_digest=split_digests.get((dom, n_tr, sd)),
                    expected_job_fields=exp_fields,
                )
                if r is None:
                    continue
                runs[(dom, n_tr, tag, sd)] = r
                total_runs += 1
                if r["best_epoch"] == r["job"]["max_epochs"]:
                    ep_hits_max += 1

    print(f"\n=== CALIBRATED ANALYSIS ({total_runs} completed runs; encoder={encoder}; primary=full-test) ===")
    if total_runs:
        print(f"Final-epoch selection rate: {ep_hits_max}/{total_runs} ({100.0 * ep_hits_max / total_runs:.1f}%)")

    summary_arms = {}
    competence_audit = {}
    paired_rows = []
    law_me_endpoints = []
    h4_endpoint = None

    for dom, n_tr, _ in cells:
        ckey = f"{dom}_{n_tr}"
        summary_arms[ckey] = {}
        arms = arms_for_cell(dom, n_tr, arm_set, include_mechanistic)

        print(f"\n--- Cell: {dom} @ {n_tr} train sentences ---")
        print(f"{'Arm':25s} {'N':>3s} {'FullF1 (mean±sd)':>17s} {'DedupF1':>7s} {'P':>6s} {'R':>6s} {'MeanEp':>6s}")
        for _, _, tag, _ in arms:
            arm_sds = seeds_24 if (dom == "law" and n_tr == 600 and expect_law24 and tag in LAW600_24_TAGS) else seeds_12
            rs = [runs[(dom, n_tr, tag, s)] for s in arm_sds if (dom, n_tr, tag, s) in runs]
            if not rs:
                continue
            f1s = [r["test_raw"]["F1"] * 100 for r in rs]
            ddp = [r["test_dedup_raw"]["F1"] * 100 for r in rs if r.get("test_dedup_raw")]
            ps = [r["test_raw"]["P"] * 100 for r in rs]
            recs = [r["test_raw"]["R"] * 100 for r in rs]
            eps = [r["best_epoch"] for r in rs]
            sd_f1 = statistics.stdev(f1s) if len(f1s) > 1 else 0.0
            arm_info = dict(
                n=len(rs),
                f1_mean=round(statistics.mean(f1s), 2),
                f1_sd=round(sd_f1, 2),
                dedup_f1_mean=round(statistics.mean(ddp), 2) if ddp else None,
                p_mean=round(statistics.mean(ps), 2),
                r_mean=round(statistics.mean(recs), 2),
                mean_best_ep=round(statistics.mean(eps), 2),
            )
            br_tw_list = [r["test_error_breakdown_raw"]["boundary_right_type_wrong"] for r in rs if r.get("test_error_breakdown_raw")]
            fp_list = [r["test_error_breakdown_raw"]["fp"] for r in rs if r.get("test_error_breakdown_raw")]
            if br_tw_list:
                arm_info["fp_mean"] = round(statistics.mean(fp_list), 1)
                arm_info["br_tw_mean"] = round(statistics.mean(br_tw_list), 1)
            if dom == "law":
                cos_vals = [_extract_live_law_cos(r) for r in rs]
                raws = [c[0] for c in cos_vals if c[0] is not None]
                scrs = [c[2] for c in cos_vals if c[2] is not None]
                if raws:
                    arm_info["law_raw_cos_mean"] = round(statistics.mean(raws), 4)
                    arm_info["law_scorer_cos_mean"] = round(statistics.mean(scrs), 4)
                me_f1s = [_extract_law_me_pair_f1(r) for r in rs]
                me_f1s = [x for x in me_f1s if x is not None]
                if me_f1s:
                    arm_info["law_me_pair_f1_mean"] = round(statistics.mean(me_f1s), 2)
                confs = [_extract_law_me_confusions(r) for r in rs]
                confs = [x for x in confs if x is not None]
                if confs:
                    arm_info["law_me_confusions_mean"] = round(statistics.mean(confs), 2)
                cent = [
                    v["centroid_cos"]
                    for r in rs
                    for v in (r.get("geometry", {}).get("test_span_centroids") or {}).values()
                    if set(v.get("pair", [])) == {"犯罪嫌疑人", "受害人"}
                ]
                if cent:
                    arm_info["law_span_centroid_cos_mean"] = round(statistics.mean(cent), 4)
            summary_arms[ckey][tag] = arm_info
            dd_str = f"{arm_info['dedup_f1_mean']:7.2f}" if arm_info["dedup_f1_mean"] is not None else "      -"
            print(
                f"{tag:25s} {len(rs):3d} {statistics.mean(f1s):7.2f} ± {sd_f1:5.2f} "
                f"{dd_str} {statistics.mean(ps):6.2f} {statistics.mean(recs):6.2f} {statistics.mean(eps):6.2f}"
            )

        # Low-resource competence gate audit on BOTH LR-matched baselines (`none` AND `none_lrtype1e3`),
        # using raw unrounded floats (GlobalPointer required on Stage 2 MacBERT law:600 & medical:600)
        exp_seeds_cell = seeds_24 if (ckey == "law_600" and expect_law24) else seeds_12
        none_rs = [runs[(dom, n_tr, "none", s)] for s in exp_seeds_cell if (dom, n_tr, "none", s) in runs]
        none_lr_rs = [runs[(dom, n_tr, "none_lrtype1e3", s)] for s in exp_seeds_cell if (dom, n_tr, "none_lrtype1e3", s) in runs]
        if none_rs:
            n_f1s = [r["test_raw"]["F1"] * 100.0 for r in none_rs]
            n_ps = [r["test_raw"]["P"] * 100.0 for r in none_rs]
            n_rs = [r["test_raw"]["R"] * 100.0 for r in none_rs]
            pr_ratio = statistics.mean(n_ps) / max(1e-6, statistics.mean(n_rs))
            collapsed = sum(1 for x in n_f1s if x < 20.0)
            needs_gp = (arm_set == "full" and include_mechanistic and ckey in ("law_600", "medical_600"))
            gp_gap_raw = None
            gp_common = [s for s in seeds_12 if (dom, n_tr, "global_pointer", s) in runs and (dom, n_tr, "none", s) in runs]
            if len(gp_common) == len(seeds_12) and len(seeds_12) >= 12:
                gp_gap_raw = statistics.mean(
                    (runs[(dom, n_tr, "none", s)]["test_raw"]["F1"] - runs[(dom, n_tr, "global_pointer", s)]["test_raw"]["F1"]) * 100.0
                    for s in gp_common
                )
            seeds_complete = (len(none_rs) >= len(exp_seeds_cell)) and (len(exp_seeds_cell) >= 12)
            pr_ok = (0.75 <= pr_ratio <= 1.33)
            collapse_ok = (collapsed == 0)
            gp_ok = (gp_gap_raw >= -5.0) if (needs_gp and gp_gap_raw is not None) else (not needs_gp)

            lr_f1s = [r["test_raw"]["F1"] * 100.0 for r in none_lr_rs]
            lr_ps = [r["test_raw"]["P"] * 100.0 for r in none_lr_rs]
            lr_rs = [r["test_raw"]["R"] * 100.0 for r in none_lr_rs]
            lr_pr_ratio = (statistics.mean(lr_ps) / max(1e-6, statistics.mean(lr_rs))) if none_lr_rs else None
            lr_collapsed = sum(1 for x in lr_f1s if x < 20.0) if none_lr_rs else None
            lr_seeds_complete = (len(none_lr_rs) >= len(exp_seeds_cell)) and (len(exp_seeds_cell) >= 12)
            lr_pr_ok = bool(lr_pr_ratio is not None and 0.75 <= lr_pr_ratio <= 1.33)
            lr_collapse_ok = bool(lr_collapsed == 0)
            lr_pass = bool(lr_seeds_complete and lr_pr_ok and lr_collapse_ok)

            competence_audit[ckey] = dict(
                n_seeds=len(none_rs),
                expected_seeds=len(exp_seeds_cell),
                seeds_complete=seeds_complete,
                none_f1_mean=round(statistics.mean(n_f1s), 2),
                none_pr_ratio=round(pr_ratio, 3),
                collapsed_seeds_lt20=collapsed,
                none_lrtype1e3_n_seeds=len(none_lr_rs),
                none_lrtype1e3_f1_mean=round(statistics.mean(lr_f1s), 2) if lr_f1s else None,
                none_lrtype1e3_pr_ratio=round(lr_pr_ratio, 3) if lr_pr_ratio is not None else None,
                none_lrtype1e3_collapsed_lt20=lr_collapsed,
                none_lrtype1e3_gate_pass=lr_pass,
                gp_required=needs_gp,
                gap_vs_global_pointer=round(gp_gap_raw, 2) if gp_gap_raw is not None else None,
                competence_gate_pass=bool(seeds_complete and pr_ok and collapse_ok and gp_ok and lr_pass),
            )

        is_core = ckey in CORE_CELL_SET
        contrasts = [
            ("explicit", "none",             "explicit - none",             "PRI" if is_core else "SEC"),
            ("implicit", "none_lrtype1e3",   "implicit - none_lrtype1e3",   "PRI" if is_core else "SEC"),
            ("explicit", "removed",          "explicit - removed",          "CTL_EXP"),
            ("implicit", "implicit_removed", "implicit - implicit_removed", "CTL_IMP"),
        ]
        if dom == "law":
            contrasts.append(("explicit", "flipped_sign",     "explicit - flipped_sign",     "CTL_EXP"))
            contrasts.append(("implicit", "implicit_flipped", "implicit - implicit_flipped", "CTL_IMP"))
        else:
            contrasts.append(("explicit", "randsign", "explicit - randsign", "CTL_EXP"))

        if arm_set == "full":
            contrasts.append(("sgcn", "explicit", "sgcn - explicit", "SEC"))
        if include_mechanistic and arm_set == "full" and n_tr == 600:
            if dom == "law":
                contrasts.extend([
                    ("implicit_lam001", "none_lrtype1e3",        "implicit_lam001 - none_lr1e3", "SEC"),
                    ("implicit_lam10",  "none_lrtype1e3",        "implicit_lam10 - none_lr1e3",  "SEC"),
                    ("global_pointer",  "none",                  "global_pointer - none",        "SEC"),
                    ("explicit_onto",   "none_lrtype1e3",        "explicit_onto - none_lr1e3",   "SEC"),
                    ("explicit_onto",   "explicit_onto_removed", "explicit_onto - removed",      "SEC"),
                    ("explicit_onto",   "explicit_onto_flipped", "explicit_onto - flipped",      "SEC"),
                ])
            elif dom in ("tcm", "medical"):
                contrasts.extend([
                    ("explicit_anchors", "explicit_anchors_removed", "anchors_real - anchors_rem", "SEC"),
                    ("explicit_anchors", "explicit",                 "anchors - explicit",         "SEC"),
                ])
                if dom == "medical":
                    contrasts.append(("global_pointer", "none", "global_pointer - none", "SEC"))

        for a, b, label, ftag in contrasts:
            common = [s for s in exp_seeds_cell if (dom, n_tr, a, s) in runs and (dom, n_tr, b, s) in runs]
            if len(common) < 2:
                continue
            diffs_std = [(runs[(dom, n_tr, a, s)]["test_raw"]["F1"] - runs[(dom, n_tr, b, s)]["test_raw"]["F1"]) * 100 for s in common]
            st = ce.summarize_paired_diffs(diffs_std, tost_delta=tost_delta)
            row = dict(cell=ckey, comparison=label, family_tag=ftag, primary=(ftag == "PRI"), **st)
            paired_rows.append(row)

            # Zero-cost undiluted ME-pair endpoints on law cells (eliminates 62% non-ME dilution!)
            if dom == "law" and (
                ftag in ("PRI", "CTL_EXP", "CTL_IMP")
                or label in (
                    "explicit - none",
                    "implicit - none_lrtype1e3",
                    "explicit_onto - none_lr1e3",
                    "explicit_onto - removed",
                    "explicit_onto - flipped",
                )
            ):
                me_diffs = []
                cf_diffs = []
                for s in common:
                    fa, fb = _extract_law_me_pair_f1(runs[(dom, n_tr, a, s)]), _extract_law_me_pair_f1(runs[(dom, n_tr, b, s)])
                    if fa is not None and fb is not None:
                        me_diffs.append(fa - fb)
                    ca, cb = _extract_law_me_confusions(runs[(dom, n_tr, a, s)]), _extract_law_me_confusions(runs[(dom, n_tr, b, s)])
                    if ca is not None and cb is not None:
                        cf_diffs.append(float(ca - cb))
                req_n_ep = len(seeds_12) if a.startswith("explicit_onto") else len(exp_seeds_cell)
                if len(me_diffs) >= 2:
                    law_me_endpoints.append(dict(
                        cell=ckey, comparison=label, endpoint="law_me_pair_F1",
                        unit="f1_points",
                        complete=bool(len(me_diffs) >= req_n_ep and req_n_ep >= 12),
                        **ce.summarize_paired_diffs(me_diffs, tost_delta=tost_delta),
                    ))
                if len(cf_diffs) >= 2:
                    st_cf = ce.summarize_paired_diffs(cf_diffs, tost_delta=tost_delta)
                    # Strip all F1-point TOST equivalence fields (unit here is span count, not F1)
                    for k in ("tost_p", "tost_p_raw", "tost_equiv_at_delta", "tost_min_margin_t", "tost_min_margin_t_raw"):
                        st_cf.pop(k, None)
                    law_me_endpoints.append(dict(
                        cell=ckey, comparison=label, endpoint="law_me_confusion_delta",
                        unit="span_count",
                        complete=bool(len(cf_diffs) >= req_n_ep and req_n_ep >= 12),
                        **st_cf,
                    ))

        # Standalone Pre-Specified Equivalence Endpoint: H4 anchor-mention F1 TOST on tcm:600
        if ckey == "tcm_600" and arm_set == "full" and include_mechanistic:
            c_h4 = [
                s for s in seeds_12
                if (dom, n_tr, "explicit_anchors", s) in runs
                and (dom, n_tr, "explicit_anchors_removed", s) in runs
                and runs[(dom, n_tr, "explicit_anchors", s)].get("test_anchor_mentions_raw") is not None
                and runs[(dom, n_tr, "explicit_anchors_removed", s)].get("test_anchor_mentions_raw") is not None
            ]
            if len(c_h4) >= 2:
                d_h4 = [
                    (runs[(dom, n_tr, "explicit_anchors", s)]["test_anchor_mentions_raw"]["F1"]
                     - runs[(dom, n_tr, "explicit_anchors_removed", s)]["test_anchor_mentions_raw"]["F1"]) * 100
                    for s in c_h4
                ]
                registered_cfg_ok_h4 = True if expected_cfg is None else (
                    expected_cfg.get("lmax") == 25
                    and expected_cfg.get("max_length") == 256
                    and expected_cfg.get("w_null") == 1.0
                    and expected_cfg.get("rho") == 0
                    and expected_cfg.get("lr") == 2e-5
                    and expected_cfg.get("batch_size") == 8
                    and expected_cfg.get("accum") == 1
                )
                h4_complete = bool((not allow_stub) and registered_cfg_ok_h4 and abs(tost_delta - 2.0) < 1e-9 and set(c_h4) == set(SEEDS_12))
                st_h4 = ce.summarize_paired_diffs(d_h4, tost_delta=tost_delta)
                h4_endpoint = dict(
                    hypothesis="H4_tcm_anchor_mention_F1",
                    cell=ckey,
                    endpoint="anchor_mention_F1_TOST",
                    confirmatory_complete=h4_complete,
                    **st_h4,
                )
                if not h4_complete:
                    h4_endpoint["tost_equiv_at_delta_provisional"] = h4_endpoint.pop("tost_equiv_at_delta")
                    h4_endpoint["tost_p_provisional"] = h4_endpoint.pop("tost_p")
                    h4_endpoint["tost_p_raw_provisional"] = h4_endpoint.pop("tost_p_raw")
                    h4_endpoint["tost_equiv_at_delta"] = None
                    h4_endpoint["tost_p"] = None
                    h4_endpoint["tost_p_raw"] = None

    # Stage-aware completeness gate: verify EXACT registered seeds (1..12 / 1..24),
    # registered hyperparameters, exact encoder, exact expected cell set, and exact unique
    # (cell, comparison) primary family. Custom seeds/configs are marked exploratory_only=True.
    registered_seeds_ok = (set(seeds_12) == set(SEEDS_12)) and ((not expect_law24) or (set(seeds_24) == set(SEEDS_24)))
    registered_cfg_ok = True if expected_cfg is None else (
        expected_cfg.get("lmax") == 25
        and expected_cfg.get("max_length") == 256
        and expected_cfg.get("w_null") == 1.0
        and expected_cfg.get("rho") == 0
        and expected_cfg.get("lr") == 2e-5
        and expected_cfg.get("batch_size") == 8
        and expected_cfg.get("accum") == 1
        and expected_cfg.get("max_epochs") == 25
        and expected_cfg.get("patience") == 8
        and (
            (expected_cfg.get("lr_head") is None and not expected_cfg.get("scale_logits"))
            or (expected_cfg.get("lr_head") == 1e-4 and not expected_cfg.get("scale_logits"))
            or (expected_cfg.get("lr_head") is None and bool(expected_cfg.get("scale_logits")))
        )
    )
    registered_stage_flags_ok = (
        (encoder == "macbert" and expect_law24 and arm_set == "full" and include_mechanistic)
        or (encoder == "roberta" and (not expect_law24) and arm_set == "core")
    )
    tost_delta_ok = abs(tost_delta - 2.0) < 1e-9
    exploratory_only = bool(allow_stub or (not registered_seeds_ok) or (not registered_cfg_ok) or (not registered_stage_flags_ok) or (not tost_delta_ok))

    confirmatory_primary_complete = False
    if encoder == "macbert" and expect_law24:
        expected_primary_cells = {"law_600", "medical_180", "medical_600", "tcm_600"}
        exp_primary_m = 8
    elif encoder == "roberta" and not expect_law24:
        expected_primary_cells = {"law_600", "medical_600"}
        exp_primary_m = 4
    else:
        expected_primary_cells = None
        exp_primary_m = 8 if expect_law24 else 4

    if paired_rows:
        pri = [r for r in paired_rows if r["primary"]]
        pri_p_by_cell_arm = {}
        if pri:
            law_req = len(SEEDS_24) if expect_law24 else len(SEEDS_12)
            req_n = {"law_600": law_req, "medical_180": len(SEEDS_12), "medical_600": len(SEEDS_12), "tcm_600": len(SEEDS_12)}
            pri_pairs = {(r["cell"], r["comparison"]) for r in pri}
            expected_pairs = (
                {(c, cmp_lbl) for c in expected_primary_cells for cmp_lbl in ("explicit - none", "implicit - none_lrtype1e3")}
                if expected_primary_cells is not None
                else set()
            )
            confirmatory_primary_complete = (
                (not exploratory_only)
                and expected_primary_cells is not None
                and len(pri) == exp_primary_m
                and pri_pairs == expected_pairs
                and all(r["n"] >= req_n.get(r["cell"], len(SEEDS_12)) for r in pri)
            )
            ce.holm_adjust(pri, p_key="p_signflip_raw", out_key=("p_holm_primary" if confirmatory_primary_complete else "p_holm_primary_provisional"))
            if confirmatory_primary_complete:
                for r in pri:
                    ft = "CTL_EXP" if r["comparison"] == "explicit - none" else "CTL_IMP"
                    pri_p_by_cell_arm[(r["cell"], ft)] = r["p_holm_primary_raw"]
        ctrl_groups = {}
        for r in paired_rows:
            if r["family_tag"] in ("CTL_EXP", "CTL_IMP"):
                ctrl_groups.setdefault((r["cell"], r["family_tag"]), []).append(r)
        for (ck, ftag), grp in ctrl_groups.items():
            dom_ck = ck.split("_")[0]
            exp_m = 2 if (dom_ck == "law" or ftag == "CTL_EXP") else 1
            req_seeds_ck = (len(SEEDS_24) if (ck == "law_600" and expect_law24) else len(SEEDS_12))
            grp_complete = (not exploratory_only) and (len(grp) == exp_m) and all(r["n"] >= req_seeds_ck for r in grp)
            step1_triggered = confirmatory_primary_complete and (pri_p_by_cell_arm.get((ck, ftag), 1.0) < 0.05)
            out_ctrl_key = "p_holm_ctrl" if (grp_complete and step1_triggered) else ("p_holm_ctrl_untriggered" if grp_complete else "p_holm_ctrl_provisional")
            ce.holm_adjust(grp, p_key="p_signflip_raw", out_key=out_ctrl_key)
        ce.holm_adjust(paired_rows, p_key="p_signflip_raw", out_key="p_holm_all")

    if paired_rows:
        if confirmatory_primary_complete:
            status_hdr = f"CONFIRMATORY COMPLETE ({exp_primary_m}/{exp_primary_m} primary, 12/24 seeds)" if expect_law24 else f"REPLICATION COMPLETE ({encoder}, {exp_primary_m}/{exp_primary_m}, 12 seeds)"
        else:
            status_hdr = "PROVISIONAL / INCOMPLETE (NOT CONFIRMATORY)"
        print(f"\n=== PAIRED CONTRASTS (Full-Test Primary, Hierarchical Gatekeeping) [{status_hdr}] ===")
        print(f"{'Cell':12s} {'Comparison':29s} {'N':>2s} {'Fam':>7s} {'Mean':>6s} {'90% t-CI':>15s} {'MDE80':>6s} {'p':>7s} {'pH_Pri':>7s} {'pH_Ctl':>7s}")
        for r in paired_rows:
            pv = r.get("p_holm_primary", r.get("p_holm_primary_provisional"))
            php = f"{pv:7.4f}" if pv is not None else "      -"
            cv = r.get("p_holm_ctrl", r.get("p_holm_ctrl_untriggered", r.get("p_holm_ctrl_provisional")))
            phc = f"{cv:7.4f}" if cv is not None else "      -"
            print(
                f"{r['cell']:12s} {r['comparison']:29s} {r['n']:2d} {r['family_tag']:>7s} {r['mean']:+6.2f} "
                f"{str(r['ci90_t']):>15s} ±{r['mde_80pct']:5.2f} {r['p_signflip']:7.4f} {php} {phc}"
            )

    if law_me_endpoints:
        print("\n=== UNDILUTED LAW ME-PAIR ENDPOINTS ({犯罪嫌疑人, 受害人} F1 & directional confusion Δ) ===")
        for r in law_me_endpoints:
            print(f"  {r['cell']:8s} {r['endpoint']:23s} {r['comparison']:28s} (n={r['n']:2d}): mean={r['mean']:+6.2f}, 90%CI={r['ci90_t']}, p={r['p_signflip']:.4f}")

    if h4_endpoint:
        h4_hdr = "CONFIRMATORY COMPLETE (n=12)" if h4_endpoint["confirmatory_complete"] else "PROVISIONAL / INCOMPLETE (NOT CONFIRMATORY)"
        print(f"\n=== H4 STANDALONE EQUIVALENCE ENDPOINT (TCM anchor-mention F1 TOST) [{h4_hdr}] ===")
        tp_v = h4_endpoint["tost_p"] if h4_endpoint["confirmatory_complete"] else h4_endpoint.get("tost_p_provisional")
        eq_v = h4_endpoint["tost_equiv_at_delta"] if h4_endpoint["confirmatory_complete"] else h4_endpoint.get("tost_equiv_at_delta_provisional")
        print(f"  {h4_endpoint['hypothesis']:25s} ({h4_endpoint['cell']}): mean={h4_endpoint['mean']:+6.2f}, 90%CI={h4_endpoint['ci90_t']}, tost_p={tp_v:.4f}, TOST<{tost_delta}={eq_v}")

    ce.dump_json(
        out_dir / "exp2_analysis.json",
        dict(
            encoder=encoder,
            total_runs=total_runs,
            final_epoch_rate=ep_hits_max / max(1, total_runs),
            exploratory_only=exploratory_only,
            registered_seeds_ok=registered_seeds_ok,
            registered_cfg_ok=registered_cfg_ok,
            confirmatory_primary_complete=confirmatory_primary_complete,
            tost_delta=tost_delta,
            competence_audit=competence_audit,
            arms=summary_arms,
            paired=paired_rows,
            law_undiluted_me_endpoints=law_me_endpoints,
            h4_equivalence_endpoint=h4_endpoint,
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./runs_stage2_macbert"))
    ap.add_argument("--encoder", choices=list(ENCODERS.keys()), default="macbert")
    ap.add_argument("--arm-set", choices=["full", "core"], default="full")
    ap.add_argument("--priority", choices=list(PRIORITY_CELLS.keys()), default="P0")
    ap.add_argument("--cells", nargs="+", default=None)
    ap.add_argument("--no-mechanistic", action="store_true")
    ap.add_argument("--no-law24", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS_12)
    ap.add_argument("--seeds-law600", nargs="+", type=int, default=SEEDS_24)
    ap.add_argument("--w-null", type=float, default=1.0)
    ap.add_argument("--rho", type=int, default=0)
    ap.add_argument("--lmax", type=int, default=25)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=None)
    ap.add_argument("--scale-logits", action="store_true")
    ap.add_argument("--warmup-ratio", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=0.0)
    ap.add_argument("--max-epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--tost-delta", type=float, default=2.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    enc_name, enc_rev = ENCODERS[args.encoder]
    cell_list = args.cells or (["law:600", "law:180", "tcm:600"] if args.dry_run else PRIORITY_CELLS[args.priority])
    cells = parse_cells(cell_list)
    seeds_12 = args.seeds[:2] if args.dry_run else args.seeds
    seeds_24 = args.seeds_law600[:3] if args.dry_run else args.seeds_law600
    include_mech = not args.no_mechanistic
    expect_law24 = (args.encoder == "macbert" and not args.no_law24)

    if not args.analyze:
        device = "cpu" if args.dry_run else args.device
        for dom, n_tr, frac in cells:
            arms = arms_for_cell(dom, n_tr, args.arm_set, include_mech)
            use_24 = (dom == "law" and n_tr == 600 and expect_law24)
            cell_seeds = seeds_24 if use_24 else seeds_12
            for sd in cell_seeds:
                tr_cap, dv_cap, te_cap = (24, 12, 0) if args.dry_run else (600, 100, 0)
                data_tuple = ce.prepare_splits(args.data_dir, dom, tr_cap, dv_cap, te_cap, frac=1.0 if args.dry_run else frac, seed=sd)
                for mode, perturb, tag, extra in arms:
                    if use_24 and (sd not in seeds_12) and (tag not in LAW600_24_TAGS):
                        continue
                    jid = f"exp2_{dom}_{n_tr}_{tag}_s{sd}"
                    job = dict(
                        id=jid,
                        family=f"stage2_calibrated_{args.encoder}",
                        domain=dom,
                        frac=frac,
                        mode=mode,
                        perturb=perturb,
                        seed=sd,
                        encoder=enc_name,
                        encoder_revision=enc_rev,
                        w_null=args.w_null,
                        rho=args.rho,
                        lmax=10 if args.dry_run else args.lmax,
                        max_length=128 if args.dry_run else args.max_length,
                        lr=args.lr,
                        lr_head=args.lr_head,
                        lr_type=None,
                        scale_logits=args.scale_logits,
                        identity_wbi=False,
                        max_epochs=2 if args.dry_run else args.max_epochs,
                        patience=2 if args.dry_run else args.patience,
                        warmup_ratio=args.warmup_ratio,
                        grad_clip=args.grad_clip,
                        gnn_depth=2,
                        lam=0.1,
                        gamma=1.0,
                        me_weight=1.0,
                        batch_size=4 if args.dry_run else args.batch_size,
                        accum=1 if args.dry_run else args.accum,
                        fast_spans=True,
                        type_mutex=False,
                        score_anchors=False,
                        fixed_tau=0.0,
                        tune_tau_during_es=False,
                    )
                    job.update(extra)
                    enc_fac = (lambda: legacy.StubEncoder(hidden=32)) if args.dry_run else None
                    ce.run_single_job(job, args.out_dir / jid, device=device, data_tuple=data_tuple, encoder_factory=enc_fac)

    expected_cfg = dict(
        w_null=args.w_null,
        rho=args.rho,
        lmax=10 if args.dry_run else args.lmax,
        max_length=128 if args.dry_run else args.max_length,
        lr=args.lr,
        lr_head=args.lr_head,
        scale_logits=args.scale_logits,
        max_epochs=2 if args.dry_run else args.max_epochs,
        patience=2 if args.dry_run else args.patience,
        batch_size=4 if args.dry_run else args.batch_size,
        accum=1 if args.dry_run else args.accum,
    )
    analyze_runs(
        args.out_dir, cells, seeds_12, seeds_24, args.arm_set, include_mech,
        tost_delta=args.tost_delta, encoder=args.encoder, expect_law24=expect_law24,
        allow_stub=args.dry_run, expected_cfg=expected_cfg, data_dir=args.data_dir,
    )


if __name__ == "__main__":
    main()
