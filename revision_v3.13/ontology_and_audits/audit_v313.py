#!/usr/bin/env python3
"""Zero-GPU v3.13 audit generator for OntoSpan (OSF DOI: 10.17605/OSF.IO/V6D2P).

Regenerates the four clean v3.13 audit JSONs directly from:
  - Locally reconstructed clean gold-only corpus splits (`data/{law,medical,tcm}/{train,dev,test}.jsonl`)
  - Frozen ontology definitions (`../preregistration_freeze/v16_core/build_datasets.py`)
  - Archived per-run and stage-summary JSONs (`../results_1392_runs/`)

Outputs (in `--out-dir`, default: script directory):
  1. me_coverage_audit.json    -> Main Table II (clean counts, exact ME coverage, unique anchors, both-endpoints-present pairs, co-occurrence)
  2. span_length_audit.json    -> Main Tables II & IV (>10/>15/>20/>25 widths, flat-BIO ceilings, observed tokenizer reachability)
  3. mde_tost_audit.json       -> Main Table VI, Tables S6b, S8, S9 (calibrated n=24/12 paired contrasts, MDE80, TOST, Holm, SGCN 5-cell, slices)
  4. geometry_ci_audit.json    -> Main Table VII, Tables S11, S11b (Law prototype Raw/GAT/Scorer cosines, span centroids, ME confusions, wrong-span FPs)

Usage:
  python3 audit_v313.py --data-dir /path/to/clean_data
  python3 audit_v313.py --skip-corpora   # Regenerate mde_tost_audit.json & geometry_ci_audit.json without third-party corpora
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from scipy import stats as sp_stats

SCRIPT_DIR = Path(__file__).resolve().parent
REV_ROOT = SCRIPT_DIR.parent
REPO_ROOT = REV_ROOT.parent

# Exact Student-t critical values from frozen calibrated_engine.py (lines 68-76)
_T_CRIT = {
    3: (4.302653, 2.919986, 1.060660),
    5: (2.776445, 2.131847, 0.940965),
    10: (2.262157, 1.833113, 0.883404),
    12: (2.200985, 1.795885, 0.875530),
    15: (2.144787, 1.761310, 0.868055),
    20: (2.093024, 1.729133, 0.860951),
    24: (2.068658, 1.713872, 0.857521),
}


def _t_crit(n: int):
    if n in _T_CRIT:
        return _T_CRIT[n]
    df = max(1, n - 1)
    return (
        float(sp_stats.t.ppf(0.975, df=df)),
        float(sp_stats.t.ppf(0.95, df=df)),
        float(sp_stats.t.ppf(0.80, df=df)),
    )


def exact_sign_flip_p(diffs) -> float:
    n = len(diffs)
    obs = abs(sum(diffs))
    if n <= 16:
        ge = 0
        total = 1 << n
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            if abs(sum(s * d for s, d in zip(signs, diffs))) >= obs - 1e-12:
                ge += 1
        return ge / total
    rng = random.Random(2026)
    ge = 0
    reps = 10000
    for _ in range(reps):
        val = abs(sum((1.0 if rng.random() < 0.5 else -1.0) * d for d in diffs))
        if val >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (reps + 1)


def summarize_paired_diffs(diffs_pts, tost_delta: float = 2.0):
    n = len(diffs_pts)
    mean = statistics.mean(diffs_pts)
    sd = statistics.stdev(diffs_pts) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    wins = sum(1 for d in diffs_pts if d > 0)
    p_raw = exact_sign_flip_p(diffs_pts)

    rng = random.Random(20261204)
    boots = sorted(
        sum(diffs_pts[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000)
    )
    ci95_boot = [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]]
    ci90_boot = [boots[int(0.05 * len(boots))], boots[int(0.95 * len(boots))]]

    t95, t90, t80 = _t_crit(n)
    ci95_t = [mean - t95 * se, mean + t95 * se]
    ci90_t = [mean - t90 * se, mean + t90 * se]
    mde80 = (t95 + t80) * se
    tost_margin = max(abs(ci90_t[0]), abs(ci90_t[1]))

    if se > 0 and n > 1:
        t_lo = (mean - (-tost_delta)) / se
        t_hi = (tost_delta - mean) / se
        p_lo = float(sp_stats.t.sf(t_lo, df=n - 1))
        p_hi = float(sp_stats.t.sf(t_hi, df=n - 1))
        tost_p = max(p_lo, p_hi)
    else:
        tost_p = 0.0 if abs(mean) < tost_delta else 1.0

    return {
        "n": n,
        "mean": round(mean, 2),
        "mean_raw": mean,
        "sd": round(sd, 2),
        "se": round(se, 2),
        "wins": f"{wins}/{n}",
        "p_signflip": round(p_raw, 5),
        "p_signflip_raw": p_raw,
        "ci95_boot": [round(x, 2) for x in ci95_boot],
        "ci90_boot": [round(x, 2) for x in ci90_boot],
        "ci95_t": [round(x, 2) for x in ci95_t],
        "ci90_t": [round(x, 2) for x in ci90_t],
        "mde_80pct": round(mde80, 2),
        "tost_min_margin_t": round(tost_margin, 2),
        "tost_min_margin_t_raw": tost_margin,
        "tost_p": round(tost_p, 5),
        "tost_p_raw": tost_p,
        "tost_equiv_at_delta": bool(tost_margin < tost_delta),
    }


def summarize_scalar(vals, digits: int = 4):
    n = len(vals)
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    t95, _, _ = _t_crit(n)
    return {
        "n": n,
        "mean": round(mean, digits),
        "sd": round(sd, digits),
        "ci95_t": [round(mean - t95 * se, digits), round(mean + t95 * se, digits)],
        "min": round(min(vals), digits),
        "max": round(max(vals), digits),
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl_split(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ents = []
            for e in obj.get("entities", []):
                if isinstance(e, dict):
                    ents.append((int(e["start"]), int(e["end"]), str(e["type"])))
                else:
                    ents.append((int(e[0]), int(e[1]), str(e[2])))
            rows.append((obj["text"], ents))
    return rows


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def build_me_and_span_audits(data_dir: Path, results_dir: Path, mutex_type, mutex_inst, attract_map):
    domain_meta = {
        "law": {
            "corpus": "CAIL2021 (xxcq)",
            "ontology_granularity": "type-level ME",
            "parent_class": None,
            "signed_unbalanced_triangles": 0,
        },
        "medical": {
            "corpus": "CMeEE-V2 (clean gold-only 15,000/2,500/2,500)",
            "ontology_granularity": "instance-level ME",
            "parent_class": "药物",
            "signed_unbalanced_triangles": 8,
        },
        "tcm": {
            "corpus": "MC-TCMNER",
            "ontology_granularity": "instance-level ME",
            "parent_class": "中药",
            "signed_unbalanced_triangles": 63,
        },
    }

    me_audit = {
        "schema_version": "v3.13",
        "osf_doi": "10.17605/OSF.IO/V6D2P",
        "manuscript_tables": ["Table II", "Table III", "Supplementary Tables S1-S3, S5"],
        "notes": {
            "me_mentions_exact": (
                "For instance-level domains (medical, tcm), counts parent-class mentions whose "
                "exact surface form matches an ME anchor string. For law (type-level ME), counts "
                "gold mentions belonging to active type-level ME endpoint types (suspect, victim)."
            ),
            "co_occurring_sents": (
                "Counts sentences containing both endpoints of at least one ME pair "
                "(active type-level pair for law; exact parent-class anchor pair for medical and tcm)."
            ),
            "clean_medical_split": (
                "Clean gold-only CMeEE-V2 split (15,000/2,500/2,500, zero text overlap, 68/7/11 verified "
                "empty sentences); replaces the legacy contaminated 18,400/2,300/2,300 split archived in legacy_round1/."
            ),
        },
        "domains": {},
    }

    span_audit = {
        "schema_version": "v3.13",
        "osf_doi": "10.17605/OSF.IO/V6D2P",
        "manuscript_tables": ["Table II", "Table IV"],
        "calibrated_protocol": {"lmax": 25, "max_length": 256},
        "legacy_protocol": {"lmax": 10, "max_length": 160},
        "notes": {
            "flat_bio_ceiling": (
                "outer_span_wins_kept sorts spans longest-first (tie-break by start index) matching standard "
                "outer-span-wins BIO flattening (10,828/13,100 = 82.66% on clean medical test); "
                "optimal_non_overlapping_kept solves exact unweighted interval scheduling (11,356/13,100 = 86.69%)."
            ),
            "tokenizer_reachability": (
                "Observed MacBERT tokenizer candidate span reachability extracted verbatim from archived "
                "results_1392_runs/ per-run JSONs. For BERT-CRF, Reachable reflects tokenizer start/end offset "
                "availability (99.65%), not flat-BIO sequence representability (bounded above by 86.69%)."
            ),
        },
        "domains": {},
    }

    # Observed tokenizer reachability from archived v3.13 per-run JSONs
    s1_dir = results_dir / "runs_stage1_cmeee"
    s2_dir = results_dir / "runs_stage2_macbert"

    def _cov(rel_path: Path):
        d = load_json(rel_path)
        return d.get("dev_coverage"), d.get("test_coverage")

    law_full_dev_cov, law_full_test_cov = _cov(s1_dir / "full_closure/full_closure_law_none_s1/result.json")
    law_s2_dev_cov, _ = _cov(s2_dir / "exp2_law_600_none_s1/result.json")
    med_full_dev_cov, med_full_test_cov = _cov(s1_dir / "stage1_rung5b_scaled_dot_s1/result.json")
    med_s2_dev_cov, _ = _cov(s2_dir / "exp2_medical_600_none_s1/result.json")
    med_leg_clean_dev_cov, med_leg_clean_test_cov = _cov(s1_dir / "stage1_rung0_v16_exact_s1/result.json")
    _, med_leg_v16_test_cov = _cov(s1_dir / "stage1_rung0_legacy_v16_s1/result.json")
    med_crf_dev_cov, med_crf_test_cov = _cov(s1_dir / "stage1_anchor_bert_crf_s1/result.json")
    tcm_s2_dev_cov, tcm_s2_test_cov = _cov(s2_dir / "exp2_tcm_600_none_s1/result.json")

    reach_by_dom = {
        "law": {
            "calibrated_lmax25_maxlen256_test_full": law_full_test_cov,
            "calibrated_lmax25_maxlen256_dev_lowres100": law_s2_dev_cov,
            "calibrated_lmax25_maxlen256_dev_full": law_full_dev_cov,
        },
        "medical": {
            "calibrated_lmax25_maxlen256_test_full": med_full_test_cov,
            "calibrated_lmax25_maxlen256_dev_lowres100": med_s2_dev_cov,
            "calibrated_lmax25_maxlen256_dev_full": med_full_dev_cov,
            "legacy_lmax10_maxlen160_clean_test_full": med_leg_clean_test_cov,
            "legacy_lmax10_maxlen160_clean_dev_full": med_leg_clean_dev_cov,
            "legacy_lmax10_maxlen160_contaminated_v16_test": med_leg_v16_test_cov,
            "bert_crf_offset_availability_test_full": med_crf_test_cov,
            "bert_crf_offset_availability_dev_full": med_crf_dev_cov,
        },
        "tcm": {
            "calibrated_lmax25_maxlen256_test_full": tcm_s2_test_cov,
            "calibrated_lmax25_maxlen256_dev_lowres100": tcm_s2_dev_cov,
        },
    }

    for dom in ["law", "medical", "tcm"]:
        meta = domain_meta[dom]
        parent = meta["parent_class"]
        tmutex = [tuple(p) for p in mutex_type.get(dom, [])]
        imutex = [tuple(p) for p in mutex_inst.get(dom, [])]
        attract = [tuple(p) for p in attract_map.get(dom, [])]
        tmutex_types = {t for p in tmutex for t in p}
        imutex_anchors = {c for p in imutex for c in p}

        me_dom = {
            **meta,
            "type_me_pairs_total": len(tmutex),
            "inst_me_pairs_total": len(imutex),
            "unique_anchors_total": len(imutex_anchors),
            "attractive_related_to_edges_total": len(attract),
            "splits": {},
        }
        span_dom = {
            "corpus": meta["corpus"],
            "tokenizer_reachability": reach_by_dom[dom],
            "splits": {},
        }

        for split in ["train", "dev", "test"]:
            sp_path = data_dir / dom / f"{split}.jsonl"
            rows = read_jsonl_split(sp_path)
            sha = file_sha256(sp_path)

            n_sents = len(rows)
            n_empty = 0
            tot_ents = 0
            gt10 = gt15 = gt20 = gt25 = 0
            end_gt158 = end_gt254 = 0
            max_len = 0
            by_type = defaultdict(lambda: [0, 0, 0, 0, 0])  # total, >10, >15, >20, >25

            present_types = set()
            present_anchors_exact = set()
            present_anchors_sub = set()
            type_me_mentions = 0
            inst_me_exact_mentions = 0
            inst_me_sub_mentions = 0
            parent_mentions = 0
            cooc_sents = 0

            outer_kept = 0
            opt_kept = 0
            overlap_sents = 0

            for text, ents in rows:
                if not ents:
                    n_empty += 1
                sent_t = set()
                sent_a = set()
                for a, b, tp in ents:
                    tot_ents += 1
                    L = b - a
                    surf = text[a:b]
                    if L > 10:
                        gt10 += 1
                    if L > 15:
                        gt15 += 1
                    if L > 20:
                        gt20 += 1
                    if L > 25:
                        gt25 += 1
                    if b > 158:
                        end_gt158 += 1
                    if b > 254:
                        end_gt254 += 1
                    if L > max_len:
                        max_len = L

                    by_type[tp][0] += 1
                    if L > 10:
                        by_type[tp][1] += 1
                    if L > 15:
                        by_type[tp][2] += 1
                    if L > 20:
                        by_type[tp][3] += 1
                    if L > 25:
                        by_type[tp][4] += 1

                    present_types.add(tp)
                    if tp in tmutex_types:
                        type_me_mentions += 1
                        sent_t.add(tp)
                    if parent and tp == parent:
                        parent_mentions += 1
                        if surf in imutex_anchors:
                            inst_me_exact_mentions += 1
                            present_anchors_exact.add(surf)
                            sent_a.add(surf)
                        matched_sub = [c for c in imutex_anchors if c in surf]
                        if matched_sub:
                            inst_me_sub_mentions += 1
                            present_anchors_sub.update(matched_sub)

                if any(u in sent_t and v in sent_t for u, v in tmutex) or any(
                    u in sent_a and v in sent_a for u, v in imutex
                ):
                    cooc_sents += 1

                # Flat-BIO ceilings: longest-first (outer-span-wins) and optimal interval scheduling
                if ents:
                    s_long = sorted(ents, key=lambda x: (-(x[1] - x[0]), x[0]))
                    occ = set()
                    ok_cnt = 0
                    for a, b, _ in s_long:
                        if not any(pos in occ for pos in range(a, b)):
                            ok_cnt += 1
                            occ.update(range(a, b))
                    outer_kept += ok_cnt
                    if ok_cnt < len(ents):
                        overlap_sents += 1

                    s_opt = sorted(ents, key=lambda x: (x[1], x[0]))
                    cur_end = -1
                    for a, b, _ in s_opt:
                        if a >= cur_end:
                            opt_kept += 1
                            cur_end = b

            active_tmutex = [list(p) for p in tmutex if p[0] in present_types and p[1] in present_types]
            active_imutex_both = [
                list(p) for p in imutex if p[0] in present_anchors_exact and p[1] in present_anchors_exact
            ]
            active_imutex_any = [
                list(p) for p in imutex if p[0] in present_anchors_exact or p[1] in present_anchors_exact
            ]

            me_exact_total = type_me_mentions if dom == "law" else inst_me_exact_mentions
            pairs_total = len(tmutex) if dom == "law" else len(imutex)
            pairs_both = len(active_tmutex) if dom == "law" else len(active_imutex_both)
            pairs_any = (
                sum(1 for u, v in tmutex if u in present_types or v in present_types)
                if dom == "law"
                else len(active_imutex_any)
            )
            pairs_both_list = active_tmutex if dom == "law" else active_imutex_both

            me_dom["splits"][split] = {
                "sentences": n_sents,
                "empty_sentences": n_empty,
                "gold_mentions": tot_ents,
                "me_mentions_exact": me_exact_total,
                "me_share_pct": round(100.0 * me_exact_total / max(1, tot_ents), 2),
                "co_occurring_sents": cooc_sents,
                "me_pairs_total": pairs_total,
                "me_pairs_both_endpoints_present": pairs_both,
                "me_pairs_both_endpoints_ratio": f"{pairs_both}/{pairs_total}",
                "me_pairs_any_endpoint_present": pairs_any,
                "me_pairs_both_endpoints_list": pairs_both_list,
                "unique_anchors_total": len(imutex_anchors),
                "unique_anchors_present": len(present_anchors_exact),
                "unique_anchors_ratio": (
                    f"{len(present_anchors_exact)}/{len(imutex_anchors)}" if imutex_anchors else "0/0"
                ),
                "unique_anchors_present_list": sorted(present_anchors_exact),
                "parent_type_mentions": parent_mentions,
                "inst_me_mentions_substring": inst_me_sub_mentions,
                "split_sha256": sha,
            }

            span_dom["splits"][split] = {
                "sentences": n_sents,
                "empty_sentences": n_empty,
                "gold_mentions": tot_ents,
                "max_len": max_len,
                "gt10": gt10,
                "gt10_pct": round(100.0 * gt10 / max(1, tot_ents), 2),
                "gt15": gt15,
                "gt15_pct": round(100.0 * gt15 / max(1, tot_ents), 2),
                "gt20": gt20,
                "gt20_pct": round(100.0 * gt20 / max(1, tot_ents), 2),
                "gt25": gt25,
                "gt25_pct": round(100.0 * gt25 / max(1, tot_ents), 2),
                "end_gt_158": end_gt158,
                "end_gt_158_pct": round(100.0 * end_gt158 / max(1, tot_ents), 2),
                "end_gt_254": end_gt254,
                "end_gt_254_pct": round(100.0 * end_gt254 / max(1, tot_ents), 2),
                "flat_bio_ceiling": {
                    "outer_span_wins_kept": outer_kept,
                    "outer_span_wins_pct": round(100.0 * outer_kept / max(1, tot_ents), 2),
                    "optimal_non_overlapping_kept": opt_kept,
                    "optimal_non_overlapping_pct": round(100.0 * opt_kept / max(1, tot_ents), 2),
                    "overlapping_sentences": overlap_sents,
                },
                "per_type": {
                    tp: {
                        "total": v[0],
                        "gt10": v[1],
                        "gt10_pct": round(100.0 * v[1] / max(1, v[0]), 2),
                        "gt15": v[2],
                        "gt20": v[3],
                        "gt25": v[4],
                        "gt25_pct": round(100.0 * v[4] / max(1, v[0]), 2),
                    }
                    for tp, v in sorted(by_type.items(), key=lambda kv: (-kv[1][1], -kv[1][0]))
                },
                "split_sha256": sha,
            }

        me_audit["domains"][dom] = me_dom
        span_audit["domains"][dom] = span_dom

    return me_audit, span_audit


def build_mde_tost_audit(results_dir: Path):
    s2_dir = results_dir / "runs_stage2_macbert"
    s3_dir = results_dir / "runs_stage3_roberta"
    mac = load_json(s2_dir / "exp2_analysis.json")
    rob = load_json(s3_dir / "exp2_analysis.json")

    def enrich_primary(enc_name: str, analysis: dict):
        rows = []
        comp_audit = analysis["competence_audit"]
        arms = analysis["arms"]
        for r in analysis["paired"]:
            if r.get("family_tag") != "PRIMARY" and r.get("family_tag") != "PRI":
                continue
            cell = r["cell"]
            arm_a, arm_b = [x.strip() for x in r["comparison"].split(" - ", 1)]
            ca = comp_audit[cell]
            strict_pass = bool(ca["competence_gate_pass"])
            # Per-arm sensitivity: standard-LR arm uses none's own collapse/PR status; high-LR uses none_lrtype1e3
            if arm_b == "none":
                arm_pass = (ca["collapsed_seeds_lt20"] == 0) and (0.75 <= ca["none_pr_ratio"] <= 1.33)
            else:
                arm_pass = bool(ca["none_lrtype1e3_gate_pass"])
            rows.append(
                {
                    "encoder": enc_name,
                    "cell": cell,
                    "comparison": r["comparison"],
                    "n": r["n"],
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "arm_a_f1_mean": arms[cell][arm_a]["f1_mean"],
                    "arm_a_f1_sd": arms[cell][arm_a]["f1_sd"],
                    "base_f1_mean": arms[cell][arm_b]["f1_mean"],
                    "base_f1_sd": arms[cell][arm_b]["f1_sd"],
                    "mean": r["mean"],
                    "mean_raw": r["mean_raw"],
                    "sd": r["sd"],
                    "se": r["se"],
                    "wins": r["wins"],
                    "ci95_t": r["ci95_t"],
                    "ci90_t": r["ci90_t"],
                    "ci95_boot": r["ci95_boot"],
                    "ci90_boot": r["ci90_boot"],
                    "mde_80pct": r["mde_80pct"],
                    "tost_min_margin_t": r["tost_min_margin_t"],
                    "p_signflip": r["p_signflip"],
                    "p_signflip_raw": r["p_signflip_raw"],
                    "p_holm_primary": r.get("p_holm_primary"),
                    "p_holm_primary_raw": r.get("p_holm_primary_raw"),
                    "tost_p": r["tost_p"],
                    "tost_p_raw": r["tost_p_raw"],
                    "strict_cell_gate_pass": strict_pass,
                    "per_arm_sensitivity_gate_pass": arm_pass,
                    "tost_equiv_strict_cell": bool(strict_pass and r["tost_equiv_at_delta"]),
                    "tost_equiv_per_arm_sensitivity": bool(arm_pass and r["tost_equiv_at_delta"]),
                }
            )
        return rows

    pri_mac = enrich_primary("macbert", mac)
    pri_rob = enrich_primary("roberta", rob)
    pri_all = pri_mac + pri_rob

    strict_passing = [r for r in pri_all if r["strict_cell_gate_pass"]]
    arm_passing = [r for r in pri_all if r["per_arm_sensitivity_gate_pass"]]

    strict_max_row = max(strict_passing, key=lambda r: r["tost_p_raw"])
    arm_max_row = max(arm_passing, key=lambda r: r["tost_p_raw"])
    all_mdes = [r["mde_80pct"] for r in pri_all]
    c600_mdes = [r["mde_80pct"] for r in pri_all if r["cell"].endswith("_600")]

    # SGCN 5-cell paired contrasts (Table S6b, seeds 1..12)
    sgcn_5cell = []
    for cell in ["medical_180", "law_180", "law_600", "medical_600", "tcm_600"]:
        entry = {"cell": cell, "n": 12, "seeds": list(range(1, 13)), "contrasts": {}}
        for ctrl in ["none", "explicit"]:
            a_vals, b_vals, diffs = [], [], []
            for sd in range(1, 13):
                ra = load_json(s2_dir / f"exp2_{cell}_sgcn_s{sd}/result.json")
                rb = load_json(s2_dir / f"exp2_{cell}_{ctrl}_s{sd}/result.json")
                fa = ra["test_raw"]["F1"] * 100.0
                fb = rb["test_raw"]["F1"] * 100.0
                a_vals.append(fa)
                b_vals.append(fb)
                diffs.append(fa - fb)
            st = summarize_paired_diffs(diffs, tost_delta=2.0)
            st["sgcn_f1_mean"] = round(statistics.mean(a_vals), 2)
            st["ctrl_f1_mean_matched_seeds"] = round(statistics.mean(b_vals), 2)
            entry["contrasts"][f"sgcn - {ctrl}"] = st
        sgcn_5cell.append(entry)

    # Medical (180) Seed-8 excluded sensitivity (Table S9, n=11)
    seeds_n11 = [sd for sd in range(1, 13) if sd != 8]
    med180_n11 = {"seeds_included": seeds_n11, "seed_excluded": 8, "contrasts": {}}
    for label, arm_a, arm_b in [
        ("implicit - none_lrtype1e3", "implicit", "none_lrtype1e3"),
        ("implicit - implicit_removed", "implicit", "implicit_removed"),
        ("explicit - none", "explicit", "none"),
    ]:
        diffs = []
        for sd in seeds_n11:
            ra = load_json(s2_dir / f"exp2_medical_180_{arm_a}_s{sd}/result.json")
            rb = load_json(s2_dir / f"exp2_medical_180_{arm_b}_s{sd}/result.json")
            diffs.append((ra["test_raw"]["F1"] - rb["test_raw"]["F1"]) * 100.0)
        med180_n11["contrasts"][label] = summarize_paired_diffs(diffs, tost_delta=2.0)

    # Evaluation-slice sensitivity across all 12 primary contrasts (Table S8)
    slice_keys = [
        ("raw_test", "test_raw"),
        ("dev_calibrated_tau_star", "test_calibrated"),
        ("dedup_test", "test_dedup_raw"),
        ("capped_300", "test_capped300_raw"),
    ]
    slice_rows = []
    for r in pri_all:
        run_root = s2_dir if r["encoder"] == "macbert" else s3_dir
        seeds = list(range(1, r["n"] + 1))
        slices_out = {}
        for s_label, j_key in slice_keys:
            diffs = []
            for sd in seeds:
                ra = load_json(run_root / f"exp2_{r['cell']}_{r['arm_a']}_s{sd}/result.json")
                rb = load_json(run_root / f"exp2_{r['cell']}_{r['arm_b']}_s{sd}/result.json")
                diffs.append((ra[j_key]["F1"] - rb[j_key]["F1"]) * 100.0)
            st = summarize_paired_diffs(diffs, tost_delta=2.0)
            slices_out[s_label] = {
                "mean": st["mean"],
                "ci90_t": st["ci90_t"],
                "tost_p_raw": st["tost_p_raw"],
                "tost_equiv_at_delta": st["tost_equiv_at_delta"],
            }
        slice_rows.append(
            {
                "encoder": r["encoder"],
                "cell": r["cell"],
                "comparison": r["comparison"],
                "n": r["n"],
                "strict_cell_gate_pass": r["strict_cell_gate_pass"],
                "per_arm_sensitivity_gate_pass": r["per_arm_sensitivity_gate_pass"],
                "slices": slices_out,
            }
        )

    return {
        "schema_version": "v3.13",
        "osf_doi": "10.17605/OSF.IO/V6D2P",
        "tost_delta": 2.0,
        "manuscript_tables": ["Table VI", "Supplementary Tables S6b, S8, S9"],
        "sources": [
            "revision_v3.13/results_1392_runs/runs_stage2_macbert/exp2_analysis.json",
            "revision_v3.13/results_1392_runs/runs_stage3_roberta/exp2_analysis.json",
            "revision_v3.13/results_1392_runs/runs_stage2_macbert/*/result.json",
            "revision_v3.13/results_1392_runs/runs_stage3_roberta/*/result.json",
        ],
        "headline_summary": {
            "primary_contrasts_total": len(pri_all),
            "macbert_primary_family_m": len(pri_mac),
            "roberta_primary_family_m": len(pri_rob),
            "strict_cell_level_gate_passing": len(strict_passing),
            "strict_cell_level_tost_equivalent": sum(1 for r in strict_passing if r["tost_equiv_strict_cell"]),
            "strict_cell_level_max_tost_p_raw": strict_max_row["tost_p_raw"],
            "strict_cell_level_max_tost_contrast": (
                f"{strict_max_row['encoder']}: {strict_max_row['cell']} {strict_max_row['comparison']}"
            ),
            "per_arm_sensitivity_gate_passing": len(arm_passing),
            "per_arm_sensitivity_tost_equivalent": sum(
                1 for r in arm_passing if r["tost_equiv_per_arm_sensitivity"]
            ),
            "per_arm_sensitivity_max_tost_p_raw": arm_max_row["tost_p_raw"],
            "per_arm_sensitivity_max_tost_contrast": (
                f"{arm_max_row['encoder']}: {arm_max_row['cell']} {arm_max_row['comparison']}"
            ),
            "primary_mde80_range": [min(all_mdes), max(all_mdes)],
            "primary_600sent_mde80_range": [min(c600_mdes), max(c600_mdes)],
        },
        "competence_audit": {
            "macbert": mac["competence_audit"],
            "roberta": rob["competence_audit"],
        },
        "primary_family_macbert_m8": pri_mac,
        "primary_family_roberta_m4": pri_rob,
        "h4_tcm_anchor_mention_endpoint": mac["h4_equivalence_endpoint"],
        "sgcn_5cell_paired_contrasts": sgcn_5cell,
        "medical_180_seed8_excluded_sensitivity_n11": med180_n11,
        "evaluation_slice_sensitivity": slice_rows,
        "all_paired_contrasts": {
            "macbert": mac["paired"],
            "roberta": rob["paired"],
        },
    }


def build_geometry_audit(results_dir: Path):
    s2_dir = results_dir / "runs_stage2_macbert"
    s3_dir = results_dir / "runs_stage3_roberta"
    mac = load_json(s2_dir / "exp2_analysis.json")
    rob = load_json(s3_dir / "exp2_analysis.json")

    active_pair = ["犯罪嫌疑人", "受害人"]
    pair_key = "犯罪嫌疑人__vs__受害人"

    def collect_cell_arms(run_root: Path, cell: str):
        by_arm = defaultdict(list)
        prefix = f"exp2_{cell}_"
        for p in sorted(run_root.glob(f"{prefix}*/result.json")):
            rest = p.parent.name[len(prefix):]
            tag, sd_s = rest.rsplit("_s", 1)
            by_arm[tag].append((int(sd_s), load_json(p)))

        out = {}
        for tag, items in sorted(by_arm.items()):
            items.sort(key=lambda x: x[0])
            seeds = [sd for sd, _ in items]
            fps, brtws, wsfp_counts, wsfp_shares, confs = [], [], [], [], []
            raws, effs, scs, cents = [], [], [], []
            n_a = n_b = None
            has_proto = True

            for _, d in items:
                eb = d["test_error_breakdown_raw"]
                fp = eb["fp"]
                br = eb["boundary_right_type_wrong"]
                ws = fp - br
                fps.append(fp)
                brtws.append(br)
                wsfp_counts.append(ws)
                wsfp_shares.append(100.0 * ws / fp if fp > 0 else 0.0)
                lmc = eb["live_me_confusion"][pair_key]
                confs.append(lmc["a_to_b"] + lmc["b_to_a"])

                best_g = (d.get("geometry") or {}).get("best") or {}
                if "type_pairs" in best_g:
                    sv = [x for x in best_g["type_pairs"] if set(x["pair"]) == set(active_pair)][0]
                    raws.append(sv["raw_cos"])
                    effs.append(sv["effective_cos"])
                    scs.append(sv["scorer_cos"])
                else:
                    has_proto = False

                sc_map = (d.get("geometry") or {}).get("test_span_centroids") or {}
                if pair_key in sc_map:
                    cents.append(sc_map[pair_key]["centroid_cos"])
                    n_a = sc_map[pair_key]["n_a"]
                    n_b = sc_map[pair_key]["n_b"]

            pooled_ws = sum(wsfp_counts)
            pooled_fp = sum(fps)
            ws_share_stat = summarize_scalar(wsfp_shares, digits=2)

            arm_entry = {
                "n": len(items),
                "seeds": seeds,
                "me_conf": summarize_scalar(confs, digits=2),
                "wrong_span_fp": {
                    "mean_wrong_span_fp": round(statistics.mean(wsfp_counts), 1),
                    "mean_total_fp": round(statistics.mean(fps), 1),
                    "mean_br_tw": round(statistics.mean(brtws), 1),
                    "seed_mean_share_pct": ws_share_stat["mean"],
                    "seed_sd_share_pct": ws_share_stat["sd"],
                    "ci95_t_share_pct": ws_share_stat["ci95_t"],
                    "pooled_wrong_span_fp": pooled_ws,
                    "pooled_total_fp": pooled_fp,
                    "pooled_share_pct": round(100.0 * pooled_ws / max(1, pooled_fp), 2),
                },
            }
            if has_proto and raws:
                arm_entry["raw_cos"] = summarize_scalar(raws, digits=4)
                arm_entry["effective_cos"] = summarize_scalar(effs, digits=4)
                arm_entry["scorer_cos"] = summarize_scalar(scs, digits=4)
            if cents:
                arm_entry["span_centroid_cos"] = {
                    **summarize_scalar(cents, digits=4),
                    "n_suspect_reachable": n_a,
                    "n_victim_reachable": n_b,
                }
            out[tag] = arm_entry
        return out

    mac_law600 = collect_cell_arms(s2_dir, "law_600")
    rob_law600 = collect_cell_arms(s3_dir, "law_600")
    mac_law180 = collect_cell_arms(s2_dir, "law_180")

    # Compute SGCN - None Law (600) paired ME confusion & ME-pair F1 (seeds 1..12, Table VII)
    def _me_pair_f1(d):
        pt = d["test_per_type_raw"]
        tp = pt["犯罪嫌疑人"]["tp"] + pt["受害人"]["tp"]
        fp = pt["犯罪嫌疑人"]["fp"] + pt["受害人"]["fp"]
        fn = pt["犯罪嫌疑人"]["fn"] + pt["受害人"]["fn"]
        return 100.0 * (2 * tp / max(1, 2 * tp + fp + fn))

    def _me_conf(d):
        lmc = d["test_error_breakdown_raw"]["live_me_confusion"][pair_key]
        return lmc["a_to_b"] + lmc["b_to_a"]

    sgcn_d_conf, sgcn_d_f1 = [], []
    for sd in range(1, 13):
        rs = load_json(s2_dir / f"exp2_law_600_sgcn_s{sd}/result.json")
        rn = load_json(s2_dir / f"exp2_law_600_none_s{sd}/result.json")
        sgcn_d_conf.append(_me_conf(rs) - _me_conf(rn))
        sgcn_d_f1.append(_me_pair_f1(rs) - _me_pair_f1(rn))

    # Table S11b summary across all 22 Law (600) calibrated arms excl. Combined Flipped-Sign
    arms_22 = []
    for enc_lbl, arm_dict in [("macbert", mac_law600), ("roberta", rob_law600)]:
        for tag, info in arm_dict.items():
            if enc_lbl == "macbert" and tag == "explicit_onto_flipped":
                continue
            arms_22.append((enc_lbl, tag, info["wrong_span_fp"]))

    table_s11b_summary = {
        "macbert_law600_none": mac_law600["none"]["wrong_span_fp"],
        "roberta_law600_none": rob_law600["none"]["wrong_span_fp"],
        "macbert_law600_combined_flipped": mac_law600["explicit_onto_flipped"]["wrong_span_fp"],
        "calibrated_arms_excl_combined_flipped": {
            "arm_count": len(arms_22),
            "mean_wrong_span_fp_range": [
                min(x[2]["mean_wrong_span_fp"] for x in arms_22),
                max(x[2]["mean_wrong_span_fp"] for x in arms_22),
            ],
            "mean_total_fp_range": [
                min(x[2]["mean_total_fp"] for x in arms_22),
                max(x[2]["mean_total_fp"] for x in arms_22),
            ],
            "mean_br_tw_range": [
                min(x[2]["mean_br_tw"] for x in arms_22),
                max(x[2]["mean_br_tw"] for x in arms_22),
            ],
            "seed_mean_share_pct_range": [
                min(x[2]["seed_mean_share_pct"] for x in arms_22),
                max(x[2]["seed_mean_share_pct"] for x in arms_22),
            ],
            "pooled_share_pct_range": [
                min(x[2]["pooled_share_pct"] for x in arms_22),
                max(x[2]["pooled_share_pct"] for x in arms_22),
            ],
        },
    }

    return {
        "schema_version": "v3.13",
        "osf_doi": "10.17605/OSF.IO/V6D2P",
        "manuscript_tables": ["Table VII", "Supplementary Tables S11, S11b"],
        "active_type_me_pair": active_pair,
        "notes": {
            "raw_cos": "Cosine similarity between raw type prototypes cos(e_suspect, e_victim).",
            "effective_cos": (
                "Post-GNN prototype cosine cos(e_tilde_suspect, e_tilde_victim), reported as 'GAT cos' in "
                "Table VII and Table S11; identically equals raw_cos on non-GNN arms (none, none_lrtype1e3, implicit*)."
            ),
            "scorer_cos": "Effective bilinear scorer direction cosine cos(W_bi e_tilde_suspect, W_bi e_tilde_victim).",
            "span_centroid_cos": "Cosine between mean test span vectors of reachable gold suspect (678/680) and victim (343/343) spans.",
            "me_conf": "Directional suspect <-> victim confusion count per seed (a_to_b + b_to_a).",
            "wrong_span_fp_share": "(fp - boundary_right_type_wrong) / fp, combining boundary shifts and spurious non-entity spans.",
        },
        "macbert_law_600": mac_law600,
        "roberta_law_600": rob_law600,
        "macbert_law_180": mac_law180,
        "law_600_undiluted_me_endpoints": {
            "macbert": [r for r in mac["law_undiluted_me_endpoints"] if r["cell"] == "law_600"],
            "roberta": [r for r in rob["law_undiluted_me_endpoints"] if r["cell"] == "law_600"],
            "macbert_sgcn_vs_none_seeds_1_12": {
                "law_me_confusion_delta": summarize_paired_diffs(sgcn_d_conf, tost_delta=2.0),
                "law_me_pair_F1": summarize_paired_diffs(sgcn_d_f1, tost_delta=2.0),
            },
        },
        "table_s11b_wrong_span_fp_summary": table_s11b_summary,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("ONTOSPAN_DATA_DIR", str(REPO_ROOT / "data"))),
        help="Directory containing clean {law,medical,tcm}/{train,dev,test}.jsonl splits matching SHA256SUMS_24_FILES.txt.",
    )
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=REV_ROOT / "results_1392_runs",
        help="Directory containing runs_stage1_cmeee/, runs_stage2_macbert/, runs_stage3_roberta/.",
    )
    ap.add_argument(
        "--v16-dir",
        type=Path,
        default=REV_ROOT / "preregistration_freeze/v16_core",
        help="Directory containing frozen build_datasets.py.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=SCRIPT_DIR,
        help="Output directory for the 4 v3.13 audit JSONs.",
    )
    ap.add_argument(
        "--skip-corpora",
        action="store_true",
        help="Only regenerate mde_tost_audit.json and geometry_ci_audit.json (when third-party corpora are not present).",
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_corpora:
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(args.v16_dir))
        from build_datasets import ATTRACT, MUTEX_INST, MUTEX_TYPE

        me_audit, span_audit = build_me_and_span_audits(
            args.data_dir, args.results_dir, MUTEX_TYPE, MUTEX_INST, ATTRACT
        )
        write_json(args.out_dir / "me_coverage_audit.json", me_audit)
        write_json(args.out_dir / "span_length_audit.json", span_audit)
        print("Wrote me_coverage_audit.json and span_length_audit.json")

    mde_audit = build_mde_tost_audit(args.results_dir)
    geom_audit = build_geometry_audit(args.results_dir)
    write_json(args.out_dir / "mde_tost_audit.json", mde_audit)
    write_json(args.out_dir / "geometry_ci_audit.json", geom_audit)
    print("Wrote mde_tost_audit.json and geometry_ci_audit.json")


if __name__ == "__main__":
    main()
