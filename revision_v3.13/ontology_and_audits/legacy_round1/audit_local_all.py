#!/usr/bin/env python3
"""Zero-GPU local audit suite for the OntoSpan v3.13 revision.

Produces exact, reproducible JSON summaries for:
  1. Gold mention share > 10 / 15 / 20 chars & max_length=160 truncation (full & capped splits)
  2. Per-domain mutual-exclusion (ME) edge & annotated span coverage (full & capped splits)
  3. MDE & TOST 90% CI across all 10-seed cells in archived resubmission_2026/results/all_runs.json
  4. Prototype separation cosine mean ± SD and 95% CI from geometry logs

Usage:
  python3 audit_local_all.py \
      --data-dir /path/to/data \
      --v16-dir ../preregistration_freeze/v16_core \
      --rev-dir ../../resubmission_2026/results \
      --out-dir .
"""
import argparse
import json
import math
import os
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent


def _parse_args():
    p = argparse.ArgumentParser(description="Run zero-GPU span-length, ME-coverage, MDE/TOST, and geometry audits.")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("ONTOSPAN_DATA_DIR", str(REPO_ROOT / "data"))),
        help="Directory containing {law,medical,tcm}/{train,dev,test}.jsonl splits.",
    )
    p.add_argument(
        "--v16-dir",
        type=Path,
        default=SCRIPT_DIR.parent / "preregistration_freeze/v16_core",
        help="Directory containing build_datasets.py.",
    )
    p.add_argument(
        "--rev-dir",
        type=Path,
        default=REPO_ROOT / "resubmission_2026/results",
        help="Directory containing all_runs.json, me_geometry_law.json, and lambda sweep JSON.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=SCRIPT_DIR,
        help="Output directory for audit JSON files.",
    )
    return p.parse_args()


def read_split(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            ents = []
            for e in o.get("entities", []):
                if isinstance(e, dict):
                    ents.append((e["start"], e["end"], e["type"]))
                else:
                    ents.append((e[0], e[1], e[2]))
            rows.append((o["text"], ents))
    return rows


def subsample(rows, cap):
    if not cap or len(rows) <= cap:
        return list(rows)
    return [rows[i] for i in sorted(random.Random(42).sample(range(len(rows)), cap))]


def audit_spans_and_me(root_data: Path, mutex_type, mutex_inst, attract_map):
    span_report = {}
    me_report = {}
    caps = {"train": 600, "dev": 100, "test": 300}
    parent_map = {"tcm": "中药", "medical": "药物", "law": None}

    for dom in ["medical", "tcm", "law"]:
        span_report[dom] = {"full": {}, "capped": {}}
        me_report[dom] = {"full": {}, "capped": {}}

        tmutex = [tuple(p) for p in mutex_type.get(dom, [])]
        imutex = [tuple(p) for p in mutex_inst.get(dom, [])]
        attract = [tuple(p) for p in attract_map.get(dom, [])]
        tmutex_types = {t for p in tmutex for t in p}
        imutex_concepts = {c for p in imutex for c in p}

        for regime in ["full", "capped"]:
            for split in ["train", "dev", "test"]:
                rows = read_split(root_data / dom / f"{split}.jsonl")
                if regime == "capped":
                    rows = subsample(rows, caps[split])

                tot_ents = 0
                gt10 = gt15 = gt20 = trunc160 = 0
                max_len = 0
                by_type = defaultdict(lambda: [0, 0, 0])  # total, >10, >20

                present_types = set()
                present_concepts_exact = set()
                present_concepts_sub = set()
                tmutex_span_hits = 0
                imutex_exact_hits = 0
                imutex_sub_hits = 0
                parent_type_hits = 0
                cooccur_me_sents = 0

                for text, ents in rows:
                    sent_t_types = set()
                    sent_i_concepts = set()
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
                        if b > 158:
                            trunc160 += 1
                        if L > max_len:
                            max_len = L
                        by_type[tp][0] += 1
                        if L > 10:
                            by_type[tp][1] += 1
                        if L > 20:
                            by_type[tp][2] += 1

                        present_types.add(tp)
                        if tp in tmutex_types:
                            tmutex_span_hits += 1
                            sent_t_types.add(tp)
                        if parent_map[dom] and tp == parent_map[dom]:
                            parent_type_hits += 1
                            if surf in imutex_concepts:
                                imutex_exact_hits += 1
                                present_concepts_exact.add(surf)
                                sent_i_concepts.add(surf)
                            matched_sub = [c for c in imutex_concepts if c in surf]
                            if matched_sub:
                                imutex_sub_hits += 1
                                present_concepts_sub.update(matched_sub)

                    if any(u in sent_t_types and v in sent_t_types for u, v in tmutex) or any(
                        u in sent_i_concepts and v in sent_i_concepts for u, v in imutex
                    ):
                        cooccur_me_sents += 1

                span_report[dom][regime][split] = {
                    "sentences": len(rows),
                    "total_mentions": tot_ents,
                    "gt10": gt10,
                    "gt10_pct": round(100 * gt10 / max(1, tot_ents), 2),
                    "gt15": gt15,
                    "gt15_pct": round(100 * gt15 / max(1, tot_ents), 2),
                    "gt20": gt20,
                    "gt20_pct": round(100 * gt20 / max(1, tot_ents), 2),
                    "trunc160": trunc160,
                    "trunc160_pct": round(100 * trunc160 / max(1, tot_ents), 2),
                    "max_len": max_len,
                    "per_type": {
                        k: {"total": v[0], "gt10": v[1], "gt10_pct": round(100 * v[1] / max(1, v[0]), 2), "gt20": v[2]}
                        for k, v in sorted(by_type.items(), key=lambda kv: -kv[1][1])
                    },
                }

                active_tmutex = [list(p) for p in tmutex if p[0] in present_types and p[1] in present_types]
                active_imutex_exact = [list(p) for p in imutex if p[0] in present_concepts_exact and p[1] in present_concepts_exact]
                active_imutex_any_end = [list(p) for p in imutex if p[0] in present_concepts_exact or p[1] in present_concepts_exact]
                active_imutex_sub = [list(p) for p in imutex if p[0] in present_concepts_sub and p[1] in present_concepts_sub]

                me_report[dom][regime][split] = {
                    "sentences": len(rows),
                    "total_mentions": tot_ents,
                    "type_me_total": len(tmutex),
                    "type_me_both_endpoints_present": len(active_tmutex),
                    "type_me_active_pairs": active_tmutex,
                    "type_me_mentions": tmutex_span_hits,
                    "type_me_mentions_pct": round(100 * tmutex_span_hits / max(1, tot_ents), 2),
                    "inst_me_total": len(imutex),
                    "inst_me_both_endpoints_exact": len(active_imutex_exact),
                    "inst_me_any_endpoint_exact": len(active_imutex_any_end),
                    "inst_me_both_endpoints_substring": len(active_imutex_sub),
                    "inst_me_unique_concepts_exact": len(present_concepts_exact),
                    "inst_me_mentions_exact": imutex_exact_hits,
                    "inst_me_mentions_exact_pct": round(100 * imutex_exact_hits / max(1, tot_ents), 2),
                    "inst_me_mentions_substring": imutex_sub_hits,
                    "parent_type_mentions": parent_type_hits,
                    "sentences_with_me_pair_cooccurrence": cooccur_me_sents,
                    "attractive_type_edges_total": len(attract),
                }

    return span_report, me_report


def paired_tost_and_mde(diffs):
    """For n=10 paired seed diffs (in F1 points):
    - mean, sample sd, se
    - 90% paired-t CI (for TOST equivalence) & 90% percentile bootstrap CI
    - 95% paired-t CI & 95% percentile bootstrap CI
    - MDE at 80% power, two-sided alpha=0.05
    - Smallest equivalence margin delta* that TOST rejects at alpha=0.05
    """
    n = len(diffs)
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    t95 = 2.262157
    t90 = 1.833113
    t80 = 0.883404
    ci95_t = [mean - t95 * se, mean + t95 * se]
    ci90_t = [mean - t90 * se, mean + t90 * se]
    mde80 = (t95 + t80) * se
    tost_min_margin_t = max(abs(ci90_t[0]), abs(ci90_t[1]))

    rng = random.Random(2026)
    boots = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(10000)
    )
    ci95_b = [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]]
    ci90_b = [boots[int(0.05 * len(boots))], boots[int(0.95 * len(boots))]]
    tost_min_margin_b = max(abs(ci90_b[0]), abs(ci90_b[1]))

    return {
        "n": n,
        "mean": round(mean, 2),
        "sd": round(sd, 2),
        "se": round(se, 2),
        "ci95_t": [round(x, 2) for x in ci95_t],
        "ci90_t": [round(x, 2) for x in ci90_t],
        "ci95_boot": [round(x, 2) for x in ci95_b],
        "ci90_boot": [round(x, 2) for x in ci90_b],
        "mde_80pct_power": round(mde80, 2),
        "tost_min_equiv_margin_t": round(tost_min_margin_t, 2),
        "tost_min_equiv_margin_boot": round(tost_min_margin_b, 2),
    }


def audit_mde_tost(rev_dir: Path):
    data = json.loads((rev_dir / "all_runs.json").read_text(encoding="utf-8"))
    idx = {}
    for r in data:
        if r.get("kind") not in ("main", "roberta"):
            continue
        key = (r["kind"], r["protocol"], r["domain"], r["train"], r["arm"], r["seed"])
        idx[key] = r["F1"] * 100.0

    seeds = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    out = {}
    for kind, prot in [("main", "default"), ("main", "typelr1e-3"), ("roberta", "roberta-default")]:
        out[f"{kind}:{prot}"] = {}
        for dom, tr in [("law", 600), ("medical", 180), ("medical", 600), ("tcm", 600)]:
            cell_key = f"{dom}_{tr}"
            out[f"{kind}:{prot}"][cell_key] = {}
            for a, b, label in [
                ("explicit", "none", "explicit-none"),
                ("explicit", "randsign", "explicit-randsign"),
                ("explicit", "removed", "explicit-removed"),
                ("sgcn", "explicit", "sgcn-explicit"),
            ]:
                diffs = [idx[(kind, prot, dom, tr, a, s)] - idx[(kind, prot, dom, tr, b, s)] for s in seeds]
                out[f"{kind}:{prot}"][cell_key][label] = paired_tost_and_mde(diffs)
    return out


def audit_geometry(rev_dir: Path):
    geom_path = rev_dir / "me_geometry_law.json"
    lam_path = rev_dir / "lambda_sweep_runs.json"
    if not lam_path.exists():
        lam_path = rev_dir / "lambda_sweep_and_separation_runs.json"
    res = {}
    if geom_path.exists():
        g = json.loads(geom_path.read_text(encoding="utf-8"))
        res["me_geometry_law_keys"] = list(g.keys()) if isinstance(g, dict) else f"list({len(g)})"
        res["me_geometry_law_sample"] = g if isinstance(g, dict) and len(json.dumps(g)) < 6000 else str(g)[:1500]
    if lam_path.exists():
        l = json.loads(lam_path.read_text(encoding="utf-8"))
        res["lambda_sweep_len"] = len(l) if isinstance(l, list) else list(l.keys())
        if isinstance(l, list):
            by_grp = defaultdict(list)
            for r in l:
                grp = (r.get("protocol"), r.get("lam"))
                val = r.get("cos_best")
                if isinstance(val, list) and val:
                    val = val[0]
                if isinstance(val, (int, float)):
                    by_grp[str(grp)].append(float(val))
            res["lambda_sample_keys"] = list(l[0].keys()) if l else []
            res["lambda_cos_summary"] = {}
            for k, vals in sorted(by_grp.items()):
                n = len(vals)
                m = statistics.mean(vals)
                sd = statistics.stdev(vals) if n > 1 else 0.0
                se = sd / math.sqrt(n)
                t95 = 2.262157 if n == 10 else 4.30265 if n == 3 else 1.96
                res["lambda_cos_summary"][k] = {
                    "n": n, "mean": round(m, 4), "sd": round(sd, 4),
                    "ci95_t": [round(m - t95 * se, 4), round(m + t95 * se, 4)],
                    "min": round(min(vals), 4), "max": round(max(vals), 4),
                }
    return res


def main():
    args = _parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(args.v16_dir))
    from build_datasets import ATTRACT, MUTEX_INST, MUTEX_TYPE

    span_rep, me_rep = audit_spans_and_me(args.data_dir, MUTEX_TYPE, MUTEX_INST, ATTRACT)
    mde_rep = audit_mde_tost(args.rev_dir)
    geom_rep = audit_geometry(args.rev_dir)

    (args.out_dir / "span_length_audit.json").write_text(json.dumps(span_rep, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "me_coverage_audit.json").write_text(json.dumps(me_rep, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "mde_tost_audit.json").write_text(json.dumps(mde_rep, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "geometry_ci_audit.json").write_text(json.dumps(geom_rep, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== 1. SPAN LENGTH (>10 / >20) & MAX_LEN=160 SUMMARY ===")
    for dom in ["medical", "tcm", "law"]:
        for reg in ["full", "capped"]:
            parts = []
            for sp in ["train", "dev", "test"]:
                d = span_rep[dom][reg][sp]
                parts.append(f"{sp}:{d['gt10']}/{d['total_mentions']}({d['gt10_pct']}%>10, {d['gt20_pct']}%>20)")
            print(f"  {dom:7s} [{reg:6s}]: " + " | ".join(parts))

    print("\n=== 2. ME COVERAGE SUMMARY (FULL / CAPPED) ===")
    for dom in ["law", "tcm", "medical"]:
        for reg in ["full", "capped"]:
            parts = []
            for sp in ["train", "dev", "test"]:
                d = me_rep[dom][reg][sp]
                if dom == "law":
                    parts.append(f"{sp}: activeTypeME={d['type_me_both_endpoints_present']}/{d['type_me_total']}, spans={d['type_me_mentions']}/{d['total_mentions']}({d['type_me_mentions_pct']}%), coocSents={d['sentences_with_me_pair_cooccurrence']}")
                else:
                    parts.append(f"{sp}: activeInstME(bothExact)={d['inst_me_both_endpoints_exact']}/{d['inst_me_total']}, exactSpans={d['inst_me_mentions_exact']}/{d['total_mentions']}({d['inst_me_mentions_exact_pct']}%), parentSpans={d['parent_type_mentions']}, coocSents={d['sentences_with_me_pair_cooccurrence']}")
            print(f"  {dom:7s} [{reg:6s}]: " + " | ".join(parts))

    print("\n=== 3. MDE (80% POWER) & TOST 90% CI (explicit - none) ===")
    for grp, cells in mde_rep.items():
        for ck, comps in cells.items():
            c = comps["explicit-none"]
            print(f"  {grp:16s} {ck:11s}: mean={c['mean']:+.2f}, 95%t={c['ci95_t']}, 90%t={c['ci90_t']}, MDE80=±{c['mde_80pct_power']}, TOST_margin=±{c['tost_min_equiv_margin_t']}")

    print("\n=== 4. GEOMETRY CI ===")
    print("  lambda_sample_keys:", geom_rep.get("lambda_sample_keys"))
    for k, v in geom_rep.get("lambda_cos_summary", {}).items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
