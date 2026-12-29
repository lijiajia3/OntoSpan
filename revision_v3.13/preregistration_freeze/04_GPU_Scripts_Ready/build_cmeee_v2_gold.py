#!/usr/bin/env python3
"""Build clean, gold-labeled CMeEE-V2 medical splits for Access-2026-53226 (v3.3).

Provenance fix:
- The legacy v16 medical split (18,400 / 2,300 / 2,300 = 23,000) inadvertently
  concatenated the 3,000 UNLABELED sentences from official CMeEE-V2_test.json
  (where entities=[] are placeholders for competition submission) and had
  15 cross-split duplicate texts.
- This script reconstructs a 100% gold-labeled medical split exclusively from
  official labeled CMeEE-V2_train.json (15,000) and CMeEE-V2_dev.json (5,000):
    * train.jsonl: all 15,000 official CMeEE-V2_train records (incl. 68 genuine empty)
    * dev.jsonl:   2,500 records from official CMeEE-V2_dev (text-grouped, seed=20261204)
    * test.jsonl:  2,500 records from official CMeEE-V2_dev (text-grouped, seed=20261204)
- Cross-split text overlap is verified to be strictly 0 across all pairs.
"""

import argparse
import hashlib
import json
import random
import zipfile
from pathlib import Path

V2_TO_ZH = {
    "bod": "身体部位",
    "dep": "科室",
    "dis": "疾病",
    "dru": "药物",
    "equ": "医疗设备",
    "ite": "检验项目",
    "mic": "微生物",
    "pro": "医疗程序",
    "sym": "临床表现",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_record(rec: dict, rid: str) -> dict:
    txt = rec["text"]
    ents = []
    seen = set()
    for e in rec.get("entities", []):
        s = int(e["start_idx"])
        ed = int(e["end_idx"])
        t = V2_TO_ZH[e["type"]]
        if 0 <= s < ed <= len(txt):
            key = (s, ed, t)
            if key not in seen:
                seen.add(key)
                ents.append([s, ed, t])
    ents.sort(key=lambda x: (x[0], x[1], x[2]))
    return {"id": rid, "text": txt, "entities": ents}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip-path", type=Path, required=True, help="Path to official CMeEE-V2.zip")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for train/dev/test.jsonl")
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    with zipfile.ZipFile(args.zip_path) as zf:
        v2_tr = json.loads(zf.read("CMeEE-V2/CMeEE-V2_train.json").decode("utf-8"))
        v2_dv = json.loads(zf.read("CMeEE-V2/CMeEE-V2_dev.json").decode("utf-8"))

    # Verify zero overlap between official train and dev
    tr_texts = {r["text"] for r in v2_tr}
    dv_texts = {r["text"] for r in v2_dv}
    overlap_official = tr_texts & dv_texts
    assert len(overlap_official) == 0, f"Unexpected official train/dev overlap: {len(overlap_official)}"

    # Group official dev by exact text (all 5,000 are unique, grouping guarantees zero leakage)
    groups = {}
    for r in v2_dv:
        groups.setdefault(r["text"], []).append(r)
    keys = sorted(groups.keys())
    rng = random.Random(args.seed)
    rng.shuffle(keys)

    dev_rows_raw, test_rows_raw = [], []
    half = len(v2_dv) // 2
    for k in keys:
        if len(dev_rows_raw) < half:
            dev_rows_raw.extend(groups[k])
        else:
            test_rows_raw.extend(groups[k])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": [convert_record(r, f"medical_v2_train_{i:06d}") for i, r in enumerate(v2_tr)],
        "dev": [convert_record(r, f"medical_v2_dev_{i:06d}") for i, r in enumerate(dev_rows_raw)],
        "test": [convert_record(r, f"medical_v2_test_{i:06d}") for i, r in enumerate(test_rows_raw)],
    }

    # Strict cross-split zero-leakage assertions
    sets = {k: {r["text"] for r in rows} for k, rows in splits.items()}
    assert len(sets["train"] & sets["dev"]) == 0
    assert len(sets["train"] & sets["test"]) == 0
    assert len(sets["dev"] & sets["test"]) == 0

    meta = {"source": str(args.zip_path.name), "seed": args.seed, "splits": {}}
    for name, rows in splits.items():
        p = args.out_dir / f"{name}.jsonl"
        with p.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_ents = sum(len(r["entities"]) for r in rows)
        n_empty = sum(1 for r in rows if not r["entities"])
        n_gt25 = sum(1 for r in rows for s, e, _ in r["entities"] if (e - s) > 25)
        n_gt15 = sum(1 for r in rows for s, e, _ in r["entities"] if (e - s) > 15)
        meta["splits"][name] = {
            "count": len(rows),
            "empty_entities": n_empty,
            "total_entities": n_ents,
            "reach_lmax15_pct": round(100.0 * (1.0 - n_gt15 / max(1, n_ents)), 2),
            "reach_lmax25_pct": round(100.0 * (1.0 - n_gt25 / max(1, n_ents)), 2),
            "sha256": sha256_file(p),
        }
        print(f"{name:5s}: n={len(rows):5d}, empty={n_empty:2d}, ents={n_ents:5d}, "
              f"reach@15={meta['splits'][name]['reach_lmax15_pct']:.2f}%, "
              f"reach@25={meta['splits'][name]['reach_lmax25_pct']:.2f}%, "
              f"sha256={meta['splits'][name]['sha256']}")

    (args.out_dir / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
