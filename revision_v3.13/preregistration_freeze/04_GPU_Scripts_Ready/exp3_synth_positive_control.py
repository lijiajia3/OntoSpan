#!/usr/bin/env python3
"""Stage 4 (R1 Smaller Point 3 / R3-C5): Production-Code OntoSpan Synthetic Positive Control.

Instantiates the production `legacy.OntoSpan` class and `calibrated_engine.make_calibrated_model` /
`calibrated_engine.run_single_job` pipeline via a deterministic `PlantedAntipodalEncoder`
(zero standalone toy head).

Controlled Experimental Overrides (Explicitly Disclosed):
  - `freeze_span_proj=True`: replaces `span_proj` (`Linear -> LayerNorm -> GELU`) and `width_emb`
    with `_IdentitySpanSlice(d_out)` so planted antipodal span coordinates pass directly to
    `W_bi` and prototype scoring without being compressed into the positive cone by `GELU`
    (lower bound `-0.17`) and shared width embeddings.
  - `gnn_depth=1`, `lmax=1`, `lr=lr_head=lr_type=5e-2`, `lam=0.3`, `max_epochs=35`, `patience=0`.

Purpose & Pre-Registered Arm Roles:
  1. Primary Positive Control (`antipodal | free_Wbi`, `implicit_real`):
     Verifies that when span features obey exact antipodal geometry (e_b = -e_a) in a scarce-pair
     setting, the production `OntoSpan` scoring, training, and signed-Laplacian regularization
     (`L_onto`) pipeline with unconstrained `W_bi` detects a reproducible, statistically significant
     ME-specific F1 gain over `none`, `implicit_removed`, and `implicit_flipped` (`flipped_sign`).
     (Note: any linear `W_bi` preserves exact antipodality, enabling 40-shot -> 1-shot direction
     transfer; what `W_bi` can absorb on real positive-cone data is non-collinear partial repulsion.)
  2. Explicit Operator Mechanism Test (`explicit_real` vs `explicit_onto_real`):
     Tests pure `SignedGAT` (no `L_onto`, unconstrained `W` + gating on isolated 2-node negative
     edges) alongside joint `SignedGAT + L_onto` (`explicit_onto`, Algorithm 1) on the exact same
     production `SignedGAT` module.
  3. Companion Regimes (`antipodal | identity_Wbi` and `dense_k4` under `free_Wbi` & `identity_Wbi`):
     Diagnostics for constrained `W_bi = I/sqrt(d)` and 4-node all-negative tetrahedral cliques
     (6 pairwise ME edges; `random_sign` N/A on all-negative cliques, all-edge sign flip omitted).
  4. Deterministic `SignedGAT` Negative-Branch Operator Unit Check (<0.01s):
     Independent analytical assertion verifying that production `legacy.SignedGAT` strictly
     subtracts negative-neighbor messages (`pos - neg`), matches hand-computed outputs against
     `removed` and `flipped` graphs, and exhibits exact component-level `W -> -W` sign-flip
     invariance on isolated 2-node negative-only components (and NOT on positive-edge components).

Usage:
  python3 exp3_synth_positive_control.py --out-dir ./runs_stage4_posctrl --device cpu
  python3 exp3_synth_positive_control.py --out-dir ./runs_stage4_dry --dry-run
"""

import argparse
import random
import statistics
from pathlib import Path

import torch
import torch.nn as nn

import calibrated_engine as ce
import ontospan_experiment as legacy

SEEDS_12 = list(range(1, 13))

PLANTED_TYPES = ["∅", "ME1_a", "ME1_b", "ME2_a", "ME2_b", "REL_a", "REL_b", "EASY_a", "EASY_b"]
PLANTED_ONTO = {
    "attract": [("REL_a", "REL_b", legacy.W_RELATED)],
    "tmutex": [("ME1_a", "ME1_b"), ("ME2_a", "ME2_b")],
    "imutex": [],
    "parent": None,
}
ME_TYPES_PLANTED = ("ME1_a", "ME1_b", "ME2_a", "ME2_b")

K4_TYPES = ["∅", "K4_0", "K4_1", "K4_2", "K4_3", "EASY_a", "EASY_b"]
K4_NAMES = ("K4_0", "K4_1", "K4_2", "K4_3")
K4_ONTO = {
    "attract": [],
    "tmutex": [(K4_NAMES[i], K4_NAMES[j]) for i in range(4) for j in range(i + 1, 4)],
    "imutex": [],
    "parent": None,
}


class PlantedAntipodalEncoder(nn.Module):
    """Deterministic frozen encoder mapping synthetic single-token spans directly
    to planted antipodal (or tetrahedral K4) hidden vectors to feed production
    `legacy.OntoSpan` + `calibrated_engine` (paired with disclosed `freeze_span_proj=True`
    so `GELU` in `span_proj` does not collapse antipodal coordinates)."""

    def __init__(self, hidden: int, token_vecs: dict[str, torch.Tensor]):
        super().__init__()
        self.hidden = hidden
        self.token_vecs = {k: v.clone().float() for k, v in token_vecs.items()}
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.resolved_snapshot = "planted_antipodal_encoder"

    def forward(self, texts: list[str]):
        dev = self._dummy.device
        reps_list, offs_list = [], []
        for txt in texts:
            parts = txt.split(" ")
            vecs = []
            offs = []
            pos = 0
            for tok in parts:
                vecs.append(self.token_vecs[tok].to(dev))
                offs.append((pos, pos + len(tok)))
                pos += len(tok) + 1
            reps_list.append(torch.stack(vecs, dim=0))
            offs_list.append(offs)
        return reps_list, offs_list


def _make_planted_dataset(seed: int, regime: str = "antipodal", hidden: int = 32, dry_run: bool = False):
    g = torch.Generator().manual_seed((202600 if regime == "antipodal" else 303700) + seed)
    q, _ = torch.linalg.qr(torch.randn(hidden, hidden, generator=g))
    if regime == "antipodal":
        onto = PLANTED_ONTO
        me_types = ME_TYPES_PLANTED
        centers = {
            "∅": torch.zeros(hidden),
            "ME1_a":  1.5 * q[:, 1],
            "ME1_b": -1.5 * q[:, 1],
            "ME2_a":  1.5 * q[:, 2],
            "ME2_b": -1.5 * q[:, 2],
            "REL_a":  1.3 * q[:, 5] + 0.6 * q[:, 6],
            "REL_b":  1.3 * q[:, 5] - 0.6 * q[:, 6],
            "EASY_a": 1.6 * q[:, 7],
            "EASY_b": 1.6 * q[:, 8],
        }
        k_rich = 12 if dry_run else 40
        k_scarce = 1
        k_other = 12 if dry_run else 40
        n_test = 30 if dry_run else 160
        tr_counts = {"∅": 40 if dry_run else 160, "ME1_a": k_rich, "ME1_b": k_scarce, "ME2_a": k_rich, "ME2_b": k_scarce,
                     "REL_a": k_other, "REL_b": k_other, "EASY_a": k_other, "EASY_b": k_other}
        dv_counts = {"∅": 20 if dry_run else 60, "ME1_a": 10, "ME1_b": 10, "ME2_a": 10, "ME2_b": 10,
                     "REL_a": 10, "REL_b": 10, "EASY_a": 10, "EASY_b": 10}
        te_counts = {"∅": 60 if dry_run else 300, "ME1_a": n_test, "ME1_b": n_test, "ME2_a": n_test, "ME2_b": n_test,
                     "REL_a": 40, "REL_b": 40, "EASY_a": 40, "EASY_b": 40}
    else:
        onto = K4_ONTO
        me_types = K4_NAMES
        tet = torch.tensor([
            [ 1.0,  1.0,  1.0],
            [ 1.0, -1.0, -1.0],
            [-1.0,  1.0, -1.0],
            [-1.0, -1.0,  1.0],
        ]) * 0.9
        basis = q[:, 1:4]
        centers = {"∅": torch.zeros(hidden), "EASY_a": 1.6 * q[:, 4], "EASY_b": 1.6 * q[:, 5]}
        for idx, nm in enumerate(K4_NAMES):
            centers[nm] = basis @ tet[idx]
        k_rich = 12 if dry_run else 40
        k_scarce = 2
        n_test = 30 if dry_run else 160
        tr_counts = {"∅": 40 if dry_run else 160, "K4_0": k_rich, "K4_1": k_scarce, "K4_2": k_scarce, "K4_3": k_scarce,
                     "EASY_a": k_rich, "EASY_b": k_rich}
        dv_counts = {"∅": 20 if dry_run else 60, "K4_0": 10, "K4_1": 10, "K4_2": 10, "K4_3": 10, "EASY_a": 10, "EASY_b": 10}
        te_counts = {"∅": 60 if dry_run else 300, "K4_0": n_test, "K4_1": n_test, "K4_2": n_test, "K4_3": n_test, "EASY_a": 40, "EASY_b": 40}

    token_vecs = {}
    tok_id = 0
    noise_std = 0.45

    def make_split(counts: dict[str, int]):
        nonlocal tok_id
        rows = []
        items = []
        for cls_name, cnt in counts.items():
            for _ in range(cnt):
                tok = f"T{tok_id}"
                tok_id += 1
                token_vecs[tok] = centers[cls_name] + noise_std * torch.randn(hidden, generator=g)
                items.append((tok, cls_name))
        rng = random.Random(int(torch.randint(0, 10**9, (1,), generator=g).item()))
        rng.shuffle(items)
        # Pack 4 independent 1-token mentions per synthetic sentence (lmax=1)
        for i in range(0, len(items), 4):
            chunk = items[i : i + 4]
            txt_parts = []
            ents = []
            pos = 0
            for tok, cls_name in chunk:
                txt_parts.append(tok)
                if cls_name != "∅":
                    ents.append((pos, pos + len(tok), cls_name))
                pos += len(tok) + 1
            rows.append((" ".join(txt_parts), ents))
        return rows

    tr_rows = make_split(tr_counts)
    dv_rows = make_split(dv_counts)
    te_rows = make_split(te_counts)
    audit = dict(domain=f"synth_{regime}", train_used=len(tr_rows), dev_used=len(dv_rows), test_used=len(te_rows))
    data_tuple = (tr_rows, dv_rows, te_rows, tr_rows + dv_rows, audit)
    return data_tuple, onto, me_types, token_vecs


def _extract_me_f1(res: dict, me_types: tuple[str, ...]) -> float:
    pt = res["test_per_type_raw"]
    tp = sum(pt.get(t, {}).get("tp", 0) for t in me_types)
    fp = sum(pt.get(t, {}).get("fp", 0) for t in me_types)
    fn = sum(pt.get(t, {}).get("fn", 0) for t in me_types)
    return 200.0 * tp / max(1, 2 * tp + fp + fn)


def verify_signedgat_operator_unit_check() -> dict:
    """Deterministic analytical unit check (<0.01s) directly verifying production `legacy.SignedGAT`'s
    negative-message subtraction branch (`agg = pos - neg`) and component-level `W -> -W` gauge
    invariance on isolated 2-node negative-only components (independent of `L_onto`)."""
    with torch.no_grad():
        d = 4
        gat = legacy.SignedGAT(d=d, depth=1)
        gat.W.weight.copy_(torch.eye(d))
        gat.a_pos.weight.zero_()
        gat.a_neg.weight.zero_()
        gat.gate.weight.zero_()
        gat.gate.bias.zero_()  # sigmoid(0) = 0.5 exactly
        gat.ln.weight.fill_(1.0)
        gat.ln.bias.zero_()

        x = torch.tensor([
            [ 2.0, -1.0,  0.5, -1.5],  # node 0 (isolated ME pair with node 1)
            [-1.0,  2.0, -1.5,  0.5],  # node 1 (isolated ME pair with node 0)
            [ 1.0,  0.5, -2.0,  0.5],  # node 2 (positive neighbor of node 3)
            [ 0.5, -1.5,  1.5, -0.5],  # node 3 (positive neighbor of node 2)
        ], dtype=torch.float32)

        pos_real = [[], [], [3], [2]]
        neg_real = [[1], [0], [], []]
        out_real = gat(x, pos_real, neg_real)

        # Analytical expected output for node 0: agg = -x[1], mix = 0.5 * (-x[1]) + 0.5 * x[0]
        exp_node0 = torch.nn.functional.layer_norm(0.5 * (-x[1]) + 0.5 * x[0], (d,))
        err_neg_branch = float((out_real[0] - exp_node0).abs().max().item())
        assert err_neg_branch < 1e-6, f"SignedGAT negative branch mismatch: {err_neg_branch}"

        # Compare against removed (no negative edges) and sign-flipped (ME edges made positive)
        out_rem = gat(x, pos_real, [[], [], [], []])
        diff_vs_rem = float((out_real[:2] - out_rem[:2]).abs().max().item())
        assert diff_vs_rem > 0.1, f"SignedGAT failed to react to negative edge removal: {diff_vs_rem}"

        pos_flip = [[1], [0], [3], [2]]
        neg_flip = [[], [], [], []]
        out_flip_same_W = gat(x, pos_flip, neg_flip)
        diff_vs_flip = float((out_real[:2] - out_flip_same_W[:2]).abs().max().item())
        assert diff_vs_flip > 0.1, f"SignedGAT failed to distinguish negative vs positive sign: {diff_vs_flip}"

        # Component-level gauge invariance check: W -> -W on flipped graph matches isolated negative
        # component (nodes 0, 1) to 0.0, while diverging on positive-edge component (nodes 2, 3)
        gat.W.weight.copy_(-torch.eye(d))
        out_flip_neg_W = gat(x, pos_flip, neg_flip)
        iso_comp_diff = float((out_real[:2] - out_flip_neg_W[:2]).abs().max().item())
        pos_comp_diff = float((out_real[2:] - out_flip_neg_W[2:]).abs().max().item())
        assert iso_comp_diff < 1e-6, f"Expected exact isolated-component gauge invariance, got {iso_comp_diff}"
        assert pos_comp_diff > 0.5, f"Expected positive-component divergence under W->-W, got {pos_comp_diff}"

    return dict(
        passed=True,
        max_analytical_err=round(err_neg_branch, 8),
        neg_vs_removed_max_diff=round(diff_vs_rem, 4),
        neg_vs_flipped_max_diff=round(diff_vs_flip, 4),
        isolated_neg_component_gauge_diff=round(iso_comp_diff, 8),
        positive_component_gauge_diff=round(pos_comp_diff, 4),
    )


def run_regime(out_dir: Path, regime: str, identity_wbi: bool, seeds: list[int], device: str, dry_run: bool):
    seeds = list(dict.fromkeys(seeds))
    wbi_tag = "identity_wbi" if identity_wbi else "free_wbi"
    arms = [
        ("none",          "real",    "none",                  {"lr_type": 5e-2}),
        ("implicit",      "real",    "implicit_real",         {"lam": 0.3, "lr_type": 5e-2}),
        ("implicit",      "removed", "implicit_removed",      {"lam": 0.3, "lr_type": 5e-2}),
        ("explicit",      "real",    "explicit_real",         {"lr_type": 5e-2}),
        ("explicit",      "removed", "explicit_removed",      {"lr_type": 5e-2}),
        ("explicit_onto", "real",    "explicit_onto_real",    {"lam": 0.3, "lr_type": 5e-2}),
        ("explicit_onto", "removed", "explicit_onto_removed", {"lam": 0.3, "lr_type": 5e-2}),
    ]
    if regime == "antipodal":
        arms.append(("implicit",      "flipped_sign", "implicit_flipped",      {"lam": 0.3, "lr_type": 5e-2}))
        arms.append(("explicit",      "flipped_sign", "explicit_flipped",      {"lr_type": 5e-2}))
        arms.append(("explicit_onto", "flipped_sign", "explicit_onto_flipped", {"lam": 0.3, "lr_type": 5e-2}))

    scores = {}
    for sd in seeds:
        data_tuple, onto, me_types, token_vecs = _make_planted_dataset(sd, regime=regime, hidden=32, dry_run=dry_run)
        for mode, pert, tag, extra in arms:
            jid = f"exp3_{regime}_{wbi_tag}_{tag}_s{sd}"
            job = dict(
                id=jid,
                family=f"stage4_prod_ontospan_{regime}_{wbi_tag}",
                domain=f"synth_{regime}",
                frac=1.0,
                mode=mode,
                perturb=pert,
                seed=sd,
                encoder="planted_antipodal_encoder",
                encoder_revision=None,
                w_null=1.0,
                rho=0,
                lmax=1,
                max_length=64,
                lr=5e-2,
                lr_head=5e-2,
                lr_type=5e-2,
                scale_logits=True,
                identity_wbi=identity_wbi,
                freeze_span_proj=True,
                max_epochs=6 if dry_run else 35,
                patience=0,
                warmup_ratio=0.0,
                grad_clip=0.0,
                gnn_depth=1,
                lam=0.3,
                gamma=1.0,
                me_weight=1.0,
                batch_size=16,
                accum=1,
                fast_spans=True,
                type_mutex=False,
                score_anchors=False,
                fixed_tau=0.0,
                tune_tau_during_es=False,
            )
            job.update(extra)
            enc_fac = lambda tv=token_vecs: PlantedAntipodalEncoder(hidden=32, token_vecs=tv)
            res = ce.run_single_job(
                job, out_dir / jid, device="cpu" if dry_run else device, data_tuple=data_tuple, onto_override=onto, encoder_factory=enc_fac
            )
            scores[(tag, sd)] = _extract_me_f1(res, me_types)

    arm_summary = {}
    for _, _, tag, _ in arms:
        vals = [scores[(tag, s)] for s in seeds]
        arm_summary[tag] = dict(
            n=len(vals),
            me_f1_mean=round(statistics.mean(vals), 2),
            me_f1_sd=round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
        )

    contrasts_spec = [
        ("implicit_real",      "none",                  "implicit_real - none"),
        ("implicit_real",      "implicit_removed",      "implicit_real - removed"),
        ("explicit_real",      "none",                  "explicit_real - none"),
        ("explicit_real",      "explicit_removed",      "explicit_real - removed"),
        ("explicit_onto_real", "none",                  "explicit_onto_real - none"),
        ("explicit_onto_real", "explicit_onto_removed", "explicit_onto_real - removed"),
    ]
    if regime == "antipodal":
        contrasts_spec.insert(2, ("implicit_real", "implicit_flipped", "implicit_real - flipped"))
        contrasts_spec.insert(5, ("explicit_real", "explicit_flipped", "explicit_real - flipped"))
        contrasts_spec.append(("explicit_onto_real", "explicit_onto_flipped", "explicit_onto_real - flipped"))

    paired_rows = []
    for a, b, label in contrasts_spec:
        diffs = [scores[(a, s)] - scores[(b, s)] for s in seeds]
        paired_rows.append(dict(comparison=label, **ce.summarize_paired_diffs(diffs)))
    ce.holm_adjust(paired_rows, p_key="p_signflip_raw", out_key="p_holm")

    by_c = {r["comparison"]: r for r in paired_rows}
    complete = (not dry_run) and (set(seeds) == set(SEEDS_12))

    def _triple_pass(prefix: str) -> bool:
        r_n = by_c[f"{prefix} - none"]
        r_r = by_c[f"{prefix} - removed"]
        r_fl = by_c[f"{prefix} - flipped"]
        return bool(
            complete
            and r_n["p_holm_raw"] < 0.05 and r_n["mean_raw"] >= 1.5
            and r_r["p_holm_raw"] < 0.05 and r_r["mean_raw"] >= 1.5
            and r_fl["p_holm_raw"] < 0.05 and r_fl["mean_raw"] >= 1.5
        )

    implicit_pass = None
    explicit_onto_pass = None
    explicit_pure_pass = None
    pos_ctrl_pass = None
    # Primary positive controls: BOTH `implicit_real` (L_onto + free W_bi) and `explicit_onto_real`
    # (SignedGAT + L_onto + free W_bi, Algorithm 1) on antipodal features. Pure `explicit_real`
    # (SignedGAT without L_onto) is reported separately as an isolated-edge gauge-invariance check.
    if regime == "antipodal" and not identity_wbi:
        implicit_pass = _triple_pass("implicit_real")
        explicit_onto_pass = _triple_pass("explicit_onto_real")
        explicit_pure_pass = _triple_pass("explicit_real")
        pos_ctrl_pass = bool(implicit_pass and explicit_onto_pass)

    print(f"\n=== STAGE 4 PROD ONTOSPAN [{regime} | {wbi_tag}] (n={len(seeds)}, pos_ctrl_pass={pos_ctrl_pass}, implicit={implicit_pass}, explicit_onto={explicit_onto_pass}, explicit_pure={explicit_pure_pass}) ===")
    for tag, st in arm_summary.items():
        print(f"  {tag:22s}: ME-F1 = {st['me_f1_mean']:6.2f} ± {st['me_f1_sd']:5.2f}")
    for r in paired_rows:
        print(f"  {r['comparison']:30s}: {r['mean']:+6.2f} 95%boot={r['ci95_boot']} wins={r['wins']} p={r['p_signflip']:.5f} pH={r['p_holm']:.5f}")

    out = dict(
        regime=regime,
        identity_wbi=identity_wbi,
        complete=complete,
        disclosed_overrides=dict(freeze_span_proj=True, gnn_depth=1, lmax=1, lr=5e-2, lam=0.3, max_epochs=6 if dry_run else 35),
        pos_ctrl_pass=pos_ctrl_pass,
        implicit_pos_ctrl_pass=implicit_pass,
        explicit_onto_pos_ctrl_pass=explicit_onto_pass,
        explicit_pure_pos_ctrl_pass=explicit_pure_pass,
        arms=arm_summary,
        paired=paired_rows,
    )
    if regime == "dense_k4":
        out["companion_note"] = "random_sign_not_applicable_all_negative_clique_and_all_edge_flip_omitted"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("./runs_stage4_posctrl"))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS_12)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    unit_check = verify_signedgat_operator_unit_check()
    print(f"=== SIGNEDGAT DETERMINISTIC OPERATOR UNIT CHECK: PASS ({unit_check}) ===")

    seeds = list(dict.fromkeys(args.seeds))
    seeds = seeds[:2] if args.dry_run else seeds
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(
        signedgat_operator_unit_check=unit_check,
        antipodal_identity_wbi=run_regime(args.out_dir / "antipodal_identity_wbi", "antipodal", True, seeds, args.device, args.dry_run),
        antipodal_free_wbi=run_regime(args.out_dir / "antipodal_free_wbi", "antipodal", False, seeds, args.device, args.dry_run),
        dense_k4_identity_wbi=run_regime(args.out_dir / "dense_k4_identity_wbi", "dense_k4", True, seeds, args.device, args.dry_run),
        dense_k4_free_wbi=run_regime(args.out_dir / "dense_k4_free_wbi", "dense_k4", False, seeds, args.device, args.dry_run),
    )
    ce.dump_json(args.out_dir / "exp3_prod_ontospan_summary.json", summary)


if __name__ == "__main__":
    main()
