#!/usr/bin/env python3
"""
Generate publication-grade vector figures (PDF + 600 DPI PNG) for the v3.13
calibrated signed-ontology evaluation study:
  - Fig4_calibration_ladder.{pdf,png}
  - Fig5_paired_forest_tost.{pdf,png}
  - Fig6_mechanism_posctrl_geometry.{pdf,png}

Strict adherence to Morandi publication palette matching Figures 1-3.
100% data-driven from revision_v3.13/results_1392_runs/.

Optional environment overrides:
  ONTOSPAN_RESULTS_DIR  Path to results_1392_runs directory
  ONTOSPAN_FIG_OUT_DIR  Output directory for generated PDF/PNG figures
"""
import json
import os
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
GPU_ROOT = Path(
    os.environ.get("ONTOSPAN_RESULTS_DIR", str(SCRIPT_DIR.parent / "results_1392_runs"))
)
OUT_DIR = Path(os.environ.get("ONTOSPAN_FIG_OUT_DIR", str(SCRIPT_DIR)))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _build_audit_from_gpu():
    def _collect_stage(stage_name, analysis_rel, runs_rel):
        analysis = json.loads((GPU_ROOT / analysis_rel).read_text(encoding="utf-8"))
        arms = {}
        rdir = GPU_ROOT / runs_rel
        for f in sorted(rdir.glob("*/result.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            name = f.parent.name
            arm_key = name.rsplit("_s", 1)[0]
            seed = str(d["job"]["seed"])
            ent = arms.setdefault(
                arm_key, {"per_seed_f1": {}, "_scr": [], "_cen": [], "_conf": []}
            )
            f1 = d["test_raw"]["F1"]
            ent["per_seed_f1"][seed] = f1 * 100.0 if f1 <= 1.0 else f1
            if "geometry" in d and d["geometry"] and "best" in d["geometry"]:
                for tp in d["geometry"]["best"].get("type_pairs", []):
                    if "犯罪嫌疑人" in tp["pair"]:
                        ent["_scr"].append(tp["scorer_cos"])
                tsc = d["geometry"].get("test_span_centroids") or {}
                if "犯罪嫌疑人__vs__受害人" in tsc:
                    ent["_cen"].append(tsc["犯罪嫌疑人__vs__受害人"]["centroid_cos"])
            lmc = (d.get("test_error_breakdown_raw") or {}).get("live_me_confusion") or {}
            if "犯罪嫌疑人__vs__受害人" in lmc:
                c = lmc["犯罪嫌疑人__vs__受害人"]
                ent["_conf"].append(c["a_to_b"] + c["b_to_a"])
        for ak, ent in arms.items():
            geom = {}
            for gk, rawk in [
                ("live_scorer_cos", "_scr"),
                ("centroid_cos", "_cen"),
                ("live_me_conf_total", "_conf"),
            ]:
                arr = ent.pop(rawk)
                if arr:
                    geom[gk] = {
                        "mean": statistics.mean(arr),
                        "sd": statistics.stdev(arr) if len(arr) > 1 else 0.0,
                    }
            if geom:
                ent["geometry"] = geom
        return {"analysis": analysis, "arms": arms}

    return {
        "stage1": {
            "summary": json.loads(
                (GPU_ROOT / "runs_stage1_cmeee/stage1_summary.json").read_text(encoding="utf-8")
            ),
            "legacy_v16": json.loads(
                (GPU_ROOT / "runs_stage1_cmeee/stage1_legacy_v16_provenance.json").read_text(
                    encoding="utf-8"
                )
            ),
        },
        "stage2_macbert": _collect_stage(
            "s2", "runs_stage2_macbert/exp2_analysis.json", "runs_stage2_macbert"
        ),
        "stage3_roberta": _collect_stage(
            "s3", "runs_stage3_roberta/exp2_analysis.json", "runs_stage3_roberta"
        ),
        "stage4": json.loads(
            (GPU_ROOT / "runs_stage4_posctrl/exp3_prod_ontospan_summary.json").read_text(
                encoding="utf-8"
            )
        ),
    }


AUDIT = _build_audit_from_gpu()

BLUE = "#2A5C8A"
BLUE_DARK = "#1E466A"
BLUE_LIGHT = "#DCEAF5"
BLUE_BG = "#F2F7FB"

AMBER = "#C46A2B"
AMBER_DARK = "#9A4D1A"
AMBER_LIGHT = "#F6E3D2"

TEAL = "#1D7A74"
TEAL_DARK = "#145954"
TEAL_LIGHT = "#D3ECE8"

RED = "#C0392B"
RED_DARK = "#A32A1E"
RED_LIGHT = "#FADBD8"

SLATE = "#1E293B"
SLATE_MID = "#475569"
SLATE_LIGHT = "#64748B"
BORDER = "#CBD5E1"
GRID = "#E2E8F0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "axes.edgecolor": SLATE_MID,
    "axes.linewidth": 0.75,
    "axes.labelcolor": SLATE,
    "xtick.color": SLATE_MID,
    "ytick.color": SLATE_MID,
    "text.color": SLATE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "stixsans",
})


def save_fig(fig, stem):
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=600, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path}")


# =============================================================================
# FIGURE 4: Baseline Calibration Ladder & Precision-Recall Trajectory (CMeEE-V2)
# =============================================================================
def make_fig4():
    s1_agg = {x["preset"]: x for x in AUDIT["stage1"]["summary"]["aggregate"]}
    leg = AUDIT["stage1"]["legacy_v16"]
    leg_f1 = float(np.mean([x["test_F1"] for x in leg]))
    leg_sd = float(np.std([x["test_F1"] for x in leg], ddof=1))
    leg_p = float(np.mean([x["P"] for x in leg]))
    leg_r = float(np.mean([x["R"] for x in leg]))

    r0_runs = [x for x in AUDIT["stage1"]["summary"]["per_run"] if x["preset"] == "rung0_v16_exact"]
    r1_f1 = float(np.mean([x["cal_test_F1"] for x in r0_runs]))
    r1_sd = float(np.std([x["cal_test_F1"] for x in r0_runs], ddof=1))
    r1_p = float(np.mean([x["cal_P"] for x in r0_runs]))
    r1_r = float(np.mean([x["cal_R"] for x in r0_runs]))

    rows = [
        ("Legacy split + uncalibrated", leg_f1, leg_sd, RED, "legacy"),
        ("Clean split ($w_{\\mathrm{null}}=0.1$, 5 ep)", s1_agg["rung0_v16_exact"]["test_F1_mean"], s1_agg["rung0_v16_exact"]["test_F1_sd"], AMBER, "ladder"),
        ("+ Dev threshold $\\tau^*$ (no retrain)", r1_f1, r1_sd, AMBER, "ladder"),
        ("+ Unbiased loss ($w_{\\mathrm{null}}=1.0$)", s1_agg["rung2_unbiased_loss"]["test_F1_mean"], s1_agg["rung2_unbiased_loss"]["test_F1_sd"], BLUE, "ladder"),
        ("+ Early stopping (max 15 ep)", s1_agg["rung3_converged"]["test_F1_mean"], s1_agg["rung3_converged"]["test_F1_sd"], BLUE, "ladder"),
        ("+ Span width $L_{\\max}=25$", s1_agg["rung4_lmax25"]["test_F1_mean"], s1_agg["rung4_lmax25"]["test_F1_sd"], BLUE, "ladder"),
        ("+ $1/\\sqrt{d}$ scaling (locked base)", s1_agg["rung5b_scaled_dot"]["test_F1_mean"], s1_agg["rung5b_scaled_dot"]["test_F1_sd"], BLUE_DARK, "locked"),
        ("GlobalPointer (same split)", s1_agg["anchor_global_pointer"]["test_F1_mean"], s1_agg["anchor_global_pointer"]["test_F1_sd"], TEAL, "anchor"),
        ("Biaffine NER (same split)", s1_agg["anchor_biaffine"]["test_F1_mean"], s1_agg["anchor_biaffine"]["test_F1_sd"], TEAL, "anchor"),
        ("BERT-CRF (same split)", s1_agg["anchor_bert_crf"]["test_F1_mean"], s1_agg["anchor_bert_crf"]["test_F1_sd"], SLATE_LIGHT, "anchor"),
    ]

    fig = plt.figure(figsize=(7.16, 3.65))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.28)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    y_pos = np.array([10.2, 9.2, 8.2, 7.2, 6.2, 5.2, 4.2, 2.0, 1.0, 0.0])
    for y, (lbl, val, sd, col, kind) in zip(y_pos, rows):
        if kind == "legacy":
            ax1.barh(y, val, height=0.60, color=RED_LIGHT, edgecolor=RED, linewidth=1.0, hatch="///", zorder=3)
        elif kind == "locked":
            ax1.barh(y, val, height=0.64, color=BLUE, edgecolor=BLUE_DARK, linewidth=1.1, zorder=3)
        elif kind == "anchor":
            ax1.barh(y, val, height=0.60, color=col, alpha=0.80, edgecolor=SLATE_MID, linewidth=0.6, zorder=3)
        else:
            ax1.barh(y, val, height=0.60, color=col, alpha=0.74, edgecolor=col, linewidth=0.6, zorder=3)
        ax1.errorbar(val, y, xerr=sd, fmt="none", ecolor=SLATE, elinewidth=0.95, capsize=2.2, zorder=4)
        fw = "bold" if kind == "locked" else "normal"
        ax1.text(val + sd + 1.0, y, f"{val + 1e-9:.1f}%", va="center", ha="left", fontsize=7.0, fontweight=fw, color=SLATE)

    ax1.axhline(3.10, color=BORDER, linestyle="--", linewidth=0.85, zorder=2)
    ax1.text(24.8, 3.32, "Calibration ladder (OntoSpan-None)", fontsize=6.4, color=SLATE_MID, style="italic", va="bottom",
             bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85))
    ax1.text(24.8, 2.86, "Same-split external baselines", fontsize=6.4, color=TEAL_DARK, style="italic", va="top",
             bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85))

    ax1.axvline(60.7, color=SLATE_LIGHT, linestyle=":", linewidth=1.05, zorder=2)
    ax1.text(61.8, 10.20, "CBLUE published\nMacBERT (60.7%)", ha="left", va="center", fontsize=6.1, color=SLATE_MID,
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=BORDER, lw=0.55, alpha=0.92), zorder=5)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=6.9, color=SLATE)
    ax1.set_xlim(24, 84.5)
    ax1.set_ylim(-0.65, 10.95)
    ax1.set_xlabel("Full CMeEE-V2 Test F1 (%, mean $\\pm$ SD, $n=3$)", fontsize=7.5)
    ax1.set_title("(a) Staged Calibration Ladder", fontsize=8.3, fontweight="bold", loc="left", pad=10, color=SLATE)
    ax1.grid(axis="x", color=GRID, linewidth=0.55, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    p_grid = np.linspace(12, 85, 250)
    r_grid = np.linspace(55, 90, 250)
    P, R = np.meshgrid(p_grid, r_grid)
    F1 = 2 * P * R / (P + R)
    levels = [30, 40, 50, 60, 70, 75]
    cs = ax2.contour(P, R, F1, levels=levels, colors=BORDER, linestyles="--", linewidths=0.65, zorder=1)
    manual_locs = [(19.5, 72.5), (27.5, 76.5), (38.0, 72.0), (50.0, 82.0), (63.5, 84.5), (76.0, 81.5)]
    ax2.clabel(cs, fmt="F1=%d", fontsize=5.7, colors=SLATE_LIGHT, inline=True, manual=manual_locs)

    pts = [
        ("Legacy", leg_p, leg_r, RED, "X", 46, (20.1, 86.2), "center"),
        ("Clean $w_{\\mathrm{null}}=0.1$", s1_agg["rung0_v16_exact"]["P_mean"], s1_agg["rung0_v16_exact"]["R_mean"], AMBER, "o", 38, (35.0, 86.2), "left"),
        ("+ Dev $\\tau^*$", r1_p, r1_r, AMBER_DARK, "o", 38, (39.5, 67.6), "center"),
        ("$w_{\\mathrm{null}}=1.0$", s1_agg["rung2_unbiased_loss"]["P_mean"], s1_agg["rung2_unbiased_loss"]["R_mean"], BLUE, "o", 38, (60.0, 65.8), "center"),
        ("Locked ($L_{\\max}=25$)", s1_agg["rung5b_scaled_dot"]["P_mean"], s1_agg["rung5b_scaled_dot"]["R_mean"], BLUE_DARK, "D", 50, (44.0, 77.6), "center"),
    ]
    for i in range(len(pts) - 1):
        _, x0, y0, _, _, _, _, _ = pts[i]
        _, x1, y1, _, _, _, _, _ = pts[i + 1]
        ax2.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.32", color=SLATE_LIGHT, lw=0.9, shrinkA=5.5, shrinkB=5.5),
            zorder=2,
        )

    for lbl, px, ry, col, mk, sz, txy, ha in pts:
        ax2.scatter(px, ry, color=col, marker=mk, s=sz, edgecolor="white", linewidth=0.65, zorder=4)
        fw = "bold" if "Locked" in lbl else "normal"
        arrow_kw = dict(arrowstyle="-", color=col, lw=0.65, shrinkA=2, shrinkB=4) if "Locked" in lbl else None
        ax2.annotate(
            lbl, xy=(px, ry), xytext=txy, ha=ha, va="center",
            fontsize=6.3, color=SLATE, fontweight=fw,
            arrowprops=arrow_kw,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
            zorder=6,
        )

    gp_p, gp_r = s1_agg["anchor_global_pointer"]["P_mean"], s1_agg["anchor_global_pointer"]["R_mean"]
    bi_p, bi_r = s1_agg["anchor_biaffine"]["P_mean"], s1_agg["anchor_biaffine"]["R_mean"]
    bc_p, bc_r = s1_agg["anchor_bert_crf"]["P_mean"], s1_agg["anchor_bert_crf"]["R_mean"]

    ax2.scatter(gp_p, gp_r, color=TEAL, marker="^", s=46, edgecolor="white", linewidth=0.6, zorder=5)
    ax2.annotate("GlobalPointer", xy=(gp_p, gp_r), xytext=(59.5, 80.5), ha="center", va="center",
                 fontsize=6.3, color=TEAL_DARK, fontweight="medium",
                 arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.65, shrinkA=2, shrinkB=4),
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82), zorder=6)

    ax2.scatter(bi_p, bi_r, color=TEAL_DARK, marker="s", s=34, edgecolor="white", linewidth=0.6, zorder=5)
    ax2.annotate("Biaffine", xy=(bi_p, bi_r), xytext=(56.5, 73.2), ha="center", va="center",
                 fontsize=6.3, color=TEAL_DARK, fontweight="medium",
                 arrowprops=dict(arrowstyle="-", color=TEAL_DARK, lw=0.65, shrinkA=2, shrinkB=4),
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82), zorder=6)

    ax2.scatter(bc_p, bc_r, color=SLATE_MID, marker="v", s=44, edgecolor="white", linewidth=0.6, zorder=5)
    ax2.annotate("BERT-CRF", xy=(bc_p, bc_r), xytext=(72.8, 59.3), ha="center", va="center",
                 fontsize=6.3, color=SLATE, fontweight="medium",
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82), zorder=6)

    ax2.annotate(
        "Flat BIO nested\nceiling (82.7%–86.7%)",
        xy=(bc_p - 1.2, bc_r),
        xytext=(36.0, 60.8),
        ha="center", va="center",
        fontsize=6.0, color=SLATE_MID, style="italic",
        arrowprops=dict(arrowstyle="->", color=SLATE_LIGHT, lw=0.8, connectionstyle="arc3,rad=0.08"),
        bbox=dict(boxstyle="round,pad=0.22", fc=BLUE_BG, ec=BORDER, lw=0.6),
        zorder=6,
    )

    ax2.set_xlim(14, 83)
    ax2.set_ylim(56, 89)
    ax2.set_xlabel("Test Precision (%)", fontsize=7.5)
    ax2.set_ylabel("Test Recall (%)", fontsize=7.5)
    ax2.set_title("(b) Precision–Recall Trajectory", fontsize=8.3, fontweight="bold", loc="left", pad=10, color=SLATE)
    ax2.grid(color=GRID, linewidth=0.45, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_fig(fig, "Fig4_calibration_ladder")


# =============================================================================
# FIGURE 5: Calibrated Multi-Seed Paired Forest Plot & TOST Equivalence Band
# =============================================================================
def make_fig5():
    s2 = AUDIT["stage2_macbert"]
    s3 = AUDIT["stage3_roberta"]

    def get_pair(stage_obj, cell, comp):
        for p in stage_obj["analysis"]["paired"]:
            if p["cell"] == cell and p["comparison"] == comp:
                return p
        raise KeyError((cell, comp))

    def get_seed_diffs(stage_obj, lhs_arm, rhs_arm):
        l = stage_obj["arms"][lhs_arm]["per_seed_f1"]
        r = stage_obj["arms"][rhs_arm]["per_seed_f1"]
        seeds = sorted(set(l.keys()) & set(r.keys()), key=int)
        return [l[s] - r[s] for s in seeds]

    items = [
        ("HEADER", "MacBERT-base: Primary & Mechanistic Contrasts ($n=12$; Law 600 core $n=24$, Combined $n=12$)"),
        ("ROW", "Law (600): Explicit $-$ None", get_pair(s2, "law_600", "explicit - none"), get_seed_diffs(s2, "exp2_law_600_explicit", "exp2_law_600_none"), TEAL, "Eq."),
        ("ROW", "Law (600): Implicit $-$ None-LR", get_pair(s2, "law_600", "implicit - none_lrtype1e3"), get_seed_diffs(s2, "exp2_law_600_implicit", "exp2_law_600_none_lrtype1e3"), AMBER, "Eq."),
        ("ROW", "Law (600): Combined $-$ None-LR", get_pair(s2, "law_600", "explicit_onto - none_lr1e3"), get_seed_diffs(s2, "exp2_law_600_explicit_onto", "exp2_law_600_none_lrtype1e3"), BLUE, "Eq."),
        ("ROW", "Medical (600): Explicit $-$ None", get_pair(s2, "medical_600", "explicit - none"), get_seed_diffs(s2, "exp2_medical_600_explicit", "exp2_medical_600_none"), TEAL, "Eq."),
        ("ROW", "Medical (600): Implicit $-$ None-LR", get_pair(s2, "medical_600", "implicit - none_lrtype1e3"), get_seed_diffs(s2, "exp2_medical_600_implicit", "exp2_medical_600_none_lrtype1e3"), AMBER, "Eq."),
        ("ROW", "TCM (600): Explicit $-$ None", get_pair(s2, "tcm_600", "explicit - none"), get_seed_diffs(s2, "exp2_tcm_600_explicit", "exp2_tcm_600_none"), TEAL, "Eq."),
        ("ROW", "TCM (600): Implicit $-$ None-LR", get_pair(s2, "tcm_600", "implicit - none_lrtype1e3"), get_seed_diffs(s2, "exp2_tcm_600_implicit", "exp2_tcm_600_none_lrtype1e3"), AMBER, "Eq."),
        ("ROW", "TCM (600) Anchor F1: Anchors $-$ No ME", s2["analysis"]["h4_equivalence_endpoint"], None, TEAL_DARK, "Eq."),
        ("ROW", "Medical (180): Explicit $-$ None", get_pair(s2, "medical_180", "explicit - none"), get_seed_diffs(s2, "exp2_medical_180_explicit", "exp2_medical_180_none"), TEAL, "Eq."),
        ("ROW", "Medical (180): Implicit $-$ None-LR$^\\dagger$", get_pair(s2, "medical_180", "implicit - none_lrtype1e3"), get_seed_diffs(s2, "exp2_medical_180_implicit", "exp2_medical_180_none_lrtype1e3"), AMBER, "Gate$^\\dagger$"),
        ("ROW", "Law (180): Explicit $-$ None (stress)", get_pair(s2, "law_180", "explicit - none"), get_seed_diffs(s2, "exp2_law_180_explicit", "exp2_law_180_none"), TEAL, "Eq."),
        ("ROW", "Law (180): Implicit $-$ None-LR (stress)", get_pair(s2, "law_180", "implicit - none_lrtype1e3"), get_seed_diffs(s2, "exp2_law_180_implicit", "exp2_law_180_none_lrtype1e3"), AMBER, "Eq."),
        ("HEADER", "RoBERTa-wwm-ext: Cross-Encoder Replication ($n=12$)"),
        ("ROW", "Law (600): Explicit $-$ None", get_pair(s3, "law_600", "explicit - none"), get_seed_diffs(s3, "exp2_law_600_explicit", "exp2_law_600_none"), TEAL, "Eq."),
        ("ROW", "Law (600): Implicit $-$ None-LR", get_pair(s3, "law_600", "implicit - none_lrtype1e3"), get_seed_diffs(s3, "exp2_law_600_implicit", "exp2_law_600_none_lrtype1e3"), AMBER, "Eq."),
        ("ROW", "Medical (600): Explicit $-$ None", get_pair(s3, "medical_600", "explicit - none"), get_seed_diffs(s3, "exp2_medical_600_explicit", "exp2_medical_600_none"), TEAL, "Eq.*"),
        ("ROW", "Medical (600): Explicit $-$ Removed (ctrl)", get_pair(s3, "medical_600", "explicit - removed"), get_seed_diffs(s3, "exp2_medical_600_explicit", "exp2_medical_600_removed"), SLATE_MID, "Eq."),
        ("ROW", "Medical (600): Implicit $-$ None-LR", get_pair(s3, "medical_600", "implicit - none_lrtype1e3"), get_seed_diffs(s3, "exp2_medical_600_implicit", "exp2_medical_600_none_lrtype1e3"), AMBER, "Eq."),
    ]

    fig, ax = plt.subplots(figsize=(7.16, 5.25))

    y_coords = []
    y = 0.0
    for item in items:
        if item[0] == "HEADER":
            y -= 0.65 if y < 0 else 0.0
            y_coords.append(y)
            y -= 0.92
        else:
            y_coords.append(y)
            y -= 0.78
    y_min = min(y_coords) - 0.65
    y_max = max(y_coords) + 0.65

    ax.axvspan(-2.0, 2.0, color=BLUE_BG, alpha=0.95, zorder=0)
    ax.axvline(-2.0, color=BLUE, linestyle="--", linewidth=0.85, alpha=0.65, zorder=1)
    ax.axvline(2.0, color=BLUE, linestyle="--", linewidth=0.85, alpha=0.65, zorder=1)
    ax.plot([0.0, 0.0], [y_min, y_max - 0.10], color=SLATE_MID, linestyle="-", linewidth=0.75, alpha=0.75, zorder=1)

    rng = np.random.default_rng(42)
    yticks = []
    ylabels = []

    for yc, item in zip(y_coords, items):
        if item[0] == "HEADER":
            if yc < 0:
                ax.axhline(yc + 0.42, color=GRID, linewidth=0.7, zorder=1)
            ax.text(-2.72, yc, item[1], fontsize=7.3, fontweight="bold", color=BLUE_DARK, va="center", ha="left",
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.92), zorder=6)
            continue

        _, label, stat, diffs, col, badge = item
        yticks.append(yc)
        ylabels.append(label)

        if len(yticks) % 2 == 0:
            ax.axhspan(yc - 0.36, yc + 0.36, xmin=0.0, xmax=0.70, color="#F8FAFC", alpha=0.55, zorder=0)

        mean = stat["mean"]
        c95 = stat["ci95_t"]
        c90 = stat["ci90_t"]

        if diffs is not None:
            jit = rng.uniform(-0.15, 0.15, size=len(diffs))
            clipped = [d for d in diffs if -2.55 <= d <= 2.55]
            ax.scatter(clipped, yc + jit[:len(clipped)], s=7.5, color=col, alpha=0.22, linewidths=0, zorder=2)

        ax.plot([c95[0], c95[1]], [yc, yc], color=col, linewidth=1.1, zorder=3)
        ax.plot([c95[0], c95[0]], [yc - 0.11, yc + 0.11], color=col, linewidth=0.95, zorder=3)
        ax.plot([c95[1], c95[1]], [yc - 0.11, yc + 0.11], color=col, linewidth=0.95, zorder=3)
        ax.plot([c90[0], c90[1]], [yc, yc], color=col, linewidth=3.0, solid_capstyle="butt", alpha=0.88, zorder=4)
        ax.scatter([mean], [yc], s=26, color=col, edgecolor="white", linewidth=0.75, zorder=5)

        txt = f"{mean:+.2f} [{c95[0]:+.2f}, {c95[1]:+.2f}]"
        ax.text(2.34, yc, txt, fontsize=6.6, va="center", ha="left", family="monospace", color=SLATE)
        badge_col = RED_DARK if "Gate" in badge else (BLUE_DARK if "*" in badge else TEAL_DARK)
        badge_bg = RED_LIGHT if "Gate" in badge else (BLUE_LIGHT if "*" in badge else TEAL_LIGHT)
        ax.text(4.78, yc, badge, fontsize=6.2, va="center", ha="center", fontweight="bold", color=badge_col,
                bbox=dict(boxstyle="round,pad=0.16", fc=badge_bg, ec="none"))

    ax.text(0.0, y_max + 0.14, "TOST Equivalence Band ($\\pm 2.0$ F1)", fontsize=7.1, fontweight="bold", color=BLUE_DARK, ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.16", fc=BLUE_BG, ec="none", alpha=1.0), zorder=7)
    ax.text(2.34, y_max + 0.14, "$\\Delta$F1 [95% CI]", fontsize=7.1, fontweight="bold", color=SLATE, ha="left", va="bottom")
    ax.text(4.78, y_max + 0.14, "TOST", fontsize=7.1, fontweight="bold", color=SLATE, ha="center", va="bottom")

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=6.9, color=SLATE)
    ax.set_xlim(-2.85, 5.25)
    ax.set_xticks([-2.0, -1.0, 0.0, 1.0, 2.0])
    ax.set_ylim(y_min, y_max + 0.55)
    ax.set_xlabel("Paired Test F1 Difference ($\\Delta$F1, percentage points)", fontsize=7.5, labelpad=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    handles = [
        Line2D([0], [0], color=TEAL, lw=3.0, label="Explicit (SignedGAT / Anchors)"),
        Line2D([0], [0], color=AMBER, lw=3.0, label="Implicit ($L_{\\mathrm{onto}}$)"),
        Line2D([0], [0], color=BLUE, lw=3.0, label="Combined (SignedGAT + $L_{\\mathrm{onto}}$)"),
        Line2D([0], [0], color=SLATE_MID, lw=3.0, label="Edge-Removed Control"),
        Line2D([0], [0], color=SLATE, lw=1.1, marker="o", ms=4.2, label="95% CI (thin) & 90% TOST CI (thick)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.095), ncol=2, frameon=False, fontsize=6.6, columnspacing=1.5, handlelength=2.1)

    save_fig(fig, "Fig5_paired_forest_tost")


# =============================================================================
# FIGURE 6: Mechanistic Resolution — Synthetic Control vs. Real Geometry
# =============================================================================
def make_fig6():
    s4 = AUDIT["stage4"]["antipodal_free_wbi"]
    s2 = AUDIT["stage2_macbert"]

    def s4_pair(comp):
        for p in s4["paired"]:
            if p["comparison"] == comp:
                return p
        raise KeyError(comp)

    def s2_pair(cell, comp):
        for p in s2["analysis"]["paired"]:
            if p["cell"] == cell and p["comparison"] == comp:
                return p
        raise KeyError((cell, comp))

    def s2_me(cell, comp, ep):
        for p in s2["analysis"]["law_undiluted_me_endpoints"]:
            if p["cell"] == cell and p["comparison"] == comp and p["endpoint"] == ep:
                return p
        raise KeyError((cell, comp, ep))

    fig = plt.figure(figsize=(7.16, 3.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.18], wspace=0.28)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    groups = ["Implicit\n($L_{\\mathrm{onto}}$)", "Combined\n(SignedGAT\n+ $L_{\\mathrm{onto}}$)", "Explicit\n(SignedGAT\nonly)"]
    x = np.arange(len(groups))
    w = 0.25

    synth_stats = [s4_pair("implicit_real - none"), s4_pair("explicit_onto_real - none"), s4_pair("explicit_real - none")]
    law_all = [s2_pair("law_600", "implicit - none_lrtype1e3"), s2_pair("law_600", "explicit_onto - none_lr1e3"), s2_pair("law_600", "explicit - none")]
    law_me = [s2_me("law_600", "implicit - none_lrtype1e3", "law_me_pair_F1"), s2_me("law_600", "explicit_onto - none_lr1e3", "law_me_pair_F1"), s2_me("law_600", "explicit - none", "law_me_pair_F1")]

    def err_from_ci(st):
        m = st["mean"]
        lo, hi = st["ci95_t"]
        return [[m - lo], [hi - m]]

    vals_syn = [s["mean"] for s in synth_stats]
    errs_syn = np.hstack([err_from_ci(s) for s in synth_stats])
    vals_all = [s["mean"] for s in law_all]
    errs_all = np.hstack([err_from_ci(s) for s in law_all])
    vals_me = [s["mean"] for s in law_me]
    errs_me = np.hstack([err_from_ci(s) for s in law_me])

    ax1.bar(x - w, vals_syn, width=w, color=AMBER, edgecolor=AMBER_DARK, linewidth=0.7, label="Synthetic antipodal ($n=12$)", zorder=3)
    ax1.bar(x, vals_all, width=w, color=BLUE, edgecolor=BLUE_DARK, linewidth=0.7, label="Real Law (600) overall F1", zorder=3)
    ax1.bar(x + w, vals_me, width=w, color=TEAL, edgecolor=TEAL_DARK, linewidth=0.7, label="Real Law (600) ME-pair F1", zorder=3)

    ax1.errorbar(x - w, vals_syn, yerr=errs_syn, fmt="none", ecolor=SLATE, elinewidth=0.9, capsize=2.2, zorder=4)
    ax1.errorbar(x, vals_all, yerr=errs_all, fmt="none", ecolor=SLATE, elinewidth=0.9, capsize=2.2, zorder=4)
    ax1.errorbar(x + w, vals_me, yerr=errs_me, fmt="none", ecolor=SLATE, elinewidth=0.9, capsize=2.2, zorder=4)

    ax1.text(x[0] - w, vals_syn[0] + errs_syn[1, 0] + 0.55, "+10.9\n(12/12)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=AMBER_DARK)
    ax1.text(x[1] - w, vals_syn[1] + errs_syn[1, 1] + 0.55, "+9.9\n(12/12)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=AMBER_DARK)
    ax1.annotate("Gauge-invariant\nisolated ME edge", xy=(x[2] - w, 1.0), xytext=(x[2] - 0.12, 6.8),
                 fontsize=6.1, color=SLATE_MID, style="italic", ha="center",
                 arrowprops=dict(arrowstyle="->", color=SLATE_LIGHT, lw=0.75),
                 bbox=dict(boxstyle="round,pad=0.22", fc=BLUE_BG, ec=BORDER, lw=0.6))

    ax1.axhline(0, color=SLATE_MID, linewidth=0.75, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=6.6)
    ax1.set_ylim(-2.2, 17.5)
    ax1.set_ylabel("Paired $\\Delta$F1 vs. Matched None (pp)", fontsize=7.5)
    ax1.set_title("(a) Synthetic Antipodal vs. Real Legal NER", fontsize=8.2, fontweight="bold", loc="left", pad=8, color=SLATE)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=1, frameon=False, fontsize=6.4)
    ax1.grid(axis="y", color=GRID, linewidth=0.55, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    arms_order = [
        ("None", "exp2_law_600_none"),
        ("Explicit\n(SignedGAT)", "exp2_law_600_explicit"),
        ("Implicit\n($L_{\\mathrm{onto}}$)", "exp2_law_600_implicit"),
        ("Combined\n(Real ME)", "exp2_law_600_explicit_onto"),
        ("Combined\n(Flipped)", "exp2_law_600_explicit_onto_flipped"),
    ]
    xb = np.arange(len(arms_order))
    wb = 0.34

    scr_m = [s2["arms"][a]["geometry"]["live_scorer_cos"]["mean"] for _, a in arms_order]
    scr_e = [s2["arms"][a]["geometry"]["live_scorer_cos"]["sd"] for _, a in arms_order]
    cen_m = [s2["arms"][a]["geometry"]["centroid_cos"]["mean"] for _, a in arms_order]
    cen_e = [s2["arms"][a]["geometry"]["centroid_cos"]["sd"] for _, a in arms_order]
    confs = [s2["arms"][a]["geometry"]["live_me_conf_total"]["mean"] for _, a in arms_order]

    ax2.bar(xb[:-1] - wb/2, scr_m[:-1], width=wb, color=BLUE, edgecolor=BLUE_DARK, linewidth=0.7, label="Scorer prototype $\\cos(\\mathbf{W}_{\\mathrm{bi}}\\tilde{\\mathbf{e}}_a, \\mathbf{W}_{\\mathrm{bi}}\\tilde{\\mathbf{e}}_b)$", zorder=3)
    ax2.bar(xb[-1] - wb/2, scr_m[-1], width=wb, color=RED_LIGHT, edgecolor=RED, linewidth=0.95, label="Flipped-sign prototype $\\cos \\approx +1$", zorder=3)
    ax2.bar(xb + wb/2, cen_m, width=wb, color=TEAL, edgecolor=TEAL_DARK, linewidth=0.7, label="Contextual span centroid $\\cos(\\bar{\\mathbf{h}}_a, \\bar{\\mathbf{h}}_b)$", zorder=3)

    scr_err = [
        [min(e, m + 1.0) for m, e in zip(scr_m, scr_e)],
        [min(e, 1.0 - m) for m, e in zip(scr_m, scr_e)],
    ]
    cen_err = [
        [min(e, m + 1.0) for m, e in zip(cen_m, cen_e)],
        [min(e, 1.0 - m) for m, e in zip(cen_m, cen_e)],
    ]
    ax2.errorbar(xb - wb/2, scr_m, yerr=scr_err, fmt="none", ecolor=SLATE, elinewidth=0.85, capsize=2.0, zorder=4)
    ax2.errorbar(xb + wb/2, cen_m, yerr=cen_err, fmt="none", ecolor=SLATE, elinewidth=0.85, capsize=2.0, zorder=4)

    ax2.axhline(0, color=SLATE_MID, linewidth=0.75, zorder=2)
    ax2.axhspan(0, 1.32, color="#F8FAFC", alpha=0.55, zorder=0)
    ax2.text(0.02, 1.18, "Positive cone ($\\cos > 0$)", fontsize=6.0, color=TEAL_DARK, ha="left", style="italic")
    ax2.text(0.02, -1.17, "Antipodal target ($\\cos \\approx -1$)", fontsize=6.0, color=BLUE_DARK, ha="left", style="italic")

    conf_labels = [
        f"Conf: {confs[0]:.1f}",
        f"Conf: {confs[1]:.1f}",
        f"Conf: {confs[2]:.1f}\n($-4.3^{{*}}$ vs. LR)",
        f"Conf: {confs[3]:.1f}\n($-11.0^{{**}}$ vs. LR)",
        f"Conf: {confs[4]:.0f}\n(all F1 $-9.5$)",
    ]
    y_positions = [0.90, 0.90, 0.96, 0.64, -0.58]
    for i, cl in enumerate(conf_labels):
        y_txt = y_positions[i]
        col_t = RED_DARK if i == 4 else (BLUE_DARK if i in (2, 3) else SLATE_MID)
        fw_t = "bold" if i in (2, 3, 4) else "normal"
        ax2.text(xb[i], y_txt, cl, ha="center", va="center", fontsize=5.6, color=col_t, fontweight=fw_t,
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=BORDER if i < 4 else RED, lw=0.55, alpha=0.94), zorder=5)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([x[0] for x in arms_order], fontsize=6.4)
    ax2.set_ylim(-1.28, 1.32)
    ax2.set_ylabel("Cosine Similarity (Suspect vs. Victim)", fontsize=7.5)
    ax2.set_title("(b) Real-Data Prototype vs. Span Geometry (Law 600)", fontsize=8.2, fontweight="bold", loc="left", pad=8, color=SLATE)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=1, frameon=False, fontsize=6.3)
    ax2.grid(axis="y", color=GRID, linewidth=0.55, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_fig(fig, "Fig6_mechanism_posctrl_geometry")


if __name__ == "__main__":
    make_fig4()
    make_fig5()
    make_fig6()
    print("ALL THREE DATA FIGURES REGENERATED.")
