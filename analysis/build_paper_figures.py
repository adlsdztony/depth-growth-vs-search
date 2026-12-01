#!/usr/bin/env python3
"""Generate the complete, stylistically unified vector PDF figure suite for
'Grow Instead of Tune: Function-Preserving Depth Growth for Reinforcement Learning'.

All figures are rendered natively at NeurIPS text width (5.5 in) with embedded
TrueType vector fonts (pdf.fonttype = 42), consistent typography, and a unified
colorblind-safe scientific palette.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
import numpy as np

import make_figures as archived

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "paper"
RUNS_DIR = ROOT / "results" / "runs"
archived.RUNS = RUNS_DIR
OUT = ROOT / "report" / "figures"

# ---------------------------------------------------------------------------
# Unified NeurIPS visual language (5.5 in text width, colorblind-safe palette)
# ---------------------------------------------------------------------------
W_NEURIPS = 5.5

INK = "#192530"
MUTED = "#526270"
LIGHT_LINE = "#B8C4CC"
GRID = "#E3E8EC"
BG_TINT = "#F5F7F9"

TEAL = "#0E746C"        # Hero: Depth growth
TEAL_SOFT = "#D8EFEA"
TEAL_MID = "#9AD3C8"

RUST = "#B24A24"        # Competitor: Live / paid search
RUST_SOFT = "#F6E2D7"
RUST_MID = "#E3B096"

BLUE = "#355E93"        # Reference: Compact / same final architecture from start
BLUE_SOFT = "#DCE7F5"

SLATE = "#5B6672"       # Baseline: Fixed shallow / depth 2
SLATE_SOFT = "#E8ECEF"

INDIGO = "#6B4C9A"      # Equal-step replay
GOLD = "#A66E14"        # Random init / secondary

FIRST_SELECTION_PF = 0.4690164375


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.6,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": LIGHT_LINE,
        "axes.linewidth": 0.65,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "mathtext.fontset": "stixsans",
        "axes.unicode_minus": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save_pdf(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.pdf"
    fig.savefig(path, metadata={"CreationDate": None, "Creator": "depth-growth-vs-search"})
    plt.close(fig)
    try:
        rel = path.relative_to(ROOT)
    except ValueError:
        rel = path
    print(f"wrote {rel}")


# ---------------------------------------------------------------------------
# Figure 1: Shared-budget protocol + Exact function-preserving residual edit
# ---------------------------------------------------------------------------
def build_fig1_method() -> None:
    apply_style()
    fig = plt.figure(figsize=(W_NEURIPS, 2.38))
    a = fig.add_axes([0.015, 0.48, 0.97, 0.50])
    b = fig.add_axes([0.015, 0.02, 0.97, 0.41])
    for ax in (a, b):
        ax.set(xlim=(0, 100), ylim=(0, 1))
        ax.axis("off")

    def txt(ax, x, y, s, **kw):
        ax.text(x, y, s, va="center", color=kw.pop("color", INK), **kw)

    def pill(ax, x, y, w, h, label, fg, bg, **kw):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.055",
            facecolor=bg, edgecolor=fg, linewidth=0.85, zorder=3
        ))
        txt(ax, x + w / 2, y + h / 2, label, ha="center", color=fg, zorder=4, **kw)

    def arrow(ax, x1, y1, x2, y2, color=INK):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", lw=0.95, color=color, shrinkA=0, shrinkB=0, mutation_scale=8.5),
            zorder=3,
        )

    def bar_seg(ax, x0, x1, y, color, hatch=None, ec="white"):
        ax.add_patch(Rectangle(
            (x0, y - 0.068), x1 - x0, 0.136,
            facecolor=color, edgecolor=ec, lw=0.7, hatch=hatch, zorder=2
        ))

    # Panel A: Shared compute cap
    txt(a, 0.0, 0.92, "A", weight="bold", fontsize=9.5)
    txt(a, 3.2, 0.92, "Two ways to spend a fixed training compute cap", weight="bold", fontsize=9.0)

    x_start, x_end = 25.0, 98.5
    a.hlines(0.75, x_start, x_end, color=LIGHT_LINE, lw=0.8)
    a.vlines([x_start, x_end], 0.71, 0.79, color=LIGHT_LINE, lw=0.8)
    txt(a, x_start, 0.835, "0", ha="center", fontsize=7.1, color=MUTED)
    txt(a, x_end, 0.835, "Shared compute cap B", ha="right", fontsize=7.1, color=MUTED)

    # Search row
    y_s = 0.50
    txt(a, 0.0, y_s, "Live search", weight="bold", fontsize=8.3, color=RUST)
    x_win_pilot = 36.0
    x_r1 = 56.5
    x_r2 = 63.0
    bar_seg(a, x_start, x_win_pilot, y_s, "#D4DCE2")
    bar_seg(a, x_win_pilot, x_r2, y_s, RUST_SOFT, hatch="////", ec=RUST_MID)
    bar_seg(a, x_r2, x_end, y_s, RUST_MID)
    for xv in (x_r1, x_r2):
        a.vlines(xv, y_s - 0.085, y_s + 0.085, color=RUST, lw=1.0, zorder=4)
    txt(a, (x_start + x_r2) / 2, y_s + 0.125, "Screen candidates (pilots + eval.)",
        ha="center", fontsize=6.9, color=MUTED)
    txt(a, (x_r2 + x_end) / 2, y_s + 0.125, "Continue winner", ha="center", fontsize=7.0, color=RUST, weight="semibold")
    txt(a, x_r1 - 1.0, y_s - 0.125, "Keep 2", ha="right", fontsize=6.6, color=RUST)
    txt(a, x_r2 + 1.0, y_s - 0.125, "Keep 1", ha="left", fontsize=6.6, color=RUST)

    # Growth row
    y_g = 0.16
    x_ins = 58.0
    txt(a, 0.0, y_g, "Depth growth", weight="bold", fontsize=8.3, color=TEAL)
    bar_seg(a, x_start, x_ins, y_g, TEAL_SOFT)
    bar_seg(a, x_ins, x_end, y_g, TEAL_MID)
    a.vlines(x_ins, y_g - 0.095, y_g + 0.095, color=TEAL, lw=1.2, zorder=4)
    txt(a, (x_start + x_ins) / 2, y_g + 0.12, "Train shallow actor", ha="center", fontsize=6.9, color=MUTED)
    txt(a, (x_ins + x_end) / 2, y_g + 0.12, "Continue same actor (added depth)",
        ha="center", fontsize=6.9, color=TEAL, weight="semibold")
    txt(a, x_ins, y_g - 0.125, "Function-preserving edit", ha="center", fontsize=6.8, color=TEAL, weight="semibold")

    # Separator
    b.hlines(0.99, 0.0, 99.5, color=GRID, lw=0.7)

    # Panel B: Residual block diagram
    txt(b, 0.0, 0.87, "B", weight="bold", fontsize=9.5)
    txt(b, 3.2, 0.87, "Function-preserving residual insertion (MT50 and Walker2d)", weight="bold", fontsize=9.0)

    pill(b, 0.0, 0.47, 20.5, 0.24, r"Hidden state $h$", INK, BG_TINT, fontsize=7.9)
    pill(b, 80.5, 0.47, 18.0, 0.24, r"Action head $\pi$", INK, BG_TINT, fontsize=7.9)
    arrow(b, 20.5, 0.59, 70.6, 0.59, INK)
    txt(b, 45.2, 0.71, "Preserved skip path (weights, critic, Adam kept)",
        ha="center", fontsize=6.9, color=MUTED)

    # Plus node (exact aspect-independent circle)
    txt(b, 73.8, 0.59, "+", ha="center", fontsize=11.0, weight="bold", color=INK,
        bbox=dict(boxstyle="circle,pad=0.14", fc="white", ec=INK, lw=0.85), zorder=4)
    arrow(b, 76.5, 0.59, 80.5, 0.59, INK)

    # Branch
    b.plot([25.5, 25.5], [0.59, 0.24], color=TEAL, lw=0.95, zorder=2)
    arrow(b, 25.5, 0.24, 30.5, 0.24, TEAL)
    pill(b, 30.5, 0.12, 18.0, 0.24, r"$z = \mathrm{ReLU}(Dh)$", TEAL, TEAL_SOFT, fontsize=7.8)
    arrow(b, 48.5, 0.24, 52.5, 0.24, TEAL)
    pill(b, 52.5, 0.12, 15.5, 0.24, r"$Uz$  ($U = 0$)", TEAL, TEAL_SOFT, fontsize=7.8)
    b.plot([68.0, 73.8], [0.24, 0.24], color=TEAL, lw=0.95, zorder=2)
    arrow(b, 73.8, 0.24, 73.8, 0.44, TEAL)

    txt(b, 49.5, 0.015, r"At insertion: $h_{\mathrm{new}} = h$ exactly;  first update: $\nabla_U \mathcal{L} = g\,\mathrm{ReLU}(Dh)^\top$",
        ha="center", fontsize=7.0, color=TEAL)

    save_pdf(fig, "fig1-method")


# ---------------------------------------------------------------------------
# Figure 2: Headline MT50 paired outcomes (n = 6, compact-inclusive search)
# ---------------------------------------------------------------------------
def build_fig2_mt50_outcomes() -> None:
    apply_style()
    d = json.loads((DATA / "mt50_live_four_candidate.json").read_text())
    fig = plt.figure(figsize=(W_NEURIPS, 2.30))
    ax = fig.add_axes([0.455, 0.20, 0.375, 0.59], xlim=(-5.5, 25.5), ylim=(-0.55, 3.65))

    fig.text(0.015, 0.945,
             f"MT50 held-out contrasts at 1.036 PFLOPs (n = {d['n_starts']}; growth = {d['mean_success_pct']['delayed']:.1f}%)",
             fontsize=8.5, weight="bold")
    fig.text(0.015, 0.835, "Comparison", fontsize=7.5, color=MUTED, weight="semibold")
    fig.text(0.428, 0.835, "Baseline", fontsize=7.5, color=MUTED, weight="semibold", ha="right")
    fig.text(0.985, 0.835, "Paired gain (wins)", fontsize=7.5, color=MUTED, weight="semibold", ha="right")

    ax.axvspan(-5.5, 0, color=BG_TINT, zorder=0)
    ax.axvline(0, color=MUTED, ls=(0, (2.2, 2.2)), lw=0.8, zorder=1)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-5, 0, 5, 10, 15, 20, 25])
    ax.set_xticklabels(["−5", "0", "5", "10", "15", "20", "25"])
    ax.set_yticks([])
    ax.set_xlabel("Paired held-out success difference (pp, 95% t-CI)", fontsize=7.8, labelpad=4)

    # Separator between growth contrasts (teal) and non-growth direct-training control (blue)
    ax.axhline(0.55, color=LIGHT_LINE, lw=0.65, ls="-", zorder=1)

    rows = [
        (3.15, "Growth vs. live search", "4-candidate 4→2→1 menu", d["mean_success_pct"]["paid"],
         d["growth_contrasts"]["paid"], TEAL),
        (2.15, "Growth vs. depth 2", "Prespecified shallow actor", d["mean_success_pct"]["plain2"],
         d["growth_contrasts"]["plain2"], TEAL),
        (1.15, "Growth vs. compact init", "Same final actor from start", d["mean_success_pct"]["compact"],
         d["growth_contrasts"]["compact"], TEAL),
        (0.00, "Full-budget selected arch.", "Trained directly vs. live search", d["mean_success_pct"]["paid"],
         d["selected_direct_minus_paid"], BLUE),
    ]

    for y, title, sub, base_mean, stats, color in rows:
        lo, hi = stats["paired_t95_pp"]
        val = stats["mean_pp"]
        wins = stats["wins"]
        ax.hlines(y, -5.5, 25.5, color=GRID, lw=0.5, zorder=1)
        ax.hlines(y, lo, hi, color=color, lw=2.0, zorder=3)
        ax.vlines([lo, hi], y - 0.12, y + 0.12, color=color, lw=1.0, zorder=3)
        ax.plot(val, y, "o", mfc=color, mec="white", mew=0.65, ms=5.2, zorder=4)

        yf = fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]
        fig.text(0.015, yf + 0.023, title, fontsize=7.7, color=color, weight="semibold", va="center")
        fig.text(0.015, yf - 0.025, sub, fontsize=6.7, color=MUTED, va="center")
        fig.text(0.428, yf, f"{base_mean:.1f}%", fontsize=7.7, color=INK, ha="right", va="center")
        fig.text(0.985, yf, f"{val:+.1f} pp ({wins}/6)", fontsize=7.7, color=color,
                 weight="semibold", ha="right", va="center")

    save_pdf(fig, "fig2-mt50-outcomes")


# ---------------------------------------------------------------------------
# Figure 3: MT10 Compute Efficiency (Widths 400 and 128) with endpoint SE bars
# ---------------------------------------------------------------------------
def build_fig3_mt10_compute() -> None:
    apply_style()
    raw_runs = archived.load()
    agg = {w["width"]: w["strategies"] for w in json.loads((DATA / "mt10_aggregates.json").read_text())["widths"]}

    def compute_curves(width: int):
        cohort = [r for r in raw_runs if r["width"] == width]
        checkpoints = archived.EVAL_STEPS
        r1, r2 = archived.R1, archived.R2
        by_seed = {}
        for r in cohort:
            by_seed.setdefault(r["seed"], {})[r["key"]] = r
        paths = {k: [] for k in ("growth", "grid", "halving", "d4")}
        eq_scores = []
        req = [*archived.FIXED, "early4"]
        for arms in by_seed.values():
            if not all(k in arms for k in req):
                continue
            dev = {(k, s): archived.at(arms[k], s, "success_dev") for k in req for s in checkpoints}
            tst = {(k, s): archived.at(arms[k], s, "success_test") for k in req for s in checkpoints}
            fl = {(k, s): archived.cum_flops(arms[k], s) for k in req for s in checkpoints}
            alive = sorted(archived.FIXED, key=lambda k: -dev[k, r1])[:2]
            win = max(alive, key=lambda k: dev[k, r2])
            eq_win = min(archived.FIXED, key=lambda k: (-dev[k, r1], archived.FIXED.index(k)))
            eq_scores.append(tst[eq_win, r2] * 100)
            s1 = sum(fl[k, r1] for k in archived.FIXED)
            s2 = s1 + sum(fl[k, r2] - fl[k, r1] for k in alive)
            g, gr, sh, d4 = [], [], [], []
            for s in checkpoints:
                g.append((fl["early4", s] / 1e15, tst["early4", s] * 100))
                d4.append((fl["d4", s] / 1e15, tst["d4", s] * 100))
                best_g = max(archived.FIXED, key=lambda k: dev[k, s])
                gr.append((sum(fl[k, s] for k in archived.FIXED) / 1e15, tst[best_g, s] * 100))
                if s <= r1:
                    c, pool = sum(fl[k, s] for k in archived.FIXED), archived.FIXED
                elif s <= r2:
                    c, pool = s1 + sum(fl[k, s] - fl[k, r1] for k in alive), alive
                else:
                    c, pool = s2 + fl[win, s] - fl[win, r2], [win]
                best_sh = max(pool, key=lambda k: dev[k, s])
                sh.append((c / 1e15, tst[best_sh, s] * 100))
            paths["growth"].append(g)
            paths["d4"].append(d4)
            paths["grid"].append(gr)
            paths["halving"].append(sh)
        out = {}
        for k, p in paths.items():
            arr = np.array(p)  # (n, T, 2)
            x = arr[:, :, 0].mean(0)
            y = arr[:, :, 1].mean(0)
            se = arr[:, :, 1].std(0, ddof=1) / np.sqrt(arr.shape[0])
            out[k] = (x, y, se)
        eq_arr = np.array(eq_scores)
        out["equal_se"] = (float(eq_arr.mean()), float(eq_arr.std(ddof=1) / np.sqrt(len(eq_arr))))
        return out

    fig, axes = plt.subplots(1, 2, figsize=(W_NEURIPS, 2.52), sharex=False, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.28, top=0.88, wspace=0.12)

    specs = [
        ("grid", "full_grid_search", "Grid replay", SLATE, "s", (0, (4.2, 2.1)), 1.3),
        ("halving", "successive_halving", "Halving replay", RUST, "D", (0, (1.4, 1.8)), 1.4),
        ("growth", "grow_to_depth_four", "Grow 1→4", TEAL, "o", "-", 1.9),
    ]
    x_cfg = {
        400: ((-0.02, 0.77), 0.2),
        128: ((-0.015, 0.49), 0.1),
    }
    # Direct value labels placed in clean empty space with zero curve crossings
    val_pos = {
        400: {
            "growth": (0.165, 95.5, "right"),
            "d4": (0.285, 96.5, "left"),
            "halving": (0.405, 85.2, "left"),
            "grid": (0.711, 97.5, "center"),
            "equal": (0.145, 72.5, "right"),
        },
        128: {
            "growth": (0.088, 91.0, "right"),
            "d4": (0.152, 91.0, "left"),
            "halving": (0.235, 84.5, "left"),
            "grid": (0.440, 89.5, "center"),
            "equal": (0.111, 52.8, "center"),
        },
    }

    for idx, (ax, width) in enumerate(zip(axes, (400, 128))):
        ax.set_title(f"{'A' if idx == 0 else 'B'}   Actor width {width}", loc="left", pad=6)
        xlim, xstep = x_cfg[width]
        ax.set(xlim=xlim, ylim=(0, 105))
        ax.grid(axis="both", color=GRID, lw=0.6)
        ax.yaxis.set_major_locator(MultipleLocator(20))
        ax.xaxis.set_major_locator(MultipleLocator(xstep))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))

        curves = compute_curves(width)
        strat = agg[width]
        pts = {}
        for key, agg_key, _, color, mk, ls, lw in specs:
            x, y, se = curves[key]
            assert abs(y[-1] - strat[agg_key]["success_pct"]) < 1e-6
            ax.plot(x, y, color=color, ls=ls, lw=lw, marker=mk, ms=2.8,
                    mec="white", mew=0.45, zorder=4 if key == "growth" else 3)
            ax.errorbar(x[-1], y[-1], yerr=se[-1], fmt=mk, color=color, ms=4.8,
                        mec="white", mew=0.6, elinewidth=1.0, capsize=2.0, zorder=5)
            pts[key] = ((x[-1], y[-1]), f"{y[-1]:.1f}%", color)

        # Fixed depth 4 endpoint with SE bar
        xd4, yd4, sed4 = curves["d4"]
        assert abs(yd4[-1] - strat["fixed_depth_four"]["success_pct"]) < 1e-6
        ax.errorbar(xd4[-1], yd4[-1], yerr=sed4[-1], fmt="^", color=BLUE, ms=5.0,
                    mec="white", mew=0.6, elinewidth=1.0, capsize=2.0, zorder=5)
        pts["d4"] = ((xd4[-1], yd4[-1]), f"{yd4[-1]:.1f}%", BLUE)

        # Equal-step replay endpoint with SE bar
        eq = strat["equal_step_search_replay"]
        eq_mean, eq_se = curves["equal_se"]
        assert abs(eq_mean - eq["success_pct"]) < 1e-6
        p_eq = (eq["learner_pflop"], eq["success_pct"])
        ax.errorbar(p_eq[0], p_eq[1], yerr=eq_se, fmt="P", color=INDIGO, ms=5.4,
                    mec="white", mew=0.6, elinewidth=1.0, capsize=2.0, zorder=6)
        pts["equal"] = (p_eq, f"{p_eq[1]:.1f}%", INDIGO)

        for key, (pt, text, color) in pts.items():
            tx, ty, ha = val_pos[width][key]
            dist = abs(tx - pt[0]) + abs(ty - pt[1]) * 0.01
            use_arrow = (width == 400 and key in ("growth", "d4")) or (width == 128 and key in ("growth", "d4", "halving"))
            if use_arrow:
                ax.annotate(
                    text, xy=pt, xytext=(tx, ty), ha=ha, va="center",
                    fontsize=7.0, weight="semibold" if key == "growth" else "normal", color=color,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.55, shrinkB=4),
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.4), zorder=7,
                )
            else:
                ax.text(tx, ty, text, ha=ha, va="center", fontsize=7.0,
                        weight="semibold" if key == "growth" else "normal", color=color,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.4), zorder=7)

    axes[0].set_ylabel("Held-out MT10 success (%)")
    fig.supxlabel("Estimated learner compute, including search candidates (PFLOPs)", fontsize=7.9, y=0.135)

    handles = [
        Line2D([0], [0], color=TEAL, ls="-", lw=1.9, marker="o", ms=4.5, mec="white", mew=0.5, label="Grow 1→4"),
        Line2D([0], [0], color=BLUE, ls="none", marker="^", ms=5.0, mec="white", mew=0.5, label="Fixed depth 4"),
        Line2D([0], [0], color=SLATE, ls=(0, (4.2, 2.1)), lw=1.3, marker="s", ms=4.2, mec="white", mew=0.5, label="Grid replay"),
        Line2D([0], [0], color=RUST, ls=(0, (1.4, 1.8)), lw=1.4, marker="D", ms=4.2, mec="white", mew=0.5, label="Halving replay"),
        Line2D([0], [0], color=INDIGO, ls="none", marker="P", ms=5.2, mec="white", mew=0.5, label="Equal-step replay"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.005),
               ncol=5, frameon=False, fontsize=7.0, handlelength=1.8, columnspacing=0.95, handletextpad=0.4)
    save_pdf(fig, "fig3-mt10-compute")


# ---------------------------------------------------------------------------
# Figure 4: MT10 Matched Initialization Ablation (Trajectories + Paired Gap)
# ---------------------------------------------------------------------------
def build_fig4_mt10_init() -> None:
    apply_style()
    init = json.loads((DATA / "mt10_initialization_matched.json").read_text())
    steps = init["trajectory_steps_m"]
    y_ident = init["identity_trajectory_pct"]
    y_rand = init["random_trajectory_pct"]
    y_diff = [a - b for a, b in zip(y_ident, y_rand)]
    assert abs(y_ident[-1] - init["identity_success_pct"]) < 1e-8
    assert abs(y_rand[-1] - init["random_success_pct"]) < 1e-8
    assert abs(y_diff[-1] - init["paired_gain_pp"]) < 1e-8

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(W_NEURIPS, 2.12), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.22, top=0.84, wspace=0.26)

    # Panel A: Trajectories
    ax.set_title("A   Matched Grow 1→4 trajectories (n = 5)", loc="left", pad=7, fontsize=8.4)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for x_ins in (0.5, 1.0, 1.5):
        ax.axvline(x_ins, color=LIGHT_LINE, ls=(0, (1.5, 2.0)), lw=0.8, zorder=1)
    ax.text(1.0, 94.0, "Layer insertions", ha="center", va="center", fontsize=6.7, color=MUTED,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8))

    ax.plot(steps, y_ident, color=TEAL, lw=1.9, marker="o", ms=4.0, mfc="white", mew=1.2,
            label="Identity init (84.4%)", zorder=4)
    ax.plot(steps, y_rand, color=RUST, lw=1.6, ls=(0, (4.2, 2.0)), marker="s", ms=3.8, mfc="white", mew=1.1,
            label="Random init (73.8%)", zorder=3)
    ax.annotate("Identical\npre-edit policy", xy=(0.5, 21.2), xytext=(0.04, 54.0),
                fontsize=6.6, color=MUTED, va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkB=4),
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))

    ax.set(xlim=(-0.12, 3.15), ylim=(0, 102), xticks=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
           yticks=[0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Environment steps (millions)")
    ax.set_ylabel("Held-out MT10 success (%)")
    ax.legend(loc="lower right", frameon=False, fontsize=7.1, handlelength=2.0)

    # Panel B: Paired gain trajectory (Identity − Random) + 3.0M 95% t-CI
    bx.set_title("B   Paired gain over training", loc="left", pad=7, fontsize=8.4)
    bx.grid(axis="y", color=GRID, lw=0.6)
    bx.axhspan(-4.0, 0.0, color=BG_TINT, zorder=0)
    bx.axhline(0.0, color=MUTED, ls=(0, (2.0, 2.0)), lw=0.8, zorder=1)
    for x_ins in (0.5, 1.0, 1.5):
        bx.axvline(x_ins, color=LIGHT_LINE, ls=(0, (1.5, 2.0)), lw=0.8, zorder=1)

    bx.fill_between(steps, 0.0, y_diff, color=TEAL_SOFT, alpha=0.65, lw=0, zorder=2)
    bx.plot(steps, y_diff, color=TEAL, lw=1.8, marker="o", ms=3.8, mfc="white", mew=1.15, zorder=3)

    lo, hi = init["paired_t_interval_95_pp"]
    gain = init["paired_gain_pp"]
    bx.errorbar(3.0, gain, yerr=[[gain - lo], [hi - gain]], fmt="o", color=TEAL,
                ms=5.0, mec="white", mew=0.65, elinewidth=1.6, capsize=3.0, zorder=5)
    bx.annotate(f"+{gain:.1f} pp (5/5)\n95% CI [{lo:.1f}, {hi:.1f}]",
                xy=(3.0, hi), xytext=(2.48, 25.8), ha="center", va="center",
                fontsize=6.4, color=TEAL, weight="semibold",
                arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.55, shrinkB=2),
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=6)

    bx.set(xlim=(-0.12, 3.22), ylim=(-3.5, 30.5), xticks=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
           yticks=[0, 5, 10, 15, 20, 25])
    bx.set_xlabel("Environment steps (millions)")
    bx.set_ylabel("Paired gain (pp)")

    save_pdf(fig, "fig4-mt10-init")


# ---------------------------------------------------------------------------
# Figure 5: MT50 Budget Breakdown + Online Learning Curves at Matched Compute
# ---------------------------------------------------------------------------
def build_fig5_mt50_training() -> None:
    apply_style()
    d = json.loads((DATA / "mt50_live_four_candidate.json").read_text())
    with (DATA / "mt50_live_four_candidate_curves.csv").open() as f:
        rows = list(csv.DictReader(f))

    fig = plt.figure(figsize=(W_NEURIPS, 3.30))
    ledger = fig.add_axes([0.105, 0.695, 0.87, 0.235], xlim=(0, 1.065), ylim=(0, 1))
    learn = fig.add_axes([0.105, 0.215, 0.87, 0.415], xlim=(0, 1.065), ylim=(0, 74))

    fig.text(0.105, 0.96, "A   Live-search compute breakdown (mean across n = 6 starts)",
             fontsize=8.6, weight="bold")

    budget = d["mean_ledger"]
    debit = budget["debit_pf"]
    shared = d["final_selection_mean_pf"]
    winner_before = shared - debit
    continuation = budget["winning_training_pf"] - winner_before
    used = shared + continuation

    ledger.barh(0.36, winner_before, height=0.22, left=0, color="#C8D2D8", edgecolor="none", zorder=2)
    ledger.barh(0.36, debit, height=0.22, left=winner_before, color=RUST_SOFT,
                hatch="////", edgecolor=RUST_MID, lw=0.4, zorder=2)
    ledger.barh(0.36, continuation, height=0.22, left=shared, color=RUST, edgecolor="none", zorder=2)
    ledger.axvline(used, ymin=0.25, ymax=0.47, color=RUST, lw=0.8)

    ledger.plot([0, shared], [0.64, 0.64], color=MUTED, lw=0.7)
    for xv in (0, FIRST_SELECTION_PF, shared):
        ledger.plot([xv, xv], [0.60, 0.68], color=MUTED, lw=0.7)
    ledger.text(FIRST_SELECTION_PF - 0.015, 0.72, "4 → 2", ha="right", va="bottom", fontsize=7.6, weight="bold")
    ledger.text(shared + 0.015, 0.72, "2 → 1", ha="left", va="bottom", fontsize=7.6, weight="bold")
    ledger.text(FIRST_SELECTION_PF - 0.015, 0.93, "Stage 1", ha="right", va="bottom", fontsize=7.0, color=MUTED)
    ledger.text(shared + 0.015, 0.93, "Final selection", ha="left", va="bottom", fontsize=7.0, color=MUTED)

    ledger.text(winner_before / 2, 0.36, "Winner\npilot", ha="center", va="center", fontsize=6.4, linespacing=0.95)
    ledger.text(winner_before + debit / 2, 0.36, "Discarded + eval (36.7%)",
                ha="center", va="center", fontsize=6.8, weight="semibold", color="#6F2B13",
                bbox=dict(facecolor=RUST_SOFT, edgecolor="none", pad=1.0))
    ledger.text(shared + continuation / 2, 0.36, "Continue live winner",
                ha="center", va="center", fontsize=7.5, weight="bold", color="white")
    ledger.text(winner_before / 2, 0.08, f"{winner_before:.3f} PF", ha="center", va="bottom", fontsize=7.0, color=MUTED)
    ledger.text(winner_before + debit / 2, 0.08, f"{debit:.3f} PF", ha="center", va="bottom", fontsize=7.2,
                color=RUST, weight="semibold")
    ledger.text(shared + continuation / 2, 0.08, f"{continuation:.3f} PF", ha="center", va="bottom",
                fontsize=7.0, color=MUTED)
    ledger.axis("off")

    # Panel B
    fig.text(0.105, 0.655, "B   Online training trajectories on shared charged compute",
             fontsize=8.8, weight="bold")
    learn.grid(axis="y", color=GRID, lw=0.6)
    learn.yaxis.set_major_locator(MultipleLocator(20))
    learn.set_xticks([0, 0.25, 0.50, 0.75, 1.00])
    learn.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
    learn.set_xlabel("Charged learner compute (PFLOPs)", labelpad=4)
    learn.set_ylabel("Online success (%)", labelpad=5)

    style = {
        "delayed": (TEAL, "-", "Delayed growth (rank-100 at 6M)", 2.0),
        "compact": (BLUE, (0, (4.8, 2.0)), "Compact from start", 1.45),
        "plain2": (SLATE, (0, (1.2, 2.0)), "Fixed depth 2", 1.45),
        "paid": (RUST, (0, (6.0, 1.8, 1.2, 1.8)), "Live architecture search (4→2→1)", 1.95),
    }

    by_arm = {}
    for arm in ("plain2", "compact", "delayed", "paid"):
        arows = [r for r in rows if r["arm"] == arm]
        x = [float(r["charged_pf"]) for r in arows]
        y = [float(r["mean_online_success_pct"]) for r in arows]
        by_arm[arm] = (x, y)
        c, ls, _, lw = style[arm]
        learn.plot(x, y, color=c, ls=ls, lw=lw, zorder=4 if arm in ("delayed", "paid") else 3)

    for xv in (FIRST_SELECTION_PF, shared):
        learn.axvline(xv, color=LIGHT_LINE, ls=(0, (1.2, 2.2)), lw=0.75, zorder=0)

    xp, yp = by_arm["paid"]
    learn.plot(xp[0], yp[0], "o", ms=4.5, mew=1.15, mfc="white", mec=RUST, zorder=5)
    learn.annotate("Winner continues\n(after 0.526 PF)", xy=(xp[0], yp[0]), xytext=(0.64, 11.5),
                   fontsize=7.2, color=RUST, va="center",
                   arrowprops=dict(arrowstyle="-", color=RUST, lw=0.7, shrinkB=4))

    xd, yd = by_arm["delayed"]
    birth = d["insertion_pf"]
    y_birth = float(np.interp(birth, xd, yd))
    learn.plot(birth, y_birth, "o", ms=4.0, mew=0.7, mec="white", mfc=TEAL, zorder=5)
    learn.annotate("Residual inserted (6M)", xy=(birth, y_birth), xytext=(0.14, 54.0),
                   fontsize=7.2, color=TEAL, weight="semibold", va="center",
                   arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.7, shrinkB=3))

    handles = [Line2D([0], [0], color=style[k][0], ls=style[k][1], lw=1.8, label=style[k][2])
               for k in ("delayed", "plain2", "compact", "paid")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.095, 0.005),
               ncol=2, frameon=False, handlelength=2.4, columnspacing=1.8, labelspacing=0.45)

    save_pdf(fig, "fig5-mt50-training")


# ---------------------------------------------------------------------------
# Figure 6: MT50 Insertion Timing (Unified Cleveland Dot Plot: Grid + Confirm)
# ---------------------------------------------------------------------------
def build_fig6_mt50_timing() -> None:
    apply_style()
    sup = json.loads((DATA / "supplement_timing_walker.json").read_text())["mt50_timing_confirmation"]
    ctrl = json.loads((DATA / "mt50_controls_aggregate.json").read_text())

    grid_rows = [
        ("Both at init", 66.1, BLUE, False),
        ("Both at 4M", 68.7, SLATE, False),
        ("Both at 6M", 68.1, SLATE, False),
        ("Staggered 4M & 6M", 69.85, TEAL, True),
        ("Staggered 4M & 8M", 68.0, RUST, True),
    ]
    for (_, val, _, _), raw in zip(grid_rows, ctrl["grid"], strict=True):
        assert abs(val - raw["mean_pct"]) < 1e-8

    e_val = sup["earlier"]["success_pct"]
    l_val = sup["later"]["success_pct"]
    delta = sup["earlier_minus_later_pp"]
    lo, hi = sup["paired_range_pp"]
    exp_delta = ctrl["effects"]["second_insertion"]["mean_pp"]

    fig = plt.figure(figsize=(W_NEURIPS, 2.26))
    ax = fig.add_axes([0.275, 0.185, 0.400, 0.640], xlim=(64.8, 71.2), ylim=(-0.65, 7.65))

    fig.text(0.015, 0.942,
             "MT50 insertion timing for a fixed two-block actor (rank 50, 1.036 PFLOPs)",
             fontsize=8.3, weight="bold")
    fig.text(0.015, 0.850, "Insertion schedule", fontsize=7.3, color=MUTED, weight="semibold")
    fig.text(0.752, 0.850, "Held-out", fontsize=7.3, color=MUTED, weight="semibold", ha="right")
    fig.text(0.792, 0.850, "4M/6M − 4M/8M", fontsize=7.3, color=MUTED, weight="semibold", ha="left")

    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([65, 66, 67, 68, 69, 70, 71])
    ax.set_yticks([])
    ax.set_xlabel("Held-out MT50 success (%)", fontsize=7.7, labelpad=4)

    def y_fig(y_data: float) -> float:
        return fig.transFigure.inverted().transform(ax.transData.transform((65.0, y_data)))[1]

    # Group 1: Exploratory timing grid (n = 2)
    fig.text(0.015, y_fig(7.25), "Exploratory grid (n = 2)", fontsize=6.9,
             color=MUTED, style="italic", va="center")
    ys_grid = [6.35, 5.45, 4.55, 3.65, 2.75]
    for y, (lbl, val, color, emph) in zip(ys_grid, grid_rows):
        ax.hlines(y, 64.8, 71.2, color=GRID, lw=0.5, zorder=1)
        ax.plot(val, y, "o", mfc=color, mec="white", mew=0.65, ms=5.5 if emph else 4.9, zorder=4)
        yf = y_fig(y)
        fig.text(0.025, yf, lbl, fontsize=7.3, color=color if emph else INK,
                 weight="semibold" if emph else "normal", va="center")
        fig.text(0.752, yf, f"{val + 1e-9:.1f}%", fontsize=7.3, color=color if emph else INK,
                 weight="semibold" if emph else "normal", ha="right", va="center")

    # Divider between cohorts
    ax.axhline(1.98, color=LIGHT_LINE, lw=0.7, zorder=1)

    # Group 2: Fresh confirmation (n = 3)
    fig.text(0.015, y_fig(1.42), "Fresh confirmation (n = 3)", fontsize=6.9,
             color=MUTED, style="italic", va="center")
    conf_rows = [
        (0.62, "Staggered 4M & 6M", e_val, TEAL),
        (-0.28, "Staggered 4M & 8M", l_val, RUST),
    ]
    for y, lbl, val, color in conf_rows:
        ax.hlines(y, 64.8, 71.2, color=GRID, lw=0.5, zorder=1)
        ax.plot(val, y, "o", mfc=color, mec="white", mew=0.65, ms=5.5, zorder=4)
        yf = y_fig(y)
        fig.text(0.025, yf, lbl, fontsize=7.3, color=color, weight="semibold", va="center")
        fig.text(0.752, yf, f"{val:.1f}%", fontsize=7.3, color=color, weight="semibold",
                 ha="right", va="center")

    # Clean right-margin brackets linking 4M/6M and 4M/8M in each cohort
    def draw_bracket(y_hi_data: float, y_lo_data: float, top_text: str, sub_text: str | None = None):
        yh, yl = y_fig(y_hi_data), y_fig(y_lo_data)
        ym = 0.5 * (yh + yl)
        xb = 0.765
        dx = 0.010
        fig.lines.append(Line2D([xb, xb + dx, xb + dx, xb], [yh, yh, yl, yl],
                                transform=fig.transFigure, color=LIGHT_LINE, lw=0.85))
        if sub_text:
            fig.text(0.792, ym + 0.026, top_text, fontsize=7.2, color=TEAL,
                     weight="semibold", ha="left", va="center")
            fig.text(0.792, ym - 0.026, sub_text, fontsize=6.3, color=MUTED,
                     ha="left", va="center")
        else:
            fig.text(0.792, ym, top_text, fontsize=7.2, color=TEAL,
                     weight="semibold", ha="left", va="center")

    draw_bracket(3.65, 2.75, f"+{exp_delta:.2f} pp (2/2)")
    draw_bracket(0.62, -0.28, f"+{delta:.2f} pp (3/3)", f"range {lo:+.1f} to {hi:+.1f}")

    save_pdf(fig, "fig6-mt50-timing")


# ---------------------------------------------------------------------------
# Figure 7: MT50 Per-Task Breadth across all 50 tasks
# ---------------------------------------------------------------------------
def build_fig7_mt50_breadth() -> None:
    apply_style()
    d = json.loads((DATA / "mt50_task_breadth.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(W_NEURIPS, 2.15), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.81, bottom=0.22, wspace=0.10)

    panels = [
        ("paid", "A   Growth vs. live search", RUST),
        ("compact", "B   Growth vs. compact from start", BLUE),
    ]
    for ax, (key, title, color) in zip(axes, panels):
        vals = sorted(row["delayed"] - row[key] for row in d["mean_success_pct_by_task"])
        s = d["descriptive_contrasts"][key]
        ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.6)
        x = list(range(1, 51))
        ax.vlines(x, 0, vals, color=color, lw=1.05, alpha=0.9, zorder=2)
        ax.scatter(x, vals, s=7.5, color=color, edgecolor="none", zorder=3)
        ax.text(0.03, 0.90, f"{s['higher']} higher · {s['tied']} tied · {s['lower']} lower",
                transform=ax.transAxes, fontsize=7.2, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        ax.set_title(title, loc="left", pad=7)
        ax.set(xlim=(0, 51), ylim=(-26, 84), xticks=[1, 10, 20, 30, 40, 50], yticks=[-20, 0, 20, 40, 60, 80])

    axes[0].set_ylabel("Growth gain (pp)")
    fig.supxlabel("MT50 task rank (sorted independently per comparator)", fontsize=7.9, y=0.03)
    save_pdf(fig, "fig7-mt50-breadth")


# ---------------------------------------------------------------------------
# Appendix Figure A1: Full-width MT10 Identity Insertion Schematic
# ---------------------------------------------------------------------------
def build_figA1_identity_edit() -> None:
    apply_style()
    fig = plt.figure(figsize=(W_NEURIPS, 1.90))
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96], xlim=(0, 100), ylim=(0, 1))
    ax.axis("off")

    def pill(x, y, w, h, label, fg, bg, sub=None):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
            facecolor=bg, edgecolor=fg, lw=0.85, zorder=3
        ))
        if sub:
            ax.text(x + w / 2, y + h * 0.63, label, ha="center", va="center",
                    fontsize=7.7, weight="semibold", color=fg, zorder=4)
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
                    fontsize=6.6, color=MUTED if fg == INK else fg, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                    fontsize=7.7, weight="semibold", color=fg, zorder=4)

    def arrow(x1, x2, y, color=INK):
        ax.annotate("", xy=(x2, y), xytext=(x1, y),
                    arrowprops=dict(arrowstyle="-|>", lw=0.95, color=color, shrinkA=0, shrinkB=0, mutation_scale=8.0))

    # Row 1: Before
    y1 = 0.65
    ax.text(0.5, y1 + 0.25, "Before insertion", fontsize=8.0, weight="bold", color=INK)
    ax.text(2.0, y1 + 0.08, r"$s$", fontsize=9.0, ha="center", va="center")
    arrow(4.5, 9.5, y1 + 0.08)
    pill(9.5, y1 - 0.04, 21.0, 0.24, "Linear + ReLU", BLUE, BLUE_SOFT, sub="trained layers")
    arrow(30.5, 34.5, y1 + 0.08)
    ax.text(39.0, y1 + 0.08, r"$h \geq 0$", fontsize=8.3, ha="center", va="center")
    arrow(43.5, 73.5, y1 + 0.08)
    pill(73.5, y1 - 0.04, 17.0, 0.24, "Action head", INK, BG_TINT, sub="mean, std")
    arrow(90.5, 93.8, y1 + 0.08)
    ax.text(97.0, y1 + 0.08, r"$\pi(a|s)$", fontsize=8.5, ha="center", va="center")

    # Row 2: After
    y2 = 0.22
    ax.text(0.5, y2 + 0.25, "After inserting identity layer", fontsize=8.0, weight="bold", color=TEAL)
    ax.text(2.0, y2 + 0.08, r"$s$", fontsize=9.0, ha="center", va="center")
    arrow(4.5, 9.5, y2 + 0.08)
    pill(9.5, y2 - 0.04, 21.0, 0.24, "Linear + ReLU", BLUE, BLUE_SOFT, sub="trained layers")
    arrow(30.5, 34.5, y2 + 0.08)
    ax.text(39.0, y2 + 0.08, r"$h \geq 0$", fontsize=8.3, ha="center", va="center")
    arrow(43.5, 46.8, y2 + 0.08, TEAL)
    pill(46.8, y2 - 0.04, 20.5, 0.24, "Identity + ReLU", TEAL, TEAL_SOFT, sub=r"$W = I$ (no bias)")
    arrow(67.3, 69.8, y2 + 0.08, TEAL)
    ax.text(71.0, y2 + 0.08, r"$h$", fontsize=8.3, ha="center", va="center")
    arrow(72.0, 73.5, y2 + 0.08)
    pill(73.5, y2 - 0.04, 17.0, 0.24, "Action head", INK, BG_TINT, sub="mean, std")
    arrow(90.5, 93.8, y2 + 0.08)
    ax.text(97.0, y2 + 0.08, r"$\pi(a|s)$", fontsize=8.5, ha="center", va="center")

    ax.text(50.0, 0.03,
            r"Since $h \geq 0$ after ReLU, $\mathrm{ReLU}(Ih) = h$, leaving $\pi(a|s)$ unchanged at insertion.",
            ha="center", va="center", fontsize=7.4, color=TEAL)

    save_pdf(fig, "figA1-identity-edit")


# ---------------------------------------------------------------------------
# Appendix Figure A2: MT10 Fixed-Depth Learning Curves (mean ± SE)
# ---------------------------------------------------------------------------
def build_figA2_mt10_fixed_curves() -> None:
    apply_style()
    runs = [r for r in archived.load() if r["width"] == 400]
    steps = np.array(archived.EVAL_STEPS) / 1e6

    fig, ax = plt.subplots(figsize=(W_NEURIPS, 2.55))
    fig.subplots_adjust(left=0.10, right=0.80, bottom=0.18, top=0.92)

    palette = {
        "d1": ("#94A7BA", (0, (1.2, 1.8)), "Depth 1"),
        "d2": ("#5B84B1", (0, (4.2, 2.0)), "Depth 2"),
        "d3": ("#2C6299", "-", "Depth 3"),
        "d4": ("#0E3A63", "-", "Depth 4"),
    }
    end_offsets = {"d1": 0.0, "d2": -3.2, "d3": 0.8, "d4": 3.0}

    ax.grid(axis="both", color=GRID, lw=0.6)
    for k in ("d1", "d2", "d3", "d4"):
        rs = [r for r in runs if r["key"] == k]
        vals = np.array([[archived.at(r, s, "success_test") for s in archived.EVAL_STEPS] for r in rs]) * 100
        mu = vals.mean(0)
        se = vals.std(0, ddof=1) / np.sqrt(len(rs))
        color, ls, label = palette[k]
        lw = 1.9 if k == "d4" else 1.45
        ax.plot(steps, mu, color=color, ls=ls, lw=lw, zorder=4 if k == "d4" else 3)
        ax.fill_between(steps, mu - se, mu + se, color=color, alpha=0.14, lw=0, zorder=2)
        ax.text(3.05, mu[-1] + end_offsets[k], f"{label} ({mu[-1]:.1f}%)",
                va="center", ha="left", fontsize=7.3, color=color,
                weight="semibold" if k == "d4" else "normal")

    ax.annotate("Rank reversal:\nDepth 3 leads at 1M,\nDepth 4 leads at 3M",
                xy=(1.0, 61.2), xytext=(0.06, 82.0), fontsize=7.0, color=MUTED, va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.65, shrinkB=4),
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))

    ax.set(xlim=(-0.05, 3.05), ylim=(0, 100), xticks=steps, yticks=[0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Environment steps (millions)")
    ax.set_ylabel("Held-out MT10 success (%)")
    ax.set_title("Fixed-depth MT10 trajectories at width 400 (mean ± SE, n = 5)", loc="left", pad=6)

    save_pdf(fig, "figA2-mt10-fixed-curves")


# ---------------------------------------------------------------------------
# Appendix Figure A3: MT10 Per-Task Heatmap (cleaned labels + sorted + colorbar)
# ---------------------------------------------------------------------------
def build_figA3_mt10_pertask() -> None:
    apply_style()
    runs = [r for r in archived.load() if r["width"] == 400]
    row_specs = [
        ("d1", "Fixed depth 1"),
        ("d2", "Fixed depth 2"),
        ("d3", "Fixed depth 3"),
        ("d4", "Fixed depth 4"),
        ("early4", "Grow 1→4 (0.5M, 1M, 1.5M)"),
        ("vearly", "Grow 1→3 (0.2M, 0.4M)"),
        ("early", "Grow 1→3 (0.5M, 1M)"),
        ("late", "Grow 1→3 (1M, 2M)"),
        ("early_rand", "Grow 1→3 (0.5M, 1M), rand. init"),
    ]
    tasks = runs[0]["state"]["task_names"]
    M = np.array([
        np.mean([r["state"]["final_per_task_success"] for r in runs if r["key"] == k], axis=0) * 100
        for k, _ in row_specs
    ])
    # Sort columns by mean difficulty (hardest on left so differences pop visually)
    order = np.argsort(M.mean(axis=0))
    M = M[:, order]
    tasks_sorted = [tasks[i].replace("-v3", "") for i in order]

    cmap = LinearSegmentedColormap.from_list("teal_slate", ["#F4F8F9", "#C4E2DF", "#60AFA8", "#16766E", "#0C3E3C"])
    fig, ax = plt.subplots(figsize=(W_NEURIPS, 3.05))
    fig.subplots_adjust(left=0.33, right=0.84, top=0.94, bottom=0.27)

    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6.9,
                    color="white" if M[i, j] >= 60 else INK)

    ax.set_yticks(range(len(row_specs)))
    ax.set_yticklabels([lbl for _, lbl in row_specs], fontsize=7.0)
    ax.set_xticks(range(len(tasks_sorted)))
    ax.set_xticklabels(tasks_sorted, rotation=32, ha="right", fontsize=7.0)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    # Highlight separation between fixed, growth, and random-init rows
    ax.axhline(3.5, color="white", lw=1.8)
    ax.axhline(7.5, color="white", lw=1.4)

    cax = fig.add_axes([0.86, 0.27, 0.022, 0.67])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Held-out success (%)", fontsize=7.3, color=INK, labelpad=6)
    cbar.ax.tick_params(labelsize=7.0, length=2)
    cbar.outline.set_linewidth(0.5)
    cbar.outline.set_edgecolor(LIGHT_LINE)

    save_pdf(fig, "figA3-mt10-pertask")


# ---------------------------------------------------------------------------
# Appendix Figure A4: Historical n = 2 Full-Width MT50 Selector Cohort
# ---------------------------------------------------------------------------
def build_figA4_mt50_historical() -> None:
    apply_style()
    with (DATA / "aggregate_learning_curves.csv").open() as f:
        rows = list(csv.DictReader(f))
    meta = json.loads((DATA / "aggregate_learning_curves_metadata.json").read_text())

    fig, ax = plt.subplots(figsize=(W_NEURIPS, 2.35))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.20, top=0.88)

    style = {
        "Delayed growth": (TEAL, "-", "Delayed growth (held-out 67.4%)", 1.9),
        "Fixed depth 2": (SLATE, (0, (4.0, 2.0)), "Fixed depth 2 (held-out 60.8%)", 1.45),
        "Paid depth search": (RUST, (0, (1.4, 1.8)), "Full-width search 3→1 (held-out 55.1%)", 1.85),
    }

    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.axvline(meta["growth_inserted_after_pf"], color=LIGHT_LINE, ls=(0, (1.5, 2.0)), lw=0.8)

    for strat in ("Fixed depth 2", "Delayed growth", "Paid depth search"):
        srows = [r for r in rows if r["strategy"] == strat and r["stream"] == "online_train"]
        x = [float(r["charged_pf"]) for r in srows]
        y = [float(r["mean_success_pct"]) for r in srows]
        c, ls, label, lw = style[strat]
        ax.plot(x, y, color=c, ls=ls, lw=lw, label=label, zorder=4 if strat != "Fixed depth 2" else 3)
        if strat == "Paid depth search":
            ax.plot(x[0], y[0], "o", ms=4.5, mfc="white", mec=RUST, mew=1.1, zorder=5)
            ax.annotate("Selection (0.352 PF)", xy=(x[0], y[0]), xytext=(0.43, 10.5),
                        fontsize=7.2, color=RUST, va="center",
                        arrowprops=dict(arrowstyle="-", color=RUST, lw=0.65, shrinkB=4))

    ax.plot(meta["growth_inserted_after_pf"], 44.6, "o", ms=3.8, mfc=TEAL, mec="white", mew=0.6, zorder=5)
    ax.annotate("Residual inserted (6M)", xy=(meta["growth_inserted_after_pf"], 44.6),
                xytext=(0.53, 66.5), fontsize=7.2, color=TEAL, weight="semibold", va="center",
                arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.65, shrinkB=3),
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8))

    ax.set(xlim=(0, 1.06), ylim=(0, 76), yticks=[0, 20, 40, 60])
    ax.set_xticks([0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel("Charged learner compute (PFLOPs)")
    ax.set_ylabel("Online success (%)")
    ax.set_title("Earlier MT50 three-candidate full-width cohort (n = 2 matched starts)", loc="left", pad=6)
    ax.legend(loc="upper left", frameon=False, fontsize=7.1, handlelength=2.2)

    save_pdf(fig, "figA4-mt50-historical")


def render_all(output_dir: Path | None = None) -> None:
    global OUT
    previous = OUT
    if output_dir is not None:
        OUT = Path(output_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        build_fig1_method()
        build_fig2_mt50_outcomes()
        build_fig3_mt10_compute()
        build_fig4_mt10_init()
        build_fig5_mt50_training()
        build_fig6_mt50_timing()
        build_fig7_mt50_breadth()
        build_figA1_identity_edit()
        build_figA2_mt10_fixed_curves()
        build_figA3_mt10_pertask()
        build_figA4_mt50_historical()
    finally:
        OUT = previous


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "report" / "figures")
    args = parser.parse_args()
    render_all(args.output_dir)


if __name__ == "__main__":
    main()
