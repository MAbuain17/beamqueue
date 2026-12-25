"""Generate Wave 4 showcase graphics (16:9) and 300-DPI technical figures from results/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

NAVY = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
GRID = "#E2E8F0"
BLUE = "#1D4ED8"
TEAL = "#0F766E"
AMBER = "#B45309"
CRIMSON = "#B91C1C"
PURPLE = "#6D28D9"
GREEN = "#15803D"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "grid.color": GRID,
    "grid.linewidth": 0.7,
})

POLICY_LABELS = {
    "round_robin": "Round robin",
    "oldest": "Oldest report",
    "drop": "Drop + age",
    "blind": "Value (no ΔP)",
    "risk": "Learned risk",
    "value": "Learned value",
}
POLICY_ORDER = ["round_robin", "oldest", "drop", "risk", "value", "blind"]
COND_LABELS = {
    "primary": "Primary\n(d=1, 10%, K=1)",
    "reliable": "No loss\n(d=1, 0%, K=1)",
    "delay2": "Delay 2\n(d=2, 10%, K=1)",
    "delay3": "Delay 3\n(d=3, 10%, K=1)",
    "loss30": "Loss 30%\n(d=1, 30%, K=1)",
    "two_scans": "Two scans\n(d=1, 10%, K=2)",
    "common_fade": "Common fade\n(IMMERSE)",
}


def make_showcase_01(out_path: Path, summary: dict, oracle_df: pd.DataFrame, demo: dict) -> None:
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=NAVY)
    fig.text(0.045, 0.915, "BEAMQUEUE", color="white", fontsize=28, fontweight="bold")
    fig.text(0.045, 0.870, "Equal-Budget 60 GHz Multi-Link Beam-Sweep Scheduling Under Delayed & Erased Feedback", color="#CBD5E1", fontsize=13.5)
    fig.text(0.045, 0.838, "DeepSense 6G (Scenarios 1–9, 20,628 Retained 64-Beam Vectors, 58 Held-Out Groups)  ·  IMMERSE Fade Stress  ·  Exact DP Oracle", color="#94A3B8", fontsize=10.5)

    # Left panel: real S8-01 link 1 trace (best beam vs held beam under drop+age and learned risk)
    ax = fig.add_axes([0.055, 0.13, 0.545, 0.635], facecolor="#1E293B")
    s8 = demo["S8-01"]
    steps = np.arange(len(s8["best"]))
    link = 1
    best_b = np.array([row[link] for row in s8["best"]], dtype=float)
    held_drop = np.array([row[link] for row in s8["runs"]["drop"]["held"]], dtype=float)
    held_risk = np.array([row[link] for row in s8["runs"]["risk"]["held"]], dtype=float)
    req_drop = [t for t, r in enumerate(s8["runs"]["drop"]["requested"]) if r == link]
    del_drop = [t for t, d in enumerate(s8["runs"]["drop"]["delivered"]) if d == link]

    ax.step(steps, best_b, where="post", color="#10B981", lw=2.3, label="Best beam (oracle reference)", zorder=3)
    ax.step(steps, held_drop, where="post", color="#F59E0B", lw=1.9, ls="--", label="Held beam (drop + age)", zorder=4)
    ax.step(steps, held_risk, where="post", color="#38BDF8", lw=1.9, alpha=0.9, label="Held beam (learned risk)", zorder=5)
    if req_drop:
        ax.scatter(req_drop, [held_drop[t] for t in req_drop], s=32, color="#F59E0B", marker="^", zorder=6, label="Sweep requested (drop+age)")
    if del_drop:
        ax.scatter(del_drop, [held_drop[t] for t in del_drop], s=36, color="#F8FAFC", edgecolors="#F59E0B", lw=1.0, zorder=7, label="Sweep delivered")
    ax.set_title("Recorded Pass Example: S8-01 Link 1 (d = 1, 10% erasure, K = 1 sweep/step)", color="white", fontsize=11, pad=10, loc="left")
    ax.set_xlabel("Sample step (64-beam sweeps metered at 1/step)", color="#CBD5E1")
    ax.set_ylabel("64-beam codebook index", color="#CBD5E1")
    ax.tick_params(colors="#94A3B8")
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(True, color="#334155", alpha=0.6)
    ax.legend(loc="upper right", facecolor="#0F172A", edgecolor="#475569", labelcolor="white", fontsize=8.3, ncol=2)

    # Right KPI cards from locked summary & oracle
    prim = summary["comparisons"]["primary"]
    fade = summary["comparisons"]["common_fade"]
    d2 = summary["comparisons"]["delay2"]
    k2 = summary["comparisons"]["two_scans"]
    oracle_mean = float(oracle_df["oracle_pct"].mean())
    oracle_rr = float(summary["comparisons"]["reliable"]["policies"]["round_robin"]["miss_pct"])

    cards = [
        ("PRIMARY LOCKED RESULT (d=1, 10% LOSS, K=1)", f"{prim['policies']['risk']['miss_pct']:.2f}%  vs.  {prim['policies']['drop']['miss_pct']:.2f}%",
         f"Risk vs. drop+age: {prim['paired']['improvement_pp']:+.2f} pp  [95% CI {prim['paired']['lo']:+.2f}, {prim['paired']['hi']:+.2f}]", "#38BDF8"),
        ("DECISION (1.0 pp THRESHOLD)", "Keep simple rule",
         f"Interval crosses zero ({prim['paired']['wins']}/58 cells favor risk); oldest = {prim['policies']['oldest']['miss_pct']:.2f}%", "#F59E0B"),
        ("DELAY & BUDGET DOMINATE RANKER CHOICE", f"+{d2['policies']['drop']['miss_pct']-prim['policies']['drop']['miss_pct']:.1f} pp  /  {k2['policies']['drop']['miss_pct']-prim['policies']['drop']['miss_pct']:.1f} pp",
         f"Delay d=1→2: {prim['policies']['drop']['miss_pct']:.1f}%→{d2['policies']['drop']['miss_pct']:.1f}%  |  K=1→2: {prim['policies']['drop']['miss_pct']:.1f}%→{k2['policies']['drop']['miss_pct']:.1f}%", "#A78BFA"),
        ("COMMON-FADE STRESS (IMMERSE OFFSETS)", f"{fade['policies']['risk']['miss_pct']:.2f}%  vs.  {fade['policies']['drop']['miss_pct']:.2f}%",
         f"Δ = +{fade['paired']['improvement_pp']:.2f} pp  [CI +{fade['paired']['lo']:.2f}, +{fade['paired']['hi']:.2f}]  ({fade['paired']['wins']}/58 cells)", "#10B981"),
        ("EXACT DP ORACLE BOUND (LOSS = 0%, K = 1)", f"{oracle_mean:.2f}% misses",
         f"Lower bound vs. {oracle_rr:.2f}% round robin (9.83 pp gap)", "#F43F5E"),
    ]
    y_top = 0.78
    for title, big, sub, accent in cards:
        box = FancyBboxPatch((0.635, y_top - 0.118), 0.32, 0.108, boxstyle="round,pad=0.008,rounding_size=0.012",
                             facecolor="#1E293B", edgecolor=accent, linewidth=1.6, transform=fig.transFigure)
        fig.patches.append(box)
        fig.text(0.652, y_top - 0.032, title, color="#94A3B8", fontsize=8.0, fontweight="bold")
        fig.text(0.652, y_top - 0.074, big, color="white", fontsize=16.5, fontweight="bold")
        fig.text(0.652, y_top - 0.103, sub, color="#CBD5E1", fontsize=8.4)
        y_top -= 0.132

    fig.text(0.045, 0.042, "Mohamed Abuain  ·  University of Edinburgh  ·  Data: DeepSense 6G (Scenarios 1–9) & IMMERSE (CC BY 4.0)", color="#94A3B8", fontsize=9.0)
    fig.savefig(out_path, dpi=120, facecolor=NAVY)
    plt.close(fig)


def make_showcase_02(out_path: Path) -> None:
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")

    ax.text(0.6, 8.35, "Receiver Loop, Feedback Queue & Offline Evaluation", fontsize=22, fontweight="bold", color=NAVY)
    ax.text(0.6, 7.95, "Four separately recorded passes share one simulated clock. All six policies receive identical observations, delays, erasures, and budgets.", fontsize=11, color=MUTED)

    def box(x, y, w, h, title, body, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor=fc, edgecolor=ec, lw=1.8))
        ax.text(x + w/2, y + h - 0.36, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=NAVY)
        ax.text(x + w/2, y + h/2 - 0.16, body, ha="center", va="center", fontsize=8.7, color=SLATE, linespacing=1.42)

    def arrow(x0, y0, x1, y1, color=SLATE, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=15, lw=1.7, color=color, linestyle=ls))

    box(0.6, 5.2, 3.0, 1.75, "1. Recorded 64-Beam Trace", "DeepSense 6G linear powers\n4 links × 64 beams/step\n256 init + 4 + 64K readings", "#EFF6FF", BLUE)
    box(4.4, 5.2, 3.2, 1.75, "2. Delay & Erasure Queue", "Deliver at step t + d (d=1,2,3)\nPaired loss masks (0/10/30%)\nMax 1 in-flight req per link", "#FFFBEB", AMBER)
    box(8.4, 5.2, 3.2, 1.75, "3. Per-Link State", "Held beam & stored peak\nAge = t − capture step\nServing power & ΔP (1 step)", "#F0FDFA", TEAL)
    box(12.4, 4.1, 3.0, 2.85, "4. Link Scheduler (K=1,2)", "Round robin · Oldest report\nDrop + age (bonus = 1)\nLearned risk (32×d2 trees)\nLearned value · Value (no ΔP)\nPicks K link(s) per step", "#F5F3FF", PURPLE)

    # Bottom feedback path below boxes 2 & 3
    ax.plot([13.9, 13.9, 6.0, 6.0], [4.05, 3.35, 3.35, 5.08], color=PURPLE, ls="--", lw=1.7)
    ax.annotate("", xy=(6.0, 5.15), xytext=(6.0, 4.95), arrowprops=dict(arrowstyle="-|>", mutation_scale=15, color=PURPLE, lw=1.7))
    ax.text(9.95, 3.45, "Requested sweep(s) — charged even if lost or terminal", fontsize=8.4, color=PURPLE, ha="center", fontweight="bold")

    # Causality wall & offline evaluator
    ax.plot([0.5, 15.5], [2.55, 2.55], ls="--", lw=2.0, color=CRIMSON)
    ax.text(0.65, 2.66, "OFFLINE BOUNDARY — Instantaneous unscheduled peaks and future rows never reach the scheduler", fontsize=8.8, fontweight="bold", color=CRIMSON)

    box(0.6, 0.75, 7.2, 1.35, "5. Exact DP Oracle Bound (oracle.py)", "Complete future, d = 1, loss = 0%, K = 1, mandatory adoption\nEquivalence-class state compression → 29.07% lower bound", "#FEF2F2", CRIMSON)
    box(8.4, 0.75, 7.0, 1.35, "6. Offline Loss & Bootstrap Evaluator", "Miss = peak − serving > 3 dB (all 58 held-out cells, equal weight)\nMean loss, p95, worst-link miss, 10,000 paired scenario resamples", "#FEF2F2", CRIMSON)

    arrow(3.65, 6.07, 4.35, 6.07, BLUE)
    arrow(7.65, 6.07, 8.35, 6.07, AMBER)
    arrow(11.65, 6.07, 12.35, 6.07, TEAL)
    ax.plot([2.1, 2.1], [5.15, 2.18], color=CRIMSON, ls=":", lw=1.8)
    ax.annotate("", xy=(2.1, 2.13), xytext=(2.1, 2.28), arrowprops=dict(arrowstyle="-|>", mutation_scale=15, color=CRIMSON, lw=1.8))
    ax.plot([10.0, 10.0], [5.15, 2.18], color=CRIMSON, ls=":", lw=1.8)
    ax.annotate("", xy=(10.0, 2.13), xytext=(10.0, 2.28), arrowprops=dict(arrowstyle="-|>", mutation_scale=15, color=CRIMSON, lw=1.8))

    ax.text(0.6, 0.3, "Split:  Train = Scenarios 1, 2, 3, 5 (34 cells, 8,180 vecs)   ·   Validation = Scenarios 4, 6 (19 cells, 2,352 vecs)   ·   Test = Scenarios 7, 8, 9 (58 cells, 10,096 vecs)", fontsize=9.0, color=SLATE)
    fig.savefig(out_path, dpi=120, facecolor="white")
    plt.close(fig)


def make_showcase_03(out_path: Path, summary: dict) -> None:
    keys = ["primary", "reliable", "delay2", "delay3", "loss30", "two_scans", "common_fade"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4), dpi=120)

    # Panel A: paired effect (drop+age minus learned risk, pp, positive favors risk)
    ax = axes[0]
    y = np.arange(len(keys))
    est = np.array([summary["comparisons"][k]["paired"]["improvement_pp"] for k in keys])
    lo = np.array([summary["comparisons"][k]["paired"]["lo"] for k in keys])
    hi = np.array([summary["comparisons"][k]["paired"]["hi"] for k in keys])
    ax.axvline(0.0, color=SLATE, lw=1.1, ls="--")
    ax.axvline(1.0, color=GREEN, lw=1.1, ls=":", label="1.0 pp target")
    ax.errorbar(est, y, xerr=[est - lo, hi - est], fmt="o", color=BLUE, ecolor=SLATE, capsize=4, lw=1.6, ms=7)
    for yi, e, h in zip(y, est, hi):
        ax.text(h + 0.16, yi, f"{e:+.2f} pp", va="center", fontsize=8.3, color=NAVY)
    ax.set_yticks(y); ax.set_yticklabels([COND_LABELS[k] for k in keys], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlabel("Miss reduction: drop+age − learned risk (pp, 95% paired CI)")
    ax.set_title("A. Paired Effect Across All 7 Conditions (58 Groups)", pad=8)
    ax.set_xlim(-1.4, 7.6); ax.grid(True, axis="x"); ax.legend(loc="upper right")

    # Panel B: absolute miss rate across conditions showing delay & budget dominate ranker choice
    ax = axes[1]
    x = np.arange(len(keys))
    w = 0.21
    for j, (pol, col) in enumerate([("oldest", TEAL), ("drop", AMBER), ("risk", BLUE), ("blind", PURPLE)]):
        vals = [summary["comparisons"][k]["policies"][pol]["miss_pct"] for k in keys]
        ax.bar(x + (j - 1.5) * w, vals, width=w, color=col, label=POLICY_LABELS[pol])
    ax.set_xticks(x); ax.set_xticklabels([COND_LABELS[k].split("\n")[0] for k in keys], fontsize=8.2)
    ax.set_ylabel("Mean link miss rate (> 3 dB, %)")
    ax.set_title("B. Absolute Miss Rate: Delay & Budget Dwarf Ranker Differences", pad=8)
    ax.grid(True, axis="y"); ax.legend(fontsize=8.3, ncol=2)

    fig.suptitle("BeamQueue Conditions & Stress Tests (58 Held-Out Groups, 8 Paired Erasure Masks)", fontsize=14, fontweight="bold", color=NAVY, y=0.97)
    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def make_showcase_04(out_path: Path, summary: dict, oracle_df: pd.DataFrame, val_df: pd.DataFrame, front_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), dpi=120)

    # Panel A: Oracle DP lower bound vs round robin / oldest / drop / risk (d=1, loss=0%, K=1)
    ax = axes[0]
    rel = summary["comparisons"]["reliable"]["policies"]
    o_pct = float(oracle_df["oracle_pct"].mean())
    items = [("Exact DP\noracle", o_pct, GREEN), ("Value\n(no ΔP)", rel["blind"]["miss_pct"], PURPLE),
             ("Round robin /\nOldest", rel["round_robin"]["miss_pct"], TEAL),
             ("Drop + age", rel["drop"]["miss_pct"], AMBER), ("Learned\nrisk", rel["risk"]["miss_pct"], BLUE)]
    x = np.arange(len(items))
    bars = ax.bar(x, [v for _, v, _ in items], color=[c for _, _, c in items], width=0.64)
    for b, (_, v, _) in zip(bars, items):
        ax.text(b.get_x() + b.get_width()/2, v + 0.5, f"{v:.2f}%", ha="center", fontsize=8.3, color=NAVY)
    ax.set_xticks(x); ax.set_xticklabels([l for l, _, _ in items], fontsize=8.0)
    ax.set_ylabel("Miss rate (%, d=1, loss=0%, K=1)")
    ax.set_title("A. Zero-Erasure Oracle Lower Bound", pad=8)
    ax.set_ylim(0, 48); ax.grid(True, axis="y")

    # Panel B: Scenario heterogeneity (primary condition)
    ax = axes[1]
    scens = [("7", "S7\n(4 cells)"), ("8", "S8\n(20 cells)"), ("9", "S9\n(34 cells)")]
    xs = np.arange(3); w = 0.25
    prim = summary["comparisons"]["primary"]["policies"]
    for j, (pol, col) in enumerate([("oldest", TEAL), ("drop", AMBER), ("risk", BLUE)]):
        vals = [prim[pol]["scenarios"][s] for s, _ in scens]
        ax.bar(xs + (j - 1) * w, vals, width=w, color=col, label=POLICY_LABELS[pol])
    ax.set_xticks(xs); ax.set_xticklabels([lbl for _, lbl in scens])
    ax.set_ylabel("Mean miss rate (%)")
    ax.set_title("B. Primary Held-Out Scenarios", pad=8)
    ax.grid(True, axis="y"); ax.legend()

    # Panel C: Validation Pareto frontier (28 configs)
    ax = axes[2]
    g = val_df.groupby(["method", "bonus", "k"]).agg(q=("miss_pct", "mean"), c=("readings", "mean"), steps=("steps", "mean")).reset_index()
    g["cost"] = g["c"] / g["steps"]
    for k_val, col, mk in [(1, SLATE, "o"), (2, MUTED, "s")]:
        sub = g[g["k"] == k_val]
        ax.scatter(sub["cost"], sub["q"], s=42, color=col, marker=mk, alpha=0.75, label=f"Validation K={k_val}")
    ax.plot(front_df["mean_cost"], front_df["mean_quality"], "D-", color=CRIMSON, lw=2.0, ms=8, label="Pareto frontier")
    for _, row in front_df.iterrows():
        ax.annotate(row["method"], (row["mean_cost"], row["mean_quality"]), xytext=(6, 7), textcoords="offset points", fontsize=8.0, fontweight="bold", color=CRIMSON)
    ax.set_xlabel("Mean readings / step")
    ax.set_ylabel("Validation miss rate (%)")
    ax.set_title("C. Validation Frontier (28 Configs)", pad=8)
    ax.set_xlim(65, 165); ax.grid(True); ax.legend(fontsize=8.0)

    fig.suptitle("Exact DP Lower Bound, Scenario Heterogeneity & Validation Pareto Frontier", fontsize=14, fontweight="bold", color=NAVY, y=0.97)
    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def make_ieee_figs(fig_dir: Path, summary: dict, oracle_df: pd.DataFrame) -> None:
    # Fig 1: Primary 6-policy comparison (miss rate, mean loss, P95, worst-link)
    prim = summary["comparisons"]["primary"]["policies"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), dpi=300)
    lbls = [POLICY_LABELS[p] for p in POLICY_ORDER]
    x = np.arange(len(POLICY_ORDER))
    axes[0].bar(x - 0.18, [prim[p]["miss_pct"] for p in POLICY_ORDER], width=0.36, color=BLUE, label="Mean miss %")
    axes[0].bar(x + 0.18, [prim[p]["worst_link_pct"] for p in POLICY_ORDER], width=0.36, color=CRIMSON, alpha=0.85, label="Worst-link miss %")
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls, rotation=18, ha="right", fontsize=8.0)
    axes[0].set_ylabel("Miss rate (%)"); axes[0].set_title("Primary Miss Rates (d=1, 10%, K=1)")
    axes[0].set_ylim(38, 49); axes[0].grid(True, axis="y"); axes[0].legend(fontsize=7.8)

    axes[1].bar(x - 0.18, [prim[p]["mean_db"] for p in POLICY_ORDER], width=0.36, color=TEAL, label="Mean loss (dB)")
    axes[1].bar(x + 0.18, [prim[p]["p95_db"] for p in POLICY_ORDER], width=0.36, color=AMBER, label="Group P95 (dB)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(lbls, rotation=18, ha="right", fontsize=8.0)
    axes[1].set_ylabel("Alignment loss (dB)"); axes[1].set_title("Primary Loss Magnitude")
    axes[1].set_ylim(0, 10.6); axes[1].grid(True, axis="y"); axes[1].legend(fontsize=7.8, loc="upper right", ncol=2)
    plt.tight_layout(); fig.savefig(fig_dir / "fig1_policy_comparison_primary.png", dpi=300); plt.close(fig)

    # Fig 2: Delay, erasure, and scan-budget sweeps
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=300, sharey=True)
    for ax, title, keys, xlabs in [
        (axes[0], "Delay Sweep (loss=10%, K=1)", ["primary", "delay2", "delay3"], ["d=1", "d=2", "d=3"]),
        (axes[1], "Erasure Sweep (d=1, K=1)", ["reliable", "primary", "loss30"], ["0%", "10%", "30%"]),
        (axes[2], "Budget Sweep (d=1, 10%)", ["primary", "two_scans"], ["K=1", "K=2"]),
    ]:
        xi = np.arange(len(keys))
        for pol, col, mk in [("oldest", TEAL, "s"), ("drop", AMBER, "^"), ("risk", BLUE, "o")]:
            ax.plot(xi, [summary["comparisons"][k]["policies"][pol]["miss_pct"] for k in keys], f"{mk}-", color=col, lw=1.8, label=POLICY_LABELS[pol])
        ax.set_xticks(xi); ax.set_xticklabels(xlabs); ax.set_title(title, fontsize=9.8); ax.grid(True)
    axes[0].set_ylabel("Mean miss rate (%)"); axes[2].legend(fontsize=7.8, loc="upper right")
    plt.tight_layout(); fig.savefig(fig_dir / "fig2_delay_and_budget_sweep.png", dpi=300); plt.close(fig)

    # Fig 3: Common-fade IMMERSE stress test vs primary
    fig, ax = plt.subplots(figsize=(9.2, 4.0), dpi=300)
    fade = summary["comparisons"]["common_fade"]["policies"]
    w = 0.36
    ax.bar(x - w/2, [prim[p]["miss_pct"] for p in POLICY_ORDER], width=w, color=SLATE, label="Primary (no common fade)")
    ax.bar(x + w/2, [fade[p]["miss_pct"] for p in POLICY_ORDER], width=w, color=CRIMSON, label="Common-fade stress (IMMERSE)")
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.4)
    ax.set_ylabel("Mean miss rate (%)"); ax.set_ylim(38, 49)
    ax.set_title("Sensitivity to Artificial Common-Mode Power Offsets (58 Groups)")
    ax.grid(True, axis="y"); ax.legend()
    plt.tight_layout(); fig.savefig(fig_dir / "fig3_common_fade_stress.png", dpi=300); plt.close(fig)

    # Fig 4: Per-cell exact DP oracle gap across all 58 held-out cells
    odf = oracle_df.sort_values("oracle_pct").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.8, 4.0), dpi=300)
    xc = np.arange(len(odf))
    ax.plot(xc, odf["round_robin_pct"], "o-", color=CRIMSON, ms=3.5, lw=1.3, label="Round robin (38.90% mean)")
    ax.plot(xc, odf["oracle_pct"], "s-", color=GREEN, ms=3.5, lw=1.5, label="Exact DP oracle (29.07% mean)")
    ax.fill_between(xc, odf["oracle_pct"], odf["round_robin_pct"], color=AMBER, alpha=0.18, label="Headroom (9.83 pp mean)")
    ax.set_xlabel("Held-out cell (58 groups, sorted by oracle miss rate)")
    ax.set_ylabel("Miss rate (%, d=1, loss=0%, K=1)")
    ax.set_title("Cell-Level Zero-Erasure Lower Bound vs. Round Robin")
    ax.grid(True); ax.legend(loc="upper left", fontsize=8.2)
    plt.tight_layout(); fig.savefig(fig_dir / "fig4_oracle_gap_by_cell.png", dpi=300); plt.close(fig)


def main() -> int:
    root = Path(__file__).resolve().parent
    fig_dir = root / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((root / "results" / "summary.json").read_text(encoding="utf-8"))
    demo = json.loads((root / "results" / "demo.json").read_text(encoding="utf-8"))
    oracle_df = pd.read_csv(root / "results" / "oracle.csv")
    val_df = pd.read_csv(root / "results" / "validation.csv")
    front_df = pd.read_csv(root / "results" / "front.csv")

    make_showcase_01(fig_dir / "showcase_01_flagship_cover_1080p.png", summary, oracle_df, demo)
    make_showcase_02(fig_dir / "showcase_02_system_architecture.png")
    make_showcase_03(fig_dir / "showcase_03_conditions_and_stress.png", summary)
    make_showcase_04(fig_dir / "showcase_04_oracle_and_scenarios.png", summary, oracle_df, val_df, front_df)
    make_ieee_figs(fig_dir, summary, oracle_df)
    print(f"Generated 8 figures in {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
