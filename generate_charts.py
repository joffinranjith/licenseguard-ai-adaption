"""
LicenseGuard-AI — Publication-grade evaluation charts.

Reads evaluation_results.json (plus the verified Adaption Measure-tab metrics)
and renders two dark-mode, high-contrast figures into assets/:

    assets/domain_rubric_comparison.png  — 5-metric Before vs. After rubric bars
    assets/adaption_platform_gains.png   — 2-panel Adaption platform summary

Run:  python generate_charts.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
os.makedirs(ASSETS, exist_ok=True)

# --------------------------------------------------------------------------
# Palette (dark, colour-blind-safe pairing)
# --------------------------------------------------------------------------
BG = "#0B1220"
PANEL = "#121B2E"
GRID = "#2A3550"
TEXT = "#F2F5FA"
MUTED = "#93A1BB"
BEFORE = "#8A94A6"          # neutral grey — "raw seed"
AFTER = "#2DD4BF"           # teal — "Adaption adaptive"
ACCENT = "#F5B942"          # amber — callouts
GOOD = "#34D399"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "savefig.facecolor": BG,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": MUTED,
    "axes.edgecolor": GRID,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
})


# --------------------------------------------------------------------------
# Load verified numbers
# --------------------------------------------------------------------------
with open(os.path.join(HERE, "evaluation_results.json"), encoding="utf-8") as f:
    results = json.load(f)

s = results["summary"]

# Adaption platform "Measure" tab (verified screenshots, Dataset ID
# 52674c89-5b80-446a-8340-1221b3b3b4f8)
PLATFORM = {
    "quality_before": 6.0,
    "quality_after": 8.8,
    "quality_gain_pct": 46.7,
    "grade_before": "C",
    "grade_after": "B",
    "percentile_before": 8.2,
    "percentile_after": 31.5,
    "words_before": 23.6,
    "words_after": 291.5,
    "prompt_before": 17.4,
    "prompt_after": 94.0,
}


def _strip_spines(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _rounded_bg(ax):
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(0.8)


def pct_gain(before, after):
    if before == 0:
        return float("inf")
    return (after - before) / before * 100.0


# ==========================================================================
# FIGURE 1 — Domain compliance rubric, Before vs. After
# ==========================================================================
metrics = [
    ("Structure &\nScannability", s["structure_before"], s["structure_after"]),
    ("Actionability &\nObligations", s["actionability_before"], s["actionability_after"]),
    ("Edge-Case /\nTrap Awareness", s["trap_awareness_before"], s["trap_awareness_after"]),
    ("Critical Legal\nTerm Retention", s["term_retention_before"], s["term_retention_after"]),
    ("Overall\nComposite", s["composite_before"], s["composite_after"]),
]

labels = [m[0] for m in metrics]
before_vals = [m[1] for m in metrics]
after_vals = [m[2] for m in metrics]

fig, ax = plt.subplots(figsize=(14.5, 8.2), dpi=200)
_rounded_bg(ax)

x = np.arange(len(metrics))
w = 0.34
b1 = ax.bar(x - w / 2, before_vals, w, label="Before — raw seed dataset (45 pairs)",
            color=BEFORE, edgecolor="#AEB7C6", linewidth=0.7, zorder=3)
b2 = ax.bar(x + w / 2, after_vals, w, label="After — Adaption adaptive data",
            color=AFTER, edgecolor="#7FF3E4", linewidth=0.7, zorder=3)

# Exact value labels
for bars, vals in ((b1, before_vals), (b2, after_vals)):
    for rect, v in zip(bars, vals):
        ax.annotate(f"{v:.2f}", (rect.get_x() + rect.get_width() / 2, v),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=10.5,
                    color=TEXT, fontweight="bold", zorder=5)

# % gain callouts
for i, (b, a) in enumerate(zip(before_vals, after_vals)):
    g = pct_gain(b, a)
    if g == float("inf"):
        txt = "0 -> 10\nunbounded gain"
    else:
        txt = f"+{g:.1f}%"
    ax.annotate(txt, (i, max(a, b) + 0.62), ha="center", va="bottom",
                fontsize=10, color=ACCENT, fontweight="bold")

ax.axhline(10, color=GRID, linewidth=0.8, linestyle=(0, (4, 4)), zorder=1)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11)
ax.set_ylim(0, 12.2)
ax.set_yticks(np.arange(0, 11, 2))
ax.set_ylabel("Rubric score  ( / 10 )", fontsize=11.5)

fig.text(0.012, 0.965,
         "Domain Compliance Rubric: Before vs. After Adaption Transformation",
         ha="left", va="center", fontsize=17, fontweight="bold", color=TEXT)
fig.text(0.012, 0.913,
         f"All {s['total_pairs']} audited instruction pairs  ·  "
         f"composite {s['composite_before']:.2f} -> {s['composite_after']:.2f}  "
         f"(+{pct_gain(s['composite_before'], s['composite_after']):.1f}%)  ·  "
         f"100% critical legal term retention",
         ha="left", va="center", fontsize=10.5, color=MUTED)
ax.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.55, zorder=0)
ax.set_axisbelow(True)
_strip_spines(ax)

leg = ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.10), ncol=2,
                frameon=False, fontsize=10.5)
for t in leg.get_texts():
    t.set_color(MUTED)

fig.text(0.99, 0.015, "LicenseGuard-AI  ·  source: evaluate.py over 45 pairs",
         ha="right", fontsize=9, color=MUTED)

fig.tight_layout(rect=(0, 0.03, 1, 0.885))
fig.savefig(os.path.join(ASSETS, "domain_rubric_comparison.png"), bbox_inches="tight")
plt.close(fig)


# ==========================================================================
# FIGURE 2 — Adaption platform gains (2 panels)
# ==========================================================================
fig = plt.figure(figsize=(15.5, 7.8), dpi=200)
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.18], wspace=0.16,
                      left=0.055, right=0.975, top=0.80, bottom=0.09)
axL = fig.add_subplot(gs[0, 0])
right = gs[0, 1].subgridspec(4, 1, height_ratios=[0.13, 1, 1, 1], hspace=0.60)
for ax in (axL,):
    _rounded_bg(ax)
    _strip_spines(ax)

# ---------------- LEFT: quality score ----------------
axL.set_title("Adaption Platform Quality Score", loc="left", fontsize=14.5, pad=12)
qb, qa = PLATFORM["quality_before"], PLATFORM["quality_after"]
bars = axL.bar(["Original seed\ndataset", "Adaption\nadaptive data"],
               [qb, qa], width=0.52, color=[BEFORE, AFTER],
               edgecolor=["#AEB7C6", "#7FF3E4"], linewidth=0.8, zorder=3)
for rect, v in zip(bars, (qb, qa)):
    axL.annotate(f"{v:.1f}", (rect.get_x() + rect.get_width() / 2, v),
                 xytext=(0, 7), textcoords="offset points", ha="center",
                 fontsize=26, fontweight="bold", color=TEXT, zorder=5)
axL.set_ylim(0, 11.6)
axL.set_yticks(range(0, 11, 2))
axL.set_ylabel("Quality score  ( / 10 )", fontsize=11)
axL.axhline(10, color=GRID, linestyle=(0, (4, 4)), linewidth=0.8, zorder=1)
axL.grid(axis="y", color=GRID, linewidth=0.6, alpha=0.5, zorder=0)
axL.set_axisbelow(True)
axL.text(0.5, 0.94, f"+{PLATFORM['quality_gain_pct']}% relative improvement",
         transform=axL.transAxes, ha="center", va="top", fontsize=12.5,
         color=ACCENT, fontweight="bold")

for i, g in enumerate((PLATFORM["grade_before"], PLATFORM["grade_after"])):
    axL.annotate(f"Grade {g}", (i, 0.55), ha="center", fontsize=13,
                 color=MUTED if i == 0 else GOOD, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor=BG,
                           edgecolor=GRID, linewidth=0.8))

# ---------------- RIGHT: percentile + depth ----------------
rows = [
    ("Legal domain percentile", PLATFORM["percentile_before"], PLATFORM["percentile_after"],
     100.0, "3.84x percentile gain  (+23.3 percentage points)", "{:.1f}%", "{:.1f}%"),
    ("Avg. completion words", PLATFORM["words_before"], PLATFORM["words_after"],
     PLATFORM["words_after"], "12.4x richer actionable detail", "{:.1f}", "{:.1f}"),
    ("Avg. prompt words", PLATFORM["prompt_before"], PLATFORM["prompt_after"],
     PLATFORM["prompt_after"], "metadata injection  (+440%)", "{:.1f}", "{:.1f}"),
]

for idx, (name, b_val, a_val, scale, note, fmt_b, fmt_a) in enumerate(rows):
    ax = fig.add_subplot(right[idx + 1, 0])
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(0.0, 0.99, name, fontsize=11, color=MUTED, va="top")
    ax.text(0.0, 0.66, fmt_b.format(b_val), fontsize=15, color=BEFORE,
            fontweight="bold", va="center")
    ax.annotate("", xy=(0.20, 0.66), xytext=(0.12, 0.66),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=1.2))
    ax.text(0.245, 0.66, fmt_a.format(a_val), fontsize=21, color=AFTER,
            fontweight="bold", va="center")

    ax.barh(0.335, b_val / scale, height=0.10, color=BEFORE, alpha=0.5,
            linewidth=0, left=0.0)
    ax.barh(0.17, a_val / scale, height=0.10, color=AFTER, linewidth=0, left=0.0)
    ax.text(0.0, 0.005, note, fontsize=9.5, color=ACCENT,
            fontweight="bold", va="bottom")

hdr = fig.add_subplot(right[0, 0])
hdr.axis("off")
hdr.text(0.0, 0.95, "Legal Domain Percentile & Response Depth",
         fontsize=14.5, fontweight="bold", color=TEXT, va="top")
hdr.text(0.0, -0.45,
         f"Dataset ID 52674c89-5b80-446a-8340-1221b3b3b4f8  ·  {s['total_pairs']} rows  ·  "
         f"98% Legal / 2% Code  ·  98% English / 2% German",
         fontsize=9, color=MUTED, va="top")

fig.text(0.012, 0.965, "Adaption Platform Measure Tab: Verified Gains After Adaptive Data Pipeline",
         ha="left", va="center", fontsize=17, fontweight="bold", color=TEXT)
fig.text(0.99, 0.02, "LicenseGuard-AI  ·  Hackyard Technologies x Adaption — Dataset Challenge 2026",
         ha="right", fontsize=9, color=MUTED)
fig.savefig(os.path.join(ASSETS, "adaption_platform_gains.png"), bbox_inches="tight")
plt.close(fig)

print("Wrote:")
print("  assets/domain_rubric_comparison.png")
print("  assets/adaption_platform_gains.png")
