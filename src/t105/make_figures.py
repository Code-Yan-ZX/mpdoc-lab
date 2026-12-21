"""T105 paper figures (print-friendly, colorblind-safe palette).

Outputs PDF and PNG under research/paper/figures/.
Data: committed T105 summary JSONs.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("research/results/T105")
OUT = Path("research/paper/figures")
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
GRAY = "#666666"
LIGHT = "#b8b8b8"
GRID = "#e6e6e6"
TEXT = "#191919"

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": GRAY,
    "axes.linewidth": 0.6,
    "pgf.texsystem": "pdflatex",
})


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.5, color=GRAY)


def load(name):
    return json.load(open(ROOT / name))


def fig_law():
    data = load("e1_summary.json")
    ops = [("lookup", "lookup"), ("diff", "difference"), ("max", "max"), ("sum", "sum")]
    rates = [float(r) for r in data["rates"]]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9), sharey=True)
    for ax, (op, title) in zip(axes, ops):
        entry = data["by_operation"][op]
        obs = [entry["rates"][str(r)]["change_rate"] for r in rates]
        pred = [entry["rates"][str(r)].get("analytic_instance_mean",
                                           entry["rates"][str(r)]["analytic_prediction"])
                for r in rates]
        ax.plot(rates, pred, color=GRAY, linewidth=1.2, linestyle="--", label="1-(1-r)^k")
        ax.plot(rates, obs, color=BLUE, linewidth=1.2, marker="o", markersize=3.5,
                label="observed")
        ax.set_title(title)
        ax.set_xlabel("deletion rate r")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(0, 0.52)
        k = entry["influence"]["mean_critical"]
        ax.text(0.03, 0.06, f"k={k:.2f}", transform=ax.transAxes, color=GRAY)
        style(ax)
    axes[0].set_ylabel("P(answer changes)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig1_sensitivity_law.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_certificate():
    data = load("e1_certificate.json")
    ops = [("max", "max"), ("argmax", "argmax"), ("top2diff", "top-2 diff"), ("sum", "sum")]
    sound, risk, oracle, risk_at = [], [], [], []
    for op, _ in ops:
        entry = data["by_operation"][op]
        sound.append(entry["baselines"]["sound"]["coverage"])
        oracle.append(entry["baselines"]["oracle"]["coverage"])
        point = next(c for c in entry["curve"] if abs(c["delta"] - 0.2) < 1e-9)
        risk.append(point["coverage"])
        risk_at.append(point["risk"])
    x = np.arange(len(ops))
    width = 0.26
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ax.bar(x - width, sound, width, color=LIGHT, label="sound", edgecolor="white", linewidth=1)
    ax.bar(x, risk, width, color=BLUE, label="risk @ δ=.2", edgecolor="white", linewidth=1)
    ax.bar(x + width, oracle, width, color=AQUA, label="oracle", edgecolor="white", linewidth=1)
    for i, (r, rr) in enumerate(zip(risk, risk_at)):
        ax.text(i, r + 0.02, f"{r:.2f}\n({rr:.3f})", ha="center", va="bottom",
                fontsize=6, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name in ops])
    ax.set_ylabel("coverage")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    style(ax)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig2_certificate_frontier.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_paired():
    data = load("natural_paired.json")
    labels = [("order_stat", "order stats"), ("financial_top2", "financial"),
              ("row_cell", "row-cell")]
    ys, diffs, los, his, ann = [], [], [], [], []
    for i, (key, label) in enumerate(labels):
        entry = data[key]
        ys.append(i)
        diffs.append(entry["diff"] * 100)
        los.append(entry["diff_ci95"][0] * 100)
        his.append(entry["diff_ci95"][1] * 100)
        pval = entry["mcnemar_p"]
        ann.append(f"n={entry['n']}, " + ("p<1e-4" if pval == 0 else f"p={pval:.3g}"))
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    ax.axvline(0, color=GRAY, linewidth=0.8)
    for y, d, lo, hi, text in zip(ys, diffs, los, his, ann):
        ax.plot([lo, hi], [y, y], color=LIGHT, linewidth=1.6, solid_capstyle="round")
        ax.plot([d], [y], "o", color=BLUE, markersize=5)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{label}\n({text})" for (_, label), text in zip(labels, ann)])
    ax.set_xlabel("method - VLM accuracy (percentage points)")
    ax.set_xlim(-25, 100)
    ax.set_ylim(-0.6, len(ys) - 0.4)
    ax.invert_yaxis()
    style(ax)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig4_natural_paired.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_interval():
    pooled = load("e5_interval_strict.json")
    binned = load("e5b_rate_calibration.json")
    rates = [0.05, 0.1, 0.2, 0.35, 0.5]
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.0), sharey=True)
    for ax, op, title in zip(axes, ("sum", "max"), ("sum", "max")):
        p = [pooled["by_operation"][op]["0.1"]["pooled"]["by_rate_coverage"][str(r)]["coverage"]
             for r in rates]
        b = [binned["by_operation"][op]["binned"]["by_rate"][str(r)] for r in rates]
        ax.axhline(0.9, color=GRAY, linewidth=0.9, linestyle=":")
        ax.plot(rates, p, color=ORANGE, marker="s", markersize=3, linewidth=1.1,
                label="pooled")
        ax.plot(rates, b, color=BLUE, marker="o", markersize=3, linewidth=1.1,
                label="missingness-conditional")
        ax.set_title(title)
        ax.set_xlabel("deletion rate r")
        ax.set_ylim(0.5, 1.03)
        ax.set_xlim(0, 0.52)
        style(ax)
    axes[0].set_ylabel("empirical coverage")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig3_interval_coverage.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_rowcell_versions():
    data = load("e21_analysis.json")["systems"]
    order = [("potatr", "PMC PDF\nPOTATR", 7, LIGHT),
             ("gold_cells", "gold cells\n(annotation)", 15, "#9dc8f7"),
             ("fullpage", "QA images\nfull page", 18, BLUE),
             ("crop", "QA images\n+ table crop", 20, ORANGE)]
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    for i, (key, label, correct, color) in enumerate(order):
        entry = data[key]
        acc = entry["accuracy"]
        lo, hi = entry["ci95"]
        ax.bar(i, acc, 0.6, color=color, edgecolor="white", linewidth=1)
        ax.errorbar(i, acc, yerr=[[acc - lo], [hi - acc]], fmt="none",
                    ecolor=GRAY, capsize=2, linewidth=0.8)
        ax.text(i, hi + 0.02, f"{correct}/46", ha="center", fontsize=6, color=TEXT)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([o[1] for o in order], fontsize=6.5)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 0.72)
    style(ax)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig5_rowcell_versions.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_two_view():
    data = load("e22_two_view.json")
    curve = data["curve"]
    x = [c["coverage"] for c in curve]
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    ax.plot(x, [c["full"] for c in curve], color=BLUE, marker="o", markersize=3,
            linewidth=1.1, label="full page")
    ax.plot(x, [c["crop"] for c in curve], color=ORANGE, marker="s", markersize=3,
            linewidth=1.1, label="table crop")
    agree = data["agreement"]
    ax.plot([agree["coverage"]], [agree["full_precision"]], "o", color=AQUA,
            markersize=6, markeredgecolor="white", markeredgewidth=1)
    ax.annotate(f"agreement\n{agree['full_correct']}/{agree['n']}",
                (agree["coverage"], agree["full_precision"]),
                textcoords="offset points", xytext=(8, -12), fontsize=6, color=GRAY)
    ax.set_xlabel("coverage")
    ax.set_ylabel("precision")
    ax.set_xlim(0.05, 1.02)
    ax.set_ylim(0.3, 0.85)
    ax.legend(frameon=False, loc="upper right")
    style(ax)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig6_two_view.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_consensus():
    data = load("e24_consensus.json")
    points = [
        ("3B full", data["single"]["3b_full"]["coverage"],
         data["single"]["3b_full"]["precision"], LIGHT),
        ("3B crop", data["single"]["3b_crop"]["coverage"],
         data["single"]["3b_crop"]["precision"], "#84b9f3"),
        ("8B crop", data["single"]["3b_crop_8b"]["coverage"],
         data["single"]["3b_crop_8b"]["precision"], BLUE),
        ("two-view", data["consensus"]["two_view_3b"]["coverage"],
         data["consensus"]["two_view_3b"]["precision"], ORANGE),
        ("2-of-3", data["consensus"]["majority_2"]["coverage"],
         data["consensus"]["majority_2"]["precision"], AQUA),
        ("3-of-3", data["consensus"]["unanimous_3"]["coverage"],
         data["consensus"]["unanimous_3"]["precision"], "#008a17"),
    ]
    fig, ax = plt.subplots(figsize=(3.2, 2.1))
    for label, x, y, color in points:
        ax.plot([x], [y], "o", color=color, markersize=6,
                markeredgecolor="white", markeredgewidth=1)
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(5, -3),
                    fontsize=6, color=TEXT)
    learned = load("e28_learned_certificate.json")["curve"]
    ax.plot([c["coverage"] for c in learned], [c["accuracy"] for c in learned],
            color="#6a4ce2", linewidth=1.0, marker="^", markersize=3,
            label="learned certificate")
    ax.set_xlabel("coverage")
    ax.set_ylabel("precision")
    ax.set_xlim(0.15, 1.08)
    ax.set_ylim(0.33, 0.9)
    ax.legend(frameon=False, loc="lower left")
    style(ax)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig7_consensus.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_consensus4():
    data = load("e31_consensus4.json")
    three = load("e24_consensus.json")
    points = [
        ("3B full", 1.0, data["single"]["3b_full"]["precision"], LIGHT),
        ("3B crop", 1.0, data["single"]["3b_crop"]["precision"], "#84b9f3"),
        ("8B-700", 1.0, data["single"]["8b_700"]["precision"], BLUE),
        ("8B-900", 1.0, data["single"]["8b_900"]["precision"], ORANGE),
        ("2-of-3", three["consensus"]["majority_2"]["coverage"],
         three["consensus"]["majority_2"]["precision"], GRAY),
        ("2-of-4", data["consensus"]["plurality_2of4"]["coverage"],
         data["consensus"]["plurality_2of4"]["precision"], "#6a4ce2"),
        ("3-of-4", data["consensus"]["majority_3of4"]["coverage"],
         data["consensus"]["majority_3of4"]["precision"], "#ec4647"),
        ("4-of-4", data["consensus"]["unanimous_4"]["coverage"],
         data["consensus"]["unanimous_4"]["precision"], "#008a17"),
    ]
    fig, ax = plt.subplots(figsize=(3.2, 2.1))
    for label, x, y, color in points:
        ax.plot([x], [y], "o", color=color, markersize=6,
                markeredgecolor="white", markeredgewidth=1)
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(5, -3),
                    fontsize=6, color=TEXT)
    ax.set_xlabel("coverage")
    ax.set_ylabel("precision")
    ax.set_xlim(0.15, 1.08)
    ax.set_ylim(0.45, 0.95)
    style(ax)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig8_consensus4.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_decision_value():
    data = load("e35_decision_value.json")["summary"]["by_operation"]
    order = [("range", "max−min"), ("top2", "top−2"), ("top2ratio", "max/second"),
             ("sum", "sum")]
    labels = [f"{title}\n({data[key]['cells']} cells)" for key, title in order]
    pivotal = [data[key]["none"]["actual_change_rate"] for key, _ in order]
    oracle = [data[key]["oracle"]["acquisition_rate"] for key, _ in order]
    x = np.arange(len(order))
    width = 0.36
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ax.bar(x - width / 2, pivotal, width - 0.03, color=ORANGE, label="pivotal (decision value)")
    ax.bar(x + width / 2, oracle, width - 0.03, color=BLUE,
           label="acquired under an oracle bound")
    ax.axhline(1.0, color=GRAY, linewidth=1.0, linestyle="--")
    handles, legend_labels = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([0], [0], color=GRAY, linewidth=1.0, linestyle="--"))
    legend_labels.append("necessary (typed support)")
    for i, (p, o) in enumerate(zip(pivotal, oracle)):
        ax.text(i - width / 2, p + 0.02, f"{p:.2f}", ha="center", va="bottom",
                fontsize=6, color=TEXT)
        ax.text(i + width / 2, o + 0.02, f"{o:.2f}", ha="center", va="bottom",
                fontsize=6, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("share of cells")
    ax.set_title("Necessity is not decision value")
    ax.legend(handles, legend_labels, frameon=False, loc="upper center", ncol=1,
              bbox_to_anchor=(0.5, -0.38))
    style(ax)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig9_decision_value.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_context_scaling():
    data = load("e38_trend.json")
    ks = [int(k) for k in data["ks"]]
    acc = [data["by_k"][str(k)]["accuracy"] for k in ks]
    ci = [data["by_k"][str(k)]["ci95_clustered"] for k in ks]
    lower = [a - c[0] for a, c in zip(acc, ci)]
    upper = [c[1] - a for a, c in zip(acc, ci)]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ax.axvspan(10, 18, color="#f2f2f2", zorder=0)
    ax.errorbar(ks, acc, yerr=[lower, upper], color=BLUE, linewidth=1.6,
                marker="o", markersize=4, capsize=2.5, capthick=0.8,
                elinewidth=0.9, label="row-cell accuracy (n=46)")
    for k, a in zip(ks, acc):
        if k in (0, 16, 24):
            ax.annotate(f"{a:.3f}", (k, a), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=6, color=TEXT)
    ax.text(14, 0.30, "threshold\n10–18 pages", ha="center", va="center",
            rotation=90, fontsize=6, color=GRAY)
    ax.set_xlabel("distractor pages K")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 0.60)
    ax.set_xlim(-1, 25)
    ax.set_title("Evidence-space threshold")
    p = data["page_test"]["p_decreasing"]
    ax.text(0.03, 0.95, f"Page L p={p:.0e}; 0 wins / 8–9 losses at K≥16",
            transform=ax.transAxes, fontsize=6, color=GRAY, va="top")
    style(ax)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig10_context_scaling.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_regime_policy():
    data = load("e42_regime_policy.json")["summary"]["by_family"]
    families = [("rowcell", "row-cell"), ("order", "order stats"), ("sum", "sums")]
    general = [data[key]["general_correct"] / data[key]["n"] for key, _ in families]
    policy = [data[key]["policy_correct"] / data[key]["n"] for key, _ in families]
    x = np.arange(len(families))
    width = 0.36
    fig, ax = plt.subplots(figsize=(3.2, 2.1))
    ax.bar(x - width / 2, general, width - 0.03, color=GRAY, label="general reader")
    ax.bar(x + width / 2, policy, width - 0.03, color=BLUE, label="regime-routed policy")
    for i, (g, p) in enumerate(zip(general, policy)):
        ax.text(i - width / 2, g + 0.015, f"{g:.2f}", ha="center", va="bottom",
                fontsize=6, color=TEXT)
        ax.text(i + width / 2, p + 0.015, f"{p:.2f}", ha="center", va="bottom",
                fontsize=6, color=TEXT)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{title}\n(n={data[key]['n']})" for key, title in families])
    ax.set_ylim(0, 0.82)
    ax.set_ylabel("accuracy")
    ax.set_title("Regime routing preserves the best arm")
    ax.legend(frameon=False, loc="upper left")
    style(ax)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig11_regime_policy.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_law()
    fig_certificate()
    fig_paired()
    fig_interval()
    fig_rowcell_versions()
    fig_two_view()
    fig_consensus()
    fig_consensus4()
    fig_decision_value()
    fig_context_scaling()
    fig_regime_policy()
    print("wrote figures to", OUT)