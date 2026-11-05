"""Threshold-determination schematic for accumulation (+) and release (-).

Run from any directory: python draw/plot_threshold_determination.py
Outputs: plot/threshold_determination/{PNG, PDF, SVG, TIFF, CSV, JSON, README}.

The logistic parameters below are illustrative, NOT fitted observations.
The thresholds follow the manuscript: maximum geometric curvature on the
lower-probability (right-of-inflection) branch, in the original alpha units.
No measured data or existing analysis scripts are changed or executed.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "plot" / "threshold_determination"
# Keep matplotlib's writable font cache inside the requested workspace.
os.environ["MPLCONFIGDIR"] = str(OUTPUT / ".mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Figure contract: a single conceptual panel demonstrates independent
# directional threshold selection; not an empirical comparison of directions.
# Blue/orange and solid/dashed provide redundant, color-safe encodings.
# Edit these parameters to adjust the schematic, not to report fitted results.
CURVES = (
    {"sign": "+", "name": "Storage accumulation", "midpoint": 3.5,
     "slope": 1.9, "floor": 0.025, "color": "#0072B2", "style": "-"},
    {"sign": "-", "name": "Storage release", "midpoint": 1.8,
     "slope": 2.5, "floor": 0.025, "color": "#D55E00", "style": "--"},
)
ALPHA_MAX = 6.6
GRID_SIZE = 40001


def evaluate(alpha, spec):
    """Return decreasing logistic probability and analytic curvature."""
    s = 1.0 / (1.0 + np.exp(spec["slope"] * (alpha - spec["midpoint"])))
    amplitude = 1.0 - spec["floor"]
    probability = spec["floor"] + amplitude * s
    first = -amplitude * spec["slope"] * s * (1.0 - s)
    second = amplitude * spec["slope"]**2 * s * (1.0 - s) * (1.0 - 2.0*s)
    curvature = np.abs(second) / (1.0 + first**2)**1.5
    return probability, curvature


def threshold(spec, grid_size=GRID_SIZE):
    """Search ONLY right of the inflection; never select the upper shoulder."""
    x = np.linspace(spec["midpoint"], ALPHA_MAX, grid_size)
    probability, curvature = evaluate(x, spec)
    j = int(np.argmax(curvature))
    if not 0 < j < len(x) - 1:
        raise ValueError("Threshold is not an interior right-branch maximum")
    return float(x[j]), float(probability[j]), float(curvature[j])


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 12, "axes.labelsize": 14, "axes.titlesize": 14,
        "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 10.5,
        "axes.linewidth": 0.8, "svg.fonttype": "none", "pdf.fonttype": 42,
        "mathtext.fontset": "stix", "savefig.facecolor": "white",
    })
    fig, ax = plt.subplots(figsize=(4.330709, 3.228346))
    fig.subplots_adjust(left=0.19, right=0.97, bottom=0.16, top=0.96)
    alpha = np.linspace(0, ALPHA_MAX, 1200)
    thresholds = []
    table = {"alpha": alpha}
    for spec in CURVES:
        probability, curvature = evaluate(alpha, spec)
        assert np.all(np.diff(probability) < 0), "Curve must decrease"
        assert np.all((probability >= 0) & (probability <= 1))
        xopt, popt, kopt = threshold(spec)
        refined, _, _ = threshold(spec, 2*GRID_SIZE-1)
        assert abs(refined-xopt) < 2*ALPHA_MAX/GRID_SIZE
        assert xopt > max(1, spec["midpoint"])
        sign, color = spec["sign"], spec["color"]
        label = spec["name"] + rf" (${sign}$)"
        ax.plot(alpha, probability, color=color, linestyle=spec["style"],
                linewidth=1.9, label=label)
        ax.plot([xopt, xopt], [0, popt], color=color, linestyle=":", linewidth=1.2)
        ax.plot(xopt, popt, marker="D", color=color, markersize=7,
                markeredgecolor="white", markeredgewidth=0.6, zorder=5)
        thresholds.append({**spec, "alpha_opt": xopt, "probability_at_threshold": popt,
                           "curvature_at_threshold": kopt})
        key = "plus" if sign == "+" else "minus"
        table[f"probability_{key}"] = probability
        table[f"curvature_{key}"] = curvature
    # Place threshold symbols inside the plot, above/right of each diamond.
    for item in thresholds:
        ax.annotate(
            rf"$\alpha_{{\mathrm{{opt}},i}}^{{{item['sign']}}}$",
            xy=(item["alpha_opt"], item["probability_at_threshold"]),
            xytext=(8, 10), textcoords="offset points",
            ha="left", va="bottom", fontsize=18, color=item["color"],
        )
    ax.set_xticks([])
    ax.set_xlim(0, ALPHA_MAX)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xlabel(r"Capacity index, $\alpha$", labelpad=10)
    ax.set_ylabel("Water-level noncompliance probability", labelpad=8, fontsize=11.5, rotation=90, rotation_mode="anchor")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", direction="out", length=3, pad=4)
    ax.legend(loc="upper right", frameon=False, borderaxespad=0.5,
              handlelength=1.2, labelspacing=0.35, fontsize=10.5)
    fig.canvas.draw()
    from audit_panel_alignment import require_matplotlib_panel_alignment
    require_matplotlib_panel_alignment(fig, json_out=str(OUTPUT / "threshold_determination.alignment.json"), strict=True)
    stem = OUTPUT / "threshold_determination"
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".tiff"), dpi=600)
    plt.close(fig)
    with (OUTPUT / "schematic_curve_points.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(table)
        writer.writerows(zip(*table.values()))
    metadata = {"data_status": "Illustrative analytic curves; not observations or fitted results",
                "threshold_rule": "argmax |f''|/(1+f'^2)^(3/2), alpha >= inflection",
                "directions": thresholds, "grid_size": GRID_SIZE}
    (OUTPUT / "schematic_parameters.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (OUTPUT / "README.txt").write_text(
        "Threshold determination schematic\n"
        "Blue solid: storage accumulation (+). Orange dashed: storage release (-).\n"
        "Diamonds and dotted projections mark alpha_opt,i^+ and alpha_opt,i^-.\n"
        "Thresholds are numerically calculated right-branch curvature maxima, not inflections.\n"
        "The two logistic curves are illustrative only, not canal-pool fits. Their ordering is not universal.\n"
        "No numerical alpha ticks are shown to avoid implying estimated threshold values.\n"
        "CSV/JSON retain illustrative parameters and calculations for reproducibility.\n"
        "PDF/SVG are vector outputs; PNG/TIFF are 600 dpi. Figure size: 110 x 82 mm.\n"
        "Run: python draw/plot_threshold_determination.py\n"
        "Only the script's plot/threshold_determination directory is written.\n", encoding="utf-8")
    print(f"Saved figure and supporting files to {OUTPUT}")
    for item in thresholds:
        print(f"Illustrative sigma={item['sign']}: alpha_opt={item['alpha_opt']:.6f}")


if __name__ == "__main__":
    main()




