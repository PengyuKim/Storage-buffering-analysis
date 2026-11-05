from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from audit_panel_alignment import require_matplotlib_panel_alignment


# Tested with the current environment: Python 3, matplotlib 3.9,
# pandas 2.2, NumPy 2.2, and openpyxl 3.1.
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 8,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 8.2,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


# Upstream-to-downstream order in the supplied data.
POOL_ORDER = [
    ("滹沱河-磁河", "P1", "Gate 1–Gate 2"),
    ("磁河-沙河北", "P2", "Gate 2–Gate 3"),
    ("沙河北-莫道沟", "P3", "Gate 3–Gate 4"),
    ("莫道沟-唐河", "P4", "Gate 4–Gate 5"),
    ("唐河-放水河", "P5", "Gate 5–Gate 6"),
    ("放水河-蒲阳河", "P6", "Gate 6–Gate 7"),
    ("蒲阳河-岗头", "P7", "Gate 7–Gate 8"),
    ("岗头-西黑山", "P8", "Gate 8–Gate 9"),
    ("西黑山-瀑河", "P9", "Gate 9–Gate 10"),
    ("瀑河-北易水", "P10", "Gate 10–Gate 11"),
    ("北易水-坟庄河", "P11", "Gate 11–Gate 12"),
]


# Negative disturbance produces water-level rise (storage accumulation),
# whereas positive disturbance produces drawdown (storage release).
STYLE = {
    "negative": {
        "label": r"Storage accumulation ($\sigma=+$)",
        "color": "#0072B2",
        "marker": "o",
        "linestyle": "-",
    },
    "positive": {
        "label": r"Storage release ($\sigma=-$)",
        "color": "#D55E00",
        "marker": "^",
        "linestyle": "--",
    },
}


def clean_pool_name(name: str) -> str:
    """Remove parenthetical fitting notes from a pool-directory name."""
    return re.sub(r"（.*?）", "", name).strip()


def load_records(input_root: Path) -> list[dict]:
    """Load adopted curves, curve points, and binned probabilities."""
    result_dirs: dict[str, Path] = {}
    for workbook in input_root.rglob("采用.xlsx"):
        result_dirs[clean_pool_name(workbook.parent.parent.name)] = workbook.parent

    records: list[dict] = []
    missing: list[str] = []

    for pool_name, pool_label, pool_code in POOL_ORDER:
        result_dir = result_dirs.get(pool_name)
        if result_dir is None:
            missing.append(pool_name)
            continue

        adopted = pd.read_excel(result_dir / "采用.xlsx", engine="openpyxl")
        bins = pd.read_csv(result_dir / "storage_index_risk_bins.csv")
        curve_points = pd.read_csv(result_dir / "storage_index_risk_curve_points.csv")

        directions = {}
        for direction in ("negative", "positive"):
            selected = adopted.loc[adopted["direction"] == direction]
            if len(selected) != 1:
                raise ValueError(
                    f"{pool_name}: expected one adopted {direction} curve, "
                    f"but found {len(selected)}."
                )
            selected = selected.iloc[0]

            curve = curve_points.loc[
                (curve_points["direction"] == direction)
                & (curve_points["curve_type"] == selected["curve_type"])
            ].sort_values("alpha")
            binned = bins.loc[
                bins["disturbance_direction"] == direction
            ].sort_values("bin_center")

            if curve.empty or binned.empty:
                raise ValueError(f"{pool_name}: missing {direction} plotting data.")

            directions[direction] = {
                "curve": curve,
                "bins": binned,
                "threshold": float(selected["classification_threshold"]),
            }

        records.append(
            {
                "pool_label": pool_label,
                "pool_code": pool_code,
                "directions": directions,
            }
        )

    if missing:
        raise FileNotFoundError(
            "Missing adopted fitting results for: " + ", ".join(missing)
        )
    return records


def plot_summary(records: list[dict], output_dir: Path, show: bool = False) -> None:
    """Draw the canal-pool small-multiple summary (former panel a only)."""
    fig = plt.figure(figsize=(6.5, 5.5), constrained_layout=False)
    grid = fig.add_gridspec(
        4,
        3,
        left=0.09,
        right=0.985,
        bottom=0.09,
        top=0.98,
        wspace=0.24,
        hspace=0.32,
    )
    fig.supylabel(
        "Water-level noncompliance probability",
        x=0.015,
        fontsize=8.5,
    )

    for index, record in enumerate(records):
        row, column = divmod(index, 3)
        ax = fig.add_subplot(grid[row, column])
        max_threshold = max(
            record["directions"]["negative"]["threshold"],
            record["directions"]["positive"]["threshold"],
        )
        lower_threshold_direction = min(
            ("negative", "positive"),
            key=lambda direction: record["directions"][direction]["threshold"],
        )

        # A common rule is applied to every pool to emphasize the transition
        # region without allowing long near-zero tails to compress the curves.
        x_max = 2.0 * max_threshold

        for direction in ("negative", "positive"):
            style = STYLE[direction]
            data = record["directions"][direction]
            binned = data["bins"]
            displayed = binned.loc[binned["bin_center"] <= x_max]

            y_error = np.vstack(
                [
                    displayed["failure_probability"]
                    - displayed["failure_probability_ci_low"],
                    displayed["failure_probability_ci_high"]
                    - displayed["failure_probability"],
                ]
            )
            ax.errorbar(
                displayed["bin_center"],
                displayed["failure_probability"],
                yerr=y_error,
                fmt=style["marker"],
                ms=2.8,
                mfc="white",
                mec=style["color"],
                mew=0.7,
                ecolor=style["color"],
                elinewidth=0.55,
                capsize=1.3,
                alpha=0.9,
                zorder=3,
            )

            curve = data["curve"]
            curve = curve.loc[curve["alpha"] <= x_max]
            ax.plot(
                curve["alpha"],
                curve["fitted_probability"],
                color=style["color"],
                lw=1.25,
                ls=style["linestyle"],
                zorder=2,
            )
            threshold_probability = np.interp(
                data["threshold"],
                curve["alpha"],
                curve["fitted_probability"],
            )
            ax.axvline(
                data["threshold"],
                color=style["color"],
                lw=0.8,
                ls=":",
                alpha=0.85,
                zorder=1,
            )
            ax.plot(
                data["threshold"],
                threshold_probability,
                marker="D",
                ms=4.4,
                mfc=style["color"],
                mec="white",
                mew=0.5,
                linestyle="none",
                zorder=5,
            )
            label_on_left = direction == lower_threshold_direction
            ax.annotate(
                f"{data['threshold']:.2f}",
                xy=(data["threshold"], 0.98),
                xycoords=("data", "axes fraction"),
                xytext=(-3, -2) if label_on_left else (3, -2),
                textcoords="offset points",
                ha="right" if label_on_left else "left",
                va="top",
                color=style["color"],
                fontsize=7.2,
                fontweight="semibold",
                annotation_clip=True,
                zorder=6,
            )

        ax.set_xlim(0, x_max)
        ax.set_ylim(-0.035, 1.035)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.tick_params(direction="in", length=2.5, width=0.6, pad=1.5)
        ax.set_title(
            f"Canal-pool {index + 1}",
            pad=2.5,
            fontweight="bold",
        )

        if column != 0:
            ax.tick_params(labelleft=False)
        if row == 3:
            ax.set_xlabel(r"Capacity index, $\alpha$")

    legend_ax = fig.add_subplot(grid[3, 2])
    legend_ax.axis("off")
    handles = [
        Line2D(
            [0],
            [0],
            color=STYLE[direction]["color"],
            ls=STYLE[direction]["linestyle"],
            marker=STYLE[direction]["marker"],
            markerfacecolor="white",
            markeredgecolor=STYLE[direction]["color"],
            lw=1.25,
            ms=4,
            label=STYLE[direction]["label"],
        )
        for direction in ("negative", "positive")
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            color="#4D4D4D",
            ls=":",
            marker="D",
            markerfacecolor="#4D4D4D",
            markeredgecolor="white",
            markeredgewidth=0.5,
            lw=0.8,
            ms=4.4,
            label=r"Maximum-curvature point ($\alpha_{\mathrm{opt}}$)",
        )
    )
    legend_ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(-0.22, 1.0),
        borderaxespad=0,
        handlelength=2.4,
    )


    output_dir.mkdir(parents=True, exist_ok=True)
    output_base = output_dir / "storage_index_noncompliance_curves"
    require_matplotlib_panel_alignment(
        fig,
        json_out=output_base.with_suffix(".alignment.json"),
        overlay_svg=output_base.with_suffix(".alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=False,
        strict=True,
        exclude_axes=[legend_ax],
    )
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".png"), dpi=400, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")

    if show:
        plt.show()
    plt.close(fig)


def parse_arguments() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    parser = argparse.ArgumentParser(
        description="Plot adopted capacity-index/noncompliance curves for all canal pools."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=project_root / "dataofplot" / "figdata",
        help="Folder containing the canal-pool fitting-result directories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "plot",
        help="Directory for SVG, PDF, PNG, and TIFF outputs.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open a Matplotlib preview window after saving the figure.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    records = load_records(args.input_root.resolve())
    plot_summary(records, args.output_dir.resolve(), show=args.show)
    print(f"Rendered {len(records)} canal pools to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
