"""Plot filtered downstream-control-section water levels for S1--S3.

The script reads only the staged data under ``dataofplot/waterleveldata``.
For every controller and scenario, it discards the 12-h warm-up period and
plots the following 24 h ([00:00, 24:00), represented by 288 five-minute samples).  One publication figure
is produced per scenario, with 12 canal-pool panels and four controller
trajectories in every panel.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "dataofplot" / "waterleveldata"
OUTPUT_DIR = PROJECT_ROOT / "plot" / "water_level_control_comparison"

# Plot order also controls the legend order.  The proposed method is drawn
# last so that it remains visible where trajectories overlap.
METHODS = OrderedDict(
    [
        ("C-MPC", "对照组-集中式控制"),
        ("MD-DMPC", "对照组-分布式控制"),
        ("LB-DMPC", "对照组-2子系统分布式控制"),
        ("SB-DMPC", "改进版ADMM结果"),
    ]
)

STYLE = {
    "C-MPC": {"color": "#202020", "linestyle": ":", "linewidth": 1.15, "zorder": 2},
    "MD-DMPC": {"color": "#D55E00", "linestyle": "--", "linewidth": 1.25, "zorder": 3},
    "LB-DMPC": {"color": "#009E73", "linestyle": "-.", "linewidth": 1.25, "zorder": 3.5},
    "SB-DMPC": {"color": "#0072B2", "linestyle": "-", "linewidth": 1.45, "zorder": 4},
}

# The 12 canal-pools extend from JZZ49--JZZ50 to JZZ60--the downstream`n# boundary. Their downstream control-section levels are Zup at JZZ50--JZZ60`n# (columns 8, 11, ..., 38) and the downstream-boundary level (column 41).
POOL_COLUMNS = tuple(range(8, 39, 3)) + (41,)
N_POOLS = 12
TARGET_LEVELS = {
    1: (74.079, 72.848, 71.863, 70.891, 69.980, 69.147,
        66.453, 65.750, 64.176, 62.937, 62.047, 60.304),
    2: (74.285, 72.993, 71.797, 70.870, 69.660, 68.407,
        66.421, 65.220, 64.247, 63.050, 62.089, 60.286),
    3: (74.062, 72.589, 71.397, 70.814, 69.760, 68.999,
        66.329, 65.590, 64.248, 62.968, 61.908, 60.274),
}


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.labelsize": 9.0,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }
)


def filtered_file(method_folder: str, scenario: int) -> Path:
    """Return the unique staged filtered-water-level file."""
    scenario_root = DATA_ROOT / method_folder / f"测试工况{scenario}"
    # Prefer this controller's filtered result over raw or comparison copies.
    source = scenario_root / "结果" / "dynamic_gate_result(COM)_filtered_steady.csv"
    if source.is_file():
        return source
    candidates = sorted(scenario_root.rglob("dynamic_gate_result(COM).csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No filtered water-level file found for {method_folder}, S{scenario}: "
            f"{scenario_root}"
        )

    # Prefer the controller's own result directory.  Comparison folders can
    # contain duplicate copies assembled for earlier pairwise analyses.
    preferred = [path for path in candidates if path.parent.name == "结果"]
    return preferred[0] if preferred else candidates[0]


def load_filtered_water_levels(path: Path) -> pd.DataFrame:
    """Read the two-row-header CSV and retain the next-day 24-h window."""
    raw = pd.read_csv(path, encoding="gb18030", header=None, skiprows=2)
    if raw.shape[1] <= max(POOL_COLUMNS):
        raise ValueError(f"Expected at least 42 columns in {path}, found {raw.shape[1]}.")

    timestamps = pd.to_datetime(raw.iloc[:, 0], errors="coerce")
    valid = timestamps.notna()
    raw = raw.loc[valid].copy()
    timestamps = timestamps.loc[valid]
    if raw.empty:
        raise ValueError(f"No valid timestamps found in {path}.")

    frame = pd.DataFrame({"datetime": timestamps.to_numpy()})
    for pool, column in enumerate(POOL_COLUMNS, start=1):
        frame[f"pool_{pool}"] = pd.to_numeric(raw.iloc[:, column], errors="coerce").to_numpy()

    frame = frame.sort_values("datetime").drop_duplicates("datetime", keep="last")
    if frame.filter(like="pool_").isna().any().any():
        bad = frame.filter(like="pool_").isna().sum()
        raise ValueError(f"Missing water levels in {path}: {bad[bad > 0].to_dict()}")

    # Most files begin at noon and contain a 12-h warm-up period; some
    # prefiltered files already begin at 00:00 and need no additional shift.
    first_time = frame["datetime"].min()
    first_midnight = first_time.normalize()
    start = (
        first_midnight
        if first_time == first_midnight
        else first_midnight + pd.Timedelta(days=1)
    )
    end = start + pd.Timedelta(hours=24)
    # Use a half-open 24-h interval. This yields 288 five-minute samples and
    # avoids giving files that store the following midnight one extra point.
    selected = frame.loc[(frame["datetime"] >= start) & (frame["datetime"] < end)].copy()
    selected["time_h"] = (selected["datetime"] - start).dt.total_seconds() / 3600.0

    if selected.empty or not np.isclose(selected["time_h"].iloc[0], 0.0):
        raise ValueError(f"The next-day 00:00 sample is missing in {path}.")
    expected_last = 24.0 - 5.0 / 60.0
    if not np.isclose(selected["time_h"].iloc[-1], expected_last):
        raise ValueError(f"The next-day 23:55 sample is missing in {path}.")
    if len(selected) != 288:
        raise ValueError(
            f"Expected 288 five-minute samples from 00:00 to 23:55 in {path}, "
            f"found {len(selected)}."
        )

    return selected.reset_index(drop=True)


def collect_scenario(scenario: int) -> dict[str, pd.DataFrame]:
    """Load and validate all four control schemes for one scenario."""
    datasets: dict[str, pd.DataFrame] = {}
    for method, folder in METHODS.items():
        source = filtered_file(folder, scenario)
        data = load_filtered_water_levels(source)
        datasets[method] = data
        print(
            f"S{scenario} {method}: {source} | "
            f"{data['datetime'].iloc[0]} to {data['datetime'].iloc[-1]} | n={len(data)}"
        )

    reference_time = datasets["C-MPC"]["time_h"].to_numpy()
    for method, data in datasets.items():
        if not np.allclose(data["time_h"].to_numpy(), reference_time):
            raise ValueError(f"Time grid mismatch for S{scenario}, {method}.")
    return datasets


def add_y_padding(ax: plt.Axes, values: list[np.ndarray]) -> None:
    """Use a compact but non-degenerate pool-specific vertical range."""
    all_values = np.concatenate(values)
    low = float(np.nanmin(all_values))
    high = float(np.nanmax(all_values))
    span = high - low
    pad = max(0.08 * span, 0.002)
    ax.set_ylim(low - pad, high + pad)


def plot_scenario(scenario: int, datasets: dict[str, pd.DataFrame]) -> None:
    """Draw one 3-by-4 figure for a scenario and export publication files."""
    fig, axes = plt.subplots(3, 4, figsize=(7.35, 4.65), sharex=True)
    axes_flat = axes.ravel()

    handles = []
    for pool_index, ax in enumerate(axes_flat, start=1):
        pool_values: list[np.ndarray] = []
        target_level = TARGET_LEVELS[scenario][pool_index - 1]
        for method in METHODS:
            data = datasets[method]
            water_level = data[f"pool_{pool_index}"].to_numpy(dtype=float)
            pool_values.append(water_level)
            (line,) = ax.plot(data["time_h"], water_level, label=method, **STYLE[method])
            if pool_index == 1:
                handles.append(line)

        pool_values.append(np.asarray([target_level]))
        add_y_padding(ax, pool_values)
        target_line = ax.axhline(
            target_level,
            color="#7B3294",
            linestyle=(0, (6, 2)),
            linewidth=1.15,
            zorder=1,
        )
        if pool_index == 1:
            handles.append(target_line)
        ax.set_xlim(0.0, 24.0)
        ax.set_xticks([0, 6, 12, 18, 24])
        locator = MaxNLocator(nbins=5, min_n_ticks=4)
        y_lower, y_upper = ax.get_ylim()
        tick_values = locator.tick_values(y_lower, y_upper)
        tick_values = tick_values[(tick_values > y_lower) & (tick_values < y_upper)]
        ax.set_yticks(tick_values)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))

        nearest_tick = int(np.argmin(np.abs(tick_values - target_level)))
        for tick_index, tick in enumerate(ax.yaxis.get_major_ticks()):
            if tick_index == nearest_tick:
                tick.label1.set_visible(False)
        ax.annotate(
            f"{target_level:.3f}",
            xy=(0.0, target_level),
            xycoords=ax.get_yaxis_transform(),
            xytext=(-3, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            color="#7B3294",
            fontsize=7.0,
            fontweight="bold",
            annotation_clip=False,
            zorder=6,
        )
        ax.tick_params(which="both", direction="in", top=False, right=False)
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, alpha=0.65)
        ax.set_axisbelow(True)
        ax.set_title(
            f"Canal-pool {pool_index}",
            pad=2.5,
            fontweight="bold",
        )

    # No panel contains a consistently empty legend-sized region in all three
    # scenarios. Place one shared legend below the panel grid to avoid hiding
    # any water-level trajectory.
    fig.legend(
        handles,
        list(METHODS.keys()) + ["Target water level"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        ncol=5,
        handlelength=3.0,
        columnspacing=1.5,
        handletextpad=0.7,
        borderaxespad=0.0,
        fontsize=8.5,
    )
    fig.supxlabel("Time (h)", x=0.52, y=0.105, fontsize=9.0)
    fig.supylabel("Water level (m)", x=0.018, y=0.53, fontsize=9.0)
    fig.subplots_adjust(left=0.095, right=0.988, bottom=0.180, top=0.960, wspace=0.36, hspace=0.32)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_DIR / f"water_level_comparison_S{scenario}"
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved S{scenario} figure set to {OUTPUT_DIR}")


def main() -> None:
    if len(POOL_COLUMNS) != N_POOLS:
        raise RuntimeError("The canal-pool column mapping is incomplete.")
    for scenario in (1, 2, 3):
        plot_scenario(scenario, collect_scenario(scenario))


if __name__ == "__main__":
    main()
