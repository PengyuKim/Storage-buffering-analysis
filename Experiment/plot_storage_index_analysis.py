from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_ROOT = PROJECT_ROOT / "dataofplot" / "storage_index_analysis"
DEFAULT_INPUT_DIR = ANALYSIS_ROOT / "input"
DEFAULT_ADOPTED_DIR = DEFAULT_INPUT_DIR / "adopted"
DEFAULT_OUTPUT_DIR = ANALYSIS_ROOT

FAILURE_COLUMN = "post_steady_level_out_of_range_flag"
QUANTILE_BIN_COUNT = 20
MIN_RISK_BIN_N = 20
DOUBLE_COLUMN_WIDTH_IN = 7.2047
FIGURE1_HEIGHT_IN = 2.8346
FIGURE2_HEIGHT_IN = 5.9055
FIGURE3_HEIGHT_IN = 4.7244
FIGURE4_HEIGHT_IN = 4.1339
FIGURE5_HEIGHT_IN = 2.9921
FIGURE6_HEIGHT_IN = 3.5433

COLORS = {
    "all": "#222222",
    "drawdown": "#2B6CB0",
    "rise": "#D97706",
    "positive": "#2B6CB0",
    "negative": "#D97706",
    "signal": "#B91C1C",
    "neutral": "#8A94A6",
    "light": "#D8DEE9",
}

REQUIRED_COLUMNS = {
    "case_name",
    "pool_id",
    "pool_length_m",
    "disturbance_direction",
    "pre_disturbance_baseline_level_m",
    "current_downstream_level_m",
    FAILURE_COLUMN,
    "effective_delta_q_m3s",
    "tau_min",
    "Tr_min",
    "regulation_horizon_min",
    "control_response_direction",
    "control_max_response_m",
    "effective_length_m",
    "dynamic_volume_m3",
    "required_regulation_volume_m3",
    "storage_index",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create manuscript-ready storage-index analysis figures."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--adopted-dir", type=Path, default=DEFAULT_ADOPTED_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--target-risk",
        type=float,
        default=0.05,
        help="Target failure probability used for empirical threshold summaries.",
    )
    parser.add_argument(
        "--no-tiff",
        action="store_true",
        help="Skip 600-dpi TIFF export.",
    )
    return parser.parse_args()


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Arial",
                "Helvetica",
                "DejaVu Sans",
            ],
            "font.size": 7.0,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8.0,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "legend.fontsize": 6.5,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def discover_inputs(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    files = sorted(input_dir.rglob("*.csv"))
    files = [path for path in files if "storage_index_results" in path.stem]
    if not files:
        raise FileNotFoundError(
            f"No storage_index_results CSV files found under {input_dir}"
        )
    return files


def read_results(files: Iterable[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    audit_rows: list[dict[str, object]] = []
    for path in files:
        table = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        missing = sorted(REQUIRED_COLUMNS.difference(table.columns))
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
        pool_ids = sorted(
            table.loc[table["pool_id"].notna(), "pool_id"].astype(str).unique()
        )
        if len(pool_ids) != 1:
            raise ValueError(
                f"{path.name} must contain exactly one pool_id; found {pool_ids}"
            )
        source = path.relative_to(path.parents[1]) if len(path.parents) > 1 else path
        table = table.copy()
        table["source_file"] = str(source)
        frames.append(table)
        audit_rows.append(
            {
                "source_file": path.name,
                "pool_id": pool_ids[0],
                "rows": len(table),
                "missing_cells": int(table[list(REQUIRED_COLUMNS)].isna().sum().sum()),
            }
        )

    combined = pd.concat(frames, ignore_index=True, sort=False)
    numeric_columns = [
        FAILURE_COLUMN,
        "pool_length_m",
        "pre_disturbance_baseline_level_m",
        "current_downstream_level_m",
        "effective_delta_q_m3s",
        "tau_min",
        "Tr_min",
        "regulation_horizon_min",
        "control_max_response_m",
        "effective_length_m",
        "dynamic_volume_m3",
        "required_regulation_volume_m3",
        "storage_index",
    ]
    for column in numeric_columns:
        combined[column] = pd.to_numeric(combined[column], errors="coerce")
    invalid = combined[numeric_columns].isna().any(axis=1)
    if invalid.any():
        raise ValueError(
            f"Found {int(invalid.sum())} rows with invalid required numeric values"
        )
    if not combined[FAILURE_COLUMN].isin([0, 1]).all():
        raise ValueError(f"{FAILURE_COLUMN} must contain only 0 and 1")
    if (combined["storage_index"] < 0).any():
        raise ValueError("storage_index cannot be negative")
    if (combined["pool_length_m"] <= 0).any():
        raise ValueError("pool_length_m must be positive")

    duplicate_mask = combined.duplicated(["pool_id", "case_name"], keep=False)
    audit = pd.DataFrame(audit_rows)
    audit["duplicate_pool_case_rows_total"] = int(duplicate_mask.sum())
    return combined, audit


def read_adopted_risk_files(
    adopted_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest_path = adopted_dir / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Adopted-model manifest not found: {manifest_path}")
    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    required_manifest = {"pool_id", "channel_name"}
    missing = required_manifest.difference(manifest.columns)
    if missing:
        raise ValueError("Adopted-model manifest is missing: " + ", ".join(sorted(missing)))

    adopted_frames: list[pd.DataFrame] = []
    point_frames: list[pd.DataFrame] = []
    bin_frames: list[pd.DataFrame] = []
    for row in manifest.itertuples(index=False):
        pool_dir = adopted_dir / str(row.pool_id)
        adopted_path = pool_dir / "adopted.xlsx"
        points_path = pool_dir / "storage_index_risk_curve_points.csv"
        bins_path = pool_dir / "storage_index_risk_bins.csv"
        for path in (adopted_path, points_path, bins_path):
            if not path.is_file():
                raise FileNotFoundError(f"Adopted risk file not found: {path}")

        adopted = pd.read_excel(adopted_path)
        required_adopted = {
            "direction",
            "curve_type",
            "curve_name",
            "threshold",
            "threshold_ci_low",
            "threshold_ci_high",
            "r_squared",
        }
        missing_adopted = required_adopted.difference(adopted.columns)
        if missing_adopted:
            raise ValueError(
                f"{adopted_path.name} is missing: "
                + ", ".join(sorted(missing_adopted))
            )
        adopted = adopted.copy()
        adopted["pool_id"] = str(row.pool_id)
        adopted["channel_name"] = str(row.channel_name)
        adopted_frames.append(adopted)

        points = pd.read_csv(points_path, encoding="utf-8-sig")
        points["pool_id"] = str(row.pool_id)
        points["channel_name"] = str(row.channel_name)
        point_frames.append(points)

        bins = pd.read_csv(bins_path, encoding="utf-8-sig")
        bins["pool_id"] = str(row.pool_id)
        bins["channel_name"] = str(row.channel_name)
        bins["quantile_bin"] = (
            bins.groupby("disturbance_direction", sort=False).cumcount() + 1
        )
        bin_frames.append(bins)

    adopted_all = pd.concat(adopted_frames, ignore_index=True)
    points_all = pd.concat(point_frames, ignore_index=True)
    bins_all = pd.concat(bin_frames, ignore_index=True)
    for column in ("threshold", "threshold_ci_low", "threshold_ci_high", "r_squared"):
        adopted_all[column] = pd.to_numeric(adopted_all[column], errors="coerce")
    if adopted_all[["threshold", "threshold_ci_low", "threshold_ci_high"]].isna().any().any():
        raise ValueError("Adopted alpha_opt table contains invalid threshold values")

    conservative_rows: list[pd.Series] = []
    selected_point_frames: list[pd.DataFrame] = []
    for pool_id, pool_models in adopted_all.groupby("pool_id", sort=True):
        conservative = pool_models.loc[pool_models["threshold"].idxmax()].copy()
        conservative_rows.append(conservative)
        for model in pool_models.itertuples(index=False):
            selected = points_all[
                (points_all["pool_id"] == pool_id)
                & (points_all["direction"] == model.direction)
                & (points_all["curve_type"] == model.curve_type)
            ].copy()
            if selected.empty:
                raise ValueError(
                    f"No curve points found for {pool_id}/{model.direction}/{model.curve_type}"
                )
            selected_point_frames.append(selected)
    conservative_all = pd.DataFrame(conservative_rows).reset_index(drop=True)
    selected_points = pd.concat(selected_point_frames, ignore_index=True)
    return adopted_all, conservative_all, selected_points, bins_all


def add_analysis_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["failure"] = result[FAILURE_COLUMN].astype(int)
    result["abs_delta_q_m3s"] = result["effective_delta_q_m3s"].abs()
    result["effective_length_ratio"] = (
        result["effective_length_m"] / result["pool_length_m"]
    )
    result["effective_length_ratio"] = result["effective_length_ratio"].clip(
        lower=0.0
    )

    def level_bins(values: pd.Series) -> pd.Series:
        low = float(values.min())
        high = float(values.max())
        if not math.isfinite(low) or not math.isfinite(high) or high <= low:
            return pd.Series(0, index=values.index, dtype=int)
        edges = np.linspace(low, high, 6)
        return pd.cut(
            values,
            bins=edges,
            labels=False,
            include_lowest=True,
        ).astype(int)

    result["level_bin"] = result.groupby("pool_id", group_keys=False)[
        "current_downstream_level_m"
    ].apply(level_bins)
    result["response_direction"] = (
        result["control_response_direction"].astype(str).str.strip().str.lower()
    )
    unknown = ~result["response_direction"].isin(["drawdown", "rise"])
    if unknown.any():
        result.loc[unknown, "response_direction"] = (
            result.loc[unknown, "disturbance_direction"]
            .astype(str)
            .str.strip()
            .str.lower()
        )
    return result


def wilson_interval(failures: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    if total <= 0:
        return float("nan"), float("nan")
    p = failures / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total**2))
    half /= denominator
    return max(0.0, center - half), min(1.0, center + half)


def risk_summary(
    df: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    grouped = df.groupby(group_columns, observed=False, dropna=False)
    for keys, group in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        total = len(group)
        failures = int(group["failure"].sum())
        lower, upper = wilson_interval(failures, total)
        row = dict(zip(group_columns, keys))
        row.update(
            {
                "n": total,
                "failures": failures,
                "failure_probability": failures / total if total else np.nan,
                "wilson_lower": lower,
                "wilson_upper": upper,
                "alpha_median": float(group["storage_index"].median()),
                "alpha_q25": float(group["storage_index"].quantile(0.25)),
                "alpha_q75": float(group["storage_index"].quantile(0.75)),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def quantile_risk_summary(
    df: pd.DataFrame,
    group_columns: list[str],
    bin_count: int = QUANTILE_BIN_COUNT,
) -> pd.DataFrame:
    """Reproduce the equal-frequency binning used by risk-analysis fitting."""
    rows: list[dict[str, object]] = []
    for keys, group in df.groupby(group_columns, observed=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        values = group["storage_index"].to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, bin_count + 1)))
        if len(edges) < 2:
            continue
        edges[-1] = np.nextafter(edges[-1], math.inf)
        categorized = pd.cut(
            group["storage_index"],
            bins=edges,
            right=False,
            include_lowest=True,
            labels=False,
        )
        working = group.assign(quantile_bin=categorized)
        for bin_number, (_, bin_group) in enumerate(
            working.groupby("quantile_bin", observed=True, sort=True), start=1
        ):
            total = len(bin_group)
            failures = int(bin_group["failure"].sum())
            lower, upper = wilson_interval(failures, total)
            row = dict(zip(group_columns, keys))
            interval_index = int(bin_group["quantile_bin"].iloc[0])
            row.update(
                {
                    "quantile_bin": bin_number,
                    "bin_left": float(edges[interval_index]),
                    "bin_right": float(edges[interval_index + 1]),
                    "bin_center": float(bin_group["storage_index"].median()),
                    "sample_count": total,
                    "failure_count": failures,
                    "failure_probability": failures / total,
                    "failure_probability_ci_low": lower,
                    "failure_probability_ci_high": upper,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def quantile_summary(
    df: pd.DataFrame,
    group_columns: list[str],
    value_columns: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for keys, group in df.groupby(group_columns, observed=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_columns, keys))
        row["n"] = len(group)
        failures = int(group["failure"].sum())
        lower, upper = wilson_interval(failures, len(group))
        row["failure_probability"] = failures / len(group)
        row["wilson_lower"] = lower
        row["wilson_upper"] = upper
        for column in value_columns:
            row[f"{column}_q25"] = float(group[column].quantile(0.25))
            row[f"{column}_median"] = float(group[column].median())
            row[f"{column}_q75"] = float(group[column].quantile(0.75))
        rows.append(row)
    return pd.DataFrame(rows)


def auc_rank(scores: pd.Series, outcome: pd.Series) -> float:
    valid = scores.notna() & outcome.notna()
    x = scores.loc[valid]
    y = outcome.loc[valid].astype(int)
    n_positive = int((y == 1).sum())
    n_negative = int((y == 0).sum())
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    ranks = x.rank(method="average")
    positive_rank_sum = float(ranks.loc[y == 1].sum())
    return (
        positive_rank_sum - n_positive * (n_positive + 1) / 2.0
    ) / (n_positive * n_negative)


def auc_summary(df: pd.DataFrame) -> pd.DataFrame:
    predictors = {
        "Storage index": -df["storage_index"],
        "Dynamic volume": -df["dynamic_volume_m3"],
        "Disturbance magnitude": df["abs_delta_q_m3s"],
        "Required regulation volume": df["required_regulation_volume_m3"],
        "Response time": df["Tr_min"],
    }
    rows: list[dict[str, object]] = []
    groups = [("All pools", df)] + list(df.groupby("pool_id", sort=True))
    for pool_id, group in groups:
        for name, full_scores in predictors.items():
            scores = full_scores.loc[group.index]
            rows.append(
                {
                    "pool_id": pool_id,
                    "predictor": name,
                    "auc": auc_rank(scores, group["failure"]),
                    "n": len(group),
                    "failure_probability": float(group["failure"].mean()),
                }
            )
    return pd.DataFrame(rows)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.05,
        label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="top",
    )


def short_pool_label(pool_id: str) -> str:
    return str(pool_id).replace("JZZ", "")


def save_figure(fig: plt.Figure, stem: Path, save_tiff: bool) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    if save_tiff:
        fig.savefig(
            stem.with_suffix(".tiff"),
            dpi=600,
            bbox_inches="tight",
            pil_kwargs={"compression": "tiff_lzw"},
        )
    plt.close(fig)


def plot_risk_envelope(
    direction_risk: pd.DataFrame,
    figures_dir: Path,
    save_tiff: bool,
) -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(DOUBLE_COLUMN_WIDTH_IN, FIGURE1_HEIGHT_IN)
    )

    for ax, direction, panel in zip(
        axes, ["positive", "negative"], ["a", "b"]
    ):
        plot = direction_risk[
            direction_risk["disturbance_direction"] == direction
        ].sort_values("quantile_bin")
        x = plot["bin_center"].to_numpy()
        y = plot["failure_probability"].to_numpy()
        lower = plot["failure_probability_ci_low"].to_numpy()
        upper = plot["failure_probability_ci_high"].to_numpy()
        color = COLORS[direction]
        ax.fill_between(x, lower, upper, color=color, alpha=0.16, linewidth=0)
        ax.plot(x, y, color=color, marker="o", ms=3.2, lw=1.35)
        ax.set_ylim(-0.03, 1.03)
        plot_limit = float(plot.iloc[-2]["bin_right"]) if len(plot) > 1 else float(x.max())
        ax.set_xlim(left=0.0, right=plot_limit)
        ax.set_xlabel(r"Storage index, $\alpha_{\mathrm{eff}}$")
        ax.set_ylabel("Failure probability")
        ax.set_title(f"{direction.title()} disturbance")
        panel_label(ax, panel)

    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.19, top=0.86, wspace=0.30)
    save_figure(fig, figures_dir / "figure1_risk_envelopes", save_tiff)


def plot_directional_state(
    level_summary: pd.DataFrame,
    channel_map: dict[str, str],
    figures_dir: Path,
    save_tiff: bool,
) -> None:
    pool_ids = sorted(level_summary["pool_id"].unique())
    n_columns = 3
    n_rows = math.ceil((len(pool_ids) + 1) / n_columns)
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(DOUBLE_COLUMN_WIDTH_IN, FIGURE2_HEIGHT_IN),
    )
    axes_flat = list(np.asarray(axes).flat)
    directions = [
        direction
        for direction in ["drawdown", "rise", "positive", "negative"]
        if direction
        in set(
            level_summary.loc[
                level_summary["response_direction"].notna(), "response_direction"
            ]
        )
    ]
    legend_handles: list[object] = []
    legend_labels: list[str] = []
    for panel_index, pool_id in enumerate(pool_ids):
        ax = axes_flat[panel_index]
        pool = level_summary[level_summary["pool_id"] == pool_id]
        for direction in directions:
            group = pool[pool["response_direction"] == direction].sort_values(
                "current_downstream_level_m_median"
            )
            if group.empty:
                continue
            x = group["current_downstream_level_m_median"].to_numpy()
            color = COLORS.get(direction, COLORS["neutral"])
            label = direction.title()
            ax.fill_between(
                x,
                group["storage_index_q25"].to_numpy(),
                group["storage_index_q75"].to_numpy(),
                color=color,
                alpha=0.14,
                linewidth=0,
            )
            line = ax.plot(
                x,
                group["storage_index_median"].to_numpy(),
                marker="o",
                ms=2.6,
                lw=1.15,
                color=color,
                label=label,
            )[0]
            if label not in legend_labels:
                legend_handles.append(line)
                legend_labels.append(label)
        ax.set_yscale("log")
        ax.set_title(channel_map.get(pool_id, pool_id), fontsize=7.2)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.2f"))
        if panel_index % n_columns == 0:
            ax.set_ylabel(r"Storage index, $\alpha_{\mathrm{eff}}$")
        if panel_index // n_columns == n_rows - 1:
            ax.set_xlabel("Downstream water level (m)")
        ax.text(
            -0.12,
            1.13,
            chr(ord("a") + panel_index),
            transform=ax.transAxes,
            fontsize=8.5,
            fontweight="bold",
            va="top",
        )

    legend_axis = axes_flat[len(pool_ids)]
    legend_axis.axis("off")
    legend_axis.legend(
        legend_handles,
        legend_labels,
        loc="center",
        title="Hydraulic response",
        title_fontsize=7.0,
    )
    for ax in axes_flat[len(pool_ids) + 1 :]:
        ax.axis("off")
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.08, top=0.95, wspace=0.34, hspace=0.50)
    save_figure(fig, figures_dir / "figure2_downstream_level_by_pool", save_tiff)


def plot_response_time(
    tr_summary: pd.DataFrame,
    figures_dir: Path,
    save_tiff: bool,
) -> None:
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(DOUBLE_COLUMN_WIDTH_IN, FIGURE3_HEIGHT_IN),
        sharex=True,
    )
    directions = [
        direction
        for direction in ["drawdown", "rise", "positive", "negative"]
        if direction
        in set(
            tr_summary.loc[
                tr_summary["response_direction"].notna(), "response_direction"
            ]
        )
    ]
    for direction in directions:
        group = tr_summary[tr_summary["response_direction"] == direction].sort_values(
            "Tr_min"
        )
        x = group["Tr_min"].to_numpy()
        color = COLORS.get(direction, COLORS["neutral"])
        label = direction.title()
        panels = [
            (axes[0, 0], "effective_length_ratio", 1.0),
            (axes[0, 1], "storage_index", 1.0),
            (axes[1, 1], "control_max_response_m", 100.0),
        ]
        for ax, variable, scale in panels:
            lower = group[f"{variable}_q25"].to_numpy() * scale
            median = group[f"{variable}_median"].to_numpy() * scale
            upper = group[f"{variable}_q75"].to_numpy() * scale
            ax.fill_between(x, lower, upper, color=color, alpha=0.14, linewidth=0)
            ax.plot(x, median, color=color, marker="o", ms=3.0, lw=1.25, label=label)
        axes[1, 0].fill_between(
            x,
            group["wilson_lower"].to_numpy(),
            group["wilson_upper"].to_numpy(),
            color=color,
            alpha=0.14,
            linewidth=0,
        )
        axes[1, 0].plot(
            x,
            group["failure_probability"].to_numpy(),
            color=color,
            marker="o",
            ms=3.0,
            lw=1.25,
        )

    axes[0, 0].set_ylabel(r"Effective length ratio, $L_{\mathrm{eff}}/L$")
    axes[0, 0].set_title("Hydraulically effective range")
    axes[0, 0].legend(loc="best")
    axes[0, 1].set_ylabel(r"Storage index, $\alpha_{\mathrm{eff}}$")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("Storage capacity")
    axes[1, 0].set_ylabel("Failure probability")
    axes[1, 0].set_ylim(-0.03, 1.03)
    axes[1, 0].set_title("Operational risk")
    axes[1, 1].set_ylabel("Peak control response (cm)")
    axes[1, 1].set_title("Maximum hydraulic response")
    for ax, label in zip(axes.flat, ["a", "b", "c", "d"]):
        ax.set_xlabel(r"Response time, $T_r$ (min)")
        panel_label(ax, label)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.12, top=0.91, wspace=0.29, hspace=0.40)
    save_figure(fig, figures_dir / "figure3_response_time_effects", save_tiff)


def plot_cross_pool(
    adopted: pd.DataFrame,
    conservative: pd.DataFrame,
    selected_points: pd.DataFrame,
    adopted_bins: pd.DataFrame,
    figures_dir: Path,
    save_tiff: bool,
) -> None:
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(DOUBLE_COLUMN_WIDTH_IN, FIGURE4_HEIGHT_IN),
        gridspec_kw={"width_ratios": [1.18, 1.35, 1.20]},
    )
    ax = axes[0]
    pool_ids = sorted(adopted["pool_id"].unique())
    palette = plt.get_cmap("tab20")
    curve_plot_limit = 1.35 * max(
        float(conservative["threshold"].max()),
        float(conservative["threshold_ci_high"].max()),
    )
    legend_handles: list[object] = []
    legend_labels: list[str] = []
    for index, pool_id in enumerate(pool_ids):
        standard = conservative.loc[conservative["pool_id"] == pool_id].iloc[0]
        group = selected_points[
            (selected_points["pool_id"] == pool_id)
            & (selected_points["direction"] == standard["direction"])
            & (selected_points["curve_type"] == standard["curve_type"])
        ].sort_values("alpha")
        group = group[group["alpha"] <= curve_plot_limit]
        color = palette(index / max(1, len(pool_ids) - 1))
        line = ax.plot(
            group["alpha"],
            group["fitted_probability"],
            color=color,
            lw=1.0,
        )[0]
        threshold_index = (group["alpha"] - standard["threshold"]).abs().idxmin()
        threshold_point = group.loc[threshold_index]
        ax.scatter(
            threshold_point["alpha"],
            threshold_point["fitted_probability"],
            color=color,
            s=10,
            zorder=3,
        )
        legend_handles.append(line)
        legend_labels.append(str(standard["channel_name"]))
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(left=0.0, right=curve_plot_limit)
    ax.set_xlabel(r"Storage index, $\alpha_{\mathrm{eff}}$")
    ax.set_ylabel("Failure probability")
    ax.set_title(r"Adopted risk curves and $\alpha_{\mathrm{opt}}$")
    ax.legend(
        legend_handles,
        legend_labels,
        loc="upper right",
        fontsize=4.8,
        ncol=2,
        columnspacing=0.7,
        handlelength=1.2,
    )
    panel_label(ax, "a")

    selected_bin_frames: list[pd.DataFrame] = []
    for _, standard in conservative.iterrows():
        selected_bin_frames.append(
            adopted_bins[
                (adopted_bins["pool_id"] == standard["pool_id"])
                & (
                    adopted_bins["disturbance_direction"]
                    == standard["direction"]
                )
            ]
        )
    selected_bins = pd.concat(selected_bin_frames, ignore_index=True)
    matrix = selected_bins.pivot(
        index="pool_id", columns="quantile_bin", values="failure_probability"
    ).reindex(index=pool_ids, columns=range(1, QUANTILE_BIN_COUNT + 1))
    ax = axes[1]
    image = ax.imshow(matrix.to_numpy(), aspect="auto", vmin=0.0, vmax=1.0, cmap="magma_r")
    tick_bins = [1, 5, 10, 15, 20]
    ax.set_xticks([value - 1 for value in tick_bins])
    ax.set_xticklabels(tick_bins)
    ax.set_yticks(np.arange(len(pool_ids)))
    name_map = adopted.drop_duplicates("pool_id").set_index("pool_id")["channel_name"]
    ax.set_yticklabels([name_map.get(pool_id, pool_id) for pool_id in pool_ids], fontsize=5.2)
    ax.set_xlabel(r"Quantile bin of $\alpha_{\mathrm{eff}}$ (low to high)")
    ax.set_ylabel("Canal pool")
    ax.set_title("Adopted-direction risk bins")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    colorbar.ax.set_title(r"$P_{\mathrm{fail}}$", fontsize=6.5, pad=3)
    panel_label(ax, "b")

    ax = axes[2]
    plot = adopted.copy()
    plot["direction"] = plot["direction"].astype(str).str.lower()
    y_base = {pool_id: index for index, pool_id in enumerate(pool_ids)}
    for direction, offset in [("positive", -0.14), ("negative", 0.14)]:
        group = plot[plot["direction"] == direction].sort_values("pool_id")
        y = np.array([y_base[pool_id] + offset for pool_id in group["pool_id"]])
        values = group["threshold"].to_numpy()
        errors = np.vstack(
            [
                values - group["threshold_ci_low"].to_numpy(),
                group["threshold_ci_high"].to_numpy() - values,
            ]
        )
        ax.errorbar(
            values,
            y,
            xerr=errors,
            fmt="o",
            ms=3.3,
            lw=0.8,
            capsize=1.6,
            color=COLORS[direction],
            label=direction.title(),
        )
    standard_y = np.array([y_base[pool_id] for pool_id in conservative["pool_id"]])
    ax.scatter(
        conservative["threshold"],
        standard_y,
        color="#222222",
        marker="D",
        s=16,
        zorder=4,
        label=r"Standard: max directional $\alpha_{\mathrm{opt}}$",
    )
    y = np.arange(len(pool_ids))
    ax.set_yticks(y)
    ax.set_yticklabels([name_map.get(pool_id, pool_id) for pool_id in pool_ids], fontsize=5.2)
    ax.set_xlabel(r"Optimal threshold, $\alpha_{\mathrm{opt}}$")
    ax.set_title(r"Adopted $\alpha_{\mathrm{opt}}$ by direction")
    ax.invert_yaxis()
    ax.legend(loc="lower right", fontsize=5.0)
    panel_label(ax, "c")

    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.19, top=0.88, wspace=0.52)
    save_figure(fig, figures_dir / "figure4_cross_pool_consistency", save_tiff)


def plot_indicator_comparison(
    df: pd.DataFrame,
    figures_dir: Path,
    save_tiff: bool,
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(4.25, FIGURE5_HEIGHT_IN))
    positive = (df["dynamic_volume_m3"] > 0) & (df["required_regulation_volume_m3"] > 0)
    x = np.log10(df.loc[positive, "required_regulation_volume_m3"].to_numpy())
    y = np.log10(df.loc[positive, "dynamic_volume_m3"].to_numpy())
    failure = df.loc[positive, "failure"].to_numpy()
    x_edges = np.linspace(np.nanpercentile(x, 0.5), np.nanpercentile(x, 99.5), 36)
    y_edges = np.linspace(np.nanpercentile(y, 0.5), np.nanpercentile(y, 99.5), 36)
    counts, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    failed, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges], weights=failure)
    probability = np.divide(
        failed,
        counts,
        out=np.full_like(failed, np.nan, dtype=float),
        where=counts >= 5,
    )
    mesh = ax.pcolormesh(
        10**x_edges,
        10**y_edges,
        probability.T,
        vmin=0.0,
        vmax=1.0,
        cmap="magma_r",
        shading="auto",
    )
    line_x = np.geomspace(10 ** x_edges[0], 10 ** x_edges[-1], 200)
    for alpha, color in [(1.0, "#333333"), (5.0, "#35618F"), (8.0, "#9B1C31")]:
        ax.plot(line_x, alpha * line_x, color=color, lw=0.9, ls="--", label=fr"$\alpha={alpha:g}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10 ** x_edges[0], 10 ** x_edges[-1])
    ax.set_ylim(10 ** y_edges[0], 10 ** y_edges[-1])
    ax.set_xlabel(r"Required regulation volume (m$^3$)")
    ax.set_ylabel(r"Available dynamic volume (m$^3$)")
    ax.set_title("Failure map in volume-ratio space")
    ax.legend(loc="lower right")
    colorbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03)
    colorbar.set_label("Failure probability")
    fig.subplots_adjust(left=0.15, right=0.92, bottom=0.20, top=0.88)
    save_figure(fig, figures_dir / "figure5_volume_ratio_risk_map", save_tiff)


def plot_adopted_directional_curves(
    adopted: pd.DataFrame,
    selected_points: pd.DataFrame,
    figures_dir: Path,
    save_tiff: bool,
) -> None:
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(DOUBLE_COLUMN_WIDTH_IN, FIGURE6_HEIGHT_IN),
        sharey=True,
    )
    adopted_plot = adopted.copy()
    adopted_plot["direction"] = (
        adopted_plot["direction"].astype(str).str.strip().str.lower()
    )
    points_plot = selected_points.copy()
    points_plot["direction"] = (
        points_plot["direction"].astype(str).str.strip().str.lower()
    )
    pool_ids = sorted(adopted_plot["pool_id"].unique())
    palette = plt.get_cmap("tab20")
    colors = {
        pool_id: palette(index / max(1, len(pool_ids) - 1))
        for index, pool_id in enumerate(pool_ids)
    }
    name_map = (
        adopted_plot.drop_duplicates("pool_id")
        .set_index("pool_id")["channel_name"]
        .to_dict()
    )
    legend_handles: list[object] = []
    legend_labels: list[str] = []

    for ax, direction, panel in zip(
        axes,
        ("positive", "negative"),
        ("a", "b"),
    ):
        direction_models = adopted_plot.loc[
            adopted_plot["direction"].eq(direction)
        ].sort_values("pool_id")
        if direction_models.empty:
            ax.text(
                0.5,
                0.5,
                f"No adopted {direction} model",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )
            ax.set_xlim(0.0, 1.0)
        else:
            curve_plot_limit = 1.35 * max(
                float(direction_models["threshold"].max()),
                float(direction_models["threshold_ci_high"].max()),
            )
            for model_index, model in enumerate(
                direction_models.itertuples(index=False)
            ):
                group = points_plot[
                    (points_plot["pool_id"] == model.pool_id)
                    & (points_plot["direction"] == direction)
                    & (points_plot["curve_type"] == model.curve_type)
                ].sort_values("alpha")
                if group.empty:
                    raise ValueError(
                        "No adopted curve points found for "
                        f"{model.pool_id}/{direction}/{model.curve_type}"
                    )
                visible = group[group["alpha"] <= curve_plot_limit]
                if visible.empty:
                    visible = group
                color = colors[model.pool_id]
                line = ax.plot(
                    visible["alpha"],
                    visible["fitted_probability"],
                    color=color,
                    lw=1.05,
                )[0]
                threshold_probability = float(
                    np.interp(
                        float(model.threshold),
                        group["alpha"].to_numpy(dtype=float),
                        group["fitted_probability"].to_numpy(dtype=float),
                    )
                )
                ax.scatter(
                    float(model.threshold),
                    threshold_probability,
                    color=color,
                    edgecolor="white",
                    linewidth=0.35,
                    s=16,
                    zorder=3,
                )
                vertical_offsets = (7, -8, 12, -13)
                ax.annotate(
                    f"{threshold_probability:.2f}",
                    (float(model.threshold), threshold_probability),
                    xytext=(3, vertical_offsets[model_index % 4]),
                    textcoords="offset points",
                    color=color,
                    fontsize=4.8,
                    ha="left",
                    va="center",
                    annotation_clip=True,
                )
                if direction == "positive":
                    legend_handles.append(line)
                    legend_labels.append(
                        str(name_map.get(model.pool_id, model.pool_id))
                    )
            ax.set_xlim(left=0.0, right=curve_plot_limit)

        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel(r"Storage index, $\alpha_{\mathrm{eff}}$")
        ax.set_title(f"{direction.title()} disturbance")
        panel_label(ax, panel)

    axes[0].set_ylabel("Failure probability")
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=5,
        fontsize=5.3,
        columnspacing=0.8,
        handlelength=1.4,
    )
    fig.text(
        0.5,
        0.875,
        r"Dots and labels show $P_{\mathrm{fail}}(\alpha_{\mathrm{opt}})$ at the adopted right curvature peak",
        ha="center",
        va="center",
        fontsize=6.0,
    )
    fig.subplots_adjust(
        left=0.085,
        right=0.985,
        bottom=0.16,
        top=0.79,
        wspace=0.20,
    )
    save_figure(
        fig,
        figures_dir / "figure6_adopted_directional_risk_curves",
        save_tiff,
    )


def write_summary(
    path: Path,
    df: pd.DataFrame,
    audit: pd.DataFrame,
    adopted: pd.DataFrame,
    conservative: pd.DataFrame,
) -> None:
    lines = [
        "# Storage-index figure analysis summary",
        "",
        f"- Input files: {len(audit)}",
        f"- Pools: {df['pool_id'].nunique()}",
        f"- Total successful simulations: {len(df):,}",
        f"- Overall failure probability: {df['failure'].mean():.4f}",
        f"- Storage-index range: {df['storage_index'].min():.4g} to {df['storage_index'].max():.4g}",
        f"- Tr levels (min): {', '.join(f'{value:g}' for value in sorted(df['Tr_min'].unique()))}",
        "",
        "## Analysis definitions",
        "",
        f"- Figure 1 uses {QUANTILE_BIN_COUNT} equal-frequency bins separately for positive and negative disturbances.",
        "- Figure 1 uncertainty bands are 95% Wilson intervals for binned failure probability.",
        "- Figure 4 uses each pool's adopted fitted curve and adopted alpha_opt file without refitting.",
        "- The conservative pool standard is the larger of the two directional adopted alpha_opt values.",
        "- Figure 2 uses current_downstream_level_m and labels panels with canal-pool names.",
        "- Figure 5 contains only the volume-ratio failure map.",
        "",
        "## Adopted directional alpha_opt",
        "",
    ]
    for pool_id, group in adopted.groupby("pool_id", sort=True):
        name = str(group["channel_name"].iloc[0])
        values = ", ".join(
            f"{row.direction}={row.threshold:.4g} ({row.curve_name})"
            for row in group.sort_values("direction").itertuples(index=False)
        )
        standard = conservative.loc[conservative["pool_id"] == pool_id].iloc[0]
        lines.append(
            f"- {name} ({pool_id}): {values}; standard={standard['threshold']:.4g}."
        )
    lines.extend(
        [
            "",
            "## Interpretation boundaries",
            "",
            "- LHS associations support population-level patterns but do not replace matched one-factor hydraulic experiments for causal claims.",
            "- Hydrodynamic failures absent from successful-result CSV files must be analyzed separately from the operational failure flag.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    configure_style()
    files = discover_inputs(args.input_dir)
    raw, audit = read_results(files)
    df = add_analysis_columns(raw)
    adopted, conservative, selected_points, adopted_bins = read_adopted_risk_files(
        args.adopted_dir
    )
    result_pools = set(df["pool_id"].unique())
    adopted_pools = set(adopted["pool_id"].unique())
    if result_pools != adopted_pools:
        raise ValueError(
            "Result and adopted-model pool sets differ: "
            f"results_only={sorted(result_pools - adopted_pools)}, "
            f"adopted_only={sorted(adopted_pools - result_pools)}"
        )
    channel_map = (
        adopted.drop_duplicates("pool_id").set_index("pool_id")["channel_name"].to_dict()
    )

    figures_dir = args.output_dir / "figures"
    tables_dir = args.output_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    direction_risk = quantile_risk_summary(df, ["disturbance_direction"])
    level_summary = quantile_summary(
        df,
        ["pool_id", "response_direction", "level_bin"],
        ["current_downstream_level_m", "storage_index", "dynamic_volume_m3"],
    )
    tr_summary = quantile_summary(
        df,
        ["response_direction", "Tr_min"],
        [
            "effective_length_ratio",
            "storage_index",
            "control_max_response_m",
        ],
    )
    audit.to_csv(tables_dir / "input_audit.csv", index=False, encoding="utf-8-sig")
    df.to_csv(tables_dir / "combined_results.csv", index=False, encoding="utf-8-sig")
    direction_risk.to_csv(
        tables_dir / "risk_bins_by_direction.csv", index=False, encoding="utf-8-sig"
    )
    level_summary.to_csv(
        tables_dir / "directional_downstream_level_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    tr_summary.to_csv(
        tables_dir / "response_time_summary.csv", index=False, encoding="utf-8-sig"
    )
    adopted.to_csv(
        tables_dir / "adopted_alpha_opt_by_direction.csv", index=False, encoding="utf-8-sig"
    )
    conservative.to_csv(
        tables_dir / "adopted_conservative_alpha_opt.csv", index=False, encoding="utf-8-sig"
    )
    adopted_bins.to_csv(
        tables_dir / "adopted_risk_bins.csv", index=False, encoding="utf-8-sig"
    )

    plot_risk_envelope(direction_risk, figures_dir, not args.no_tiff)
    plot_directional_state(level_summary, channel_map, figures_dir, not args.no_tiff)
    plot_response_time(tr_summary, figures_dir, not args.no_tiff)
    plot_cross_pool(
        adopted,
        conservative,
        selected_points,
        adopted_bins,
        figures_dir,
        not args.no_tiff,
    )
    plot_indicator_comparison(df, figures_dir, not args.no_tiff)
    plot_adopted_directional_curves(
        adopted,
        selected_points,
        figures_dir,
        not args.no_tiff,
    )
    write_summary(
        args.output_dir / "analysis_summary.md",
        df,
        audit,
        adopted,
        conservative,
    )

    print(f"Input files: {len(files)}")
    print(f"Pools: {df['pool_id'].nunique()}")
    print(f"Rows: {len(df)}")
    print(f"Figures: {figures_dir}")
    print(f"Tables: {tables_dir}")


if __name__ == "__main__":
    main()
