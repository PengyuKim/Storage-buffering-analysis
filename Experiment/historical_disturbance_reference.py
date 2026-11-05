from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# ========================== Editable settings ==========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_CSV = (
    PROJECT_ROOT
    / "data"
    / "Processing"
    / "Output"
    / "steady_transitions.csv"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "Processing"
    / "HistoricalDisturbanceReference"
)

# This follows the effective disturbance threshold used by
# steady_state_detector.py. Set it to 0 to retain every non-zero change.
MIN_DISTURBANCE_M3S = 0.5
MIN_BASELINE_FLOW_M3S = 1.0
QUANTILE_LEVELS = (0.90, 0.95, 0.975, 0.99)
CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_REPEATS = 2000
RANDOM_SEED = 20260725

# Ten observations are requested in the upper tail. This gives recommended
# sample sizes of 100, 200, 400 and 1000 for the four default quantiles.
RECOMMENDED_UPPER_TAIL_EVENTS = 10

# Flow-stratified results are only produced when a pool-direction sample has
# enough observations to form meaningful low/medium/high groups.
FLOW_STRATA_COUNT = 3
MIN_EVENTS_FOR_STRATIFICATION = 30

# Optional independent validation CSV. If supplied, it must contain:
# canal_id, storage_direction, quantile, failure_flag
DEFAULT_VALIDATION_CSV: Path | None = None
TARGET_FAILURE_PROBABILITY = 0.05
# ======================================================================


EVENT_OUTPUT_NAME = "historical_disturbance_events.csv"
RESULT_OUTPUT_NAME = "disturbance_reference_results.csv"
FIGURE_OUTPUT_NAME = "disturbance_ratio_empirical_cdf.png"
LEGACY_OUTPUT_NAMES = (
    "disturbance_sample_summary.csv",
    "disturbance_ratio_quantiles.csv",
    "disturbance_ratio_diagnostics.csv",
    "disturbance_ratio_stratified_quantiles.csv",
    "quantile_validation_results.csv",
    "selected_reference_quantiles.csv",
    "rejected_disturbance_candidates.csv",
)


SOURCE_COLUMNS = {
    "downstream_outflow": "delta_q_out",
    "diversion": "delta_q_diversion_measured",
}

REQUIRED_COLUMNS = {
    "canal_id",
    "transition_start",
    "transition_end",
    "q_in_before",
    "h_down_before",
    *SOURCE_COLUMNS.values(),
}


@dataclass(frozen=True)
class Settings:
    minimum_disturbance_m3s: float
    minimum_baseline_flow_m3s: float
    bootstrap_repeats: int
    confidence_level: float
    random_seed: int


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {path}")
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="gb18030")


def _validate_settings(settings: Settings) -> None:
    if settings.minimum_disturbance_m3s < 0:
        raise ValueError("minimum_disturbance_m3s cannot be negative")
    if settings.minimum_baseline_flow_m3s <= 0:
        raise ValueError("minimum_baseline_flow_m3s must be positive")
    if settings.bootstrap_repeats < 0:
        raise ValueError("bootstrap_repeats cannot be negative")
    if not 0 < settings.confidence_level < 1:
        raise ValueError("confidence_level must be in (0, 1)")
    if any(not 0 < value < 1 for value in QUANTILE_LEVELS):
        raise ValueError("All quantile levels must be in (0, 1)")


def _load_transitions(path: Path) -> pd.DataFrame:
    table = _read_csv(path)
    missing = sorted(REQUIRED_COLUMNS.difference(table.columns))
    if missing:
        raise ValueError(
            "steady_transitions.csv is missing columns: " + ", ".join(missing)
        )

    result = table.copy()
    numeric_columns = {
        "q_in_before",
        "h_down_before",
        *SOURCE_COLUMNS.values(),
    }
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    result["canal_id"] = result["canal_id"].astype(str).str.strip()
    result["transition_start"] = pd.to_datetime(
        result["transition_start"], errors="coerce"
    )
    result["transition_end"] = pd.to_datetime(
        result["transition_end"], errors="coerce"
    )
    result = result.loc[result["canal_id"].ne("")].copy()
    if result.empty:
        raise ValueError("Input CSV contains no valid canal rows")

    result = result.reset_index(drop=True)
    result["parent_transition_id"] = [
        f"{canal}_{number:04d}"
        for number, canal in enumerate(result["canal_id"], start=1)
    ]
    return result


def _storage_direction(source_delta: float) -> str:
    # Both source variables are outflow terms. A positive change removes more
    # water from the pool, while a negative change increases stored water.
    return "storage_decrease" if source_delta > 0 else "storage_increase"


def _build_event_samples(
    transitions: pd.DataFrame,
    settings: Settings,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    events: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []

    for row in transitions.itertuples(index=False):
        q0 = float(row.q_in_before) if pd.notna(row.q_in_before) else math.nan
        h0 = (
            float(row.h_down_before)
            if pd.notna(row.h_down_before)
            else math.nan
        )
        parent_id = str(row.parent_transition_id)

        for source_name, source_column in SOURCE_COLUMNS.items():
            raw_value = getattr(row, source_column)
            source_delta = (
                float(raw_value) if pd.notna(raw_value) else math.nan
            )
            reason = ""
            if not np.isfinite(source_delta):
                reason = "missing_source_delta"
            elif abs(source_delta) < settings.minimum_disturbance_m3s:
                reason = "below_disturbance_threshold"
            elif not np.isfinite(q0):
                reason = "missing_baseline_flow"
            elif q0 < settings.minimum_baseline_flow_m3s:
                reason = "baseline_flow_too_low"

            common = {
                "parent_transition_id": parent_id,
                "canal_id": row.canal_id,
                "transition_start": row.transition_start,
                "transition_end": row.transition_end,
                "disturbance_source": source_name,
                "source_column": source_column,
                "source_delta_q_m3s": source_delta,
                "baseline_flow_q0_m3s": q0,
                "baseline_downstream_level_m": h0,
                "measurement_method": "before_after_steady_state_endpoint_change",
            }
            if reason:
                rejected.append({**common, "rejection_reason": reason})
                continue

            magnitude = abs(source_delta)
            events.append(
                {
                    **common,
                    "event_id": f"{parent_id}_{source_name}",
                    "storage_direction": _storage_direction(source_delta),
                    "disturbance_magnitude_m3s": magnitude,
                    "relative_disturbance_ratio": magnitude / q0,
                }
            )

    event_columns = [
        "event_id",
        "parent_transition_id",
        "canal_id",
        "transition_start",
        "transition_end",
        "disturbance_source",
        "source_column",
        "source_delta_q_m3s",
        "storage_direction",
        "disturbance_magnitude_m3s",
        "baseline_flow_q0_m3s",
        "baseline_downstream_level_m",
        "relative_disturbance_ratio",
        "measurement_method",
    ]
    rejection_columns = [
        "parent_transition_id",
        "canal_id",
        "transition_start",
        "transition_end",
        "disturbance_source",
        "source_column",
        "source_delta_q_m3s",
        "baseline_flow_q0_m3s",
        "baseline_downstream_level_m",
        "measurement_method",
        "rejection_reason",
    ]
    return (
        pd.DataFrame(events, columns=event_columns),
        pd.DataFrame(rejected, columns=rejection_columns),
    )


def _recommended_sample_count(quantile: float) -> int:
    raw_count = RECOMMENDED_UPPER_TAIL_EVENTS / (1.0 - quantile)
    return math.ceil(raw_count - 1.0e-10)


def _cluster_bootstrap_quantiles(
    group: pd.DataFrame,
    quantiles: tuple[float, ...],
    settings: Settings,
    rng: np.random.Generator,
) -> dict[float, tuple[float, float, int]]:
    if settings.bootstrap_repeats == 0:
        return {value: (math.nan, math.nan, 0) for value in quantiles}

    clusters = {
        parent_id: values["relative_disturbance_ratio"].to_numpy(dtype=float)
        for parent_id, values in group.groupby(
            "parent_transition_id", sort=False
        )
    }
    cluster_ids = np.asarray(list(clusters), dtype=object)
    if len(cluster_ids) < 2:
        return {value: (math.nan, math.nan, 0) for value in quantiles}

    estimates = {value: [] for value in quantiles}
    for _ in range(settings.bootstrap_repeats):
        sampled_ids = rng.choice(cluster_ids, size=len(cluster_ids), replace=True)
        sample = np.concatenate([clusters[item] for item in sampled_ids])
        for value in quantiles:
            estimates[value].append(float(np.quantile(sample, value)))

    alpha = 1.0 - settings.confidence_level
    lower_probability = alpha / 2.0
    upper_probability = 1.0 - alpha / 2.0
    return {
        value: (
            float(np.quantile(estimates[value], lower_probability)),
            float(np.quantile(estimates[value], upper_probability)),
            len(estimates[value]),
        )
        for value in quantiles
    }


def _sample_summary(events: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (canal_id, direction), group in events.groupby(
        ["canal_id", "storage_direction"], sort=True
    ):
        source_counts = group["disturbance_source"].value_counts()
        rows.append(
            {
                "canal_id": canal_id,
                "storage_direction": direction,
                "event_count": len(group),
                "independent_parent_transition_count": group[
                    "parent_transition_id"
                ].nunique(),
                "downstream_outflow_event_count": int(
                    source_counts.get("downstream_outflow", 0)
                ),
                "diversion_event_count": int(
                    source_counts.get("diversion", 0)
                ),
                "q0_min_m3s": group["baseline_flow_q0_m3s"].min(),
                "q0_median_m3s": group["baseline_flow_q0_m3s"].median(),
                "q0_max_m3s": group["baseline_flow_q0_m3s"].max(),
                "ratio_min": group["relative_disturbance_ratio"].min(),
                "ratio_median": group["relative_disturbance_ratio"].median(),
                "ratio_max": group["relative_disturbance_ratio"].max(),
            }
        )
    return pd.DataFrame(rows)


def _quantile_table(
    events: pd.DataFrame,
    settings: Settings,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(settings.random_seed)
    for (canal_id, direction), group in events.groupby(
        ["canal_id", "storage_direction"], sort=True
    ):
        ratios = group["relative_disturbance_ratio"].to_numpy(dtype=float)
        bootstrap = _cluster_bootstrap_quantiles(
            group, QUANTILE_LEVELS, settings, rng
        )
        parent_count = group["parent_transition_id"].nunique()
        for quantile in QUANTILE_LEVELS:
            ci_low, ci_high, successes = bootstrap[quantile]
            recommended = _recommended_sample_count(quantile)
            rows.append(
                {
                    "canal_id": canal_id,
                    "storage_direction": direction,
                    "quantile": quantile,
                    "event_count": len(group),
                    "independent_parent_transition_count": parent_count,
                    "recommended_min_independent_events": recommended,
                    "tail_sample_sufficient": int(parent_count >= recommended),
                    "reference_ratio_point_estimate": float(
                        np.quantile(ratios, quantile)
                    ),
                    "reference_ratio_ci_low": ci_low,
                    "reference_ratio_ci_high": ci_high,
                    "conservative_design_ratio": ci_high,
                    "bootstrap_successes": successes,
                    "measurement_method": (
                        "before_after_steady_state_endpoint_change"
                    ),
                }
            )
    return pd.DataFrame(rows)


def _safe_spearman(
    x: pd.Series,
    y: pd.Series,
) -> tuple[float, float]:
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3:
        return math.nan, math.nan
    x_valid = x.loc[valid]
    y_valid = y.loc[valid]
    if x_valid.nunique() < 2 or y_valid.nunique() < 2:
        return math.nan, math.nan
    result = spearmanr(x_valid, y_valid)
    return float(result.statistic), float(result.pvalue)


def _diagnostics(events: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (canal_id, direction), group in events.groupby(
        ["canal_id", "storage_direction"], sort=True
    ):
        dq_q0_rho, dq_q0_p = _safe_spearman(
            group["disturbance_magnitude_m3s"],
            group["baseline_flow_q0_m3s"],
        )
        ratio_q0_rho, ratio_q0_p = _safe_spearman(
            group["relative_disturbance_ratio"],
            group["baseline_flow_q0_m3s"],
        )
        ratio_h0_rho, ratio_h0_p = _safe_spearman(
            group["relative_disturbance_ratio"],
            group["baseline_downstream_level_m"],
        )
        dependence_detected = (
            (
                np.isfinite(ratio_q0_p)
                and ratio_q0_p < 0.05
                and abs(ratio_q0_rho) >= 0.30
            )
            or (
                np.isfinite(ratio_h0_p)
                and ratio_h0_p < 0.05
                and abs(ratio_h0_rho) >= 0.30
            )
        )
        rows.append(
            {
                "canal_id": canal_id,
                "storage_direction": direction,
                "event_count": len(group),
                "spearman_dq_vs_q0": dq_q0_rho,
                "spearman_dq_vs_q0_pvalue": dq_q0_p,
                "spearman_ratio_vs_q0": ratio_q0_rho,
                "spearman_ratio_vs_q0_pvalue": ratio_q0_p,
                "spearman_ratio_vs_h0": ratio_h0_rho,
                "spearman_ratio_vs_h0_pvalue": ratio_h0_p,
                "conditional_distribution_recommended": int(
                    dependence_detected
                ),
                "diagnostic_rule": (
                    "recommend stratification when abs(rho)>=0.30 and p<0.05"
                ),
            }
        )
    return pd.DataFrame(rows)


def _stratified_quantiles(events: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    labels = ["low", "medium", "high"]
    for (canal_id, direction), group in events.groupby(
        ["canal_id", "storage_direction"], sort=True
    ):
        if (
            len(group) < MIN_EVENTS_FOR_STRATIFICATION
            or group["baseline_flow_q0_m3s"].nunique() < FLOW_STRATA_COUNT
        ):
            continue
        ranked = group["baseline_flow_q0_m3s"].rank(
            method="first", pct=True
        )
        stratum_codes = np.minimum(
            (ranked * FLOW_STRATA_COUNT).astype(int),
            FLOW_STRATA_COUNT - 1,
        )
        working = group.copy()
        working["flow_stratum"] = [
            labels[code] for code in stratum_codes.to_numpy()
        ]
        for stratum, stratum_group in working.groupby(
            "flow_stratum", sort=False
        ):
            ratios = stratum_group["relative_disturbance_ratio"].to_numpy(
                dtype=float
            )
            for quantile in QUANTILE_LEVELS:
                rows.append(
                    {
                        "canal_id": canal_id,
                        "storage_direction": direction,
                        "flow_stratum": stratum,
                        "event_count": len(stratum_group),
                        "q0_min_m3s": stratum_group[
                            "baseline_flow_q0_m3s"
                        ].min(),
                        "q0_max_m3s": stratum_group[
                            "baseline_flow_q0_m3s"
                        ].max(),
                        "quantile": quantile,
                        "reference_ratio_point_estimate": float(
                            np.quantile(ratios, quantile)
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _wilson_interval(
    failures: int,
    total: int,
    confidence_level: float,
) -> tuple[float, float]:
    if total <= 0:
        return math.nan, math.nan
    z = NormalDist().inv_cdf(0.5 + confidence_level / 2.0)
    probability = failures / total
    denominator = 1.0 + z * z / total
    center = (probability + z * z / (2.0 * total)) / denominator
    half_width = (
        z
        * math.sqrt(
            probability * (1.0 - probability) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _analyze_validation(
    validation_path: Path,
    settings: Settings,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = _read_csv(validation_path)
    required = {
        "canal_id",
        "storage_direction",
        "quantile",
        "failure_flag",
    }
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(
            "Validation CSV is missing columns: " + ", ".join(missing)
        )
    table = table.copy()
    table["canal_id"] = table["canal_id"].astype(str).str.strip()
    table["storage_direction"] = (
        table["storage_direction"].astype(str).str.strip().str.lower()
    )
    table["quantile"] = pd.to_numeric(table["quantile"], errors="coerce")
    table["failure_flag"] = pd.to_numeric(
        table["failure_flag"], errors="coerce"
    )
    table = table.loc[
        np.isfinite(table["quantile"])
        & table["failure_flag"].isin([0, 1])
    ].copy()
    if table.empty:
        raise ValueError("Validation CSV contains no valid rows")

    rows: list[dict[str, object]] = []
    for keys, group in table.groupby(
        ["canal_id", "storage_direction", "quantile"], sort=True
    ):
        canal_id, direction, quantile = keys
        failures = int(group["failure_flag"].sum())
        total = len(group)
        ci_low, ci_high = _wilson_interval(
            failures, total, settings.confidence_level
        )
        rows.append(
            {
                "canal_id": canal_id,
                "storage_direction": direction,
                "quantile": float(quantile),
                "validation_event_count": total,
                "failure_count": failures,
                "failure_probability": failures / total,
                "failure_probability_ci_low": ci_low,
                "failure_probability_ci_high": ci_high,
                "passes_target_by_ci_upper": int(
                    ci_high <= TARGET_FAILURE_PROBABILITY
                ),
            }
        )
    results = pd.DataFrame(rows)

    selections: list[dict[str, object]] = []
    for (canal_id, direction), group in results.groupby(
        ["canal_id", "storage_direction"], sort=True
    ):
        passing = group.loc[group["passes_target_by_ci_upper"].eq(1)]
        if passing.empty:
            selected_quantile = math.nan
            status = "no_candidate_meets_target"
        else:
            selected_quantile = float(passing["quantile"].min())
            status = "selected_smallest_passing_quantile"
        selections.append(
            {
                "canal_id": canal_id,
                "storage_direction": direction,
                "selected_quantile": selected_quantile,
                "target_failure_probability": TARGET_FAILURE_PROBABILITY,
                "selection_status": status,
            }
        )
    return results, pd.DataFrame(selections)


def _empty_selection_table(events: pd.DataFrame) -> pd.DataFrame:
    rows = (
        events[["canal_id", "storage_direction"]]
        .drop_duplicates()
        .sort_values(["canal_id", "storage_direction"])
        .copy()
    )
    rows["selected_quantile"] = math.nan
    rows["target_failure_probability"] = TARGET_FAILURE_PROBABILITY
    rows["selection_status"] = "independent_validation_not_provided"
    return rows


def _combine_results(
    summary: pd.DataFrame,
    quantiles: pd.DataFrame,
    diagnostics: pd.DataFrame,
    selection: pd.DataFrame,
    validation: pd.DataFrame | None,
) -> pd.DataFrame:
    keys = ["canal_id", "storage_direction"]
    summary_columns = [
        *keys,
        "downstream_outflow_event_count",
        "diversion_event_count",
        "q0_min_m3s",
        "q0_median_m3s",
        "q0_max_m3s",
        "ratio_min",
        "ratio_median",
        "ratio_max",
    ]
    diagnostic_columns = [
        *keys,
        "spearman_dq_vs_q0",
        "spearman_dq_vs_q0_pvalue",
        "spearman_ratio_vs_q0",
        "spearman_ratio_vs_q0_pvalue",
        "spearman_ratio_vs_h0",
        "spearman_ratio_vs_h0_pvalue",
        "conditional_distribution_recommended",
        "diagnostic_rule",
    ]
    result = quantiles.merge(
        summary[summary_columns], on=keys, how="left"
    ).merge(
        diagnostics[diagnostic_columns], on=keys, how="left"
    ).merge(
        selection, on=keys, how="left"
    )
    if validation is not None:
        result = result.merge(
            validation,
            on=[*keys, "quantile"],
            how="left",
        )
    return result


def _plot_empirical_cdf(
    events: pd.DataFrame,
    quantiles: pd.DataFrame,
    output_path: Path,
) -> None:
    canals = sorted(events["canal_id"].unique())
    column_count = 3
    row_count = math.ceil(len(canals) / column_count)
    figure, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(15, max(4.0, 3.4 * row_count)),
        squeeze=False,
    )
    colors = {
        "storage_increase": "#247BA0",
        "storage_decrease": "#D1495B",
    }
    for axis, canal_id in zip(axes.flat, canals):
        canal_events = events.loc[events["canal_id"].eq(canal_id)]
        for direction in ("storage_increase", "storage_decrease"):
            values = np.sort(
                canal_events.loc[
                    canal_events["storage_direction"].eq(direction),
                    "relative_disturbance_ratio",
                ].to_numpy(dtype=float)
            )
            if len(values) == 0:
                continue
            probabilities = np.arange(1, len(values) + 1) / len(values)
            axis.step(
                values,
                probabilities,
                where="post",
                color=colors[direction],
                linewidth=1.5,
                label=f"{direction} (n={len(values)})",
            )
            p95 = quantiles.loc[
                quantiles["canal_id"].eq(canal_id)
                & quantiles["storage_direction"].eq(direction)
                & np.isclose(quantiles["quantile"], 0.95),
                "reference_ratio_point_estimate",
            ]
            if not p95.empty:
                axis.axvline(
                    float(p95.iloc[0]),
                    color=colors[direction],
                    linestyle="--",
                    linewidth=1.0,
                    alpha=0.8,
                )
        axis.set_title(canal_id)
        axis.set_xlabel("Relative disturbance ratio")
        axis.set_ylabel("Empirical CDF")
        axis.set_ylim(0.0, 1.02)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7, loc="lower right")

    for axis in axes.flat[len(canals) :]:
        axis.set_visible(False)
    figure.suptitle(
        "Pool-specific directional disturbance distributions",
        fontsize=14,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _write_csv(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False, encoding="utf-8-sig")


def run_analysis(
    input_csv: Path,
    output_dir: Path,
    settings: Settings,
    validation_csv: Path | None = None,
) -> dict[str, Path]:
    _validate_settings(settings)
    transitions = _load_transitions(input_csv)
    events, rejected = _build_event_samples(transitions, settings)
    if events.empty:
        raise ValueError(
            "No disturbance events remain after filtering. "
            "Lower --min-disturbance or inspect the input data."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = _sample_summary(events)
    quantiles = _quantile_table(events, settings)
    diagnostics = _diagnostics(events)

    paths = {
        "events": output_dir / EVENT_OUTPUT_NAME,
        "results": output_dir / RESULT_OUTPUT_NAME,
        "figure": output_dir / FIGURE_OUTPUT_NAME,
    }
    for legacy_name in LEGACY_OUTPUT_NAMES:
        legacy_path = output_dir / legacy_name
        if legacy_path.is_file():
            legacy_path.unlink()
    _write_csv(events, paths["events"])

    if validation_csv is not None:
        validation, selection = _analyze_validation(
            validation_csv, settings
        )
    else:
        validation = None
        selection = _empty_selection_table(events)
    results = _combine_results(
        summary,
        quantiles,
        diagnostics,
        selection,
        validation,
    )
    _write_csv(results, paths["results"])
    _plot_empirical_cdf(events, quantiles, paths["figure"])

    print(f"Input transitions: {len(transitions)}")
    print(f"Accepted child events: {len(events)}")
    print(f"Rejected source candidates: {len(rejected)}")
    print(
        "Pool-direction sample spaces: "
        f"{summary[['canal_id', 'storage_direction']].drop_duplicates().shape[0]}"
    )
    print(f"Output directory: {output_dir}")
    if validation_csv is None:
        print(
            "Independent validation was not provided; candidate quantiles "
            "were calculated, but no final quantile was selected."
        )
    return paths


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build pool-specific, direction-specific historical disturbance "
            "sample spaces and estimate reference ratio quantiles."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help="Path to steady_transitions.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for all analysis outputs",
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=DEFAULT_VALIDATION_CSV,
        help=(
            "Optional independent validation CSV with canal_id, "
            "storage_direction, quantile and failure_flag"
        ),
    )
    parser.add_argument(
        "--min-disturbance",
        type=float,
        default=MIN_DISTURBANCE_M3S,
        help="Minimum absolute source disturbance in m3/s",
    )
    parser.add_argument(
        "--min-baseline-flow",
        type=float,
        default=MIN_BASELINE_FLOW_M3S,
        help="Minimum valid pre-event baseline flow in m3/s",
    )
    parser.add_argument(
        "--bootstrap-repeats",
        type=int,
        default=BOOTSTRAP_REPEATS,
        help="Cluster bootstrap repetitions",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    settings = Settings(
        minimum_disturbance_m3s=args.min_disturbance,
        minimum_baseline_flow_m3s=args.min_baseline_flow,
        bootstrap_repeats=args.bootstrap_repeats,
        confidence_level=CONFIDENCE_LEVEL,
        random_seed=args.seed,
    )
    run_analysis(
        input_csv=args.input.resolve(),
        output_dir=args.output_dir.resolve(),
        settings=settings,
        validation_csv=(
            args.validation.resolve() if args.validation is not None else None
        ),
    )


if __name__ == "__main__":
    main()
