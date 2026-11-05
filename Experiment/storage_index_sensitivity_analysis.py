from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_ROOT = (
    PROJECT_ROOT / "data" / "Processing" / "SensitivityAnalysis"
)
DEFAULT_INPUT_CSV = ANALYSIS_ROOT / "Input" / "sensitivity_analysis_input.csv"
DEFAULT_CONFIG_CSV = (
    ANALYSIS_ROOT / "Input" / "sensitivity_analysis_config.csv"
)
DEFAULT_PHYSICAL_INPUT_CSV = (
    ANALYSIS_ROOT
    / "Input"
    / "physical_response_sensitivity_input.csv"
)
DEFAULT_OUTPUT_DIR = ANALYSIS_ROOT / "Output"

DETAIL_OUTPUT = "sensitivity_analysis_detail.csv"
SUMMARY_OUTPUT = "sensitivity_analysis_summary.csv"
CONCLUSION_OUTPUT = "sensitivity_analysis_conclusions.csv"
PHYSICAL_DETAIL_OUTPUT = "physical_response_sensitivity_detail.csv"
PHYSICAL_SUMMARY_OUTPUT = "physical_response_sensitivity_summary.csv"
PHYSICAL_POOL_SUMMARY_OUTPUT = "physical_response_sensitivity_pool_summary.csv"

ANALYSIS_GROUPS = (
    "response_threshold",
    "sample_size",
    "bin_count",
    "sample_bin_interaction",
)

GROUP_ALIASES = {
    "response_threshold": "response_threshold",
    "response": "response_threshold",
    "threshold": "response_threshold",
    "sample_size": "sample_size",
    "sample": "sample_size",
    "n": "sample_size",
    "bin_count": "bin_count",
    "bin": "bin_count",
    "bins": "bin_count",
    "sample_bin_interaction": "sample_bin_interaction",
    "interaction": "sample_bin_interaction",
    "sample_bin": "sample_bin_interaction",
}

SETTING_COLUMNS = {
    "response_threshold": ["response_threshold"],
    "sample_size": ["sample_size"],
    "bin_count": ["bin_count"],
    "sample_bin_interaction": ["sample_size", "bin_count"],
}

REQUIRED_COLUMNS = {
    "analysis_group",
    "pool_id",
    "disturbance_direction",
    "response_threshold",
    "sample_size",
    "bin_count",
    "replicate_id",
    "alpha_opt",
    "alpha_opt_ci_low",
    "alpha_opt_ci_high",
    "p_fail_at_alpha_opt",
    "right_peak_identified",
    "parameter_degeneracy_flag",
    "adopted_curve_type",
}

NUMERIC_COLUMNS = (
    "response_threshold",
    "sample_size",
    "bin_count",
    "replicate_id",
    "alpha_opt",
    "alpha_opt_ci_low",
    "alpha_opt_ci_high",
    "p_fail_at_alpha_opt",
    "right_peak_identified",
    "parameter_degeneracy_flag",
)

PHYSICAL_REQUIRED_COLUMNS = {
    "case_name",
    "pool_id",
    "disturbance_direction",
    "response_threshold",
    "effective_length_m",
    "dynamic_volume_m3",
}


@dataclass(frozen=True)
class StabilityConfig:
    relative_tolerance: float
    maximum_relative_tolerance: float
    probability_tolerance: float
    cv_tolerance: float
    minimum_peak_success_rate: float
    maximum_degeneracy_rate: float
    minimum_ci_overlap_ratio_q05: float
    minimum_bin_sample_size: int
    minimum_replicates_for_convergence: int
    physical_relative_tolerance: float
    physical_maximum_relative_tolerance: float
    minimum_paired_case_coverage_rate: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Assess response-threshold sensitivity, sample-size convergence, "
            "binning robustness, and sample-size/bin-count interaction."
        )
    )
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument(
        "--physical-input-csv",
        type=Path,
        default=DEFAULT_PHYSICAL_INPUT_CSV,
    )
    parser.add_argument("--config-csv", type=Path, default=DEFAULT_CONFIG_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def load_config(path: Path) -> StabilityConfig:
    table = _read_csv(path)
    if len(table) != 1:
        raise ValueError("The sensitivity config CSV must contain exactly one row")
    required = {
        "relative_tolerance",
        "maximum_relative_tolerance",
        "probability_tolerance",
        "cv_tolerance",
        "minimum_peak_success_rate",
        "maximum_degeneracy_rate",
        "minimum_ci_overlap_ratio_q05",
        "minimum_bin_sample_size",
        "minimum_replicates_for_convergence",
        "physical_relative_tolerance",
        "physical_maximum_relative_tolerance",
        "minimum_paired_case_coverage_rate",
    }
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(
            "Sensitivity config is missing columns: "
            + ", ".join(sorted(missing))
        )
    row = table.iloc[0]
    config = StabilityConfig(
        relative_tolerance=float(row["relative_tolerance"]),
        maximum_relative_tolerance=float(
            row["maximum_relative_tolerance"]
        ),
        probability_tolerance=float(row["probability_tolerance"]),
        cv_tolerance=float(row["cv_tolerance"]),
        minimum_peak_success_rate=float(row["minimum_peak_success_rate"]),
        maximum_degeneracy_rate=float(row["maximum_degeneracy_rate"]),
        minimum_ci_overlap_ratio_q05=float(
            row["minimum_ci_overlap_ratio_q05"]
        ),
        minimum_bin_sample_size=int(row["minimum_bin_sample_size"]),
        minimum_replicates_for_convergence=int(
            row["minimum_replicates_for_convergence"]
        ),
        physical_relative_tolerance=float(
            row["physical_relative_tolerance"]
        ),
        physical_maximum_relative_tolerance=float(
            row["physical_maximum_relative_tolerance"]
        ),
        minimum_paired_case_coverage_rate=float(
            row["minimum_paired_case_coverage_rate"]
        ),
    )
    probability_fields = (
        config.relative_tolerance,
        config.maximum_relative_tolerance,
        config.probability_tolerance,
        config.cv_tolerance,
        config.minimum_peak_success_rate,
        config.maximum_degeneracy_rate,
        config.minimum_ci_overlap_ratio_q05,
        config.physical_relative_tolerance,
        config.physical_maximum_relative_tolerance,
        config.minimum_paired_case_coverage_rate,
    )
    if any(value < 0.0 or value > 1.0 for value in probability_fields):
        raise ValueError("Config tolerance and rate values must be within [0, 1]")
    if config.maximum_relative_tolerance < config.relative_tolerance:
        raise ValueError(
            "maximum_relative_tolerance must be >= relative_tolerance"
        )
    if (
        config.physical_maximum_relative_tolerance
        < config.physical_relative_tolerance
    ):
        raise ValueError(
            "physical_maximum_relative_tolerance must be >= "
            "physical_relative_tolerance"
        )
    if config.minimum_bin_sample_size < 1:
        raise ValueError("minimum_bin_sample_size must be positive")
    if config.minimum_replicates_for_convergence < 2:
        raise ValueError(
            "minimum_replicates_for_convergence must be at least 2"
        )
    return config


def load_observations(path: Path) -> pd.DataFrame:
    table = _read_csv(path)
    missing = REQUIRED_COLUMNS.difference(table.columns)
    if missing:
        raise ValueError(
            "Sensitivity input is missing columns: "
            + ", ".join(sorted(missing))
        )
    result = table.copy()
    result["analysis_group"] = (
        result["analysis_group"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(GROUP_ALIASES)
    )
    if result["analysis_group"].isna().any():
        bad_rows = table.loc[result["analysis_group"].isna(), "analysis_group"]
        raise ValueError(
            "Unsupported analysis_group values: "
            + ", ".join(sorted(set(bad_rows.astype(str))))
        )
    result["pool_id"] = result["pool_id"].astype(str).str.strip()
    result["disturbance_direction"] = (
        result["disturbance_direction"].astype(str).str.strip().str.lower()
    )
    bad_directions = ~result["disturbance_direction"].isin(
        ["positive", "negative"]
    )
    if bad_directions.any():
        raise ValueError(
            "disturbance_direction must be positive or negative; invalid values: "
            + ", ".join(
                sorted(set(result.loc[bad_directions, "disturbance_direction"]))
            )
        )
    result["adopted_curve_type"] = (
        result["adopted_curve_type"].astype(str).str.strip()
    )
    for column in NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result[list(NUMERIC_COLUMNS)].isna().any().any():
        invalid = [
            column
            for column in NUMERIC_COLUMNS
            if result[column].isna().any()
        ]
        raise ValueError(
            "Sensitivity input contains invalid numeric values in: "
            + ", ".join(invalid)
        )
    if (result["alpha_opt"] <= 0.0).any():
        raise ValueError("alpha_opt must be positive")
    if (
        (result["alpha_opt_ci_low"] > result["alpha_opt"])
        | (result["alpha_opt_ci_high"] < result["alpha_opt"])
        | (result["alpha_opt_ci_low"] > result["alpha_opt_ci_high"])
    ).any():
        raise ValueError(
            "Each alpha_opt confidence interval must contain alpha_opt"
        )
    if (
        (result["p_fail_at_alpha_opt"] < 0.0)
        | (result["p_fail_at_alpha_opt"] > 1.0)
    ).any():
        raise ValueError("p_fail_at_alpha_opt must be within [0, 1]")
    for column in ("right_peak_identified", "parameter_degeneracy_flag"):
        if not result[column].isin([0, 1]).all():
            raise ValueError(f"{column} must contain only 0 or 1")
    result["sample_size"] = result["sample_size"].astype(int)
    result["bin_count"] = result["bin_count"].astype(int)
    result["replicate_id"] = result["replicate_id"].astype(int)
    if (result[["sample_size", "bin_count", "replicate_id"]] < 1).any().any():
        raise ValueError("sample_size, bin_count, and replicate_id must be positive")
    return result


def load_physical_observations(path: Path) -> pd.DataFrame:
    table = _read_csv(path)
    missing = PHYSICAL_REQUIRED_COLUMNS.difference(table.columns)
    if missing:
        raise ValueError(
            "Physical-response input is missing columns: "
            + ", ".join(sorted(missing))
        )
    result = table.copy()
    result["case_name"] = result["case_name"].astype(str).str.strip()
    result["pool_id"] = result["pool_id"].astype(str).str.strip()
    result["disturbance_direction"] = (
        result["disturbance_direction"].astype(str).str.strip().str.lower()
    )
    bad_directions = ~result["disturbance_direction"].isin(
        ["positive", "negative"]
    )
    if bad_directions.any():
        raise ValueError(
            "Physical-response disturbance_direction must be positive or negative"
        )
    for column in (
        "response_threshold",
        "effective_length_m",
        "dynamic_volume_m3",
    ):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result[
        ["response_threshold", "effective_length_m", "dynamic_volume_m3"]
    ].isna().any().any():
        raise ValueError("Physical-response input contains invalid numeric values")
    if (result["response_threshold"] <= 0.0).any():
        raise ValueError("Physical response_threshold must be positive")
    if (
        (result["effective_length_m"] <= 0.0)
        | (result["dynamic_volume_m3"] <= 0.0)
    ).any():
        raise ValueError(
            "effective_length_m and dynamic_volume_m3 must be positive"
        )
    duplicate_columns = [
        "case_name",
        "pool_id",
        "disturbance_direction",
        "response_threshold",
    ]
    if result.duplicated(duplicate_columns).any():
        raise ValueError(
            "Physical-response input contains duplicate case/threshold rows"
        )
    return result


def _mode_or_first(series: pd.Series) -> str:
    mode = series.mode(dropna=True)
    return str(mode.iloc[0] if len(mode) else series.iloc[0])


def _finite_quantile(series: pd.Series, quantile: float) -> float:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, quantile)) if len(values) else math.nan


def aggregate_settings(table: pd.DataFrame) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for analysis_group in ANALYSIS_GROUPS:
        subset = table.loc[table["analysis_group"].eq(analysis_group)]
        if subset.empty:
            continue
        setting_columns = SETTING_COLUMNS[analysis_group]
        group_columns = [
            "analysis_group",
            "pool_id",
            "disturbance_direction",
            "adopted_curve_type",
            *setting_columns,
        ]
        aggregated = (
            subset.groupby(group_columns, as_index=False, dropna=False)
            .agg(
                replicate_count=("replicate_id", "nunique"),
                source_row_count=("replicate_id", "size"),
                alpha_opt_mean=("alpha_opt", "mean"),
                alpha_opt_sd=("alpha_opt", "std"),
                alpha_opt_ci_low_mean=("alpha_opt_ci_low", "mean"),
                alpha_opt_ci_high_mean=("alpha_opt_ci_high", "mean"),
                p_fail_at_alpha_opt_mean=("p_fail_at_alpha_opt", "mean"),
                peak_success_rate=("right_peak_identified", "mean"),
                parameter_degeneracy_rate=(
                    "parameter_degeneracy_flag",
                    "mean",
                ),
            )
        )
        aggregated["alpha_opt_cv"] = np.where(
            (aggregated["replicate_count"] >= 2)
            & (aggregated["alpha_opt_mean"].abs() > 1.0e-12),
            aggregated["alpha_opt_sd"] / aggregated["alpha_opt_mean"].abs(),
            np.nan,
        )
        for column in (
            "response_threshold",
            "sample_size",
            "bin_count",
        ):
            if column not in aggregated.columns:
                values = subset.groupby(
                    [
                        "pool_id",
                        "disturbance_direction",
                        "adopted_curve_type",
                    ],
                    as_index=False,
                )[column].first()
                aggregated = aggregated.merge(
                    values,
                    on=[
                        "pool_id",
                        "disturbance_direction",
                        "adopted_curve_type",
                    ],
                    how="left",
                )
        frames.append(aggregated)
    if not frames:
        raise ValueError("Sensitivity input contains no supported analysis rows")
    return pd.concat(frames, ignore_index=True)


def add_reference_deviations(detail: pd.DataFrame) -> pd.DataFrame:
    output_frames: list[pd.DataFrame] = []
    unit_columns = [
        "pool_id",
        "disturbance_direction",
        "adopted_curve_type",
    ]
    for analysis_group in ANALYSIS_GROUPS:
        subset = detail.loc[detail["analysis_group"].eq(analysis_group)].copy()
        if subset.empty:
            continue
        reference_rows: list[dict[str, object]] = []
        for unit_values, unit in subset.groupby(unit_columns, sort=False):
            candidate_sample_sizes = (
                sorted(unit["sample_size"].astype(int).unique())
                if analysis_group == "sample_size"
                else []
            )
            candidate_bin_counts = (
                sorted(unit["bin_count"].astype(int).unique())
                if analysis_group == "bin_count"
                else []
            )
            unit_map = dict(zip(unit_columns, unit_values))
            if analysis_group == "sample_size":
                for sample_index, sample_size in enumerate(
                    candidate_sample_sizes
                ):
                    current_source = unit.loc[
                        unit["sample_size"].eq(sample_size)
                    ]
                    if current_source.empty:
                        continue
                    if sample_index < len(candidate_sample_sizes) - 1:
                        adjacent_sample_size = candidate_sample_sizes[
                            sample_index + 1
                        ]
                        reference_source = unit.loc[
                            unit["sample_size"].eq(adjacent_sample_size)
                        ]
                        if reference_source.empty:
                            reference_source = current_source
                            reference_kind = "missing_adjacent_finer_setting"
                        else:
                            reference_kind = "adjacent_finer_setting"
                    else:
                        if len(candidate_sample_sizes) == 1:
                            reference_source = current_source
                            reference_kind = "no_adjacent_setting"
                        else:
                            adjacent_sample_size = candidate_sample_sizes[
                                sample_index - 1
                            ]
                            reference_source = unit.loc[
                                unit["sample_size"].eq(adjacent_sample_size)
                            ]
                            if reference_source.empty:
                                reference_source = current_source
                                reference_kind = (
                                    "missing_adjacent_coarser_terminal_setting"
                                )
                            else:
                                reference_kind = (
                                    "adjacent_coarser_terminal_setting"
                                )
                    reference_rows.append(
                        {
                            **unit_map,
                            "sample_size": int(sample_size),
                            "reference_alpha_opt": float(
                                reference_source["alpha_opt_mean"].median()
                            ),
                            "reference_p_fail": float(
                                reference_source[
                                    "p_fail_at_alpha_opt_mean"
                                ].median()
                            ),
                            "reference_ci_low": float(
                                reference_source[
                                    "alpha_opt_ci_low_mean"
                                ].median()
                            ),
                            "reference_ci_high": float(
                                reference_source[
                                    "alpha_opt_ci_high_mean"
                                ].median()
                            ),
                            "reference_kind": reference_kind,
                        }
                    )
                continue
            elif analysis_group == "bin_count":
                for bin_index, bin_count in enumerate(candidate_bin_counts):
                    current_source = unit.loc[unit["bin_count"].eq(bin_count)]
                    if current_source.empty:
                        continue
                    if bin_index < len(candidate_bin_counts) - 1:
                        adjacent_bin_count = candidate_bin_counts[bin_index + 1]
                        reference_source = unit.loc[
                            unit["bin_count"].eq(adjacent_bin_count)
                        ]
                        if reference_source.empty:
                            reference_source = current_source
                            reference_kind = "missing_adjacent_finer_setting"
                        else:
                            reference_kind = "adjacent_finer_setting"
                    else:
                        if len(candidate_bin_counts) == 1:
                            reference_source = current_source
                            reference_kind = "no_adjacent_setting"
                        else:
                            adjacent_bin_count = candidate_bin_counts[bin_index - 1]
                            reference_source = unit.loc[
                                unit["bin_count"].eq(adjacent_bin_count)
                            ]
                            if reference_source.empty:
                                reference_source = current_source
                                reference_kind = (
                                    "missing_adjacent_coarser_terminal_setting"
                                )
                            else:
                                reference_kind = (
                                    "adjacent_coarser_terminal_setting"
                                )
                    reference_rows.append(
                        {
                            **unit_map,
                            "bin_count": int(bin_count),
                            "reference_alpha_opt": float(
                                reference_source["alpha_opt_mean"].median()
                            ),
                            "reference_p_fail": float(
                                reference_source[
                                    "p_fail_at_alpha_opt_mean"
                                ].median()
                            ),
                            "reference_ci_low": float(
                                reference_source[
                                    "alpha_opt_ci_low_mean"
                                ].median()
                            ),
                            "reference_ci_high": float(
                                reference_source[
                                    "alpha_opt_ci_high_mean"
                                ].median()
                            ),
                            "reference_kind": reference_kind,
                        }
                    )
                continue
            else:
                reference_source = unit
                reference_kind = "median_across_candidate_settings"
            reference_rows.append(
                {
                    **unit_map,
                    "reference_alpha_opt": float(
                        reference_source["alpha_opt_mean"].median()
                    ),
                    "reference_p_fail": float(
                        reference_source["p_fail_at_alpha_opt_mean"].median()
                    ),
                    "reference_ci_low": float(
                        reference_source["alpha_opt_ci_low_mean"].median()
                    ),
                    "reference_ci_high": float(
                        reference_source["alpha_opt_ci_high_mean"].median()
                    ),
                    "reference_kind": reference_kind,
                }
            )
        reference = pd.DataFrame(reference_rows)
        reference_keys = [
            *unit_columns,
            *(
                ["sample_size"]
                if analysis_group == "sample_size"
                else ["bin_count"]
                if analysis_group == "bin_count"
                else []
            ),
        ]
        subset = subset.merge(reference, on=reference_keys, how="left")
        subset["alpha_opt_relative_deviation"] = (
            (subset["alpha_opt_mean"] - subset["reference_alpha_opt"]).abs()
            / subset["reference_alpha_opt"].abs()
        )
        subset["p_fail_absolute_deviation"] = (
            subset["p_fail_at_alpha_opt_mean"] - subset["reference_p_fail"]
        ).abs()
        current_low = subset["alpha_opt_ci_low_mean"].to_numpy(dtype=float)
        current_high = subset["alpha_opt_ci_high_mean"].to_numpy(dtype=float)
        reference_low = subset["reference_ci_low"].to_numpy(dtype=float)
        reference_high = subset["reference_ci_high"].to_numpy(dtype=float)

        intersection_width = np.maximum(
            0.0,
            np.minimum(current_high, reference_high)
            - np.maximum(current_low, reference_low),
        )
        union_width = (
            np.maximum(current_high, reference_high)
            - np.minimum(current_low, reference_low)
        )
        overlap_ratio = np.zeros(len(subset), dtype=float)
        positive_union = union_width > np.finfo(float).eps
        np.divide(
            intersection_width,
            union_width,
            out=overlap_ratio,
            where=positive_union,
        )
        identical_zero_width = (
            ~positive_union
            & np.isclose(current_low, reference_low)
            & np.isclose(current_high, reference_high)
        )
        overlap_ratio[identical_zero_width] = 1.0
        subset["ci_overlap_ratio"] = overlap_ratio
        if analysis_group in {"sample_size", "bin_count"}:
            missing_reference = ~subset["reference_kind"].isin(
                [
                    "adjacent_finer_setting",
                    "adjacent_coarser_terminal_setting",
                ]
            )
            subset.loc[
                missing_reference,
                [
                    "alpha_opt_relative_deviation",
                    "p_fail_absolute_deviation",
                    "ci_overlap_ratio",
                ],
            ] = np.nan
        subset["alpha_opt_ci_width_mean"] = (
            subset["alpha_opt_ci_high_mean"]
            - subset["alpha_opt_ci_low_mean"]
        )
        subset["estimated_samples_per_bin"] = (
            subset["sample_size"] / subset["bin_count"]
        )
        output_frames.append(subset)
    return pd.concat(output_frames, ignore_index=True)


def _setting_group_columns(analysis_group: str) -> list[str]:
    return [
        "analysis_group",
        "adopted_curve_type",
        *SETTING_COLUMNS[analysis_group],
    ]


def summarize_settings(
    detail: pd.DataFrame,
    config: StabilityConfig,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for analysis_group in ANALYSIS_GROUPS:
        subset = detail.loc[detail["analysis_group"].eq(analysis_group)]
        if subset.empty:
            continue
        expected_counts = {
            curve_type: len(
                curve_rows[
                    ["pool_id", "disturbance_direction"]
                ].drop_duplicates()
            )
            for curve_type, curve_rows in subset.groupby(
                "adopted_curve_type", sort=False
            )
        }
        for setting_values, group in subset.groupby(
            _setting_group_columns(analysis_group),
            sort=True,
            dropna=False,
        ):
            if not isinstance(setting_values, tuple):
                setting_values = (setting_values,)
            setting_map = dict(
                zip(_setting_group_columns(analysis_group), setting_values)
            )
            expected_pool_direction_count = expected_counts[
                setting_map["adopted_curve_type"]
            ]
            relative_q95 = _finite_quantile(
                group["alpha_opt_relative_deviation"], 0.95
            )
            maximum_relative = float(
                group["alpha_opt_relative_deviation"].max()
            )
            probability_q95 = _finite_quantile(
                group["p_fail_absolute_deviation"], 0.95
            )
            cv_q95 = _finite_quantile(group["alpha_opt_cv"], 0.95)
            peak_success_rate = float(group["peak_success_rate"].mean())
            degeneracy_rate = float(
                group["parameter_degeneracy_rate"].mean()
            )
            ci_overlap_ratio_median = _finite_quantile(
                group["ci_overlap_ratio"], 0.50
            )
            ci_overlap_ratio_q05 = _finite_quantile(
                group["ci_overlap_ratio"], 0.05
            )
            ci_overlap_ratio_min = float(group["ci_overlap_ratio"].min())
            minimum_replicates = int(group["replicate_count"].min())
            samples_per_bin_minimum = float(
                group["estimated_samples_per_bin"].min()
            )
            pool_direction_count = len(group)
            coverage_rate = (
                pool_direction_count / expected_pool_direction_count
                if expected_pool_direction_count
                else math.nan
            )
            failures: list[str] = []
            if analysis_group == "bin_count" and not group[
                "reference_kind"
            ].isin(
                [
                    "adjacent_finer_setting",
                    "adjacent_coarser_terminal_setting",
                ]
            ).all():
                failures.append("adjacent_setting_unavailable")
            if pool_direction_count < expected_pool_direction_count:
                failures.append("incomplete_pool_direction_coverage")
            if relative_q95 > config.relative_tolerance:
                failures.append("relative_deviation_q95_exceeds_tolerance")
            if maximum_relative > config.maximum_relative_tolerance:
                failures.append("maximum_relative_deviation_exceeds_tolerance")
            if probability_q95 > config.probability_tolerance:
                failures.append("failure_probability_change_exceeds_tolerance")
            if peak_success_rate < config.minimum_peak_success_rate:
                failures.append("right_peak_success_rate_too_low")
            if degeneracy_rate > config.maximum_degeneracy_rate:
                failures.append("parameter_degeneracy_rate_too_high")
            if (
                not np.isfinite(ci_overlap_ratio_q05)
                or ci_overlap_ratio_q05
                < config.minimum_ci_overlap_ratio_q05
            ):
                failures.append(
                    "confidence_interval_overlap_ratio_q05_too_low"
                )
            if samples_per_bin_minimum < config.minimum_bin_sample_size:
                failures.append("estimated_samples_per_bin_too_low")
            rows.append(
                {
                    **setting_map,
                    "pool_direction_count": pool_direction_count,
                    "expected_pool_direction_count": (
                        expected_pool_direction_count
                    ),
                    "pool_direction_coverage_rate": coverage_rate,
                    "source_row_count": int(group["source_row_count"].sum()),
                    "minimum_replicates": minimum_replicates,
                    "alpha_opt_median": float(group["alpha_opt_mean"].median()),
                    "alpha_opt_relative_deviation_median": _finite_quantile(
                        group["alpha_opt_relative_deviation"], 0.50
                    ),
                    "alpha_opt_relative_deviation_q95": relative_q95,
                    "alpha_opt_relative_deviation_max": maximum_relative,
                    "alpha_opt_cv_q95": cv_q95,
                    "alpha_opt_ci_width_median": float(
                        group["alpha_opt_ci_width_mean"].median()
                    ),
                    "p_fail_at_alpha_opt_median": float(
                        group["p_fail_at_alpha_opt_mean"].median()
                    ),
                    "p_fail_absolute_deviation_q95": probability_q95,
                    "ci_overlap_ratio_median": ci_overlap_ratio_median,
                    "ci_overlap_ratio_q05": ci_overlap_ratio_q05,
                    "ci_overlap_ratio_min": ci_overlap_ratio_min,
                    "right_peak_success_rate": peak_success_rate,
                    "parameter_degeneracy_rate": degeneracy_rate,
                    "estimated_samples_per_bin_minimum": samples_per_bin_minimum,
                    "stable_flag": int(not failures),
                    "stability_reason": ";".join(failures) if failures else "stable",
                }
            )
    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary = _require_bin_count_endpoint_quality(summary, config)
    return summary


def _bin_count_quality_passes(
    row: pd.Series,
    config: StabilityConfig,
) -> bool:
    return bool(
        row["pool_direction_count"] >= row["expected_pool_direction_count"]
        and row["right_peak_success_rate"] >= config.minimum_peak_success_rate
        and row["parameter_degeneracy_rate"] <= config.maximum_degeneracy_rate
        and row["estimated_samples_per_bin_minimum"]
        >= config.minimum_bin_sample_size
    )


def _require_bin_count_endpoint_quality(
    summary: pd.DataFrame,
    config: StabilityConfig,
) -> pd.DataFrame:
    result = summary.copy()
    bin_rows = result.loc[result["analysis_group"].eq("bin_count")]
    for _, curve_rows in bin_rows.groupby(
        "adopted_curve_type", sort=False, dropna=False
    ):
        indexes = curve_rows.index.tolist()
        indexes.sort(key=lambda index: int(result.at[index, "bin_count"]))
        for position, index in enumerate(indexes):
            if len(indexes) == 1:
                continue
            reference_index = (
                indexes[position + 1]
                if position < len(indexes) - 1
                else indexes[position - 1]
            )
            if _bin_count_quality_passes(result.loc[reference_index], config):
                continue
            result.at[index, "stable_flag"] = 0
            reason = str(result.at[index, "stability_reason"])
            extra = "adjacent_reference_setting_quality_failed"
            if reason == "stable":
                result.at[index, "stability_reason"] = extra
            elif extra not in reason.split(";"):
                result.at[index, "stability_reason"] = f"{reason};{extra}"
    return result


def analyze_physical_response(
    table: pd.DataFrame,
    config: StabilityConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    thresholds = np.sort(table["response_threshold"].unique())
    expected_threshold_count = len(thresholds)
    case_columns = ["case_name", "pool_id", "disturbance_direction"]
    detail = table.sort_values(
        [*case_columns, "response_threshold"]
    ).reset_index(drop=True)
    detail["available_threshold_count"] = detail.groupby(case_columns)[
        "response_threshold"
    ].transform("nunique")
    detail["expected_threshold_count"] = expected_threshold_count
    detail["complete_paired_case"] = (
        detail["available_threshold_count"].eq(expected_threshold_count)
    ).astype(int)

    grouped = detail.groupby(case_columns, sort=False, dropna=False)
    detail["left_response_threshold"] = grouped["response_threshold"].shift(1)
    detail["right_response_threshold"] = grouped["response_threshold"].shift(-1)

    for metric in ("effective_length_m", "dynamic_volume_m3"):
        left_value = grouped[metric].shift(1)
        right_value = grouped[metric].shift(-1)
        current_value = detail[metric]
        left_denominator = current_value.abs() + left_value.abs()
        right_denominator = current_value.abs() + right_value.abs()
        left_change = np.where(
            left_denominator > 1.0e-12,
            2.0 * (current_value - left_value).abs() / left_denominator,
            0.0,
        )
        right_change = np.where(
            right_denominator > 1.0e-12,
            2.0 * (right_value - current_value).abs() / right_denominator,
            0.0,
        )
        left_column = f"{metric}_left_relative_change"
        right_column = f"{metric}_right_relative_change"
        local_column = f"{metric}_local_relative_change"
        detail[left_column] = np.where(
            detail["left_response_threshold"].notna(), left_change, np.nan
        )
        detail[right_column] = np.where(
            detail["right_response_threshold"].notna(), right_change, np.nan
        )
        detail[local_column] = detail[[left_column, right_column]].max(
            axis=1, skipna=True
        )

    total_case_count = len(detail[case_columns].drop_duplicates())
    complete_case_count = len(
        detail.loc[detail["complete_paired_case"].eq(1), case_columns]
        .drop_duplicates()
    )
    paired_case_coverage_rate = (
        complete_case_count / total_case_count if total_case_count else math.nan
    )
    complete = detail.loc[detail["complete_paired_case"].eq(1)]
    pool_direction_rows: list[dict[str, object]] = []
    pool_direction_columns = ["pool_id", "disturbance_direction"]

    for threshold in thresholds:
        threshold_rows = detail.loc[detail["response_threshold"].eq(threshold)]
        complete_threshold_rows = complete.loc[
            complete["response_threshold"].eq(threshold)
        ]
        for (pool_id, direction), all_group in threshold_rows.groupby(
            pool_direction_columns, sort=True, dropna=False
        ):
            complete_group = complete_threshold_rows.loc[
                complete_threshold_rows["pool_id"].eq(pool_id)
                & complete_threshold_rows["disturbance_direction"].eq(direction)
            ]
            group_case_count = len(all_group[case_columns].drop_duplicates())
            complete_group_case_count = len(
                complete_group[case_columns].drop_duplicates()
            )
            group_coverage = (
                complete_group_case_count / group_case_count
                if group_case_count
                else math.nan
            )
            failures: list[str] = []
            if complete_group.empty:
                length_q95 = length_max = math.nan
                volume_q95 = volume_max = math.nan
                failures.append("no_complete_paired_cases_at_threshold")
            else:
                length_q95 = _finite_quantile(
                    complete_group[
                        "effective_length_m_local_relative_change"
                    ],
                    0.95,
                )
                length_max = float(
                    complete_group[
                        "effective_length_m_local_relative_change"
                    ].max()
                )
                volume_q95 = _finite_quantile(
                    complete_group[
                        "dynamic_volume_m3_local_relative_change"
                    ],
                    0.95,
                )
                volume_max = float(
                    complete_group[
                        "dynamic_volume_m3_local_relative_change"
                    ].max()
                )
            if group_coverage < config.minimum_paired_case_coverage_rate:
                failures.append("paired_case_coverage_rate_too_low")
            if np.isfinite(length_q95) and (
                length_q95 > config.physical_relative_tolerance
            ):
                failures.append(
                    "effective_length_local_change_q95_exceeds_tolerance"
                )
            if np.isfinite(volume_q95) and (
                volume_q95 > config.physical_relative_tolerance
            ):
                failures.append(
                    "dynamic_volume_local_change_q95_exceeds_tolerance"
                )
            if np.isfinite(length_max) and (
                length_max > config.physical_maximum_relative_tolerance
            ):
                failures.append(
                    "effective_length_local_change_maximum_too_high"
                )
            if np.isfinite(volume_max) and (
                volume_max > config.physical_maximum_relative_tolerance
            ):
                failures.append(
                    "dynamic_volume_local_change_maximum_too_high"
                )
            pool_direction_rows.append(
                {
                    "analysis_group": "physical_response_threshold",
                    "pool_id": pool_id,
                    "disturbance_direction": direction,
                    "response_threshold": float(threshold),
                    "case_count": group_case_count,
                    "complete_paired_case_count": complete_group_case_count,
                    "paired_case_coverage_rate": group_coverage,
                    "effective_length_relative_deviation_q95": length_q95,
                    "effective_length_relative_deviation_max": length_max,
                    "dynamic_volume_relative_deviation_q95": volume_q95,
                    "dynamic_volume_relative_deviation_max": volume_max,
                    "physical_response_relative_deviation_q95": (
                        max(length_q95, volume_q95)
                        if np.isfinite(length_q95) and np.isfinite(volume_q95)
                        else math.nan
                    ),
                    "stable_flag": int(not failures),
                    "stability_reason": (
                        ";".join(failures) if failures else "stable"
                    ),
                }
            )

    pool_direction_summary = pd.DataFrame(pool_direction_rows)
    summary_rows: list[dict[str, object]] = []
    for threshold in thresholds:
        group = complete.loc[complete["response_threshold"].eq(threshold)]
        threshold_pool_direction = pool_direction_summary.loc[
            pool_direction_summary["response_threshold"].eq(threshold)
        ]
        pool_rows: list[dict[str, object]] = []
        for pool_id, pool_group in threshold_pool_direction.groupby(
            "pool_id", sort=True, dropna=False
        ):
            pool_rows.append(
                {
                    "pool_id": pool_id,
                    "stable_flag": int(pool_group["stable_flag"].eq(1).all()),
                    "effective_length_q95": float(
                        pool_group[
                            "effective_length_relative_deviation_q95"
                        ].max()
                    ),
                    "effective_length_max": float(
                        pool_group[
                            "effective_length_relative_deviation_max"
                        ].max()
                    ),
                    "dynamic_volume_q95": float(
                        pool_group[
                            "dynamic_volume_relative_deviation_q95"
                        ].max()
                    ),
                    "dynamic_volume_max": float(
                        pool_group[
                            "dynamic_volume_relative_deviation_max"
                        ].max()
                    ),
                }
            )
        pool_summary = pd.DataFrame(pool_rows)
        pool_count = len(pool_summary)
        stable_pool_count = (
            int(pool_summary["stable_flag"].sum()) if pool_count else 0
        )
        pool_stability_rate = (
            stable_pool_count / pool_count if pool_count else math.nan
        )
        unstable_pool_ids = (
            ";".join(
                pool_summary.loc[
                    pool_summary["stable_flag"].eq(0), "pool_id"
                ].astype(str)
            )
            if pool_count
            else ""
        )
        failures: list[str] = []
        if paired_case_coverage_rate < config.minimum_paired_case_coverage_rate:
            failures.append("paired_case_coverage_rate_too_low")
        if not pool_count:
            failures.append("no_pool_level_results_at_threshold")
            length_q95 = length_max = math.nan
            volume_q95 = volume_max = math.nan
        else:
            length_q95 = float(pool_summary["effective_length_q95"].max())
            length_max = float(pool_summary["effective_length_max"].max())
            volume_q95 = float(pool_summary["dynamic_volume_q95"].max())
            volume_max = float(pool_summary["dynamic_volume_max"].max())
            if stable_pool_count != pool_count:
                failures.append("one_or_more_pools_are_sensitive")
        summary_rows.append(
            {
                "analysis_group": "physical_response_threshold",
                "response_threshold": float(threshold),
                "total_case_count": total_case_count,
                "complete_paired_case_count": complete_case_count,
                "paired_case_coverage_rate": paired_case_coverage_rate,
                "effective_length_m_median": (
                    float(group["effective_length_m"].median())
                    if len(group)
                    else math.nan
                ),
                "effective_length_relative_deviation_median": (
                    _finite_quantile(
                        group[
                            "effective_length_m_local_relative_change"
                        ],
                        0.50,
                    )
                    if len(group)
                    else math.nan
                ),
                "effective_length_relative_deviation_q95": length_q95,
                "effective_length_relative_deviation_max": length_max,
                "dynamic_volume_m3_median": (
                    float(group["dynamic_volume_m3"].median())
                    if len(group)
                    else math.nan
                ),
                "dynamic_volume_relative_deviation_median": (
                    _finite_quantile(
                        group[
                            "dynamic_volume_m3_local_relative_change"
                        ],
                        0.50,
                    )
                    if len(group)
                    else math.nan
                ),
                "dynamic_volume_relative_deviation_q95": volume_q95,
                "dynamic_volume_relative_deviation_max": volume_max,
                "physical_response_relative_deviation_q95": (
                    max(length_q95, volume_q95)
                    if np.isfinite(length_q95) and np.isfinite(volume_q95)
                    else math.nan
                ),
                "pool_count": pool_count,
                "stable_pool_count": stable_pool_count,
                "pool_stability_rate": pool_stability_rate,
                "unstable_pool_ids": unstable_pool_ids,
                "stable_flag": int(not failures),
                "stability_reason": ";".join(failures) if failures else "stable",
            }
        )
    return detail, pd.DataFrame(summary_rows), pool_direction_summary


def _longest_stable_run(
    summary: pd.DataFrame,
    value_column: str,
    score_column: str = "alpha_opt_relative_deviation_q95",
) -> pd.DataFrame:
    ordered = summary.sort_values(value_column).reset_index(drop=True)
    best = pd.DataFrame()
    start = 0
    while start < len(ordered):
        if int(ordered.loc[start, "stable_flag"]) != 1:
            start += 1
            continue
        end = start
        while end + 1 < len(ordered) and int(
            ordered.loc[end + 1, "stable_flag"]
        ) == 1:
            end += 1
        candidate = ordered.iloc[start : end + 1]
        if len(candidate) > len(best):
            best = candidate
        elif (
            len(candidate) == len(best)
            and len(candidate)
            and score_column in candidate.columns
            and score_column in best.columns
        ):
            candidate_error = float(
                candidate[score_column].mean()
            )
            best_error = float(best[score_column].mean())
            if candidate_error < best_error:
                best = candidate
        start = end + 1
    return best


def _conclusion_row(
    analysis_group: str,
    status: str,
    recommended_value: object,
    stable_range_low: object,
    stable_range_high: object,
    selection_rule: str,
    conclusion_text: str,
    adopted_curve_type: str = "",
) -> dict[str, object]:
    return {
        "analysis_group": analysis_group,
        "adopted_curve_type": adopted_curve_type,
        "conclusion_status": status,
        "recommended_value": recommended_value,
        "stable_range_low": stable_range_low,
        "stable_range_high": stable_range_high,
        "selection_rule": selection_rule,
        "conclusion_text": conclusion_text,
    }


def build_conclusions(
    summary: pd.DataFrame,
    physical_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for analysis_group, value_column, display_name in (
        ("response_threshold", "response_threshold", "响应阈值"),
        ("bin_count", "bin_count", "等频分箱数量"),
    ):
        subset = summary.loc[summary["analysis_group"].eq(analysis_group)]
        if subset.empty:
            rows.append(
                _conclusion_row(
                    analysis_group,
                    "missing_input",
                    "",
                    "",
                    "",
                    "longest_contiguous_stable_interval_center",
                    f"未提供{display_name}分析数据，无法形成结论。",
                )
            )
            continue
        if analysis_group == "bin_count":
            candidates = sorted(subset[value_column].astype(int).unique())
            transition_subset = subset.loc[
                subset[value_column].astype(int).ne(candidates[-1])
            ]
            stable_transitions = _longest_stable_run(
                transition_subset,
                value_column,
            )
            if len(stable_transitions) < 2:
                rows.append(
                    _conclusion_row(
                        analysis_group,
                        "sensitive_no_stable_interval",
                        "",
                        "",
                        "",
                        (
                            "minimum_bin_count_at_start_of_persistent_"
                            "adjacent_convergence_plateau"
                        ),
                        (
                            "No plateau with at least two consecutive stable "
                            "bin refinements was identified."
                        ),
                    )
                )
                continue
            low = int(stable_transitions[value_column].min())
            last_transition_start = int(
                stable_transitions[value_column].max()
            )
            last_transition_position = candidates.index(last_transition_start)
            if last_transition_position >= len(candidates) - 1:
                rows.append(
                    _conclusion_row(
                        analysis_group,
                        "sensitive_no_stable_interval",
                        "",
                        "",
                        "",
                        (
                            "minimum_bin_count_at_start_of_persistent_"
                            "adjacent_convergence_plateau"
                        ),
                        "The stable transition run has no finer endpoint.",
                    )
                )
                continue
            high = int(candidates[last_transition_position + 1])
            rows.append(
                _conclusion_row(
                    analysis_group,
                    "stable_interval_identified",
                    low,
                    low,
                    high,
                    (
                        "minimum_bin_count_at_start_of_persistent_"
                        "adjacent_convergence_plateau"
                    ),
                    (
                        f"Adjacent refinements are stable from {low} to {high} "
                        f"bins; the minimum plateau setting {low} is recommended."
                    ),
                )
            )
            continue
        stable_run = _longest_stable_run(subset, value_column)
        if stable_run.empty:
            rows.append(
                _conclusion_row(
                    analysis_group,
                    "sensitive_no_stable_interval",
                    "",
                    "",
                    "",
                    "longest_contiguous_stable_interval_center",
                    f"候选{display_name}中未识别出满足全部预设判据的连续稳定区间。",
                )
            )
            continue
        low = float(stable_run[value_column].min())
        high = float(stable_run[value_column].max())
        midpoint = 0.5 * (low + high)
        recommended_index = (
            stable_run[value_column].astype(float) - midpoint
        ).abs().idxmin()
        recommended = stable_run.loc[recommended_index, value_column]
        if value_column == "bin_count":
            recommended = int(recommended)
            low = int(low)
            high = int(high)
        rows.append(
            _conclusion_row(
                analysis_group,
                "stable_interval_identified",
                recommended,
                low,
                high,
                "longest_contiguous_stable_interval_center",
                (
                    f"{display_name}在[{low}, {high}]范围内满足预设稳定性判据；"
                    f"建议采用最接近该稳定区间中心的候选值{recommended}。"
                ),
            )
        )

    sample = summary.loc[
        summary["analysis_group"].eq("sample_size")
    ].copy()
    if not sample.empty:
        sample = sample.sort_values("sample_size")
    if sample.empty:
        rows.append(
            _conclusion_row(
                "sample_size",
                "missing_input",
                "",
                "",
                "",
                "minimum_sample_size_with_persistent_convergence",
                "未提供样本规模收敛分析数据，无法形成结论。",
            )
        )
    else:
        recommended = None
        for index in range(len(sample)):
            if sample.iloc[index:]["stable_flag"].eq(1).all():
                recommended = int(sample.iloc[index]["sample_size"])
                break
        if recommended is None:
            rows.append(
                _conclusion_row(
                    "sample_size",
                    "not_converged",
                    "",
                    "",
                    int(sample["sample_size"].max()),
                    "minimum_sample_size_with_persistent_convergence",
                    "在当前最大样本规模内未达到持续收敛，建议扩大样本规模或检查重复抽样稳定性。",
                )
            )
        else:
            rows.append(
                _conclusion_row(
                    "sample_size",
                    "converged",
                    recommended,
                    recommended,
                    int(sample["sample_size"].max()),
                    "minimum_sample_size_with_persistent_convergence",
                    (
                        f"样本规模自{recommended}起持续满足相邻等级相对偏差、"
                        "曲率峰和参数退化判据；建议采用该最小收敛样本规模。"
                    ),
                )
            )

    interaction = summary.loc[
        summary["analysis_group"].eq("sample_bin_interaction")
    ]
    if interaction.empty:
        rows.append(
            _conclusion_row(
                "sample_bin_interaction",
                "missing_input",
                "",
                "",
                "",
                "stable_sample_size_bin_count_combinations",
                "未提供样本规模—分箱数量交互数据，无法检验组合稳健性。",
            )
        )
    else:
        stable = interaction.loc[interaction["stable_flag"].eq(1)]
        combinations = ";".join(
            f"N={int(row.sample_size)},B={int(row.bin_count)}"
            for row in stable.sort_values(["sample_size", "bin_count"]).itertuples()
        )
        status = "stable_combinations_identified" if len(stable) else "no_stable_combination"
        text = (
            f"共识别出{len(stable)}个满足预设判据的样本规模—分箱数组合：{combinations}。"
            if len(stable)
            else "当前候选组合中未识别出满足全部预设判据的稳定组合。"
        )
        rows.append(
            _conclusion_row(
                "sample_bin_interaction",
                status,
                combinations,
                "",
                "",
                "stable_sample_size_bin_count_combinations",
                text,
            )
        )

    physical = physical_summary.sort_values("response_threshold")
    if physical.empty:
        rows.append(
            _conclusion_row(
                "physical_response_threshold",
                "missing_input",
                "",
                "",
                "",
                "longest_contiguous_paired_physical_stable_interval_center",
                "未提供配对物理响应数据，无法评价有效调蓄长度和动态容积对响应阈值的敏感性。",
            )
        )
    else:
        physical_run = _longest_stable_run(
            physical,
            "response_threshold",
            "physical_response_relative_deviation_q95",
        )
        if physical_run.empty:
            rows.append(
                _conclusion_row(
                    "physical_response_threshold",
                    "sensitive_no_stable_interval",
                    "",
                    "",
                    "",
                    "longest_contiguous_paired_physical_stable_interval_center",
                    "配对物理响应中未识别出同时满足长度、动态容积和样本覆盖率要求的连续稳定区间。",
                )
            )
        else:
            low = float(physical_run["response_threshold"].min())
            high = float(physical_run["response_threshold"].max())
            midpoint = 0.5 * (low + high)
            index = (
                physical_run["response_threshold"].astype(float) - midpoint
            ).abs().idxmin()
            recommended = float(
                physical_run.loc[index, "response_threshold"]
            )
            rows.append(
                _conclusion_row(
                    "physical_response_threshold",
                    "stable_interval_identified",
                    recommended,
                    low,
                    high,
                    "longest_contiguous_paired_physical_stable_interval_center",
                    (
                        f"配对物理响应在[{low}, {high}]内满足稳定性判据；"
                        f"建议物理层候选响应阈值为{recommended}。"
                    ),
                )
            )

    threshold_columns = {
        "response_threshold",
        "stable_flag",
        "alpha_opt_relative_deviation_q95",
    }
    if threshold_columns.issubset(summary.columns):
        statistical_threshold = summary.loc[
            summary["analysis_group"].eq("response_threshold"),
            [
                "response_threshold",
                "stable_flag",
                "alpha_opt_relative_deviation_q95",
            ],
        ].rename(
            columns={
                "stable_flag": "statistical_stable_flag",
                "alpha_opt_relative_deviation_q95": "statistical_deviation_q95",
            }
        )
    else:
        statistical_threshold = pd.DataFrame(
            columns=[
                "response_threshold",
                "statistical_stable_flag",
                "statistical_deviation_q95",
            ]
        )
    physical_threshold = physical_summary.loc[
        :,
        [
            "response_threshold",
            "stable_flag",
            "physical_response_relative_deviation_q95",
        ],
    ].rename(columns={"stable_flag": "physical_stable_flag"})
    joint = statistical_threshold.merge(
        physical_threshold,
        on="response_threshold",
        how="inner",
    )
    if joint.empty:
        rows.append(
            _conclusion_row(
                "response_threshold_joint",
                "missing_common_thresholds",
                "",
                "",
                "",
                "intersection_of_statistical_and_physical_stable_intervals",
                "统计分析与配对物理响应没有共同的响应阈值水平，无法形成联合推荐。",
            )
        )
    else:
        joint["stable_flag"] = (
            joint["statistical_stable_flag"].eq(1)
            & joint["physical_stable_flag"].eq(1)
        ).astype(int)
        joint["joint_stability_score"] = joint[
            [
                "statistical_deviation_q95",
                "physical_response_relative_deviation_q95",
            ]
        ].max(axis=1)
        joint_run = _longest_stable_run(
            joint,
            "response_threshold",
            "joint_stability_score",
        )
        if joint_run.empty:
            rows.append(
                _conclusion_row(
                    "response_threshold_joint",
                    "no_joint_stable_interval",
                    "",
                    "",
                    "",
                    "intersection_of_statistical_and_physical_stable_intervals",
                    "统计稳定区间与物理响应稳定区间不存在交集，当前数据不足以支持统一响应阈值。",
                )
            )
        else:
            low = float(joint_run["response_threshold"].min())
            high = float(joint_run["response_threshold"].max())
            midpoint = 0.5 * (low + high)
            index = (
                joint_run["response_threshold"].astype(float) - midpoint
            ).abs().idxmin()
            recommended = float(joint_run.loc[index, "response_threshold"])
            rows.append(
                _conclusion_row(
                    "response_threshold_joint",
                    "joint_stable_interval_identified",
                    recommended,
                    low,
                    high,
                    "intersection_of_statistical_and_physical_stable_intervals",
                    (
                        f"统计稳健性与配对物理响应的共同稳定区间为[{low}, {high}]；"
                        f"建议采用最接近区间中心的候选响应阈值{recommended}。"
                    ),
                )
            )
    return pd.DataFrame(rows)


def _append_curve_statistical_conclusions(
    rows: list[dict[str, object]],
    curve_summary: pd.DataFrame,
    curve_type: str,
) -> None:
    for analysis_group, value_column in (
        ("response_threshold", "response_threshold"),
        ("bin_count", "bin_count"),
    ):
        subset = curve_summary.loc[
            curve_summary["analysis_group"].eq(analysis_group)
        ]
        if subset.empty:
            continue

        if analysis_group == "bin_count":
            candidates = sorted(subset[value_column].astype(int).unique())
            transitions = subset.loc[
                subset[value_column].astype(int).ne(candidates[-1])
            ]
            stable_run = _longest_stable_run(transitions, value_column)
            if len(stable_run) < 2:
                rows.append(
                    _conclusion_row(
                        analysis_group,
                        "sensitive_no_stable_interval",
                        "",
                        "",
                        "",
                        (
                            "minimum_bin_count_at_start_of_persistent_"
                            "adjacent_convergence_plateau"
                        ),
                        (
                            "No plateau with at least two consecutive stable "
                            "bin refinements was identified for this curve."
                        ),
                        curve_type,
                    )
                )
                continue
            low = int(stable_run[value_column].min())
            last_start = int(stable_run[value_column].max())
            last_position = candidates.index(last_start)
            if last_position >= len(candidates) - 1:
                rows.append(
                    _conclusion_row(
                        analysis_group,
                        "sensitive_no_stable_interval",
                        "",
                        "",
                        "",
                        (
                            "minimum_bin_count_at_start_of_persistent_"
                            "adjacent_convergence_plateau"
                        ),
                        "The stable transition run has no finer endpoint.",
                        curve_type,
                    )
                )
                continue
            high = int(candidates[last_position + 1])
            rows.append(
                _conclusion_row(
                    analysis_group,
                    "stable_interval_identified",
                    low,
                    low,
                    high,
                    (
                        "minimum_bin_count_at_start_of_persistent_"
                        "adjacent_convergence_plateau"
                    ),
                    (
                        f"For {curve_type}, adjacent refinements are stable "
                        f"from {low} to {high} bins; {low} bins is recommended."
                    ),
                    curve_type,
                )
            )
            continue

        stable_run = _longest_stable_run(subset, value_column)
        if stable_run.empty:
            rows.append(
                _conclusion_row(
                    analysis_group,
                    "sensitive_no_stable_interval",
                    "",
                    "",
                    "",
                    "longest_contiguous_stable_interval_center",
                    "No contiguous stable interval was identified for this curve.",
                    curve_type,
                )
            )
            continue
        low = float(stable_run[value_column].min())
        high = float(stable_run[value_column].max())
        midpoint = 0.5 * (low + high)
        index = (
            stable_run[value_column].astype(float) - midpoint
        ).abs().idxmin()
        recommended = stable_run.loc[index, value_column]
        rows.append(
            _conclusion_row(
                analysis_group,
                "stable_interval_identified",
                recommended,
                low,
                high,
                "longest_contiguous_stable_interval_center",
                (
                    f"For {curve_type}, the stable interval is [{low}, {high}] "
                    f"and the center-nearest candidate {recommended} is recommended."
                ),
                curve_type,
            )
        )

    sample = curve_summary.loc[
        curve_summary["analysis_group"].eq("sample_size")
    ].copy()
    if not sample.empty:
        sample = sample.sort_values("sample_size")
    if sample.empty:
        pass
    else:
        recommended = None
        for index in range(len(sample)):
            if sample.iloc[index:]["stable_flag"].eq(1).all():
                recommended = int(sample.iloc[index]["sample_size"])
                break
        if recommended is None:
            rows.append(
                _conclusion_row(
                    "sample_size",
                    "not_converged",
                    "",
                    "",
                    int(sample["sample_size"].max()),
                    "minimum_sample_size_with_persistent_convergence",
                    "Persistent sample-size convergence was not identified.",
                    curve_type,
                )
            )
        else:
            rows.append(
                _conclusion_row(
                    "sample_size",
                    "converged",
                    recommended,
                    recommended,
                    int(sample["sample_size"].max()),
                    "minimum_sample_size_with_persistent_convergence",
                    f"Persistent convergence starts at N={recommended}.",
                    curve_type,
                )
            )

    interaction = curve_summary.loc[
        curve_summary["analysis_group"].eq("sample_bin_interaction")
    ]
    if interaction.empty:
        pass
    else:
        stable = interaction.loc[interaction["stable_flag"].eq(1)]
        combinations = ";".join(
            f"N={int(row.sample_size)},B={int(row.bin_count)}"
            for row in stable.sort_values(["sample_size", "bin_count"]).itertuples()
        )
        rows.append(
            _conclusion_row(
                "sample_bin_interaction",
                (
                    "stable_combinations_identified"
                    if len(stable)
                    else "no_stable_combination"
                ),
                combinations,
                "",
                "",
                "stable_sample_size_bin_count_combinations",
                (
                    f"Stable combinations: {combinations}."
                    if len(stable)
                    else "No stable sample-size/bin-count combination was identified."
                ),
                curve_type,
            )
        )


def build_curve_specific_conclusions(
    summary: pd.DataFrame,
    physical_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    curve_types = sorted(
        summary["adopted_curve_type"].dropna().astype(str).unique()
    )
    for curve_type in curve_types:
        curve_summary = summary.loc[
            summary["adopted_curve_type"].eq(curve_type)
        ].copy()
        _append_curve_statistical_conclusions(rows, curve_summary, curve_type)

    physical = physical_summary.sort_values("response_threshold")
    if physical.empty:
        rows.append(
            _conclusion_row(
                "physical_response_threshold",
                "missing_input",
                "",
                "",
                "",
                "longest_contiguous_paired_physical_stable_interval_center",
                "No paired physical-response input was provided.",
            )
        )
    else:
        physical_run = _longest_stable_run(
            physical,
            "response_threshold",
            "physical_response_relative_deviation_q95",
        )
        if physical_run.empty:
            rows.append(
                _conclusion_row(
                    "physical_response_threshold",
                    "sensitive_no_stable_interval",
                    "",
                    "",
                    "",
                    "longest_contiguous_paired_physical_stable_interval_center",
                    "No stable physical-response interval was identified.",
                )
            )
        else:
            low = float(physical_run["response_threshold"].min())
            high = float(physical_run["response_threshold"].max())
            midpoint = 0.5 * (low + high)
            index = (
                physical_run["response_threshold"].astype(float) - midpoint
            ).abs().idxmin()
            recommended = float(
                physical_run.loc[index, "response_threshold"]
            )
            rows.append(
                _conclusion_row(
                    "physical_response_threshold",
                    "stable_interval_identified",
                    recommended,
                    low,
                    high,
                    "longest_contiguous_paired_physical_stable_interval_center",
                    f"The physical-response stable interval is [{low}, {high}].",
                )
            )

    for curve_type in curve_types:
        if not (
            summary["analysis_group"].eq("response_threshold")
            & summary["adopted_curve_type"].eq(curve_type)
        ).any():
            continue
        statistical_columns = {
            "response_threshold",
            "stable_flag",
            "alpha_opt_relative_deviation_q95",
        }
        if statistical_columns.issubset(summary.columns):
            statistical = summary.loc[
                summary["analysis_group"].eq("response_threshold")
                & summary["adopted_curve_type"].eq(curve_type),
                list(statistical_columns),
            ].rename(
                columns={
                    "stable_flag": "statistical_stable_flag",
                    "alpha_opt_relative_deviation_q95": (
                        "statistical_deviation_q95"
                    ),
                }
            )
        else:
            statistical = pd.DataFrame(
                columns=[
                    "response_threshold",
                    "statistical_stable_flag",
                    "statistical_deviation_q95",
                ]
            )
        physical_columns = {
            "response_threshold",
            "stable_flag",
            "physical_response_relative_deviation_q95",
        }
        if physical_columns.issubset(physical_summary.columns):
            physical_for_merge = physical_summary.loc[
                :, list(physical_columns)
            ].rename(columns={"stable_flag": "physical_stable_flag"})
        else:
            physical_for_merge = pd.DataFrame(
                columns=[
                    "response_threshold",
                    "physical_stable_flag",
                    "physical_response_relative_deviation_q95",
                ]
            )
        joint = statistical.merge(
            physical_for_merge,
            on="response_threshold",
            how="inner",
        )
        if joint.empty:
            rows.append(
                _conclusion_row(
                    "response_threshold_joint",
                    "missing_common_thresholds",
                    "",
                    "",
                    "",
                    "intersection_of_statistical_and_physical_stable_intervals",
                    "No common statistical and physical response thresholds exist.",
                    curve_type,
                )
            )
            continue
        joint["stable_flag"] = (
            joint["statistical_stable_flag"].eq(1)
            & joint["physical_stable_flag"].eq(1)
        ).astype(int)
        joint["joint_stability_score"] = joint[
            [
                "statistical_deviation_q95",
                "physical_response_relative_deviation_q95",
            ]
        ].max(axis=1)
        joint_run = _longest_stable_run(
            joint,
            "response_threshold",
            "joint_stability_score",
        )
        if joint_run.empty:
            rows.append(
                _conclusion_row(
                    "response_threshold_joint",
                    "no_joint_stable_interval",
                    "",
                    "",
                    "",
                    "intersection_of_statistical_and_physical_stable_intervals",
                    "No joint statistical/physical stable interval was identified.",
                    curve_type,
                )
            )
            continue
        low = float(joint_run["response_threshold"].min())
        high = float(joint_run["response_threshold"].max())
        midpoint = 0.5 * (low + high)
        index = (
            joint_run["response_threshold"].astype(float) - midpoint
        ).abs().idxmin()
        recommended = float(joint_run.loc[index, "response_threshold"])
        rows.append(
            _conclusion_row(
                "response_threshold_joint",
                "joint_stable_interval_identified",
                recommended,
                low,
                high,
                "intersection_of_statistical_and_physical_stable_intervals",
                f"The joint stable interval is [{low}, {high}].",
                curve_type,
            )
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    config = load_config(args.config_csv)
    observations = load_observations(args.input_csv)
    physical_observations = load_physical_observations(args.physical_input_csv)
    aggregated = aggregate_settings(observations)
    detail = add_reference_deviations(aggregated)
    summary = summarize_settings(detail, config)
    (
        physical_detail,
        physical_summary,
        physical_pool_summary,
    ) = analyze_physical_response(physical_observations, config)
    conclusions = build_curve_specific_conclusions(summary, physical_summary)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail.to_csv(
        args.output_dir / DETAIL_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(
        args.output_dir / SUMMARY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )
    conclusions.to_csv(
        args.output_dir / CONCLUSION_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )
    physical_detail.to_csv(
        args.output_dir / PHYSICAL_DETAIL_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )
    physical_summary.to_csv(
        args.output_dir / PHYSICAL_SUMMARY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )
    physical_pool_summary.to_csv(
        args.output_dir / PHYSICAL_POOL_SUMMARY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Input rows: {len(observations)}")
    print(f"Physical-response rows: {len(physical_observations)}")
    print(f"Pool-direction units: {len(detail[['pool_id', 'disturbance_direction']].drop_duplicates())}")
    print(f"Output directory: {args.output_dir.resolve()}")
    for row in conclusions.itertuples(index=False):
        print(f"[{row.analysis_group}] {row.conclusion_status}: {row.conclusion_text}")


if __name__ == "__main__":
    main()
