from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, least_squares, minimize
from scipy.signal import find_peaks
from scipy.special import expit, logit, ndtr
from scipy.stats import chi2


# ========================== Editable settings ==========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORAGE_INDEX_DIR = PROJECT_ROOT / "data" / "Processing" / "StorageIndex"
INPUT_CSV = STORAGE_INDEX_DIR / "storage_index_results.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "Processing" / "RiskAnalysis"

INDEX_COLUMN = "storage_index"
FAILURE_COLUMN = "post_steady_level_out_of_range_flag"
DIRECTION_COLUMN = "disturbance_direction"
OPERATING_LIMIT_COLUMNS = [
    "failure_level_lower_limit_m",
    "failure_level_upper_limit_m",
    "post_disturbance_min_level_m",
    "post_disturbance_max_level_m",
]

# "quantile" keeps similar sample counts in each bin and is robust to the
# long-tailed storage-index distribution. "fixed_width" follows examples such
# as 1.50 <= alpha < 1.55.
BINNING_METHOD = "quantile"
QUANTILE_BIN_COUNT = 30
BIN_WIDTH = 0.05
MIN_SAMPLES_PER_BIN = 1
CONFIDENCE_LEVEL = 0.95
ENVELOPE_PROBABILITY_CAP = 0.995
ENVELOPE_CONSTRAINT_TOLERANCE = 1.0e-7
MIN_ENVELOPE_AMPLITUDE = 0.02
OBSERVED_UNDERCOVERAGE_PENALTY = 5.0

BOOTSTRAP_REPEATS = 1000
RANDOM_SEED = 20260723
MIN_BOOTSTRAP_MODEL_R_SQUARED = 0.50
MIN_BINS_FOR_CURVE = 3
CURVE_GRID_POINTS = 5000
# The fit uses all events. The figure focuses on this empirical quantile so
# long-tail storage-index values do not compress the risk-transition region.
PLOT_INDEX_QUANTILE = 0.95
# Compare the original model with other monotone probability curves without
# changing the existing Logistic outputs used by downstream scripts.
CURVE_COMPARISON_ENABLED = True
CURVE_COMPARISON_BOOTSTRAP_REPEATS = BOOTSTRAP_REPEATS
CURVATURE_PEAK_MIN_PROMINENCE_FRACTION = 0.01
# ======================================================================


BIN_OUTPUT_CSV = OUTPUT_DIR / "storage_index_risk_bins.csv"
MODEL_OUTPUT_CSV = OUTPUT_DIR / "storage_index_risk_models.csv"
THRESHOLD_OUTPUT_CSV = OUTPUT_DIR / "storage_index_risk_thresholds.csv"
FIGURE_OUTPUT_PNG = OUTPUT_DIR / "storage_index_risk_envelope.png"
CURVE_COMPARISON_OUTPUT_CSV = (
    OUTPUT_DIR / "storage_index_risk_curve_comparison.csv"
)
CURVE_COMPARISON_POINTS_CSV = (
    OUTPUT_DIR / "storage_index_risk_curve_points.csv"
)
CURVE_COMPARISON_FIGURE_PNG = (
    OUTPUT_DIR / "storage_index_risk_curve_comparison.png"
)

CURVE_COMPARISON_TYPES = (
    "ordinary_logistic",
    "four_parameter_logistic",
    "richards_logistic",
    "gompertz",
    "weibull_survival",
    "hill_log_logistic",
    "lognormal_survival",
)

CURVE_DISPLAY_NAMES = {
    "ordinary_logistic": "Ordinary Logistic",
    "four_parameter_logistic": "Four-parameter Logistic",
    "richards_logistic": "Richards Logistic",
    "gompertz": "Gompertz",
    "weibull_survival": "Weibull survival",
    "hill_log_logistic": "Hill / Log-logistic",
    "lognormal_survival": "Lognormal survival",
}


@dataclass(frozen=True)
class RiskModel:
    direction: str
    event_count: int
    failure_count: int
    valid_bin_count: int
    floor_probability: float
    slope: float
    midpoint: float
    r_squared: float
    threshold: float
    threshold_ci_low: float
    threshold_ci_high: float
    bootstrap_successes: int
    equation: str
    status: str


def _validate_settings() -> None:
    if BIN_WIDTH <= 0:
        raise ValueError("BIN_WIDTH must be positive")
    if BINNING_METHOD not in {"quantile", "fixed_width"}:
        raise ValueError("BINNING_METHOD must be quantile or fixed_width")
    if QUANTILE_BIN_COUNT < 3:
        raise ValueError("QUANTILE_BIN_COUNT must be at least 3")
    if MIN_SAMPLES_PER_BIN <= 0:
        raise ValueError("MIN_SAMPLES_PER_BIN must be positive")
    if not 0 < CONFIDENCE_LEVEL < 1:
        raise ValueError("CONFIDENCE_LEVEL must be in (0, 1)")
    if not 0 < ENVELOPE_PROBABILITY_CAP < 1:
        raise ValueError("ENVELOPE_PROBABILITY_CAP must be in (0, 1)")
    if ENVELOPE_CONSTRAINT_TOLERANCE <= 0:
        raise ValueError("ENVELOPE_CONSTRAINT_TOLERANCE must be positive")
    if not 0 < MIN_ENVELOPE_AMPLITUDE < 1:
        raise ValueError("MIN_ENVELOPE_AMPLITUDE must be in (0, 1)")
    if OBSERVED_UNDERCOVERAGE_PENALTY < 0:
        raise ValueError(
            "OBSERVED_UNDERCOVERAGE_PENALTY cannot be negative"
        )
    if BOOTSTRAP_REPEATS < 0:
        raise ValueError("BOOTSTRAP_REPEATS cannot be negative")
    if CURVE_COMPARISON_BOOTSTRAP_REPEATS < 0:
        raise ValueError("CURVE_COMPARISON_BOOTSTRAP_REPEATS cannot be negative")
    if not 0 < CURVATURE_PEAK_MIN_PROMINENCE_FRACTION < 1:
        raise ValueError(
            "CURVATURE_PEAK_MIN_PROMINENCE_FRACTION must be in (0, 1)"
        )
    if not 0 <= MIN_BOOTSTRAP_MODEL_R_SQUARED < 1:
        raise ValueError(
            "MIN_BOOTSTRAP_MODEL_R_SQUARED must be in [0, 1)"
        )
    if MIN_BINS_FOR_CURVE < 3:
        raise ValueError("MIN_BINS_FOR_CURVE must be at least 3")
    if CURVE_GRID_POINTS < 500:
        raise ValueError("CURVE_GRID_POINTS must be at least 500")
    if not 0 < PLOT_INDEX_QUANTILE <= 1:
        raise ValueError("PLOT_INDEX_QUANTILE must be in (0, 1]")


def _load_results(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Storage-index result CSV not found: {path}")
    table = pd.read_csv(path, encoding="utf-8-sig")
    required = [INDEX_COLUMN, FAILURE_COLUMN, DIRECTION_COLUMN]
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError("Result CSV is missing columns: " + ", ".join(missing))

    operating_columns_present = [
        column in table.columns for column in OPERATING_LIMIT_COLUMNS
    ]
    if any(operating_columns_present) and not all(operating_columns_present):
        missing_operating = [
            column
            for column in OPERATING_LIMIT_COLUMNS
            if column not in table.columns
        ]
        raise ValueError(
            "Result CSV has an incomplete operating-level audit format; "
            "missing columns: " + ", ".join(missing_operating)
        )

    result = table.copy()
    result[INDEX_COLUMN] = pd.to_numeric(result[INDEX_COLUMN], errors="coerce")
    result[FAILURE_COLUMN] = pd.to_numeric(
        result[FAILURE_COLUMN], errors="coerce"
    )
    if all(operating_columns_present):
        for column in OPERATING_LIMIT_COLUMNS:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    result[DIRECTION_COLUMN] = (
        result[DIRECTION_COLUMN].astype(str).str.strip().str.lower()
    )
    valid = (
        np.isfinite(result[INDEX_COLUMN])
        & np.isfinite(result[FAILURE_COLUMN])
        & result[DIRECTION_COLUMN].ne("")
    )
    if all(operating_columns_present):
        for column in OPERATING_LIMIT_COLUMNS:
            valid &= np.isfinite(result[column])
    result = result.loc[valid].copy()
    if result.empty:
        raise ValueError("Result CSV contains no valid risk-analysis rows")
    if (result[INDEX_COLUMN] < 0).any():
        raise ValueError("storage_index cannot be negative")
    invalid_failure = ~result[FAILURE_COLUMN].isin([0, 1])
    if invalid_failure.any():
        values = sorted(result.loc[invalid_failure, FAILURE_COLUMN].unique())
        raise ValueError(f"Failure flag must be 0 or 1; found {values}")
    result[FAILURE_COLUMN] = result[FAILURE_COLUMN].astype(int)

    if all(operating_columns_present):
        invalid_limits = (
            result["failure_level_lower_limit_m"]
            >= result["failure_level_upper_limit_m"]
        )
        if invalid_limits.any():
            raise ValueError(
                "Operating-level lower limit must be below upper limit"
            )
        invalid_extrema = (
            result["post_disturbance_min_level_m"]
            > result["post_disturbance_max_level_m"]
        )
        if invalid_extrema.any():
            raise ValueError(
                "Post-disturbance minimum level cannot exceed maximum level"
            )

        recalculated_failure = (
            (
                result["post_disturbance_min_level_m"]
                < result["failure_level_lower_limit_m"] - 1.0e-12
            )
            | (
                result["post_disturbance_max_level_m"]
                > result["failure_level_upper_limit_m"] + 1.0e-12
            )
        ).astype(int)
        inconsistent = result[FAILURE_COLUMN].ne(recalculated_failure)
        if inconsistent.any():
            identity_columns = [
                column
                for column in ("case_name", "pool_id")
                if column in result.columns
            ]
            examples = (
                result.loc[inconsistent, identity_columns]
                .head(5)
                .to_dict(orient="records")
                if identity_columns
                else []
            )
            raise ValueError(
                "Failure flags are inconsistent with the operating-level "
                f"limits in {int(inconsistent.sum())} rows; examples: "
                f"{examples}"
            )
        if "pre_disturbance_baseline_level_m" in result.columns:
            result["pre_disturbance_baseline_level_m"] = pd.to_numeric(
                result["pre_disturbance_baseline_level_m"],
                errors="coerce",
            )
            baseline_is_valid = (
                np.isfinite(result["pre_disturbance_baseline_level_m"])
                & (
                    result["pre_disturbance_baseline_level_m"]
                    >= result["failure_level_lower_limit_m"] - 1.0e-12
                )
                & (
                    result["pre_disturbance_baseline_level_m"]
                    <= result["failure_level_upper_limit_m"] + 1.0e-12
                )
            )
            excluded_count = int((~baseline_is_valid).sum())
            result = result.loc[baseline_is_valid].copy()
            result.attrs["excluded_pre_disturbance_outside_limits"] = (
                excluded_count
            )
            if result.empty:
                raise ValueError(
                    "All result rows have pre-disturbance baseline levels "
                    "outside their allowed ranges"
                )
    return result


def _fixed_bin_edges(values: np.ndarray) -> np.ndarray:
    minimum = float(np.nanmin(values))
    maximum = float(np.nanmax(values))
    lower = math.floor(minimum / BIN_WIDTH) * BIN_WIDTH
    upper = math.ceil(maximum / BIN_WIDTH) * BIN_WIDTH
    if upper <= maximum + 1.0e-12:
        upper += BIN_WIDTH
    if upper <= lower:
        upper = lower + BIN_WIDTH
    count = max(1, int(round((upper - lower) / BIN_WIDTH)))
    return lower + np.arange(count + 1, dtype=float) * BIN_WIDTH


def _bin_edges(values: np.ndarray) -> np.ndarray:
    if BINNING_METHOD == "fixed_width":
        return _fixed_bin_edges(values)
    quantiles = np.linspace(0.0, 1.0, QUANTILE_BIN_COUNT + 1)
    edges = np.unique(np.quantile(values, quantiles))
    if len(edges) < 4:
        raise ValueError("Storage-index values cannot form at least three bins")
    edges[-1] = np.nextafter(edges[-1], math.inf)
    return edges


def _wilson_interval(
    failures: int,
    total: int,
) -> tuple[float, float]:
    if total <= 0:
        return math.nan, math.nan
    alpha = 1.0 - CONFIDENCE_LEVEL
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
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


def _wilson_upper_bound(
    failures: int,
    total: int,
    confidence_level: float,
) -> float:
    """One-sided Wilson upper bound for a binomial probability."""
    if total <= 0:
        return math.nan
    z = NormalDist().inv_cdf(confidence_level)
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
    return min(1.0, center + half_width)


def _bin_direction(
    table: pd.DataFrame,
    direction: str,
    edges: np.ndarray,
) -> pd.DataFrame:
    subset = table.loc[table[DIRECTION_COLUMN] == direction].copy()
    categories = pd.cut(
        subset[INDEX_COLUMN],
        bins=edges,
        right=False,
        include_lowest=True,
    )
    subset["_risk_bin"] = categories
    grouped = subset.groupby("_risk_bin", observed=True)[FAILURE_COLUMN]

    rows: list[dict[str, object]] = []
    for interval, flags in grouped:
        total = int(flags.count())
        if total < MIN_SAMPLES_PER_BIN:
            continue
        failures = int(flags.sum())
        ci_low, ci_high = _wilson_interval(failures, total)
        representative_alpha = float(
            subset.loc[flags.index, INDEX_COLUMN].median()
        )
        rows.append(
            {
                "disturbance_direction": direction,
                "bin_left": float(interval.left),
                "bin_right": float(interval.right),
                "bin_center": representative_alpha,
                "sample_count": total,
                "failure_count": failures,
                "failure_probability": failures / total,
                "confidence_level": CONFIDENCE_LEVEL,
                "failure_probability_ci_low": ci_low,
                "failure_probability_ci_high": ci_high,
            }
        )
    bins = pd.DataFrame(rows)
    if bins.empty:
        return bins
    bins = bins.sort_values("bin_center").reset_index(drop=True)
    # This column is replaced by the pointwise bootstrap upper boundary in
    # main(). Wilson limits remain available as bin-level uncertainty bars.
    bins["risk_upper_envelope"] = bins["failure_probability_ci_high"]
    return bins


def _unpack_curve_parameters(theta: np.ndarray) -> tuple[float, float, float]:
    floor_probability = float(expit(theta[0]))
    slope = float(math.exp(float(np.clip(theta[1], -12.0, 12.0))))
    midpoint = float(theta[2])
    return floor_probability, slope, midpoint


def _risk_curve(
    alpha: np.ndarray,
    floor_probability: float,
    slope: float,
    midpoint: float,
) -> np.ndarray:
    return floor_probability + (1.0 - floor_probability) * expit(
        -slope * (alpha - midpoint)
    )


def _fit_upper_curve(
    bins: pd.DataFrame,
    probability_column: str = "risk_upper_envelope",
) -> tuple[float, float, float, float]:
    if len(bins) < MIN_BINS_FOR_CURVE:
        raise ValueError(
            f"At least {MIN_BINS_FOR_CURVE} populated bins are required "
            "to fit the upper risk boundary"
        )
    x = bins["bin_center"].to_numpy(dtype=float)
    y = bins[probability_column].to_numpy(dtype=float)
    weights = np.sqrt(bins["sample_count"].to_numpy(dtype=float))
    x_span = max(float(np.ptp(x)), BIN_WIDTH)
    floor_initial = float(np.clip(y[-1], 1.0e-4, 1.0 - 1.0e-4))

    def residual(theta: np.ndarray) -> np.ndarray:
        floor_probability, slope, midpoint = _unpack_curve_parameters(theta)
        return weights * (
            _risk_curve(x, floor_probability, slope, midpoint) - y
        )

    lower_bounds = np.array([-12.0, -12.0, float(x.min())])
    upper_bounds = np.array([12.0, 12.0, float(x.max())])
    transition_target = floor_initial + 0.5 * (1.0 - floor_initial)
    transition_midpoint = float(x[np.argmin(np.abs(y - transition_target))])
    midpoint_starts = np.unique(
        np.concatenate(
            (
                np.quantile(x, [0.25, 0.5, 0.75]),
                np.asarray([transition_midpoint]),
            )
        )
    )
    slope_starts = np.asarray(
        [0.1, 0.25, 0.5, 1.0, 2.0, 4.0], dtype=float
    )
    candidates = []
    for midpoint_start in midpoint_starts:
        for slope_start in slope_starts:
            fitted = least_squares(
                residual,
                np.array(
                    [
                        logit(floor_initial),
                        math.log(slope_start),
                        midpoint_start,
                    ]
                ),
                bounds=(lower_bounds, upper_bounds),
                loss="soft_l1",
                max_nfev=5000,
            )
            if fitted.success and np.all(np.isfinite(fitted.x)):
                candidates.append(fitted)
    if not candidates:
        raise RuntimeError("Risk-curve fit did not converge")
    fitted = min(candidates, key=lambda candidate: candidate.cost)
    floor_probability, slope, midpoint = _unpack_curve_parameters(fitted.x)
    predicted = _risk_curve(x, floor_probability, slope, midpoint)
    weighted_mean = float(np.average(y, weights=weights))
    residual_sum = float(np.sum(weights * (y - predicted) ** 2))
    total_sum = float(np.sum(weights * (y - weighted_mean) ** 2))
    r_squared = 1.0 - residual_sum / total_sum if total_sum > 0 else math.nan
    return floor_probability, slope, midpoint, r_squared


def _curve_threshold(
    floor_probability: float,
    slope: float,
    midpoint: float,
    alpha_min: float,
    alpha_max: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    grid = np.linspace(alpha_min, alpha_max, CURVE_GRID_POINTS)
    logistic = expit(-slope * (grid - midpoint))
    amplitude = 1.0 - floor_probability
    first_derivative = -amplitude * slope * logistic * (1.0 - logistic)
    second_derivative = (
        amplitude
        * slope**2
        * logistic
        * (1.0 - logistic)
        * (1.0 - 2.0 * logistic)
    )
    curvature = np.abs(second_derivative) / (
        1.0 + first_derivative**2
    ) ** 1.5
    maximum = float(np.nanmax(curvature))
    if not np.isfinite(maximum) or maximum <= 1.0e-12:
        raise ValueError("Fitted upper risk boundary has no identifiable curvature")
    # Use the curvature maximum on the larger-alpha,
    # declining-to-low-risk side of the fitted envelope.
    right_side = np.flatnonzero(grid >= midpoint)
    if not len(right_side):
        raise ValueError(
            "Fitted risk envelope has no supported right-side transition"
        )
    threshold_index = int(
        right_side[np.argmax(curvature[right_side])]
    )
    fitted_probability = _risk_curve(
        grid, floor_probability, slope, midpoint
    )
    return float(grid[threshold_index]), grid, fitted_probability, curvature


def _fit_direction(
    table: pd.DataFrame,
    direction: str,
    edges: np.ndarray,
) -> tuple[pd.DataFrame, RiskModel, np.ndarray, np.ndarray, np.ndarray]:
    bins = _bin_direction(table, direction, edges)
    subset = table.loc[table[DIRECTION_COLUMN] == direction]
    failure_count = int(subset[FAILURE_COLUMN].sum())
    if failure_count in {0, len(subset)}:
        status = (
            "no_failures_observed"
            if failure_count == 0
            else "all_events_failed"
        )
        model = RiskModel(
            direction=direction,
            event_count=len(subset),
            failure_count=failure_count,
            valid_bin_count=len(bins),
            floor_probability=math.nan,
            slope=math.nan,
            midpoint=math.nan,
            r_squared=math.nan,
            threshold=math.nan,
            threshold_ci_low=math.nan,
            threshold_ci_high=math.nan,
            bootstrap_successes=0,
            equation="",
            status=status,
        )
        empty = np.asarray([], dtype=float)
        return bins, model, empty, empty, empty

    floor_probability, slope, midpoint, r_squared = _fit_upper_curve(
        bins,
        probability_column="failure_probability",
    )
    alpha_min = float(bins["bin_left"].min())
    alpha_max = float(bins["bin_right"].max())
    threshold, grid, fitted_probability, curvature = _curve_threshold(
        floor_probability,
        slope,
        midpoint,
        alpha_min,
        alpha_max,
    )

    status_parts: list[str] = []
    if len(subset) < 100:
        status_parts.append("exploratory_low_sample")
    if threshold <= alpha_min + BIN_WIDTH or threshold >= alpha_max - BIN_WIDTH:
        status_parts.append("threshold_near_boundary")
    status = "ok" if not status_parts else ";".join(status_parts)
    equation = (
        "P_upper(alpha) = "
        f"{floor_probability:.10g} + (1 - {floor_probability:.10g}) / "
        f"(1 + exp({slope:.10g} * "
        f"(alpha - {midpoint:.10g})))"
    )
    model = RiskModel(
        direction=direction,
        event_count=len(subset),
        failure_count=int(subset[FAILURE_COLUMN].sum()),
        valid_bin_count=len(bins),
        floor_probability=floor_probability,
        slope=slope,
        midpoint=midpoint,
        r_squared=r_squared,
        threshold=threshold,
        threshold_ci_low=math.nan,
        threshold_ci_high=math.nan,
        bootstrap_successes=0,
        equation=equation,
        status=status,
    )
    return bins, model, grid, fitted_probability, curvature


def _central_curve_fit_metrics(
    bins: pd.DataFrame,
    model: RiskModel,
) -> dict[str, float]:
    metric_names = (
        "central_r_squared",
        "central_weighted_rmse",
        "central_weighted_mae",
        "central_max_absolute_error",
        "central_binomial_log_loss",
    )
    if (
        bins.empty
        or not np.isfinite(model.floor_probability)
        or not np.isfinite(model.slope)
        or not np.isfinite(model.midpoint)
    ):
        return {name: math.nan for name in metric_names}

    alpha = bins["bin_center"].to_numpy(dtype=float)
    observed = bins["failure_probability"].to_numpy(dtype=float)
    sample_count = bins["sample_count"].to_numpy(dtype=float)
    failure_count = bins["failure_count"].to_numpy(dtype=float)
    predicted = _risk_curve(
        alpha,
        model.floor_probability,
        model.slope,
        model.midpoint,
    )
    valid = (
        np.isfinite(alpha)
        & np.isfinite(observed)
        & np.isfinite(sample_count)
        & np.isfinite(failure_count)
        & np.isfinite(predicted)
        & (sample_count > 0.0)
    )
    if not valid.any():
        return {name: math.nan for name in metric_names}

    observed = observed[valid]
    sample_count = sample_count[valid]
    failure_count = failure_count[valid]
    predicted = predicted[valid]
    residual = predicted - observed
    total = float(sample_count.sum())
    weighted_rmse = math.sqrt(
        float(np.sum(sample_count * residual**2)) / total
    )
    weighted_mae = float(np.sum(sample_count * np.abs(residual))) / total
    maximum_absolute_error = float(np.max(np.abs(residual)))

    clipped_probability = np.clip(predicted, 1.0e-12, 1.0 - 1.0e-12)
    binomial_log_loss = -float(
        np.sum(
            failure_count * np.log(clipped_probability)
            + (sample_count - failure_count)
            * np.log1p(-clipped_probability)
        )
    ) / total
    return {
        "central_r_squared": float(model.r_squared),
        "central_weighted_rmse": weighted_rmse,
        "central_weighted_mae": weighted_mae,
        "central_max_absolute_error": maximum_absolute_error,
        "central_binomial_log_loss": binomial_log_loss,
    }


def _bootstrap_direction_models(
    table: pd.DataFrame,
    direction: str,
    edges: np.ndarray,
    evaluation_alpha: np.ndarray,
    random_source: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    subset = table.loc[table[DIRECTION_COLUMN] == direction].reset_index(drop=True)
    failure_count = int(subset[FAILURE_COLUMN].sum())
    if failure_count in {0, len(subset)}:
        return (
            np.asarray([], dtype=float),
            np.empty((0, len(evaluation_alpha)), dtype=float),
            np.empty((0, 3), dtype=float),
        )
    thresholds: list[float] = []
    predictions: list[np.ndarray] = []
    parameters: list[tuple[float, float, float]] = []
    for _ in range(BOOTSTRAP_REPEATS):
        sample_indices = random_source.integers(0, len(subset), len(subset))
        sample = subset.iloc[sample_indices]
        try:
            bins = _bin_direction(sample, direction, edges)
            floor_probability, slope, midpoint, r_squared = _fit_upper_curve(
                bins,
                probability_column="failure_probability",
            )
            if (
                not np.isfinite(r_squared)
                or r_squared < MIN_BOOTSTRAP_MODEL_R_SQUARED
            ):
                continue
            threshold, _, _, _ = _curve_threshold(
                floor_probability,
                slope,
                midpoint,
                float(bins["bin_left"].min()),
                float(bins["bin_right"].max()),
            )
        except (ValueError, RuntimeError, FloatingPointError):
            continue
        if np.isfinite(threshold):
            thresholds.append(threshold)
            predictions.append(
                _risk_curve(
                    evaluation_alpha,
                    floor_probability,
                    slope,
                    midpoint,
                )
            )
            parameters.append((floor_probability, slope, midpoint))
    prediction_array = (
        np.vstack(predictions)
        if predictions
        else np.empty((0, len(evaluation_alpha)), dtype=float)
    )
    parameter_array = (
        np.asarray(parameters, dtype=float)
        if parameters
        else np.empty((0, 3), dtype=float)
    )
    return (
        np.asarray(thresholds, dtype=float),
        prediction_array,
        parameter_array,
    )


def _simultaneous_upper_risk_boundary(
    fitted_probability: np.ndarray,
    bootstrap_predictions: np.ndarray,
    familywise_confidence_level: float,
) -> np.ndarray:
    """Construct a one-sided simultaneous upper band on a fixed alpha grid."""
    fitted_probability = np.asarray(fitted_probability, dtype=float)
    if (
        len(bootstrap_predictions) < 2
        or bootstrap_predictions.shape[1] != len(fitted_probability)
    ):
        return np.full_like(fitted_probability, np.nan)

    pointwise_standard_error = np.std(
        bootstrap_predictions,
        axis=0,
        ddof=1,
    )
    usable = (
        np.isfinite(pointwise_standard_error)
        & (pointwise_standard_error > 1.0e-12)
        & np.isfinite(fitted_probability)
    )
    if not np.any(usable):
        return np.full_like(fitted_probability, np.nan)

    standardized_deviation = np.full(
        bootstrap_predictions.shape,
        -np.inf,
        dtype=float,
    )
    standardized_deviation[:, usable] = (
        bootstrap_predictions[:, usable] - fitted_probability[usable]
    ) / pointwise_standard_error[usable]
    maximum_deviation = np.max(standardized_deviation, axis=1)
    maximum_deviation = maximum_deviation[np.isfinite(maximum_deviation)]
    if not len(maximum_deviation):
        return np.full_like(fitted_probability, np.nan)

    critical_value = max(
        0.0,
        float(
            np.quantile(
                maximum_deviation,
                familywise_confidence_level,
            )
        ),
    )
    upper_boundary = fitted_probability.copy()
    upper_boundary[usable] += (
        critical_value * pointwise_standard_error[usable]
    )
    upper_boundary = np.clip(upper_boundary, 0.0, 1.0)
    upper_boundary = np.maximum(upper_boundary, fitted_probability)
    # The modeled failure risk is non-increasing. Use the least
    # non-increasing majorant so sampling noise in the standard errors does
    # not make the displayed upper risk boundary rise with alpha.
    upper_boundary = np.maximum.accumulate(upper_boundary[::-1])[::-1]
    return upper_boundary


def _calibrate_upper_boundary_to_empirical_bins(
    evaluation_alpha: np.ndarray,
    fitted_probability: np.ndarray,
    model_upper_boundary: np.ndarray,
    bins: pd.DataFrame,
    direction_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Make the plotted envelope cover family-wise binomial upper bounds."""
    comparison_count = max(direction_count * len(bins), 1)
    comparison_confidence_level = 1.0 - (
        (1.0 - CONFIDENCE_LEVEL) / comparison_count
    )
    empirical_upper = np.asarray(
        [
            _wilson_upper_bound(
                int(row.failure_count),
                int(row.sample_count),
                comparison_confidence_level,
            )
            for row in bins.itertuples(index=False)
        ],
        dtype=float,
    )
    # The smallest non-increasing sequence that is no lower than every
    # family-wise empirical upper bound.
    empirical_upper = np.maximum.accumulate(empirical_upper[::-1])[::-1]
    bin_centers = bins["bin_center"].to_numpy(dtype=float)
    empirical_boundary = np.interp(
        evaluation_alpha,
        bin_centers,
        empirical_upper,
        left=empirical_upper[0],
        right=empirical_upper[-1],
    )

    usable_model_boundary = np.where(
        np.isfinite(model_upper_boundary),
        model_upper_boundary,
        fitted_probability,
    )
    calibrated_boundary = np.maximum(
        usable_model_boundary,
        empirical_boundary,
    )
    calibrated_boundary = np.maximum(
        calibrated_boundary,
        fitted_probability,
    )
    calibrated_boundary = np.clip(calibrated_boundary, 0.0, 1.0)
    calibrated_boundary = np.maximum.accumulate(
        calibrated_boundary[::-1]
    )[::-1]
    return calibrated_boundary, empirical_upper


def _fit_smooth_simultaneous_upper_envelope(
    bins: pd.DataFrame,
    base_model: RiskModel,
    evaluation_alpha: np.ndarray,
    raw_upper_boundary: np.ndarray,
    bootstrap_successes: int,
) -> tuple[RiskModel, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a smooth monotone curve constrained above the simultaneous UCB."""
    if (
        len(evaluation_alpha) < MIN_BINS_FOR_CURVE
        or len(evaluation_alpha) != len(raw_upper_boundary)
        or not np.all(np.isfinite(raw_upper_boundary))
    ):
        raise ValueError("A valid simultaneous upper boundary is required")

    constraint_upper = np.minimum(
        raw_upper_boundary,
        ENVELOPE_PROBABILITY_CAP,
    )
    bin_centers = bins["bin_center"].to_numpy(dtype=float)
    bin_targets = np.interp(
        bin_centers,
        evaluation_alpha,
        constraint_upper,
    )
    observed_probability = bins["failure_probability"].to_numpy(dtype=float)
    bin_weights = bins["sample_count"].to_numpy(dtype=float)
    bin_weights = bin_weights / float(np.sum(bin_weights))

    initial_bins = bins.copy()
    initial_bins["risk_upper_envelope"] = bin_targets
    initial_floor, initial_slope, initial_midpoint, _ = _fit_upper_curve(
        initial_bins,
        probability_column="risk_upper_envelope",
    )

    def predict(
        alpha: np.ndarray,
        parameters: np.ndarray,
    ) -> np.ndarray:
        return _risk_curve(
            alpha,
            float(parameters[0]),
            float(parameters[1]),
            float(parameters[2]),
        )

    def objective(parameters: np.ndarray) -> float:
        predicted_bins = predict(bin_centers, parameters)
        bin_difference = predicted_bins - bin_targets
        grid_difference = predict(
            evaluation_alpha,
            parameters,
        ) - constraint_upper
        observed_undercoverage = np.maximum(
            observed_probability - predicted_bins,
            0.0,
        )
        return float(
            np.sum(bin_weights * bin_difference**2)
            + 0.05 * np.mean(grid_difference**2)
            + OBSERVED_UNDERCOVERAGE_PENALTY
            * np.sum(bin_weights * observed_undercoverage**2)
        )

    def feasible_floor(slope_value: float, midpoint_value: float) -> float:
        zero_floor = expit(
            -slope_value * (evaluation_alpha - midpoint_value)
        )
        denominator = 1.0 - zero_floor
        required = np.zeros_like(constraint_upper)
        usable = denominator > 1.0e-12
        required[usable] = (
            constraint_upper[usable] - zero_floor[usable]
        ) / denominator[usable]
        required[~usable] = np.where(
            constraint_upper[~usable] <= zero_floor[~usable] + 1.0e-12,
            0.0,
            1.0,
        )
        return float(
            np.clip(
                np.max(required),
                0.0,
                1.0 - 1.0e-9,
            )
        )

    alpha_min = float(evaluation_alpha[0])
    alpha_max = float(evaluation_alpha[-1])
    slope_midpoint_starts = [
        (initial_slope, initial_midpoint),
        (base_model.slope, base_model.midpoint),
        (0.5 * initial_slope, initial_midpoint),
        (1.5 * initial_slope, initial_midpoint),
        (0.5, initial_midpoint),
        (1.0, initial_midpoint),
        (2.0, initial_midpoint),
        (4.0, initial_midpoint),
        (8.0, initial_midpoint),
        (initial_slope, float(np.quantile(bin_centers, 0.40))),
        (initial_slope, float(np.quantile(bin_centers, 0.60))),
    ]
    starts = [
        np.asarray(
            [
                max(
                    initial_floor,
                    feasible_floor(slope_value, midpoint_value),
                ),
                slope_value,
                midpoint_value,
            ],
            dtype=float,
        )
        for slope_value, midpoint_value in slope_midpoint_starts
    ]
    parameter_bounds = [
        (0.0, 1.0 - 1.0e-9),
        (1.0e-4, 20.0),
        (alpha_min, alpha_max),
    ]
    candidates = []
    for start in starts:
        fitted = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=parameter_bounds,
            constraints={
                "type": "ineq",
                "fun": lambda parameters: (
                    predict(evaluation_alpha, parameters)
                    - constraint_upper
                ),
            },
            options={"maxiter": 3000, "ftol": 1.0e-12},
        )
        fitted_boundary = (
            predict(evaluation_alpha, fitted.x)
            if np.all(np.isfinite(fitted.x))
            else np.asarray([], dtype=float)
        )
        if (
            np.all(np.isfinite(fitted.x))
            and np.isfinite(fitted.fun)
            and len(fitted_boundary)
            and np.min(fitted_boundary - constraint_upper)
            >= -ENVELOPE_CONSTRAINT_TOLERANCE
            and 1.0 - float(fitted.x[0])
            >= MIN_ENVELOPE_AMPLITUDE
        ):
            candidates.append(fitted)
    if not candidates:
        raise RuntimeError(
            "Constrained simultaneous risk-envelope fit did not converge"
        )

    fitted = min(candidates, key=lambda candidate: candidate.fun)
    floor_probability, slope, midpoint = (
        float(fitted.x[0]),
        float(fitted.x[1]),
        float(fitted.x[2]),
    )
    if 1.0 - floor_probability < MIN_ENVELOPE_AMPLITUDE:
        raise RuntimeError(
            "Risk-envelope fit collapsed to a near-constant probability"
        )
    threshold, grid, fitted_probability, curvature = _curve_threshold(
        floor_probability,
        slope,
        midpoint,
        alpha_min,
        alpha_max,
    )
    fitted_at_bins = _risk_curve(
        bin_centers,
        floor_probability,
        slope,
        midpoint,
    )
    weighted_mean = float(
        np.average(bin_targets, weights=bin_weights)
    )
    residual_sum = float(
        np.sum(bin_weights * (bin_targets - fitted_at_bins) ** 2)
    )
    total_sum = float(
        np.sum(bin_weights * (bin_targets - weighted_mean) ** 2)
    )
    r_squared = (
        1.0 - residual_sum / total_sum if total_sum > 0 else math.nan
    )
    if not np.isfinite(r_squared) or r_squared < 0:
        raise RuntimeError(
            "Risk-envelope fit has unacceptable goodness of fit"
        )

    status_parts: list[str] = []
    if base_model.event_count < 100:
        status_parts.append("exploratory_low_sample")
    if threshold <= alpha_min + BIN_WIDTH or threshold >= alpha_max - BIN_WIDTH:
        status_parts.append("threshold_near_boundary")
    status = "ok" if not status_parts else ";".join(status_parts)
    equation = (
        "P_upper(alpha) = "
        f"{floor_probability:.10g} + (1 - {floor_probability:.10g}) / "
        f"(1 + exp({slope:.10g} * "
        f"(alpha - {midpoint:.10g})))"
    )
    model = RiskModel(
        direction=base_model.direction,
        event_count=base_model.event_count,
        failure_count=base_model.failure_count,
        valid_bin_count=len(bins),
        floor_probability=floor_probability,
        slope=slope,
        midpoint=midpoint,
        r_squared=r_squared,
        threshold=threshold,
        threshold_ci_low=math.nan,
        threshold_ci_high=math.nan,
        bootstrap_successes=bootstrap_successes,
        equation=equation,
        status=status,
    )
    return model, grid, fitted_probability, curvature


def _fit_bootstrap_upper_boundary(
    bins: pd.DataFrame,
    base_model: RiskModel,
    bootstrap_predictions: np.ndarray,
) -> tuple[RiskModel, np.ndarray, np.ndarray, np.ndarray]:
    if len(bootstrap_predictions):
        bins["risk_upper_envelope"] = np.quantile(
            bootstrap_predictions,
            CONFIDENCE_LEVEL,
            axis=0,
        )
    floor_probability, slope, midpoint, r_squared = _fit_upper_curve(
        bins,
        probability_column="risk_upper_envelope",
    )
    alpha_min = float(bins["bin_left"].min())
    alpha_max = float(bins["bin_right"].max())
    threshold, grid, fitted_probability, curvature = _curve_threshold(
        floor_probability,
        slope,
        midpoint,
        alpha_min,
        alpha_max,
    )

    status_parts: list[str] = []
    if base_model.event_count < 100:
        status_parts.append("exploratory_low_sample")
    if threshold <= alpha_min + BIN_WIDTH or threshold >= alpha_max - BIN_WIDTH:
        status_parts.append("threshold_near_boundary")
    status = "ok" if not status_parts else ";".join(status_parts)
    equation = (
        "P_upper(alpha) = "
        f"{floor_probability:.10g} + (1 - {floor_probability:.10g}) / "
        f"(1 + exp({slope:.10g} * "
        f"(alpha - {midpoint:.10g})))"
    )
    model = RiskModel(
        direction=base_model.direction,
        event_count=base_model.event_count,
        failure_count=base_model.failure_count,
        valid_bin_count=len(bins),
        floor_probability=floor_probability,
        slope=slope,
        midpoint=midpoint,
        r_squared=r_squared,
        threshold=threshold,
        threshold_ci_low=math.nan,
        threshold_ci_high=math.nan,
        bootstrap_successes=0,
        equation=equation,
        status=status,
    )
    return model, grid, fitted_probability, curvature


def _with_bootstrap_interval(
    model: RiskModel,
    bootstrap_thresholds: np.ndarray,
) -> RiskModel:
    if not np.isfinite(model.threshold):
        return model
    minimum_successes = max(30, int(0.1 * max(BOOTSTRAP_REPEATS, 1)))
    status = model.status
    if len(bootstrap_thresholds) >= minimum_successes:
        alpha = 1.0 - CONFIDENCE_LEVEL
        ci_low, ci_high = np.quantile(
            bootstrap_thresholds,
            [alpha / 2.0, 1.0 - alpha / 2.0],
        )
    else:
        ci_low = ci_high = math.nan
        status = (
            status + ";bootstrap_insufficient"
            if status != "ok"
            else "bootstrap_insufficient"
        )
    return RiskModel(
        **{
            **model.__dict__,
            "threshold_ci_low": float(ci_low),
            "threshold_ci_high": float(ci_high),
            "bootstrap_successes": int(len(bootstrap_thresholds)),
            "status": status,
        }
    )


def _shifted_envelope_bootstrap_thresholds(
    central_model: RiskModel,
    envelope_model: RiskModel,
    bootstrap_parameters: np.ndarray,
    alpha_min: float,
    alpha_max: float,
) -> np.ndarray:
    """First-order bootstrap propagation from central to envelope parameters."""
    if (
        len(bootstrap_parameters) == 0
        or not np.all(
            np.isfinite(
                [
                    central_model.floor_probability,
                    central_model.slope,
                    central_model.midpoint,
                    envelope_model.floor_probability,
                    envelope_model.slope,
                    envelope_model.midpoint,
                ]
            )
        )
    ):
        return np.asarray([], dtype=float)

    def transformed(
        floor_probability: np.ndarray | float,
        slope: np.ndarray | float,
        midpoint: np.ndarray | float,
    ) -> np.ndarray:
        floor_array = np.clip(
            np.asarray(floor_probability, dtype=float),
            1.0e-9,
            1.0 - 1.0e-9,
        )
        slope_array = np.clip(
            np.asarray(slope, dtype=float),
            1.0e-9,
            math.inf,
        )
        midpoint_array = np.asarray(midpoint, dtype=float)
        return np.column_stack(
            (
                np.log(floor_array / (1.0 - floor_array)),
                np.log(slope_array),
                midpoint_array,
            )
        )

    central_transformed = transformed(
        central_model.floor_probability,
        central_model.slope,
        central_model.midpoint,
    )[0]
    envelope_transformed = transformed(
        envelope_model.floor_probability,
        envelope_model.slope,
        envelope_model.midpoint,
    )[0]
    bootstrap_transformed = transformed(
        bootstrap_parameters[:, 0],
        bootstrap_parameters[:, 1],
        bootstrap_parameters[:, 2],
    )
    shifted = (
        envelope_transformed
        + bootstrap_transformed
        - central_transformed
    )
    thresholds: list[float] = []
    for logit_floor, log_slope, midpoint in shifted:
        floor_probability = float(expit(logit_floor))
        slope = float(math.exp(float(np.clip(log_slope, -12.0, 12.0))))
        try:
            threshold, _, _, _ = _curve_threshold(
                floor_probability,
                slope,
                float(midpoint),
                alpha_min,
                alpha_max,
            )
        except (ValueError, FloatingPointError):
            continue
        if np.isfinite(threshold):
            thresholds.append(threshold)
    return np.asarray(thresholds, dtype=float)


def _worst_case_threshold_interval(
    bootstrap_by_direction: dict[str, np.ndarray],
    directions: list[str],
    random_source: np.random.Generator,
) -> tuple[float, float]:
    arrays = [
        bootstrap_by_direction[direction]
        for direction in directions
        if direction in bootstrap_by_direction
        and len(bootstrap_by_direction[direction])
    ]
    if len(arrays) != len(directions) or not arrays:
        return math.nan, math.nan
    paired_count = min(len(values) for values in arrays)
    paired = np.vstack(
        [
            random_source.choice(values, paired_count, replace=True)
            for values in arrays
        ]
    )
    worst_bootstrap = np.max(paired, axis=0)
    alpha = 1.0 - CONFIDENCE_LEVEL
    ci_low, ci_high = np.quantile(
        worst_bootstrap,
        [alpha / 2.0, 1.0 - alpha / 2.0],
    )
    return float(ci_low), float(ci_high)


def _comparison_asymptotes(
    curve_type: str,
    theta: np.ndarray,
) -> tuple[float, float, int]:
    floor_probability = float(expit(theta[0]))
    if curve_type == "ordinary_logistic":
        return floor_probability, 1.0, 1
    upper_fraction = float(expit(theta[1]))
    upper_probability = floor_probability + (
        1.0 - floor_probability
    ) * upper_fraction
    return floor_probability, upper_probability, 2


def _comparison_predict(
    curve_type: str,
    alpha: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    alpha = np.asarray(alpha, dtype=float)
    floor_probability, upper_probability, offset = _comparison_asymptotes(
        curve_type, theta
    )
    amplitude = upper_probability - floor_probability

    if curve_type in {
        "ordinary_logistic",
        "four_parameter_logistic",
    }:
        slope = math.exp(float(np.clip(theta[offset], -12.0, 12.0)))
        midpoint = float(theta[offset + 1])
        normalized = expit(-slope * (alpha - midpoint))
    elif curve_type == "richards_logistic":
        slope = math.exp(float(np.clip(theta[offset], -12.0, 12.0)))
        location = float(theta[offset + 1])
        shape = math.exp(float(np.clip(theta[offset + 2], -8.0, 8.0)))
        z = slope * (alpha - location)
        normalized = np.exp(-np.logaddexp(0.0, z) / shape)
    elif curve_type == "gompertz":
        slope = math.exp(float(np.clip(theta[offset], -12.0, 12.0)))
        location = float(theta[offset + 1])
        z = np.clip(slope * (alpha - location), -50.0, 50.0)
        normalized = np.exp(-np.exp(z))
    elif curve_type in {"weibull_survival", "hill_log_logistic"}:
        scale = math.exp(float(theta[offset]))
        shape = math.exp(float(np.clip(theta[offset + 1], -8.0, 8.0)))
        positive_alpha = np.maximum(alpha, np.finfo(float).tiny)
        log_ratio = np.log(positive_alpha) - math.log(scale)
        if curve_type == "weibull_survival":
            power = np.exp(np.clip(shape * log_ratio, -50.0, 50.0))
            normalized = np.exp(-power)
        else:
            normalized = expit(-shape * log_ratio)
        normalized = np.where(alpha <= 0.0, 1.0, normalized)
    elif curve_type == "lognormal_survival":
        mu = float(theta[offset])
        sigma = math.exp(float(np.clip(theta[offset + 1], -8.0, 8.0)))
        positive_alpha = np.maximum(alpha, np.finfo(float).tiny)
        normalized = ndtr(-(np.log(positive_alpha) - mu) / sigma)
        normalized = np.where(alpha <= 0.0, 1.0, normalized)
    else:
        raise ValueError(f"Unsupported comparison curve: {curve_type}")
    return np.clip(floor_probability + amplitude * normalized, 0.0, 1.0)


def _comparison_parameter_bounds(
    curve_type: str,
    alpha: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    alpha = np.asarray(alpha, dtype=float)
    alpha_min = float(np.min(alpha))
    alpha_max = float(np.max(alpha))
    positive = alpha[alpha > 0.0]
    minimum_positive = (
        float(np.min(positive)) if len(positive) else max(BIN_WIDTH, 1.0e-6)
    )
    scale_low = max(minimum_positive / 100.0, 1.0e-8)
    scale_high = max(alpha_max * 100.0, scale_low * 1000.0, 1.0)
    common_probability_bounds = [(-12.0, 12.0)]
    if curve_type != "ordinary_logistic":
        common_probability_bounds.append((-12.0, 12.0))

    if curve_type in {
        "ordinary_logistic",
        "four_parameter_logistic",
        "gompertz",
    }:
        remaining = [(-8.0, 10.0), (alpha_min, alpha_max)]
    elif curve_type == "richards_logistic":
        remaining = [
            (-8.0, 10.0),
            (alpha_min, alpha_max),
            (-4.0, 4.0),
        ]
    elif curve_type in {"weibull_survival", "hill_log_logistic"}:
        remaining = [
            (math.log(scale_low), math.log(scale_high)),
            (-4.0, 4.0),
        ]
    elif curve_type == "lognormal_survival":
        remaining = [
            (math.log(scale_low), math.log(scale_high)),
            (-4.0, 4.0),
        ]
    else:
        raise ValueError(f"Unsupported comparison curve: {curve_type}")
    bounds = common_probability_bounds + remaining
    return (
        np.asarray([item[0] for item in bounds], dtype=float),
        np.asarray([item[1] for item in bounds], dtype=float),
    )


def _comparison_parameter_degeneracy(
    curve_type: str,
    parameters: np.ndarray,
    alpha: np.ndarray,
) -> tuple[int, str]:
    """Flag structural curve parameters that are pinned to fitting bounds."""
    lower_bounds, upper_bounds = _comparison_parameter_bounds(curve_type, alpha)
    _, _, offset = _comparison_asymptotes(curve_type, parameters)
    structural_names = {
        "ordinary_logistic": ("slope", "location_parameter"),
        "four_parameter_logistic": ("slope", "location_parameter"),
        "richards_logistic": ("slope", "location_parameter", "shape"),
        "gompertz": ("slope", "location_parameter"),
        "weibull_survival": ("scale", "shape"),
        "hill_log_logistic": ("scale", "shape"),
        "lognormal_survival": ("location_parameter", "sigma"),
    }[curve_type]
    reasons: list[str] = []
    relative_tolerance = 1.0e-4
    absolute_tolerance = 1.0e-8
    for parameter_index, parameter_name in enumerate(
        structural_names,
        start=offset,
    ):
        value = float(parameters[parameter_index])
        lower = float(lower_bounds[parameter_index])
        upper = float(upper_bounds[parameter_index])
        tolerance = max(
            relative_tolerance * max(upper - lower, 1.0),
            absolute_tolerance,
        )
        if value - lower <= tolerance:
            reasons.append(f"{parameter_name}_at_lower_bound")
        if upper - value <= tolerance:
            reasons.append(f"{parameter_name}_at_upper_bound")
    return int(bool(reasons)), ";".join(reasons) if reasons else "none"


def _comparison_initial_parameters(
    curve_type: str,
    alpha: np.ndarray,
    observed: np.ndarray,
) -> np.ndarray:
    floor_initial = float(np.clip(np.mean(observed[-3:]), 1.0e-4, 0.95))
    upper_initial = float(
        np.clip(max(np.mean(observed[:3]), floor_initial + 0.05), 0.05, 0.999)
    )
    upper_fraction = np.clip(
        (upper_initial - floor_initial) / max(1.0 - floor_initial, 1.0e-8),
        1.0e-4,
        1.0 - 1.0e-4,
    )
    target = floor_initial + 0.5 * (upper_initial - floor_initial)
    midpoint = float(alpha[np.argmin(np.abs(observed - target))])
    span = max(float(np.ptp(alpha)), BIN_WIDTH)
    slope = max(4.0 / span, 0.1)
    parameters = [logit(floor_initial)]
    if curve_type != "ordinary_logistic":
        parameters.append(logit(float(upper_fraction)))
    if curve_type in {
        "ordinary_logistic",
        "four_parameter_logistic",
        "gompertz",
    }:
        parameters.extend([math.log(slope), midpoint])
    elif curve_type == "richards_logistic":
        parameters.extend([math.log(slope), midpoint, 0.0])
    elif curve_type in {
        "weibull_survival",
        "hill_log_logistic",
        "lognormal_survival",
    }:
        parameters.extend([math.log(max(midpoint, 1.0e-6)), math.log(2.0)])
    else:
        raise ValueError(f"Unsupported comparison curve: {curve_type}")
    return np.asarray(parameters, dtype=float)


def _comparison_robust_cost(residual: np.ndarray) -> float:
    return float(np.sum(np.sqrt(1.0 + residual**2) - 1.0))


def _fit_comparison_curve(
    curve_type: str,
    bins: pd.DataFrame,
    random_source: np.random.Generator,
    initial_parameters: np.ndarray | None = None,
    global_search: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    alpha = bins["bin_center"].to_numpy(dtype=float)
    observed = bins["failure_probability"].to_numpy(dtype=float)
    weights = np.sqrt(bins["sample_count"].to_numpy(dtype=float))
    lower_bounds, upper_bounds = _comparison_parameter_bounds(curve_type, alpha)

    def residual(parameters: np.ndarray) -> np.ndarray:
        return weights * (
            _comparison_predict(curve_type, alpha, parameters) - observed
        )

    if initial_parameters is None:
        initial_parameters = _comparison_initial_parameters(
            curve_type, alpha, observed
        )
    initial_parameters = np.clip(
        np.asarray(initial_parameters, dtype=float),
        lower_bounds + 1.0e-10,
        upper_bounds - 1.0e-10,
    )
    starts = [initial_parameters]
    if global_search:
        seed = int(random_source.integers(0, np.iinfo(np.uint32).max))
        global_result = differential_evolution(
            lambda parameters: _comparison_robust_cost(residual(parameters)),
            list(zip(lower_bounds, upper_bounds)),
            seed=seed,
            popsize=18,
            maxiter=700,
            tol=1.0e-9,
            polish=False,
            workers=1,
        )
        if np.all(np.isfinite(global_result.x)):
            starts.insert(0, global_result.x)

    candidates = []
    for start in starts:
        fitted = least_squares(
            residual,
            start,
            bounds=(lower_bounds, upper_bounds),
            loss="soft_l1",
            max_nfev=10000,
        )
        if fitted.success and np.all(np.isfinite(fitted.x)):
            candidates.append(fitted)
    if not candidates:
        raise RuntimeError(f"{curve_type} fit did not converge")
    fitted = min(candidates, key=lambda candidate: candidate.cost)
    predicted = _comparison_predict(curve_type, alpha, fitted.x)
    weighted_mean = float(np.average(observed, weights=weights))
    residual_sum = float(np.sum(weights * (observed - predicted) ** 2))
    total_sum = float(np.sum(weights * (observed - weighted_mean) ** 2))
    r_squared = 1.0 - residual_sum / total_sum if total_sum > 0 else math.nan
    return fitted.x, predicted, r_squared


def _comparison_evaluation_grid(
    alpha_min: float,
    alpha_max: float,
) -> np.ndarray:
    linear_count = max(CURVE_GRID_POINTS // 2, 250)
    linear_grid = np.linspace(alpha_min, alpha_max, linear_count)
    if alpha_max <= 0.0:
        return linear_grid
    positive_min = (
        alpha_min
        if alpha_min > 0.0
        else max(alpha_max * 1.0e-8, 1.0e-10)
    )
    if positive_min >= alpha_max:
        return linear_grid
    logarithmic_count = max(CURVE_GRID_POINTS - linear_count, 250)
    logarithmic_grid = np.geomspace(
        positive_min,
        alpha_max,
        logarithmic_count,
    )
    return np.unique(
        np.concatenate(([alpha_min], linear_grid, logarithmic_grid, [alpha_max]))
    )


def _side_curvature_peak(
    curvature: np.ndarray,
    side_indices: np.ndarray,
) -> int | None:
    if len(side_indices) < 5:
        return None
    side_curvature = curvature[side_indices]
    side_maximum = float(np.nanmax(side_curvature))
    if not np.isfinite(side_maximum) or side_maximum <= 1.0e-12:
        return None
    local_peaks, _ = find_peaks(
        side_curvature,
        prominence=max(
            CURVATURE_PEAK_MIN_PROMINENCE_FRACTION * side_maximum,
            1.0e-12,
        ),
        distance=5,
    )
    if not len(local_peaks):
        return None
    global_peaks = side_indices[local_peaks]
    return int(global_peaks[np.nanargmax(curvature[global_peaks])])


def _comparison_curve_threshold(
    curve_type: str,
    parameters: np.ndarray,
    alpha_min: float,
    alpha_max: float,
) -> tuple[
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
    float,
    float,
    str,
    str,
]:
    grid = _comparison_evaluation_grid(alpha_min, alpha_max)
    probability = _comparison_predict(curve_type, grid, parameters)
    floor_probability, upper_probability, _ = _comparison_asymptotes(
        curve_type, parameters
    )
    if upper_probability - floor_probability < MIN_ENVELOPE_AMPLITUDE:
        raise ValueError(f"{curve_type} collapsed to a near-constant curve")
    derivative_step = max((alpha_max - alpha_min) * 1.0e-6, 1.0e-7)
    interior = (
        (grid - derivative_step >= alpha_min)
        & (grid + derivative_step <= alpha_max)
    )
    first_derivative = np.full(len(grid), np.nan, dtype=float)
    second_derivative = np.full(len(grid), np.nan, dtype=float)
    if np.any(interior):
        centers = grid[interior]
        lower_probability = _comparison_predict(
            curve_type, centers - derivative_step, parameters
        )
        upper_probability_values = _comparison_predict(
            curve_type, centers + derivative_step, parameters
        )
        center_probability = probability[interior]
        first_derivative[interior] = (
            upper_probability_values - lower_probability
        ) / (2.0 * derivative_step)
        second_derivative[interior] = (
            upper_probability_values
            - 2.0 * center_probability
            + lower_probability
        ) / derivative_step**2
    curvature = np.abs(second_derivative) / (
        1.0 + first_derivative**2
    ) ** 1.5
    half_probability = floor_probability + 0.5 * (
        upper_probability - floor_probability
    )
    midpoint_index = int(np.argmin(np.abs(probability - half_probability)))
    midpoint = float(grid[midpoint_index])
    maximum_curvature = float(np.nanmax(curvature))
    if not np.isfinite(maximum_curvature) or maximum_curvature <= 1.0e-12:
        raise ValueError(f"{curve_type} has no identifiable curvature")
    amplitude = upper_probability - floor_probability
    active = (
        (probability > floor_probability + 0.001 * amplitude)
        & (probability < upper_probability - 0.001 * amplitude)
        & np.isfinite(second_derivative)
    )
    sign_changes = np.flatnonzero(
        active[:-1]
        & active[1:]
        & (second_derivative[:-1] < 0.0)
        & (second_derivative[1:] >= 0.0)
    )
    if not len(sign_changes):
        return (
            math.nan,
            grid,
            probability,
            curvature,
            midpoint,
            math.nan,
            math.nan,
            math.nan,
            "inflection_not_identified",
            "not_sigmoidal_in_supported_range",
        )
    decline_rate = np.maximum(-first_derivative, 0.0)
    crossing_index = int(
        sign_changes[
            np.nanargmax(
                np.maximum(
                    decline_rate[sign_changes],
                    decline_rate[sign_changes + 1],
                )
            )
        ]
    )
    left_x = float(grid[crossing_index])
    right_x = float(grid[crossing_index + 1])
    left_d2 = float(second_derivative[crossing_index])
    right_d2 = float(second_derivative[crossing_index + 1])
    denominator = right_d2 - left_d2
    inflection_point = (
        left_x - left_d2 * (right_x - left_x) / denominator
        if abs(denominator) > 1.0e-20
        else 0.5 * (left_x + right_x)
    )
    inflection_index = int(np.argmin(np.abs(grid - inflection_point)))
    active_indices = np.flatnonzero(active)
    active_start = int(active_indices[0])
    active_end = int(active_indices[-1])
    left_indices = np.arange(active_start, inflection_index + 1, dtype=int)
    right_indices = np.arange(inflection_index, active_end + 1, dtype=int)
    left_index = _side_curvature_peak(curvature, left_indices)
    right_index = _side_curvature_peak(curvature, right_indices)
    left_peak = float(grid[left_index]) if left_index is not None else math.nan
    right_peak = (
        float(grid[right_index]) if right_index is not None else math.nan
    )
    if left_index is not None and right_index is not None:
        peak_status = "both_peaks_identified"
    elif left_index is None and right_index is not None:
        peak_status = "left_peak_missing"
    elif left_index is not None and right_index is None:
        peak_status = "right_peak_missing"
    else:
        peak_status = "both_peaks_missing"
    return (
        right_peak,
        grid,
        probability,
        curvature,
        midpoint,
        float(inflection_point),
        left_peak,
        right_peak,
        peak_status,
        "sigmoidal",
    )


def _comparison_parameter_summary(
    curve_type: str,
    parameters: np.ndarray,
    midpoint: float,
) -> dict[str, float | str]:
    floor_probability, upper_probability, offset = _comparison_asymptotes(
        curve_type, parameters
    )
    slope = math.nan
    shape = math.nan
    scale = math.nan
    location = math.nan
    sigma = math.nan
    if curve_type in {
        "ordinary_logistic",
        "four_parameter_logistic",
        "gompertz",
    }:
        slope = math.exp(float(parameters[offset]))
        location = float(parameters[offset + 1])
    elif curve_type == "richards_logistic":
        slope = math.exp(float(parameters[offset]))
        location = float(parameters[offset + 1])
        shape = math.exp(float(parameters[offset + 2]))
    elif curve_type in {"weibull_survival", "hill_log_logistic"}:
        scale = math.exp(float(parameters[offset]))
        shape = math.exp(float(parameters[offset + 1]))
    elif curve_type == "lognormal_survival":
        location = float(parameters[offset])
        sigma = math.exp(float(parameters[offset + 1]))
        scale = math.exp(location)
    decoded = {
        "floor_probability": floor_probability,
        "upper_probability": upper_probability,
        "slope": slope,
        "midpoint": midpoint,
        "shape": shape,
        "scale": scale,
        "location_parameter": location,
        "sigma": sigma,
    }
    parameter_json = json.dumps(
        {
            key: value
            for key, value in decoded.items()
            if isinstance(value, (int, float)) and np.isfinite(value)
        },
        ensure_ascii=True,
        sort_keys=True,
    )
    return {**decoded, "parameters": parameter_json}


def _comparison_equation(curve_type: str) -> str:
    equations = {
        "ordinary_logistic": "pL + (1-pL)/(1+exp(k*(alpha-m)))",
        "four_parameter_logistic": "pL + (pU-pL)/(1+exp(k*(alpha-m)))",
        "richards_logistic": (
            "pL + (pU-pL)/(1+exp(k*(alpha-m)))^(1/nu)"
        ),
        "gompertz": "pL + (pU-pL)*exp(-exp(k*(alpha-m)))",
        "weibull_survival": "pL + (pU-pL)*exp(-(alpha/lambda)^beta)",
        "hill_log_logistic": (
            "pL + (pU-pL)/(1+(alpha/lambda)^beta)"
        ),
        "lognormal_survival": (
            "pL + (pU-pL)*(1-Phi((ln(alpha)-mu)/sigma))"
        ),
    }
    return equations[curve_type]


def _comparison_fit_metrics(
    bins: pd.DataFrame,
    predicted: np.ndarray,
    r_squared: float,
) -> dict[str, float]:
    observed = bins["failure_probability"].to_numpy(dtype=float)
    sample_count = bins["sample_count"].to_numpy(dtype=float)
    failure_count = bins["failure_count"].to_numpy(dtype=float)
    residual = predicted - observed
    total = float(sample_count.sum())
    clipped = np.clip(predicted, 1.0e-12, 1.0 - 1.0e-12)
    return {
        "central_r_squared": float(r_squared),
        "central_weighted_rmse": math.sqrt(
            float(np.sum(sample_count * residual**2)) / total
        ),
        "central_weighted_mae": (
            float(np.sum(sample_count * np.abs(residual))) / total
        ),
        "central_max_absolute_error": float(np.max(np.abs(residual))),
        "central_binomial_log_loss": -float(
            np.sum(
                failure_count * np.log(clipped)
                + (sample_count - failure_count) * np.log1p(-clipped)
            )
        )
        / total,
    }


def _grouped_binomial_log_likelihood(
    failure_count: np.ndarray,
    sample_count: np.ndarray,
    probability: np.ndarray,
) -> float:
    clipped = np.clip(
        np.asarray(probability, dtype=float),
        1.0e-12,
        1.0 - 1.0e-12,
    )
    failures = np.asarray(failure_count, dtype=float)
    samples = np.asarray(sample_count, dtype=float)
    return float(
        np.sum(
            failures * np.log(clipped)
            + (samples - failures) * np.log1p(-clipped)
        )
    )


def _comparison_likelihood_ratio_metrics(
    curve_type: str,
    bins: pd.DataFrame,
    fitted_parameters: np.ndarray,
) -> dict[str, float | int | str]:
    """Compare a binomial-MLE curve with a constant-risk null model."""
    alpha = bins["bin_center"].to_numpy(dtype=float)
    failures = bins["failure_count"].to_numpy(dtype=float)
    samples = bins["sample_count"].to_numpy(dtype=float)
    total = float(samples.sum())
    total_failures = float(failures.sum())
    null_probability = float(np.clip(total_failures / total, 1.0e-12, 1.0 - 1.0e-12))
    null_log_likelihood = _grouped_binomial_log_likelihood(
        failures,
        samples,
        np.full(len(samples), null_probability, dtype=float),
    )
    lower_bounds, upper_bounds = _comparison_parameter_bounds(curve_type, alpha)

    def negative_log_likelihood(parameters: np.ndarray) -> float:
        probability = _comparison_predict(curve_type, alpha, parameters)
        return -_grouped_binomial_log_likelihood(
            failures, samples, probability
        )

    start = np.clip(
        np.asarray(fitted_parameters, dtype=float),
        lower_bounds + 1.0e-10,
        upper_bounds - 1.0e-10,
    )
    fitted = minimize(
        negative_log_likelihood,
        start,
        method="L-BFGS-B",
        bounds=list(zip(lower_bounds, upper_bounds)),
        options={"maxiter": 20000, "ftol": 1.0e-12},
    )
    if fitted.success and np.all(np.isfinite(fitted.x)):
        likelihood_parameters = fitted.x
        fit_status = "ok"
    else:
        likelihood_parameters = start
        fit_status = "mle_fallback_to_curve_parameters"
    model_log_likelihood = _grouped_binomial_log_likelihood(
        failures,
        samples,
        _comparison_predict(curve_type, alpha, likelihood_parameters),
    )
    likelihood_ratio = max(
        0.0,
        2.0 * (model_log_likelihood - null_log_likelihood),
    )
    degrees_of_freedom = max(len(likelihood_parameters) - 1, 1)
    p_value = float(chi2.sf(likelihood_ratio, degrees_of_freedom))
    return {
        "null_log_likelihood": null_log_likelihood,
        "model_log_likelihood": model_log_likelihood,
        "likelihood_ratio_statistic": likelihood_ratio,
        "likelihood_ratio_df": degrees_of_freedom,
        "likelihood_ratio_p_value": p_value,
        "likelihood_ratio_method": "grouped_binomial_mle_chi_square",
        "likelihood_fit_status": fit_status,
    }


def _comparison_transition_slope(
    curve_type: str,
    parameters: np.ndarray,
    threshold: float,
    alpha_min: float,
    alpha_max: float,
) -> float:
    """Return dP/dalpha at alpha_opt using a stable central difference."""
    span = max(alpha_max - alpha_min, 1.0e-8)
    step = max(span * 1.0e-6, abs(threshold) * 1.0e-7, 1.0e-8)
    left = max(alpha_min, threshold - step)
    right = min(alpha_max, threshold + step)
    if right <= left:
        return math.nan
    probability = _comparison_predict(
        curve_type,
        np.asarray([left, right], dtype=float),
        parameters,
    )
    return float((probability[1] - probability[0]) / (right - left))


def _comparison_steepness_parameter(
    curve_type: str,
    parameters: np.ndarray,
) -> float:
    """Decode each family's positive parameter controlling transition steepness."""
    _, _, offset = _comparison_asymptotes(curve_type, parameters)
    if curve_type in {
        "ordinary_logistic",
        "four_parameter_logistic",
        "richards_logistic",
        "gompertz",
    }:
        return math.exp(float(parameters[offset]))
    if curve_type in {"weibull_survival", "hill_log_logistic"}:
        return math.exp(float(parameters[offset + 1]))
    if curve_type == "lognormal_survival":
        return 1.0 / math.exp(float(parameters[offset + 1]))
    raise ValueError(f"Unsupported comparison curve: {curve_type}")


def _ordinary_curve_inference_metrics(
    bins: pd.DataFrame,
    model: RiskModel,
    bootstrap_thresholds: np.ndarray,
    bootstrap_parameters: np.ndarray,
) -> dict[str, float | int | str]:
    if not np.isfinite(model.threshold):
        return {
            "null_log_likelihood": math.nan,
            "model_log_likelihood": math.nan,
            "likelihood_ratio_statistic": math.nan,
            "likelihood_ratio_df": 2,
            "likelihood_ratio_p_value": math.nan,
            "likelihood_ratio_method": "grouped_binomial_mle_chi_square",
            "likelihood_fit_status": "curve_unavailable",
            "slope_ci_low": math.nan,
            "slope_ci_high": math.nan,
            "slope_ci_method": "event_percentile_bootstrap",
            "transition_slope": math.nan,
            "transition_slope_ci_low": math.nan,
            "transition_slope_ci_high": math.nan,
            "transition_slope_ci_method": "event_percentile_bootstrap",
        }
    theta = np.asarray(
        [
            logit(float(np.clip(model.floor_probability, 1.0e-12, 1.0 - 1.0e-12))),
            math.log(model.slope),
            model.midpoint,
        ],
        dtype=float,
    )
    metrics = _comparison_likelihood_ratio_metrics(
        "ordinary_logistic",
        bins,
        theta,
    )
    alpha_min = float(bins["bin_left"].min())
    alpha_max = float(bins["bin_right"].max())
    transition_slope = _comparison_transition_slope(
        "ordinary_logistic",
        theta,
        model.threshold,
        alpha_min,
        alpha_max,
    )
    slope_ci_low = slope_ci_high = math.nan
    transition_slope_ci_low = transition_slope_ci_high = math.nan
    if len(bootstrap_parameters) >= 2:
        confidence_tail = (1.0 - CONFIDENCE_LEVEL) / 2.0
        slope_ci_low, slope_ci_high = np.quantile(
            bootstrap_parameters[:, 1],
            [confidence_tail, 1.0 - confidence_tail],
        )
        bootstrap_slopes = []
        for threshold, parameters in zip(
            bootstrap_thresholds,
            bootstrap_parameters,
        ):
            bootstrap_theta = np.asarray(
                [
                    logit(
                        float(
                            np.clip(parameters[0], 1.0e-12, 1.0 - 1.0e-12)
                        )
                    ),
                    math.log(parameters[1]),
                    parameters[2],
                ],
                dtype=float,
            )
            bootstrap_slopes.append(
                _comparison_transition_slope(
                    "ordinary_logistic",
                    bootstrap_theta,
                    float(threshold),
                    alpha_min,
                    alpha_max,
                )
            )
        finite_slopes = np.asarray(bootstrap_slopes, dtype=float)
        finite_slopes = finite_slopes[np.isfinite(finite_slopes)]
        if len(finite_slopes) >= 2:
            transition_slope_ci_low, transition_slope_ci_high = np.quantile(
                finite_slopes,
                [confidence_tail, 1.0 - confidence_tail],
            )
    return {
        **metrics,
        "slope_ci_low": float(slope_ci_low),
        "slope_ci_high": float(slope_ci_high),
        "slope_ci_method": "event_percentile_bootstrap",
        "transition_slope": transition_slope,
        "transition_slope_ci_low": float(transition_slope_ci_low),
        "transition_slope_ci_high": float(transition_slope_ci_high),
        "transition_slope_ci_method": "event_percentile_bootstrap",
    }


def _bootstrap_comparison_thresholds(
    curve_type: str,
    table: pd.DataFrame,
    direction: str,
    edges: np.ndarray,
    base_parameters: np.ndarray,
    random_source: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    subset = table.loc[table[DIRECTION_COLUMN] == direction].reset_index(drop=True)
    thresholds: list[float] = []
    transition_slopes: list[float] = []
    steepness_parameters: list[float] = []
    for _ in range(CURVE_COMPARISON_BOOTSTRAP_REPEATS):
        sample_indices = random_source.integers(0, len(subset), len(subset))
        sample = subset.iloc[sample_indices]
        try:
            bins = _bin_direction(sample, direction, edges)
            parameters, _, r_squared = _fit_comparison_curve(
                curve_type,
                bins,
                random_source,
                initial_parameters=base_parameters,
                global_search=False,
            )
            if (
                not np.isfinite(r_squared)
                or r_squared < MIN_BOOTSTRAP_MODEL_R_SQUARED
            ):
                continue
            threshold, _, _, _, _, _, _, _, _, _ = _comparison_curve_threshold(
                curve_type,
                parameters,
                float(bins["bin_left"].min()),
                float(bins["bin_right"].max()),
            )
            if not np.isfinite(threshold):
                continue
            transition_slope = _comparison_transition_slope(
                curve_type,
                parameters,
                threshold,
                float(bins["bin_left"].min()),
                float(bins["bin_right"].max()),
            )
            steepness_parameter = _comparison_steepness_parameter(
                curve_type,
                parameters,
            )
        except (ValueError, RuntimeError, FloatingPointError):
            continue
        if (
            np.isfinite(threshold)
            and np.isfinite(transition_slope)
            and np.isfinite(steepness_parameter)
        ):
            thresholds.append(threshold)
            transition_slopes.append(transition_slope)
            steepness_parameters.append(steepness_parameter)
    return (
        np.asarray(thresholds, dtype=float),
        np.asarray(transition_slopes, dtype=float),
        np.asarray(steepness_parameters, dtype=float),
    )


def _fit_curve_comparisons(
    table: pd.DataFrame,
    bins_by_direction: dict[str, pd.DataFrame],
    random_source: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_rows: list[dict[str, object]] = []
    point_tables: list[pd.DataFrame] = []
    for direction, bins in bins_by_direction.items():
        subset = table.loc[table[DIRECTION_COLUMN] == direction]
        if bins.empty or subset[FAILURE_COLUMN].nunique() < 2:
            continue
        edges = _bin_edges(subset[INDEX_COLUMN].to_numpy(dtype=float))
        for curve_type in CURVE_COMPARISON_TYPES:
            try:
                parameters, fitted_at_bins, r_squared = _fit_comparison_curve(
                    curve_type,
                    bins,
                    random_source,
                )
                (
                    threshold,
                    grid,
                    probability,
                    curvature,
                    midpoint,
                    inflection_point,
                    left_curvature_peak,
                    right_curvature_peak,
                    curvature_peak_status,
                    curve_shape_status,
                ) = _comparison_curve_threshold(
                    curve_type,
                    parameters,
                    float(bins["bin_left"].min()),
                    float(bins["bin_right"].max()),
                )
                if np.isfinite(threshold):
                    (
                        bootstrap_thresholds,
                        bootstrap_transition_slopes,
                        bootstrap_steepness_parameters,
                    ) = _bootstrap_comparison_thresholds(
                        curve_type,
                        table,
                        direction,
                        edges,
                        parameters,
                        random_source,
                    )
                else:
                    bootstrap_thresholds = np.asarray([], dtype=float)
                    bootstrap_transition_slopes = np.asarray([], dtype=float)
                    bootstrap_steepness_parameters = np.asarray([], dtype=float)
                minimum_successes = max(
                    30,
                    int(0.1 * max(CURVE_COMPARISON_BOOTSTRAP_REPEATS, 1)),
                )
                confidence_tail = (1.0 - CONFIDENCE_LEVEL) / 2.0
                if (
                    np.isfinite(threshold)
                    and len(bootstrap_thresholds) >= minimum_successes
                ):
                    ci_low, ci_high = np.quantile(
                        bootstrap_thresholds,
                        [confidence_tail, 1.0 - confidence_tail],
                    )
                    slope_ci_low, slope_ci_high = np.quantile(
                        bootstrap_transition_slopes,
                        [confidence_tail, 1.0 - confidence_tail],
                    )
                    steepness_ci_low, steepness_ci_high = np.quantile(
                        bootstrap_steepness_parameters,
                        [confidence_tail, 1.0 - confidence_tail],
                    )
                    status = "ok"
                else:
                    ci_low = ci_high = math.nan
                    slope_ci_low = slope_ci_high = math.nan
                    steepness_ci_low = steepness_ci_high = math.nan
                    status = (
                        "right_curvature_peak_missing"
                        if not np.isfinite(threshold)
                        else "insufficient_bootstrap_successes"
                    )
                summary = _comparison_parameter_summary(
                    curve_type, parameters, midpoint
                )
                metrics = _comparison_fit_metrics(
                    bins, fitted_at_bins, r_squared
                )
                likelihood_metrics = _comparison_likelihood_ratio_metrics(
                    curve_type,
                    bins,
                    parameters,
                )
                transition_slope = (
                    _comparison_transition_slope(
                        curve_type,
                        parameters,
                        threshold,
                        float(bins["bin_left"].min()),
                        float(bins["bin_right"].max()),
                    )
                    if np.isfinite(threshold)
                    else math.nan
                )
                steepness_parameter = _comparison_steepness_parameter(
                    curve_type,
                    parameters,
                )
                (
                    parameter_degeneracy_flag,
                    parameter_degeneracy_reason,
                ) = _comparison_parameter_degeneracy(
                    curve_type,
                    parameters,
                    bins["bin_center"].to_numpy(dtype=float),
                )
                model_rows.append(
                    {
                        "direction": direction,
                        "curve_type": curve_type,
                        "curve_name": CURVE_DISPLAY_NAMES[curve_type],
                        "event_count": len(subset),
                        "failure_count": int(subset[FAILURE_COLUMN].sum()),
                        "valid_bin_count": len(bins),
                        **summary,
                        "r_squared": r_squared,
                        "threshold": threshold,
                        "threshold_ci_low": float(ci_low),
                        "threshold_ci_high": float(ci_high),
                        "bootstrap_successes": len(bootstrap_thresholds),
                        "classification_threshold": threshold,
                        "confidence_level": CONFIDENCE_LEVEL,
                        "equation": _comparison_equation(curve_type),
                        "status": status,
                        **metrics,
                        **likelihood_metrics,
                        "transition_slope": transition_slope,
                        "transition_slope_ci_low": float(slope_ci_low),
                        "transition_slope_ci_high": float(slope_ci_high),
                        "transition_slope_ci_method": (
                            "event_percentile_bootstrap"
                        ),
                        "steepness_parameter": steepness_parameter,
                        "steepness_parameter_ci_low": float(
                            steepness_ci_low
                        ),
                        "steepness_parameter_ci_high": float(
                            steepness_ci_high
                        ),
                        "steepness_parameter_ci_method": (
                            "event_percentile_bootstrap"
                        ),
                        "central_transition_point": threshold,
                        "central_transition_ci_low": float(ci_low),
                        "central_transition_ci_high": float(ci_high),
                        "central_bootstrap_successes": len(
                            bootstrap_thresholds
                        ),
                        "central_transition_ci_method": (
                            "event_percentile_bootstrap"
                        ),
                        "upper_envelope_ci_method": "not_fitted_in_comparison",
                        "left_curvature_peak": left_curvature_peak,
                        "left_curvature_peak_exists": int(
                            np.isfinite(left_curvature_peak)
                        ),
                        "right_curvature_peak": right_curvature_peak,
                        "right_curvature_peak_exists": int(
                            np.isfinite(right_curvature_peak)
                        ),
                        "curvature_peak_status": curvature_peak_status,
                        "inflection_point": inflection_point,
                        "curve_shape_status": curve_shape_status,
                        "parameter_degeneracy_flag": (
                            parameter_degeneracy_flag
                        ),
                        "parameter_degeneracy_reason": (
                            parameter_degeneracy_reason
                        ),
                    }
                )
                point_tables.append(
                    pd.DataFrame(
                        {
                            "direction": direction,
                            "curve_type": curve_type,
                            "curve_name": CURVE_DISPLAY_NAMES[curve_type],
                            "alpha": grid,
                            "fitted_probability": probability,
                            "curvature": curvature,
                            "is_left_curvature_peak": np.isclose(
                                grid,
                                left_curvature_peak,
                                rtol=0.0,
                                atol=(grid[1] - grid[0]) / 2.0,
                            )
                            if np.isfinite(left_curvature_peak)
                            else np.zeros(len(grid), dtype=bool),
                            "is_right_curvature_peak": np.isclose(
                                grid,
                                right_curvature_peak,
                                rtol=0.0,
                                atol=(grid[1] - grid[0]) / 2.0,
                            )
                            if np.isfinite(right_curvature_peak)
                            else np.zeros(len(grid), dtype=bool),
                        }
                    )
                )
            except (ValueError, RuntimeError, FloatingPointError) as error:
                model_rows.append(
                    {
                        "direction": direction,
                        "curve_type": curve_type,
                        "curve_name": CURVE_DISPLAY_NAMES[curve_type],
                        "event_count": len(subset),
                        "failure_count": int(subset[FAILURE_COLUMN].sum()),
                        "valid_bin_count": len(bins),
                        "status": f"fit_failed: {error}",
                        "parameter_degeneracy_flag": math.nan,
                        "parameter_degeneracy_reason": (
                            "not_evaluated_fit_failed"
                        ),
                    }
                )
    points = (
        pd.concat(point_tables, ignore_index=True)
        if point_tables
        else pd.DataFrame()
    )
    return pd.DataFrame(model_rows), points


def _plot_curve_comparisons(
    bins_by_direction: dict[str, pd.DataFrame],
    comparison_models: pd.DataFrame,
    comparison_points: pd.DataFrame,
    raw_plot_limits: dict[str, float],
    output_path: Path,
) -> None:
    directions = [
        direction
        for direction in bins_by_direction
        if direction in set(comparison_points["direction"])
    ]
    if not directions or comparison_points.empty:
        return
    figure, axes = plt.subplots(
        len(directions),
        2,
        figsize=(15.5, 5.2 * len(directions)),
        squeeze=False,
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.45, 1.0]},
    )
    colors = {
        "ordinary_logistic": "#111111",
        "four_parameter_logistic": "#0072B2",
        "richards_logistic": "#D55E00",
        "gompertz": "#009E73",
        "weibull_survival": "#CC79A7",
        "hill_log_logistic": "#E69F00",
        "lognormal_survival": "#6A51A3",
    }
    line_styles = {
        "ordinary_logistic": "-",
        "four_parameter_logistic": "--",
        "richards_logistic": "-.",
        "gompertz": ":",
        "weibull_survival": (0, (5, 1)),
        "hill_log_logistic": (0, (3, 1, 1, 1)),
        "lognormal_survival": (0, (1, 1)),
    }
    markers = {
        "ordinary_logistic": None,
        "four_parameter_logistic": "s",
        "richards_logistic": "^",
        "gompertz": "D",
        "weibull_survival": "v",
        "hill_log_logistic": "P",
        "lognormal_survival": "X",
    }
    for row_index, direction in enumerate(directions):
        risk_axis, difference_axis = axes[row_index]
        bins = bins_by_direction[direction]
        x = bins["bin_center"].to_numpy(dtype=float)
        probability = bins["failure_probability"].to_numpy(dtype=float)
        ci_low = bins["failure_probability_ci_low"].to_numpy(dtype=float)
        ci_high = bins["failure_probability_ci_high"].to_numpy(dtype=float)
        risk_axis.errorbar(
            x,
            probability,
            yerr=np.vstack(
                [
                    np.maximum(probability - ci_low, 0.0),
                    np.maximum(ci_high - probability, 0.0),
                ]
            ),
            fmt="o",
            markersize=4,
            capsize=2,
            color="#666666",
            alpha=0.75,
            label=f"Binned probability ({CONFIDENCE_LEVEL:.0%} Wilson CI)",
            zorder=2,
        )
        plot_limit = raw_plot_limits[direction]
        direction_models = comparison_models.loc[
            comparison_models["direction"].eq(direction)
        ]
        for threshold in direction_models["threshold"].dropna():
            plot_limit = max(plot_limit, 1.25 * float(threshold))
        ordinary_probability = None
        ordinary_alpha = None
        ordinary_points = comparison_points.loc[
            comparison_points["direction"].eq(direction)
            & comparison_points["curve_type"].eq("ordinary_logistic")
        ]
        if not ordinary_points.empty:
            ordinary_alpha = ordinary_points["alpha"].to_numpy(dtype=float)
            ordinary_probability = ordinary_points[
                "fitted_probability"
            ].to_numpy(dtype=float)
        for curve_type in CURVE_COMPARISON_TYPES:
            points = comparison_points.loc[
                comparison_points["direction"].eq(direction)
                & comparison_points["curve_type"].eq(curve_type)
            ]
            model_rows = direction_models.loc[
                direction_models["curve_type"].eq(curve_type)
            ]
            if points.empty or model_rows.empty:
                continue
            model = model_rows.iloc[0]
            alpha_values = points["alpha"].to_numpy(dtype=float)
            fitted = points["fitted_probability"].to_numpy(dtype=float)
            visible = alpha_values <= plot_limit
            mark_every = max(int(np.count_nonzero(visible) / 12), 1)
            threshold = float(model.get("threshold", math.nan))
            label = (
                f"{CURVE_DISPLAY_NAMES[curve_type]} "
                + (
                    f"(alpha_opt={threshold:.3f})"
                    if np.isfinite(threshold)
                    else "(alpha_opt=not identified)"
                )
            )
            risk_axis.plot(
                alpha_values[visible],
                fitted[visible],
                color=colors[curve_type],
                linestyle=line_styles[curve_type],
                linewidth=2.0,
                marker=markers[curve_type],
                markersize=3.5,
                markevery=mark_every,
                label=label,
                zorder=3,
            )
            if np.isfinite(threshold):
                risk_axis.scatter(
                    [threshold],
                    [-0.012],
                    color=colors[curve_type],
                    marker="v",
                    s=28,
                    clip_on=False,
                    zorder=4,
                )
            if ordinary_probability is not None and curve_type != "ordinary_logistic":
                baseline = np.interp(
                    alpha_values, ordinary_alpha, ordinary_probability
                )
                difference_axis.plot(
                    alpha_values[visible],
                    (fitted - baseline)[visible],
                    color=colors[curve_type],
                    linestyle=line_styles[curve_type],
                    linewidth=2.0,
                    marker=markers[curve_type],
                    markersize=3.5,
                    markevery=mark_every,
                    label=CURVE_DISPLAY_NAMES[curve_type],
                )
        event_count = int(direction_models["event_count"].max())
        failure_count = int(direction_models["failure_count"].max())
        risk_axis.set_title(
            f"{direction.capitalize()} disturbance: "
            f"n={event_count}, failures={failure_count}"
        )
        risk_axis.set_xlabel("Storage index, alpha")
        risk_axis.set_ylabel("Failure probability")
        risk_axis.set_xlim(left=max(0.0, float(bins["bin_left"].min())), right=plot_limit)
        risk_axis.set_ylim(-0.03, 1.03)
        risk_axis.grid(True, linewidth=0.5, alpha=0.25)
        risk_axis.legend(loc="best", fontsize=7.5)

        difference_axis.axhline(0.0, color="#111111", linewidth=1.0, alpha=0.6)
        difference_axis.set_title("Difference from Ordinary Logistic")
        difference_axis.set_xlabel("Storage index, alpha")
        difference_axis.set_ylabel("Probability difference")
        difference_axis.set_xlim(
            left=max(0.0, float(bins["bin_left"].min())), right=plot_limit
        )
        difference_axis.grid(True, linewidth=0.5, alpha=0.25)
        difference_axis.legend(loc="best", fontsize=7.5)
    figure.suptitle(
        "Monotone storage-index risk-curve comparison",
        fontsize=15,
        fontweight="bold",
    )
    figure.savefig(output_path, dpi=260, bbox_inches="tight")
    plt.close(figure)


def _plot_results(
    direction_results: dict[
        str, tuple[pd.DataFrame, RiskModel, np.ndarray, np.ndarray, np.ndarray]
    ],
    central_curves: dict[str, tuple[np.ndarray, np.ndarray]],
    central_models: dict[str, RiskModel],
    raw_plot_limits: dict[str, float],
    worst_threshold: float,
    worst_ci_low: float,
    worst_ci_high: float,
    worst_central_threshold: float,
    worst_central_ci_low: float,
    worst_central_ci_high: float,
    output_path: Path,
) -> None:
    directions = list(direction_results)
    figure, axes = plt.subplots(
        len(directions),
        1,
        figsize=(10.5, 4.8 * len(directions)),
        squeeze=False,
        constrained_layout=True,
    )
    colors = {
        "positive": "#B33A3A",
        "negative": "#246B8E",
    }
    for axis, direction in zip(axes[:, 0], directions):
        bins, model, grid, fitted_probability, _ = direction_results[direction]
        central_model = central_models[direction]
        color = colors.get(direction, "#4C566A")
        x = bins["bin_center"].to_numpy(dtype=float)
        probability = bins["failure_probability"].to_numpy(dtype=float)
        ci_low = bins["failure_probability_ci_low"].to_numpy(dtype=float)
        ci_high = bins["failure_probability_ci_high"].to_numpy(dtype=float)
        axis.errorbar(
            x,
            probability,
            yerr=np.vstack(
                [
                    np.maximum(probability - ci_low, 0.0),
                    np.maximum(ci_high - probability, 0.0),
                ]
            ),
            fmt="o",
            markersize=4,
            capsize=2,
            color=color,
            alpha=0.85,
            label=f"Binned failure probability ({CONFIDENCE_LEVEL:.0%} Wilson CI)",
        )
        central_grid, central_probability = central_curves.get(
            direction,
            (
                np.asarray([], dtype=float),
                np.asarray([], dtype=float),
            ),
        )
        central_is_available = (
            len(central_grid)
            and len(central_grid) == len(central_probability)
            and np.all(np.isfinite(central_probability))
        )
        if central_is_available:
            axis.plot(
                central_grid,
                central_probability,
                color=color,
                linewidth=1.35,
                alpha=0.75,
                label="Fitted central risk curve",
            )
        if np.isfinite(central_model.threshold):
            if np.isfinite(central_model.threshold_ci_low) and np.isfinite(
                central_model.threshold_ci_high
            ):
                axis.axvspan(
                    central_model.threshold_ci_low,
                    central_model.threshold_ci_high,
                    color=color,
                    alpha=0.08,
                    linewidth=0,
                    label=(
                        f"Central transition {CONFIDENCE_LEVEL:.0%} CI"
                    ),
                )
            axis.axvline(
                central_model.threshold,
                color=color,
                linewidth=1.15,
                linestyle=":",
                label=(
                    "Central-curve transition point "
                    f"= {central_model.threshold:.3f}"
                ),
            )
        if np.isfinite(model.threshold):
            axis.plot(
                grid,
                fitted_probability,
                color=color,
                linewidth=2.4,
                linestyle="--",
                label=(
                    f"One-sided simultaneous {CONFIDENCE_LEVEL:.0%} "
                    "upper risk envelope"
                ),
            )
            if np.isfinite(model.threshold_ci_low) and np.isfinite(
                model.threshold_ci_high
            ):
                axis.axvspan(
                    model.threshold_ci_low,
                    model.threshold_ci_high,
                    color="#555555",
                    alpha=0.12,
                    linewidth=0,
                    label=(
                        f"Upper-envelope transition "
                        f"{CONFIDENCE_LEVEL:.0%} CI"
                    ),
                )
            axis.axvline(
                model.threshold,
                color="#111111",
                linewidth=1.6,
                label=(
                    "Upper-envelope curvature transition point "
                    f"= {model.threshold:.3f}"
                ),
            )
        else:
            axis.text(
                0.02,
                0.92,
                model.status.replace("_", " "),
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=9,
                color=color,
            )
        axis.set_title(
            f"{direction.capitalize()} disturbance: "
            f"n={model.event_count}, failures={model.failure_count}"
        )
        axis.set_xlabel("Storage index, alpha")
        axis.set_ylabel("Failure probability")
        axis.set_ylim(-0.03, 1.03)
        plot_limit = raw_plot_limits[direction]
        if np.isfinite(central_model.threshold_ci_high):
            plot_limit = max(
                plot_limit,
                1.35 * central_model.threshold_ci_high,
            )
        if np.isfinite(model.threshold_ci_high):
            plot_limit = max(plot_limit, 1.35 * model.threshold_ci_high)
        if np.isfinite(model.threshold):
            plot_limit = max(plot_limit, 1.35 * model.threshold)
        axis.set_xlim(left=max(0.0, float(bins["bin_left"].min())), right=plot_limit)
        axis.grid(True, linewidth=0.5, alpha=0.25)
        axis.legend(loc="best", fontsize=8)

    worst_text = (
        f"Worst-case upper-envelope transition: {worst_threshold:.3f}"
    )
    if np.isfinite(worst_ci_low) and np.isfinite(worst_ci_high):
        worst_text += (
            f" ({CONFIDENCE_LEVEL:.0%} CI: "
            f"{worst_ci_low:.3f}-{worst_ci_high:.3f})"
        )
    central_text = (
        f"Worst-case central-curve transition: "
        f"{worst_central_threshold:.3f}"
    )
    if np.isfinite(worst_central_ci_low) and np.isfinite(
        worst_central_ci_high
    ):
        central_text += (
            f" ({CONFIDENCE_LEVEL:.0%} CI: "
            f"{worst_central_ci_low:.3f}-"
            f"{worst_central_ci_high:.3f})"
        )
    figure.suptitle(
        "Storage-index failure-risk envelope\n"
        + worst_text
        + "\n"
        + central_text,
        fontsize=14,
        fontweight="bold",
    )
    figure.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    _validate_settings()
    table = _load_results(INPUT_CSV)
    excluded_baseline_count = int(
        table.attrs.get("excluded_pre_disturbance_outside_limits", 0)
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    directions = sorted(table[DIRECTION_COLUMN].unique())
    random_source = np.random.default_rng(RANDOM_SEED)
    all_bins: list[pd.DataFrame] = []
    direction_results: dict[
        str, tuple[pd.DataFrame, RiskModel, np.ndarray, np.ndarray, np.ndarray]
    ] = {}
    central_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    central_models: dict[str, RiskModel] = {}
    central_fit_metrics: dict[str, dict[str, float]] = {}
    central_inference_metrics: dict[str, dict[str, float | int | str]] = {}
    raw_plot_limits: dict[str, float] = {}
    central_bootstrap_by_direction: dict[str, np.ndarray] = {}
    envelope_bootstrap_by_direction: dict[str, np.ndarray] = {}

    for direction in directions:
        direction_values = table.loc[
            table[DIRECTION_COLUMN] == direction, INDEX_COLUMN
        ].to_numpy(dtype=float)
        raw_plot_limits[direction] = float(
            np.quantile(direction_values, PLOT_INDEX_QUANTILE)
        )
        edges = _bin_edges(direction_values)
        (
            bins,
            base_model,
            grid,
            fitted_probability,
            curvature,
        ) = _fit_direction(
            table,
            direction,
            edges,
        )
        if np.isfinite(base_model.threshold):
            bin_centers = bins["bin_center"].to_numpy(dtype=float)
            # Include every displayed empirical point in the evaluation grid
            # so the calibrated curve is guaranteed to cover its bin-level
            # upper bound without interpolation error.
            base_grid = np.unique(
                np.concatenate((grid.copy(), bin_centers))
            )
            base_fitted_probability = _risk_curve(
                base_grid,
                base_model.floor_probability,
                base_model.slope,
                base_model.midpoint,
            )
            central_curves[direction] = (
                base_grid,
                base_fitted_probability,
            )
            (
                bootstrap_thresholds,
                bootstrap_grid_predictions,
                bootstrap_parameters,
            ) = _bootstrap_direction_models(
                table,
                direction,
                edges,
                base_grid,
                random_source,
            )
            direction_confidence_level = 1.0 - (
                (1.0 - CONFIDENCE_LEVEL) / max(len(directions), 1)
            )
            model_simultaneous_upper = _simultaneous_upper_risk_boundary(
                base_fitted_probability,
                bootstrap_grid_predictions,
                direction_confidence_level,
            )
            (
                _,
                empirical_familywise_upper,
            ) = _calibrate_upper_boundary_to_empirical_bins(
                base_grid,
                base_fitted_probability,
                model_simultaneous_upper,
                bins,
                len(directions),
            )
            bins["empirical_familywise_upper"] = (
                empirical_familywise_upper
            )
            (
                model,
                grid,
                fitted_probability,
                curvature,
            ) = _fit_smooth_simultaneous_upper_envelope(
                bins,
                base_model,
                base_grid,
                model_simultaneous_upper,
                len(bootstrap_grid_predictions),
            )
            central_model = _with_bootstrap_interval(
                base_model,
                bootstrap_thresholds,
            )
            envelope_bootstrap_thresholds = (
                _shifted_envelope_bootstrap_thresholds(
                    base_model,
                    model,
                    bootstrap_parameters,
                    float(bins["bin_left"].min()),
                    float(bins["bin_right"].max()),
                )
            )
            model = _with_bootstrap_interval(
                model,
                envelope_bootstrap_thresholds,
            )
            bins["risk_upper_envelope"] = _risk_curve(
                bin_centers,
                model.floor_probability,
                model.slope,
                model.midpoint,
            )
        else:
            model = base_model
            central_model = base_model
            bootstrap_thresholds = np.asarray([], dtype=float)
            bootstrap_parameters = np.empty((0, 3), dtype=float)
            envelope_bootstrap_thresholds = np.asarray([], dtype=float)
            empty = np.asarray([], dtype=float)
            central_curves[direction] = (empty, empty)
        central_models[direction] = central_model
        central_fit_metrics[direction] = _central_curve_fit_metrics(
            bins,
            central_model,
        )
        central_inference_metrics[direction] = _ordinary_curve_inference_metrics(
            bins,
            central_model,
            bootstrap_thresholds,
            bootstrap_parameters,
        )
        central_bootstrap_by_direction[direction] = bootstrap_thresholds
        envelope_bootstrap_by_direction[direction] = (
            envelope_bootstrap_thresholds
        )
        all_bins.append(bins)
        direction_results[direction] = (
            bins,
            model,
            grid,
            fitted_probability,
            curvature,
        )

    models = [value[1] for value in direction_results.values()]
    models_with_thresholds = [
        model for model in models if np.isfinite(model.threshold)
    ]
    if not models_with_thresholds:
        raise ValueError(
            "No disturbance direction contains both failures and successes; "
            "a curvature threshold cannot be identified"
        )
    worst_model = max(models_with_thresholds, key=lambda item: item.threshold)
    worst_threshold = worst_model.threshold

    threshold_direction_names = [
        model.direction for model in models_with_thresholds
    ]
    worst_ci_low, worst_ci_high = _worst_case_threshold_interval(
        envelope_bootstrap_by_direction,
        threshold_direction_names,
        random_source,
    )
    central_models_with_thresholds = [
        central_models[direction]
        for direction in threshold_direction_names
        if np.isfinite(central_models[direction].threshold)
    ]
    worst_central_model = max(
        central_models_with_thresholds,
        key=lambda item: item.threshold,
    )
    worst_central_threshold = worst_central_model.threshold
    (
        worst_central_ci_low,
        worst_central_ci_high,
    ) = _worst_case_threshold_interval(
        central_bootstrap_by_direction,
        [model.direction for model in central_models_with_thresholds],
        random_source,
    )

    bin_table = pd.concat(all_bins, ignore_index=True)
    bin_table.to_csv(BIN_OUTPUT_CSV, index=False, encoding="utf-8-sig")

    model_rows = [
        {
            **model.__dict__,
            **central_fit_metrics[model.direction],
            **central_inference_metrics[model.direction],
            "central_transition_point": (
                central_models[model.direction].threshold
            ),
            "central_transition_ci_low": (
                central_models[model.direction].threshold_ci_low
            ),
            "central_transition_ci_high": (
                central_models[model.direction].threshold_ci_high
            ),
            "central_bootstrap_successes": (
                central_models[model.direction].bootstrap_successes
            ),
            "upper_envelope_ci_method": (
                "shifted_parameter_percentile_bootstrap"
            ),
            "central_transition_ci_method": (
                "event_percentile_bootstrap"
            ),
        }
        for model in models
    ]
    pd.DataFrame(model_rows).to_csv(
        MODEL_OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    threshold_rows = [
        {
            "disturbance_direction": model.direction,
            "classification_threshold": model.threshold,
            "threshold_ci_low": model.threshold_ci_low,
            "threshold_ci_high": model.threshold_ci_high,
            "central_transition_point": (
                central_models[model.direction].threshold
            ),
            "central_transition_ci_low": (
                central_models[model.direction].threshold_ci_low
            ),
            "central_transition_ci_high": (
                central_models[model.direction].threshold_ci_high
            ),
            "upper_envelope_ci_method": (
                "shifted_parameter_percentile_bootstrap"
            ),
            "central_transition_ci_method": (
                "event_percentile_bootstrap"
            ),
            "confidence_level": CONFIDENCE_LEVEL,
            "is_worst_case_direction": int(
                np.isfinite(model.threshold)
                and model.direction == worst_model.direction
            ),
            "status": model.status,
        }
        for model in models
    ]
    threshold_rows.append(
        {
            "disturbance_direction": "worst_case",
            "classification_threshold": worst_threshold,
            "threshold_ci_low": float(worst_ci_low),
            "threshold_ci_high": float(worst_ci_high),
            "central_transition_point": worst_central_threshold,
            "central_transition_ci_low": float(worst_central_ci_low),
            "central_transition_ci_high": float(worst_central_ci_high),
            "upper_envelope_ci_method": (
                "shifted_parameter_percentile_bootstrap"
            ),
            "central_transition_ci_method": (
                "event_percentile_bootstrap"
            ),
            "confidence_level": CONFIDENCE_LEVEL,
            "is_worst_case_direction": 1,
            "status": (
                f"selected_from_{worst_model.direction};"
                "max_positive_negative_threshold"
            ),
        }
    )
    pd.DataFrame(threshold_rows).to_csv(
        THRESHOLD_OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    if CURVE_COMPARISON_ENABLED:
        bins_by_direction = {
            direction: result[0].copy()
            for direction, result in direction_results.items()
        }
        comparison_models, comparison_points = _fit_curve_comparisons(
            table,
            bins_by_direction,
            random_source,
        )
        comparison_models.to_csv(
            CURVE_COMPARISON_OUTPUT_CSV,
            index=False,
            encoding="utf-8-sig",
        )
        comparison_points.to_csv(
            CURVE_COMPARISON_POINTS_CSV,
            index=False,
            encoding="utf-8-sig",
        )
        _plot_curve_comparisons(
            bins_by_direction,
            comparison_models,
            comparison_points,
            raw_plot_limits,
            CURVE_COMPARISON_FIGURE_PNG,
        )

    _plot_results(
        direction_results,
        central_curves,
        central_models,
        raw_plot_limits,
        worst_threshold,
        float(worst_ci_low),
        float(worst_ci_high),
        worst_central_threshold,
        float(worst_central_ci_low),
        float(worst_central_ci_high),
        FIGURE_OUTPUT_PNG,
    )

    print("Storage-index risk analysis completed.")
    print(f"Valid events: {len(table)}")
    if excluded_baseline_count:
        print(
            "Excluded events with pre-disturbance baseline outside limits: "
            f"{excluded_baseline_count}"
        )
    for model in models:
        central_model = central_models[model.direction]
        print(
            f"{model.direction}: upper-envelope transition="
            f"{model.threshold:.6f}, CI=({model.threshold_ci_low:.6f}, "
            f"{model.threshold_ci_high:.6f}); central transition="
            f"{central_model.threshold:.6f}, CI=("
            f"{central_model.threshold_ci_low:.6f}, "
            f"{central_model.threshold_ci_high:.6f}); "
            f"status={model.status}"
        )
    print(
        f"Worst-case threshold: {worst_threshold:.6f} "
        f"from {worst_model.direction}"
    )
    print(f"Risk bins: {BIN_OUTPUT_CSV.resolve()}")
    print(f"Risk models: {MODEL_OUTPUT_CSV.resolve()}")
    print(f"Risk thresholds: {THRESHOLD_OUTPUT_CSV.resolve()}")
    print(f"Risk figure: {FIGURE_OUTPUT_PNG.resolve()}")
    if CURVE_COMPARISON_ENABLED:
        print(f"Curve comparison: {CURVE_COMPARISON_OUTPUT_CSV.resolve()}")
        print(f"Curve comparison figure: {CURVE_COMPARISON_FIGURE_PNG.resolve()}")


if __name__ == "__main__":
    main()
