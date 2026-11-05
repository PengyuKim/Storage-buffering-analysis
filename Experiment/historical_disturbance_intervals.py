from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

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
    / "HistoricalDisturbanceIntervals"
)

# This matches the effective transition threshold used by the existing
# historical_disturbance_reference.py workflow.
MIN_DISTURBANCE_M3S = 0.5
MIN_BASELINE_FLOW_M3S = 1.0
BOOTSTRAP_REPEATS = 1000
CONFIDENCE_LEVEL = 0.95
RANDOM_SEED = 20260727
BREAKPOINT_MIN_BODY_MASS = 0.60
BREAKPOINT_MIN_TAIL_EVENTS = 20
# ======================================================================


SOURCE_COLUMNS = {
    "downstream_outflow": "delta_q_out",
    "diversion": "delta_q_diversion_measured",
}

REQUIRED_COLUMNS = {
    "canal_id",
    "q_in_before",
    *SOURCE_COLUMNS.values(),
}


@dataclass(frozen=True)
class Settings:
    minimum_disturbance_m3s: float
    minimum_baseline_flow_m3s: float
    bootstrap_repeats: int
    confidence_level: float
    random_seed: int
    breakpoint_min_body_mass: float
    breakpoint_min_tail_events: int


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
    if not 0 < settings.breakpoint_min_body_mass < 1:
        raise ValueError("breakpoint_min_body_mass must be in (0, 1)")
    if settings.breakpoint_min_tail_events < 3:
        raise ValueError("breakpoint_min_tail_events must be at least 3")


def _load_transitions(path: Path) -> pd.DataFrame:
    table = _read_csv(path)
    missing = sorted(REQUIRED_COLUMNS.difference(table.columns))
    if missing:
        raise ValueError(
            "steady_transitions.csv is missing columns: " + ", ".join(missing)
        )

    result = table.copy()
    for column in ["q_in_before", *SOURCE_COLUMNS.values()]:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    result["canal_id"] = result["canal_id"].astype(str).str.strip()
    for column in ["transition_start", "transition_end"]:
        if column in result:
            result[column] = pd.to_datetime(result[column], errors="coerce")

    result = result.loc[result["canal_id"].ne("")].reset_index(drop=True)
    result["source_row_number"] = np.arange(1, len(result) + 1)
    result["parent_transition_id"] = [
        f"{canal}_{row_number:04d}"
        for canal, row_number in zip(
            result["canal_id"], result["source_row_number"]
        )
    ]
    return result


def _storage_direction(source_delta: float) -> str:
    # Both source columns are outflow terms. A positive change removes more
    # water from the pool; a negative change retains more water in the pool.
    return "storage_decrease" if source_delta > 0 else "storage_increase"


def _build_event_samples(
    transitions: pd.DataFrame,
    settings: Settings,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    events: list[dict[str, object]] = []
    rejected: list[dict[str, object]] = []

    carry_columns = [
        "pool_id",
        "canal_id",
        "from_segment",
        "to_segment",
        "transition_start",
        "transition_end",
        "transition_duration_h",
        "confidence",
        "transition_reason",
    ]

    for row in transitions.to_dict(orient="records"):
        q0 = row.get("q_in_before", math.nan)
        q0 = float(q0) if pd.notna(q0) else math.nan
        parent_id = str(row["parent_transition_id"])

        common = {
            "parent_transition_id": parent_id,
            "source_row_number": int(row["source_row_number"]),
            **{
                column: row.get(column, pd.NA)
                for column in carry_columns
            },
            "baseline_flow_q0_m3s": q0,
        }

        accepted_sources: list[str] = []
        for source_name, source_column in SOURCE_COLUMNS.items():
            raw_value = row.get(source_column, math.nan)
            source_delta = (
                float(raw_value) if pd.notna(raw_value) else math.nan
            )

            rejection_reason = ""
            if not np.isfinite(source_delta):
                rejection_reason = "missing_source_delta"
            elif abs(source_delta) < settings.minimum_disturbance_m3s:
                rejection_reason = "below_disturbance_threshold"
            elif not np.isfinite(q0):
                rejection_reason = "missing_baseline_flow"
            elif q0 < settings.minimum_baseline_flow_m3s:
                rejection_reason = "baseline_flow_too_low"

            source_common = {
                **common,
                "disturbance_source": source_name,
                "source_column": source_column,
                "signed_delta_q_m3s": source_delta,
            }
            if rejection_reason:
                rejected.append(
                    {
                        **source_common,
                        "rejection_reason": rejection_reason,
                    }
                )
                continue

            magnitude = abs(source_delta)
            accepted_sources.append(source_name)
            events.append(
                {
                    **source_common,
                    "event_id": f"{parent_id}_{source_name}",
                    "source_change_direction": (
                        "increase" if source_delta > 0 else "decrease"
                    ),
                    "storage_direction": _storage_direction(source_delta),
                    "disturbance_magnitude_m3s": magnitude,
                    "relative_disturbance_ratio": magnitude / q0,
                }
            )

        accepted_count = len(accepted_sources)
        if accepted_count:
            for event in events[-accepted_count:]:
                if event["parent_transition_id"] == parent_id:
                    event["events_from_parent_transition"] = accepted_count
                    event["parent_transition_split"] = accepted_count > 1

    event_columns = [
        "event_id",
        "parent_transition_id",
        "source_row_number",
        "events_from_parent_transition",
        "parent_transition_split",
        *carry_columns,
        "disturbance_source",
        "source_column",
        "signed_delta_q_m3s",
        "source_change_direction",
        "storage_direction",
        "disturbance_magnitude_m3s",
        "baseline_flow_q0_m3s",
        "relative_disturbance_ratio",
    ]
    rejection_columns = [
        "parent_transition_id",
        "source_row_number",
        *carry_columns,
        "disturbance_source",
        "source_column",
        "signed_delta_q_m3s",
        "baseline_flow_q0_m3s",
        "rejection_reason",
    ]
    return (
        pd.DataFrame(events, columns=event_columns),
        pd.DataFrame(rejected, columns=rejection_columns),
    )


def _shortest_interval(
    values: np.ndarray,
    mass: float,
) -> tuple[float, float, int, float]:
    clean = np.sort(values[np.isfinite(values)].astype(float))
    if clean.size == 0:
        return math.nan, math.nan, 0, math.nan

    interval_count = max(1, math.ceil(mass * clean.size))
    if interval_count >= clean.size:
        return (
            float(clean[0]),
            float(clean[-1]),
            int(clean.size),
            1.0,
        )

    widths = clean[interval_count - 1 :] - clean[: clean.size - interval_count + 1]
    start = int(np.argmin(widths))
    end = start + interval_count - 1
    return (
        float(clean[start]),
        float(clean[end]),
        interval_count,
        interval_count / clean.size,
    )


def _cluster_values(group: pd.DataFrame) -> list[np.ndarray]:
    clusters: list[np.ndarray] = []
    for _, cluster in group.groupby("parent_transition_id", sort=False):
        values = cluster["relative_disturbance_ratio"].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            clusters.append(values)
    return clusters


def _draw_cluster_sample(
    clusters: list[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    selected = rng.integers(0, len(clusters), size=len(clusters))
    return np.concatenate([clusters[index] for index in selected])


def _fit_bic(
    response: np.ndarray,
    design: np.ndarray,
    parameter_count: int,
) -> tuple[np.ndarray, float, float]:
    coefficients = np.linalg.lstsq(design, response, rcond=None)[0]
    residuals = response - design @ coefficients
    sse = max(float(np.dot(residuals, residuals)), np.finfo(float).tiny)
    sample_count = response.size
    bic = (
        sample_count * math.log(sse / sample_count)
        + parameter_count * math.log(sample_count)
    )
    return coefficients, sse, bic


def _estimate_gamma(
    values: np.ndarray,
    settings: Settings,
) -> dict[str, float | int | str]:
    sample = np.asarray(values, dtype=float)
    sample = np.sort(sample[np.isfinite(sample) & (sample > 0)])
    sample_count = sample.size
    minimum_body_count = max(
        3,
        int(math.ceil(settings.breakpoint_min_body_mass * sample_count)),
    )
    maximum_body_count = sample_count - settings.breakpoint_min_tail_events
    if maximum_body_count < minimum_body_count:
        raise ValueError(
            "有效事件数量不足，无法同时满足主体段和上尾段最小样本要求"
        )

    probabilities = (np.arange(sample_count) + 0.5) / sample_count
    log_ratios = np.log(sample)
    linear_design = np.column_stack(
        [np.ones(sample_count), probabilities]
    )
    _, linear_sse, linear_bic = _fit_bic(
        log_ratios,
        linear_design,
        parameter_count=2,
    )

    best: dict[str, float | int] | None = None
    for body_count in range(minimum_body_count, maximum_body_count + 1):
        gamma = body_count / sample_count
        hinge = np.maximum(0.0, probabilities - gamma)
        segmented_design = np.column_stack(
            [np.ones(sample_count), probabilities, hinge]
        )
        coefficients, sse, bic = _fit_bic(
            log_ratios,
            segmented_design,
            parameter_count=4,
        )
        candidate = {
            "gamma": gamma,
            "body_count": body_count,
            "tail_count": sample_count - body_count,
            "cutoff_ratio": float(sample[body_count - 1]),
            "body_slope": float(coefficients[1]),
            "tail_slope": float(coefficients[1] + coefficients[2]),
            "segmented_sse": sse,
            "segmented_bic": bic,
        }
        if best is None or bic < float(best["segmented_bic"]):
            best = candidate

    if best is None:
        raise ValueError("未找到有效的上尾转折点")
    bic_improvement = linear_bic - float(best["segmented_bic"])
    tail_is_steeper = (
        float(best["tail_slope"]) > float(best["body_slope"])
    )
    if bic_improvement <= 0 or not tail_is_steeper:
        raise ValueError(
            "历史扰动分布未呈现可由分段模型支持的显著上尾转折"
        )

    return {
        "sample_count": sample_count,
        **best,
        "linear_sse": linear_sse,
        "linear_bic": linear_bic,
        "bic_improvement": bic_improvement,
        "method": "对数经验分位曲线连续分段回归（BIC选择转折点）",
    }


def _bootstrap_gamma(
    events: pd.DataFrame,
    settings: Settings,
    rng: np.random.Generator,
) -> tuple[list[float], list[float]]:
    clusters = _cluster_values(events)
    if len(clusters) < 2 or settings.bootstrap_repeats == 0:
        return [], []

    gamma_samples: list[float] = []
    cutoff_samples: list[float] = []
    for _ in range(settings.bootstrap_repeats):
        sample = _draw_cluster_sample(clusters, rng)
        try:
            result = _estimate_gamma(sample, settings)
        except ValueError:
            continue
        gamma_samples.append(float(result["gamma"]))
        cutoff_samples.append(float(result["cutoff_ratio"]))
    return gamma_samples, cutoff_samples


def _gamma_summary(
    events: pd.DataFrame,
    settings: Settings,
    seed_offset: int,
) -> tuple[pd.DataFrame, float]:
    values = events["relative_disturbance_ratio"].to_numpy(dtype=float)
    estimate = _estimate_gamma(values, settings)
    rng = np.random.default_rng(settings.random_seed + seed_offset)
    gamma_samples, cutoff_samples = _bootstrap_gamma(
        events,
        settings,
        rng,
    )
    tail_probability = (1.0 - settings.confidence_level) / 2.0

    def confidence_bounds(samples: list[float]) -> tuple[float, float]:
        if not samples:
            return math.nan, math.nan
        return (
            float(np.quantile(samples, tail_probability)),
            float(np.quantile(samples, 1.0 - tail_probability)),
        )

    gamma_ci_low, gamma_ci_high = confidence_bounds(gamma_samples)
    cutoff_ci_low, cutoff_ci_high = confidence_bounds(cutoff_samples)
    gamma = float(estimate["gamma"])
    row = {
        "历史有效事件数": int(estimate["sample_count"]),
        "γ识别方法": estimate["method"],
        "主体段最小累计比例": settings.breakpoint_min_body_mass,
        "上尾段最小事件数": settings.breakpoint_min_tail_events,
        "识别得到的覆盖比例γ": gamma,
        "常规扰动事件数": int(estimate["body_count"]),
        "上尾极端扰动事件数": int(estimate["tail_count"]),
        "常规与极端扰动分界比例r_c": float(
            estimate["cutoff_ratio"]
        ),
        "主体段斜率": float(estimate["body_slope"]),
        "上尾段斜率": float(estimate["tail_slope"]),
        "单一直线模型BIC": float(estimate["linear_bic"]),
        "分段模型BIC": float(estimate["segmented_bic"]),
        "BIC改善量": float(estimate["bic_improvement"]),
        "γ的95%置信下限": gamma_ci_low,
        "γ的95%置信上限": gamma_ci_high,
        "r_c的95%置信下限": cutoff_ci_low,
        "r_c的95%置信上限": cutoff_ci_high,
        "Bootstrap成功次数": len(gamma_samples),
        "Bootstrap失败次数": (
            settings.bootstrap_repeats - len(gamma_samples)
        ),
        "Bootstrap成功率": (
            len(gamma_samples) / settings.bootstrap_repeats
            if settings.bootstrap_repeats > 0
            else math.nan
        ),
        "说明": (
            "先识别历史相对扰动分布的上尾转折点，"
            "再以转折点以下事件所占比例定义γ"
        ),
    }
    return pd.DataFrame([row]), gamma


def _bootstrap_interval_bounds(
    group: pd.DataFrame,
    interval_mass: float,
    settings: Settings,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, int]:
    clusters = _cluster_values(group)
    event_count = sum(len(cluster) for cluster in clusters)
    if (
        len(clusters) < 2
        or event_count < 2
        or settings.bootstrap_repeats == 0
    ):
        return math.nan, math.nan, math.nan, math.nan, 0

    lower_bounds: list[float] = []
    upper_bounds: list[float] = []
    for _ in range(settings.bootstrap_repeats):
        sample = _draw_cluster_sample(clusters, rng)
        lower, upper, _, _ = _shortest_interval(sample, interval_mass)
        if np.isfinite(lower) and np.isfinite(upper):
            lower_bounds.append(lower)
            upper_bounds.append(upper)

    if not lower_bounds:
        return math.nan, math.nan, math.nan, math.nan, 0

    tail = (1.0 - settings.confidence_level) / 2.0
    return (
        float(np.quantile(lower_bounds, tail)),
        float(np.quantile(lower_bounds, 1.0 - tail)),
        float(np.quantile(upper_bounds, tail)),
        float(np.quantile(upper_bounds, 1.0 - tail)),
        len(lower_bounds),
    )


def _sample_status(sample_count: int) -> str:
    if sample_count >= 30:
        return "样本量较充分"
    if sample_count >= 10:
        return "小样本，结果供探索"
    return "样本不足"


def _translate_direction(value: str) -> str:
    translations = {
        "storage_increase": "蓄水增加（吸纳型）",
        "storage_decrease": "蓄水减少（补充型）",
    }
    return translations.get(value, value)


def _summarize_intervals(
    events: pd.DataFrame,
    interval_mass: float,
    settings: Settings,
    seed_offset: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(settings.random_seed + seed_offset)
    grouped = events.groupby(
        ["canal_id", "storage_direction"],
        dropna=False,
        sort=True,
    )

    for (canal_id, storage_direction), group in grouped:
        values = group["relative_disturbance_ratio"].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue

        lower, upper, interval_count, actual_mass = _shortest_interval(
            values,
            interval_mass,
        )
        (
            lower_ci_low,
            lower_ci_high,
            upper_ci_low,
            upper_ci_high,
            bootstrap_successes,
        ) = _bootstrap_interval_bounds(
            group,
            interval_mass,
            settings,
            rng,
        )
        rows.append(
            {
                "渠池": str(canal_id),
                "蓄水变化方向": _translate_direction(
                    str(storage_direction)
                ),
                "历史事件数": int(values.size),
                "样本量状态": _sample_status(int(values.size)),
                "统一覆盖比例γ": interval_mass,
                "目标覆盖事件数": interval_count,
                "实际经验覆盖率": actual_mass,
                "最短经验区间下限": lower,
                "最短经验区间上限": upper,
                "最短经验区间宽度": upper - lower,
                "区间下限95%置信下限": lower_ci_low,
                "区间下限95%置信上限": lower_ci_high,
                "区间上限95%置信下限": upper_ci_low,
                "区间上限95%置信上限": upper_ci_high,
                "Bootstrap成功次数": bootstrap_successes,
            }
        )

    return pd.DataFrame(rows)


def _write_csv(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False, encoding="utf-8-sig")


def run_analysis(
    input_csv: Path,
    output_dir: Path,
    settings: Settings,
) -> tuple[float, dict[str, Path]]:
    _validate_settings(settings)
    transitions = _load_transitions(input_csv)
    events, _ = _build_event_samples(transitions, settings)
    if events.empty:
        raise ValueError(
            "No disturbance events passed the configured thresholds"
        )

    gamma_table, gamma = _gamma_summary(
        events,
        settings,
        seed_offset=10,
    )
    intervals = _summarize_intervals(
        events,
        gamma,
        settings,
        seed_offset=20,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "gamma": output_dir / "gamma确定结果.csv",
        "intervals": output_dir / "基于确定gamma的典型扰动区间.csv",
    }
    _write_csv(gamma_table, paths["gamma"])
    _write_csv(intervals, paths["intervals"])
    return gamma, paths


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Split downstream-outflow and diversion changes into independent "
            "historical events, normalize by q_in_before, and estimate the "
            "main relative-disturbance intervals."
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
        help="Directory for gamma and interval outputs",
    )
    parser.add_argument(
        "--min-disturbance",
        type=float,
        default=MIN_DISTURBANCE_M3S,
        help="Minimum accepted absolute disturbance in m3/s",
    )
    parser.add_argument(
        "--min-baseline-flow",
        type=float,
        default=MIN_BASELINE_FLOW_M3S,
        help="Minimum accepted q_in_before in m3/s",
    )
    parser.add_argument(
        "--breakpoint-min-body-mass",
        type=float,
        default=BREAKPOINT_MIN_BODY_MASS,
        help="Minimum cumulative mass allowed before the tail breakpoint",
    )
    parser.add_argument(
        "--breakpoint-min-tail-events",
        type=int,
        default=BREAKPOINT_MIN_TAIL_EVENTS,
        help="Minimum number of events retained in the upper-tail segment",
    )
    parser.add_argument(
        "--bootstrap-repeats",
        type=int,
        default=BOOTSTRAP_REPEATS,
        help="Bootstrap repetitions for interval-bound confidence ranges",
    )
    parser.add_argument(
        "--confidence-level",
        type=float,
        default=CONFIDENCE_LEVEL,
        help="Confidence level for bootstrap interval-bound ranges",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed used by bootstrap resampling",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    settings = Settings(
        minimum_disturbance_m3s=args.min_disturbance,
        minimum_baseline_flow_m3s=args.min_baseline_flow,
        bootstrap_repeats=args.bootstrap_repeats,
        confidence_level=args.confidence_level,
        random_seed=args.seed,
        breakpoint_min_body_mass=args.breakpoint_min_body_mass,
        breakpoint_min_tail_events=args.breakpoint_min_tail_events,
    )
    gamma, paths = run_analysis(
        args.input,
        args.output_dir,
        settings,
    )
    print(f"完成：γ={gamma:.6f}")
    print(paths["gamma"])
    print(paths["intervals"])


if __name__ == "__main__":
    main()
