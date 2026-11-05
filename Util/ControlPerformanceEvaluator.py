"""Evaluate target-level tracking performance from hydrodynamic gate results.

The script is designed to run directly in PyCharm. By default it reads
``data/resultanalysis/dynamic_gate_result(COM).csv`` together with the target
levels in ``data/resultanalysis/模型参数表_jingshi.xlsx`` and writes three CSV
reports to the same directory.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


# ========================== 可调整参数 ==========================
# 模型参数表中闸门目标水位所在工作表。
TARGET_LEVEL_SHEET = "gate_para"

# CSV 含日期时间列时，从该时刻开始评价；0:00 以前的数据不参与评价。
CONTROL_START_CLOCK = "00:00"
# CSV 没有日期时间列时使用的评价起点，单位 s。
# 水动力模拟从前一天 12:00 开始，因此 0:00 对应 43,200 s。
CONTROL_START_SECONDS = 12 * 60 * 60

# 稳态水位标准差自动识别阈值：从最后一次相邻采样水位变幅达到或
# 超过该值之后的下一个采样时刻起，一直到结果文件末尾均视为稳态区间。
STEADY_LEVEL_STEP_CHANGE_TOLERANCE_M = 0.001
# 从自动识别起点到结果末尾的累计水位范围不得超过该值，避免把
# “每一步都很小、但长期持续漂移”的过程误判为稳态。
STEADY_LEVEL_TOTAL_RANGE_TOLERANCE_M = 0.003
# 自动识别出的稳态区间至少需要持续该时长，避免末尾过短的数据段
# 得到失真的极小标准差。
STEADY_LEVEL_MINIMUM_DURATION_MINUTES = 120.0

# 统计下游闸门动作次数、总调节量、平滑性和最大单次调节的阈值，单位 m3/s。
# 该参数与流量扰动识别阈值完全独立，可单独调整；严格超过该值才计一次动作。
GATE_ACTION_CHANGE_TOLERANCE_M3S = 0.1

# 是否评价末端渠池 JZZ60-JZZ61；启用时采用下边界 Q/Z 作为下游流量和闸前水位。
INCLUDE_TERMINAL_BOUNDARY_POOL = True
# 指定需要评价的渠池；None 表示评价全部渠池。
# 示例：("JZZ48-JZZ49", "JZZ58-JZZ59")。
SELECTED_POOL_IDS: tuple[str, ...] | None = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULT_DIR = PROJECT_ROOT / "data" / "resultanalysis"
DEFAULT_INPUT_CSV = DEFAULT_RESULT_DIR / "dynamic_gate_result(COM).csv"
DEFAULT_PARAMETER_XLSX = DEFAULT_RESULT_DIR / "模型参数表_jingshi.xlsx"

# ====================== 对照方案标签与结果路径 ======================
# 保留1组时按原来的单方案模式输出；增加第2组后自动生成两组独立报告和
# 对照报告。标签可使用中文，但不能重复。
COMPARISON_CASES: list[tuple[str, Path]] = [
    ("方案-ADMM控制2子系统", DEFAULT_INPUT_CSV),
    # 取消下一行注释，并修改标签和CSV路径即可启用两组对照：
    ("方案B-ADMM控制改进", DEFAULT_RESULT_DIR / "dynamic_gate_result(COM)_filtered_steady.csv"),
]

# 两个数值差异低于该相对尺度时判为平局，避免浮点误差影响胜负。
COMPARISON_RELATIVE_TOLERANCE = 1.0e-9
# 改善百分比95%置信区间采用逐渠池配对bootstrap，固定随机种子保证结果可复现。
IMPROVEMENT_CI_BOOTSTRAP_SAMPLES = 20000
IMPROVEMENT_CI_RANDOM_SEED = 20260826

# 六个核心指标及其优劣方向，全部都是越小越好。
CORE_METRIC_DIRECTIONS: tuple[tuple[str, str], ...] = (
    ("均方根误差_RMSE_m", "lower"),
    ("最大绝对目标偏差_m", "lower"),
    ("稳态水位标准差_m", "lower"),
    ("闸门调节次数_次", "lower"),
    ("闸门流量总调节量_m3s", "lower"),
    ("闸门最大单次调节_m3s", "lower"),
)


def read_csv_raw(path: Path) -> tuple[pd.DataFrame, str]:
    """Read the two-header-row hydrodynamic CSV with encoding detection."""
    errors: list[str] = []
    for encoding in ("gb18030", "utf-8-sig", "utf-8"):
        try:
            frame = pd.read_csv(path, header=None, encoding=encoding)
            if frame.shape[0] < 3 or frame.shape[1] < 4:
                raise ValueError(f"CSV shape is too small: {frame.shape}")
            return frame, encoding
        except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
            errors.append(f"{encoding}: {exc}")
    raise ValueError(f"Cannot read CSV {path}. Attempts: {'; '.join(errors)}")


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def read_target_levels(path: Path) -> dict[str, float]:
    """Read ``gate id -> target forebay level`` from the model workbook."""

    if not path.exists():
        raise FileNotFoundError(f"Model parameter workbook not found: {path}")
    try:
        frame = pd.read_excel(path, sheet_name=TARGET_LEVEL_SHEET)
    except ValueError as exc:
        raise ValueError(
            f"Workbook {path} is missing sheet {TARGET_LEVEL_SHEET!r}"
        ) from exc
    if frame.empty:
        raise ValueError(f"Sheet {TARGET_LEVEL_SHEET!r} is empty: {path}")

    normalized_columns = {
        normalize_text(column).replace(" ", ""): column
        for column in frame.columns
    }
    gate_column = next(
        (
            original
            for normalized, original in normalized_columns.items()
            if normalized in {"闸门编号", "闸编号", "gateid", "gate_id"}
        ),
        frame.columns[0],
    )
    target_column = next(
        (
            original
            for normalized, original in normalized_columns.items()
            if normalized in {"目标水位", "目标闸前水位", "targetlevel"}
        ),
        None,
    )
    if target_column is None:
        raise ValueError(
            f"Sheet {TARGET_LEVEL_SHEET!r} is missing target-level column; "
            f"columns={list(frame.columns)}"
        )

    targets: dict[str, float] = {}
    for row_index, row in frame.iterrows():
        match = re.search(r"JZZ\d+", normalize_text(row[gate_column]), re.IGNORECASE)
        if not match:
            continue
        gate_id = match.group(0).upper()
        target = pd.to_numeric(pd.Series([row[target_column]]), errors="coerce").iloc[0]
        if not np.isfinite(target):
            raise ValueError(
                f"{TARGET_LEVEL_SHEET} row {row_index + 2} has invalid "
                f"target level for {gate_id}: {row[target_column]!r}"
            )
        target_value = float(target)
        if gate_id in targets and not math.isclose(
            targets[gate_id], target_value, rel_tol=0.0, abs_tol=1.0e-12
        ):
            raise ValueError(f"Conflicting target levels for {gate_id}")
        targets[gate_id] = target_value
    if not targets:
        raise ValueError(f"No JZZ gate target levels found in {path}")
    return targets


def parse_start_clock(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", value)
    if not match:
        raise ValueError(f"CONTROL_START_CLOCK must be HH:MM, got {value!r}")
    hour, minute = int(match.group(1)), int(match.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid CONTROL_START_CLOCK: {value!r}")
    return hour, minute


def parse_time_axis(raw: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, int, str]:
    """Return data rows, relative evaluation minutes, start index and label."""
    data = raw.iloc[2:].copy().reset_index(drop=True)
    first_column_datetime = pd.to_datetime(data.iloc[:, 0], errors="coerce")
    datetime_ratio = float(first_column_datetime.notna().mean())

    if datetime_ratio >= 0.95:
        datetimes = pd.DatetimeIndex(first_column_datetime)
        hour, minute = parse_start_clock(CONTROL_START_CLOCK)
        matches = np.flatnonzero(
            (datetimes.hour == hour)
            & (datetimes.minute == minute)
            & (datetimes.second == 0)
        )
        if len(matches) == 0:
            raise ValueError(f"No {CONTROL_START_CLOCK} timestamp found in CSV")
        start_index = int(matches[0])
        evaluation_time = datetimes[start_index:]
        relative_minutes = (
            (evaluation_time - evaluation_time[0]).total_seconds().to_numpy(dtype=float)
            / 60.0
        )
        start_label = str(evaluation_time[0])
    else:
        time_seconds = pd.to_numeric(data.iloc[:, 0], errors="coerce")
        time_col = 0
        if float(time_seconds.notna().mean()) < 0.95 and data.shape[1] > 1:
            time_col = 1
            time_seconds = pd.to_numeric(data.iloc[:, time_col], errors="coerce")
        if float(time_seconds.notna().mean()) < 0.95:
            raise ValueError("Cannot identify numeric time(s) column")
        seconds = time_seconds.to_numpy(dtype=float)
        candidates = np.flatnonzero(seconds >= CONTROL_START_SECONDS - 1.0e-9)
        if len(candidates) == 0:
            # 如果文件已经从控制起点截取，则直接使用第 0 行。
            start_index = 0
        else:
            start_index = int(candidates[0])
        relative_minutes = (seconds[start_index:] - seconds[start_index]) / 60.0
        start_label = f"{seconds[start_index]:g} s"

    if len(relative_minutes) < 2:
        raise ValueError("Fewer than two samples remain after control start")
    differences = np.diff(relative_minutes)
    if not np.all(np.isfinite(differences)) or np.any(differences <= 0):
        raise ValueError("Time axis is not strictly increasing")
    return data, relative_minutes, start_index, start_label


def detect_steady_statistics_start(
    level: np.ndarray,
    time_minutes: np.ndarray,
) -> tuple[int | None, float]:
    """Find the earliest sufficiently long, non-drifting steady interval."""

    if len(level) != len(time_minutes):
        raise ValueError("Level and time series lengths do not match")
    violations = np.flatnonzero(
        np.abs(np.diff(level)) >= STEADY_LEVEL_STEP_CHANGE_TOLERANCE_M
    )
    first_candidate = 0 if len(violations) == 0 else int(violations[-1] + 1)
    final_minute = float(time_minutes[-1])
    for start_index in range(first_candidate, len(level)):
        duration = final_minute - float(time_minutes[start_index])
        if duration < STEADY_LEVEL_MINIMUM_DURATION_MINUTES - 1.0e-9:
            break
        steady_level = level[start_index:]
        if float(np.ptp(steady_level)) <= (
            STEADY_LEVEL_TOTAL_RANGE_TOLERANCE_M + 1.0e-12
        ):
            return start_index, float(time_minutes[start_index])
    return None, math.nan


def numeric_column(data: pd.DataFrame, column: int, start_index: int, label: str) -> np.ndarray:
    values = pd.to_numeric(data.iloc[start_index:, column], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        bad = np.flatnonzero(~np.isfinite(values))[:5].tolist()
        raise ValueError(f"{label} contains missing/non-finite values at rows {bad}")
    return values


def extract_pool_series(
    raw: pd.DataFrame,
    data: pd.DataFrame,
    start_index: int,
) -> list[dict[str, object]]:
    """Extract each pool's downstream-gate Q and forebay Zup series."""
    groups = [normalize_text(value) for value in raw.iloc[0].tolist()]
    fields = [normalize_text(value) for value in raw.iloc[1].tolist()]
    pools: list[dict[str, object]] = []
    seen_gate_ids: set[str] = set()
    flow_by_gate: dict[str, np.ndarray] = {}

    for column in range(len(fields) - 2):
        if fields[column].upper() != "Q":
            continue
        if fields[column + 1].lower() != "zup" or fields[column + 2].lower() != "zdown":
            continue
        match = re.search(r"(JZZ\d+)", groups[column], flags=re.IGNORECASE)
        if not match:
            continue
        gate_id = match.group(1).upper()
        if gate_id in seen_gate_ids:
            continue
        seen_gate_ids.add(gate_id)
        gate_number = int(gate_id[3:])
        pool_id = f"JZZ{gate_number - 1}-{gate_id}"
        gate_name = groups[column].split("-", 1)[1] if "-" in groups[column] else groups[column]
        gate_flow = numeric_column(data, column, start_index, f"{gate_id} Q")
        flow_by_gate[gate_id] = gate_flow
        pools.append(
            {
                "pool_id": pool_id,
                "gate_id": gate_id,
                "gate_name": gate_name,
                "flow": gate_flow,
                "level": numeric_column(data, column + 1, start_index, f"{gate_id} Zup"),
            }
        )

    upper_q_columns = [i for i, field in enumerate(fields) if field == "上边界Q"]
    if not upper_q_columns:
        raise ValueError("CSV is missing upstream-boundary Q")
    upper_boundary_flow = numeric_column(
        data, upper_q_columns[0], start_index, "upstream-boundary Q"
    )
    for pool in pools:
        downstream_number = int(str(pool["gate_id"])[3:])
        upstream_gate_id = f"JZZ{downstream_number - 1}"
        if upstream_gate_id == "JZZ48":
            upstream_flow = upper_boundary_flow
            upstream_name = "上边界Q"
        else:
            if upstream_gate_id not in flow_by_gate:
                raise ValueError(f"CSV is missing upstream-gate Q: {upstream_gate_id}")
            upstream_flow = flow_by_gate[upstream_gate_id]
            upstream_name = f"{upstream_gate_id} Q"
        pool["upstream_flow"] = upstream_flow
        pool["upstream_flow_name"] = upstream_name
        pool["downstream_flow"] = pool["flow"]
        pool["downstream_flow_name"] = f"{pool['gate_id']} Q"

    if INCLUDE_TERMINAL_BOUNDARY_POOL:
        lower_q_columns = [i for i, field in enumerate(fields) if field == "下边界Q"]
        lower_z_columns = [i for i, field in enumerate(fields) if field == "下边界Z"]
        if lower_q_columns and lower_z_columns:
            pools.append(
                {
                    "pool_id": "JZZ60-JZZ61",
                    "gate_id": "JZZ61",
                    "gate_name": "北拒马河暗渠进口节制闸（下边界）",
                    "flow": numeric_column(data, lower_q_columns[0], start_index, "JZZ61 lower-boundary Q"),
                    "level": numeric_column(data, lower_z_columns[0], start_index, "JZZ61 lower-boundary Z"),
                    "upstream_flow": flow_by_gate["JZZ60"],
                    "upstream_flow_name": "JZZ60 Q",
                    "downstream_flow": numeric_column(data, lower_q_columns[0], start_index, "JZZ61 lower-boundary Q"),
                    "downstream_flow_name": "下边界Q",
                }
            )

    if SELECTED_POOL_IDS is not None:
        selected = set(SELECTED_POOL_IDS)
        unknown = selected - {str(pool["pool_id"]) for pool in pools}
        if unknown:
            raise ValueError(f"SELECTED_POOL_IDS contains unknown pools: {sorted(unknown)}")
        pools = [pool for pool in pools if pool["pool_id"] in selected]

    if not pools:
        raise ValueError("No pool Q/Zup series found in CSV")
    return pools


def evaluate_pool(
    pool: dict[str, object],
    target_level: float,
    time_minutes: np.ndarray,
) -> dict[str, object]:
    level = np.asarray(pool["level"], dtype=float)
    flow = np.asarray(pool["flow"], dtype=float)
    if len(level) != len(time_minutes) or len(flow) != len(time_minutes):
        raise ValueError(f"Series length mismatch for {pool['pool_id']}")

    error = level - float(target_level)
    absolute_error = np.abs(error)
    squared_error = error ** 2

    (
        steady_statistics_start_index,
        steady_statistics_start_minute,
    ) = detect_steady_statistics_start(level, time_minutes)
    steady_level_standard_deviation = (
        math.nan
        if steady_statistics_start_index is None
        else float(np.std(level[steady_statistics_start_index:], ddof=0))
    )
    raw_flow_changes = np.diff(flow)
    action_threshold = GATE_ACTION_CHANGE_TOLERANCE_M3S + 1.0e-12
    flow_changes = np.where(
        np.abs(raw_flow_changes) > action_threshold,
        raw_flow_changes,
        0.0,
    )

    return {
        "渠池编号": pool["pool_id"],
        "下游闸编号": pool["gate_id"],
        "下游闸名称": pool["gate_name"],
        "目标水位_m": float(target_level),
        "均方根误差_RMSE_m": float(np.sqrt(np.mean(squared_error))),
        "最大绝对目标偏差_m": float(np.max(absolute_error)),
        "稳态识别起点_控制后min": steady_statistics_start_minute,
        "稳态水位标准差_m": steady_level_standard_deviation,
        "闸门调节次数_次": int(np.count_nonzero(flow_changes)),
        "闸门流量总调节量_m3s": float(np.sum(np.abs(flow_changes))),
        "闸门最大单次调节_m3s": float(np.max(np.abs(flow_changes))) if len(flow_changes) else 0.0,
    }


def mean_with_95_confidence_interval(
    values: pd.Series,
) -> tuple[float, float, float]:
    """Return mean and two-sided 95% Student-t CI across valid pools."""

    valid = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    count = len(valid)
    if count == 0:
        return math.nan, math.nan, math.nan
    mean_value = float(np.mean(valid))
    if count == 1:
        return mean_value, math.nan, math.nan
    standard_error = float(np.std(valid, ddof=1) / math.sqrt(count))
    margin = float(student_t.ppf(0.975, count - 1) * standard_error)
    return mean_value, mean_value - margin, mean_value + margin


def format_estimate_with_ci(
    estimate: float,
    lower: float,
    upper: float,
    suffix: str = "",
) -> str:
    """Format an estimate and its 95% CI in one CSV cell."""

    if not np.isfinite(estimate):
        return ""
    estimate_text = f"{estimate:.10g}{suffix}"
    if not np.isfinite(lower) or not np.isfinite(upper):
        return f"{estimate_text} [95%CI: N/A]"
    return f"{estimate_text} [95%CI: {lower:.10g}{suffix}, {upper:.10g}{suffix}]"


def build_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    specifications = [
        (
            metric,
            "min" if direction == "higher" else "max",
            0.05 if direction == "higher" else 0.95,
        )
        for metric, direction in CORE_METRIC_DIRECTIONS
    ]
    rows: list[dict[str, object]] = []
    for metric, worst_mode, quantile in specifications:
        values = pd.to_numeric(metrics[metric], errors="coerce")
        valid = values.dropna()
        if valid.empty:
            rows.append(
                {
                    "指标": metric,
                    "有效渠池数": 0,
                    "平均值及95%CI": "",
                    "最差值": math.nan,
                    "最差渠池": "",
                    "分位数": f"P{int(quantile * 100):02d}",
                    "分位值": math.nan,
                }
            )
            continue
        if worst_mode == "min":
            worst_index = valid.idxmin()
            quantile_value = float(valid.quantile(quantile))
        else:
            worst_index = valid.idxmax()
            quantile_value = float(valid.quantile(quantile))
        mean_value, ci_lower, ci_upper = mean_with_95_confidence_interval(valid)
        rows.append(
            {
                "指标": metric,
                "有效渠池数": int(len(valid)),
                "平均值及95%CI": format_estimate_with_ci(
                    mean_value, ci_lower, ci_upper
                ),
                "最差值": float(valid.loc[worst_index]),
                "最差渠池": metrics.loc[worst_index, "渠池编号"],
                "分位数": f"P{int(quantile * 100):02d}",
                "分位值": quantile_value,
            }
        )
    return pd.DataFrame(rows)


def sanitize_label(label: str) -> str:
    """Return a readable Windows-safe label for output filenames."""

    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", label.strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip(" ._")
    if not cleaned:
        raise ValueError(f"Invalid empty comparison label: {label!r}")
    return cleaned


def compare_metric_values(
    first: float,
    second: float,
    direction: str,
    first_label: str,
    second_label: str,
) -> tuple[str, float]:
    """Return winner and second-versus-first improvement percentage."""

    first_finite = bool(np.isfinite(first))
    second_finite = bool(np.isfinite(second))
    if not first_finite and not second_finite:
        return "无法比较", math.nan
    if first_finite and not second_finite:
        return first_label, math.nan
    if second_finite and not first_finite:
        return second_label, math.nan

    scale = max(1.0, abs(first), abs(second))
    if abs(first - second) <= COMPARISON_RELATIVE_TOLERANCE * scale:
        return "平局", 0.0
    if direction == "higher":
        winner = first_label if first > second else second_label
        signed_change = second - first
    else:
        winner = first_label if first < second else second_label
        signed_change = first - second
    improvement = (
        math.nan
        if abs(first) <= 1.0e-12
        else float(signed_change / abs(first) * 100.0)
    )
    return winner, improvement


def paired_improvement_with_95_bootstrap_ci(
    first_values: pd.Series,
    second_values: pd.Series,
    direction: str,
    random_seed: int,
) -> tuple[float, float, float]:
    """Return improvement of means and paired-bootstrap 95% percentile CI."""

    paired = pd.DataFrame(
        {
            "first": pd.to_numeric(first_values, errors="coerce"),
            "second": pd.to_numeric(second_values, errors="coerce"),
        }
    ).dropna()
    if paired.empty:
        return math.nan, math.nan, math.nan
    first = paired["first"].to_numpy(dtype=float)
    second = paired["second"].to_numpy(dtype=float)

    def improvement(first_mean: np.ndarray, second_mean: np.ndarray) -> np.ndarray:
        denominator = np.abs(first_mean)
        signed_change = (
            second_mean - first_mean
            if direction == "higher"
            else first_mean - second_mean
        )
        return np.divide(
            signed_change * 100.0,
            denominator,
            out=np.full_like(signed_change, np.nan, dtype=float),
            where=denominator > 1.0e-12,
        )

    observed = float(
        improvement(np.asarray([first.mean()]), np.asarray([second.mean()]))[0]
    )
    if len(first) == 1 or not np.isfinite(observed):
        return observed, math.nan, math.nan

    rng = np.random.default_rng(random_seed)
    indices = rng.integers(
        0,
        len(first),
        size=(IMPROVEMENT_CI_BOOTSTRAP_SAMPLES, len(first)),
    )
    bootstrap = improvement(first[indices].mean(axis=1), second[indices].mean(axis=1))
    bootstrap = bootstrap[np.isfinite(bootstrap)]
    if len(bootstrap) == 0:
        return observed, math.nan, math.nan
    lower, upper = np.quantile(bootstrap, [0.025, 0.975])
    return observed, float(lower), float(upper)


def build_comparison_reports(
    first_label: str,
    first_metrics: pd.DataFrame,
    second_label: str,
    second_metrics: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare two cases pool-by-pool and provide a transparent win count."""

    key = "渠池编号"
    first = first_metrics.set_index(key, drop=False)
    second = second_metrics.set_index(key, drop=False)
    if set(first.index) != set(second.index):
        raise ValueError(
            "The two cases do not contain the same pools: "
            f"{sorted(set(first.index) - set(second.index))=} ; "
            f"{sorted(set(second.index) - set(first.index))=}"
        )

    detail_rows: list[dict[str, object]] = []
    for pool_id in first.index:
        first_row = first.loc[pool_id]
        second_row = second.loc[pool_id]
        if str(first_row["下游闸编号"]) != str(second_row["下游闸编号"]):
            raise ValueError(f"Downstream gate mismatch for pool {pool_id}")
        if not math.isclose(
            float(first_row["目标水位_m"]),
            float(second_row["目标水位_m"]),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError(f"Target-level mismatch for pool {pool_id}")
        for metric, direction in CORE_METRIC_DIRECTIONS:
            first_value = float(first_row[metric])
            second_value = float(second_row[metric])
            winner, improvement = compare_metric_values(
                first_value,
                second_value,
                direction,
                first_label,
                second_label,
            )
            detail_rows.append(
                {
                    "渠池编号": pool_id,
                    "下游闸编号": first_row["下游闸编号"],
                    "指标": metric,
                    "优劣方向": "越大越好" if direction == "higher" else "越小越好",
                    "方案1标签": first_label,
                    "方案1数值": first_value,
                    "方案2标签": second_label,
                    "方案2数值": second_value,
                    "方案2相对方案1改善率_pct": improvement,
                    "更优方案": winner,
                }
            )
    detail = pd.DataFrame(detail_rows)

    summary_rows: list[dict[str, object]] = []
    total_first_wins = 0
    total_second_wins = 0
    total_ties = 0
    total_unavailable = 0
    for metric_index, (metric, direction) in enumerate(CORE_METRIC_DIRECTIONS):
        metric_detail = detail.loc[detail["指标"] == metric]
        first_wins = int((metric_detail["更优方案"] == first_label).sum())
        second_wins = int((metric_detail["更优方案"] == second_label).sum())
        ties = int((metric_detail["更优方案"] == "平局").sum())
        unavailable = int((metric_detail["更优方案"] == "无法比较").sum())
        total_first_wins += first_wins
        total_second_wins += second_wins
        total_ties += ties
        total_unavailable += unavailable

        first_values = pd.to_numeric(first_metrics[metric], errors="coerce")
        second_values = pd.to_numeric(second_metrics[metric], errors="coerce")
        first_average, first_ci_lower, first_ci_upper = (
            mean_with_95_confidence_interval(first_values)
        )
        second_average, second_ci_lower, second_ci_upper = (
            mean_with_95_confidence_interval(second_values)
        )
        improvement, improvement_ci_lower, improvement_ci_upper = (
            paired_improvement_with_95_bootstrap_ci(
                first_values,
                second_values,
                direction,
                IMPROVEMENT_CI_RANDOM_SEED + metric_index,
            )
        )
        average_winner, _average_improvement = compare_metric_values(
            first_average,
            second_average,
            direction,
            first_label,
            second_label,
        )
        summary_rows.append(
            {
                "指标": metric,
                "优劣方向": "越大越好" if direction == "higher" else "越小越好",
                "方案1标签": first_label,
                "方案1平均值及95%CI": format_estimate_with_ci(
                    first_average, first_ci_lower, first_ci_upper
                ),
                "方案2标签": second_label,
                "方案2平均值及95%CI": format_estimate_with_ci(
                    second_average, second_ci_lower, second_ci_upper
                ),
                "方案2相对方案1平均改善率及95%CI": format_estimate_with_ci(
                    improvement,
                    improvement_ci_lower,
                    improvement_ci_upper,
                    suffix="%",
                ),
                "平均值更优方案": average_winner,
                "方案1胜出渠池数": first_wins,
                "方案2胜出渠池数": second_wins,
                "平局渠池数": ties,
                "无法比较渠池数": unavailable,
            }
        )

    overall_winner = (
        first_label
        if total_first_wins > total_second_wins
        else second_label
        if total_second_wins > total_first_wins
        else "两组相当"
    )
    summary_rows.append(
        {
            "指标": "综合结论（逐渠池×指标胜项数）",
            "优劣方向": "胜项数越多越好",
            "方案1标签": first_label,
            "方案1平均值及95%CI": "",
            "方案2标签": second_label,
            "方案2平均值及95%CI": "",
            "方案2相对方案1平均改善率及95%CI": "",
            "平均值更优方案": overall_winner,
            "方案1胜出渠池数": total_first_wins,
            "方案2胜出渠池数": total_second_wins,
            "平局渠池数": total_ties,
            "无法比较渠池数": total_unavailable,
        }
    )
    return detail, pd.DataFrame(summary_rows)


def build_parameters(
    input_path: Path,
    parameter_path: Path,
    encoding: str,
    pool_count: int,
    target_count: int,
    sample_minutes: float,
    steady_statistics_start_minimum: float,
    steady_statistics_start_maximum: float,
) -> pd.DataFrame:
    rows = [
        ("输入文件", str(input_path), "", "水动力闸门结果CSV"),
        ("模型参数表", str(parameter_path), "", "读取各闸门目标水位"),
        ("目标水位工作表", TARGET_LEVEL_SHEET, "", "闸门编号与目标水位映射"),
        ("目标水位数量", target_count, "个", "模型参数表中有效JZZ闸门数"),
        ("输入编码", encoding, "", "自动识别"),
        ("评价渠池数", pool_count, "个", "包括启用的末端边界渠池"),
        ("评价起始时刻", CONTROL_START_CLOCK, "", "有日期列时使用"),
        ("无日期列评价起点", CONTROL_START_SECONDS, "s", "相对模拟起点"),
        ("稳态水位标准差统计起点", "逐渠池自动识别", "", "最后一次逐步长水位变幅达到或超过阈值后的下一采样时刻"),
        ("稳态逐步长水位变幅阈值", STEADY_LEVEL_STEP_CHANGE_TOLERANCE_M, "m", "稳态区间内每一步均必须严格小于该值"),
        ("稳态区间总水位范围阈值", STEADY_LEVEL_TOTAL_RANGE_TOLERANCE_M, "m", "从识别起点到结果末尾的最大水位减最小水位"),
        ("稳态区间最短持续时间", STEADY_LEVEL_MINIMUM_DURATION_MINUTES, "min", "不足该时长则不判定为稳态"),
        ("各渠池稳态识别起点范围", f"{steady_statistics_start_minimum:g}--{steady_statistics_start_maximum:g}", "控制起点后min", "各渠池分别识别并统计至文件末尾"),
        ("实际采样步长", sample_minutes, "min", "由CSV时间轴计算"),
        ("平均值置信区间", "双侧95% Student-t", "", "以渠池为样本，样本标准差ddof=1"),
        ("改善率置信区间", f"配对bootstrap 95% ({IMPROVEMENT_CI_BOOTSTRAP_SAMPLES}次)", "", f"逐渠池配对重采样，随机种子={IMPROVEMENT_CI_RANDOM_SEED}"),
        ("闸门动作统计阈值", GATE_ACTION_CHANGE_TOLERANCE_M3S, "m3/s", "仅用于下游闸动作次数及调节量指标，严格超过该值才计入"),
        ("末端渠池", INCLUDE_TERMINAL_BOUNDARY_POOL, "", "JZZ60-JZZ61采用下边界Q/Z"),
        ("指定渠池", "全部" if SELECTED_POOL_IDS is None else ";".join(SELECTED_POOL_IDS), "", "代码顶部可修改"),
    ]
    return pd.DataFrame(rows, columns=["参数", "值", "单位", "说明"])


def write_reports(
    metrics: pd.DataFrame,
    summary: pd.DataFrame,
    parameters: pd.DataFrame,
    output_dir: Path,
    label: str | None = None,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if label is None else f"_{sanitize_label(label)}"
    paths = [
        output_dir / f"control_performance_metrics_by_pool{suffix}.csv",
        output_dir / f"control_performance_summary{suffix}.csv",
        output_dir / f"control_performance_parameters{suffix}.csv",
    ]
    for frame, path in zip((metrics, summary, parameters), paths):
        frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g")
    return paths


def write_comparison_reports(
    detail: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    paths = [
        output_dir / "control_performance_comparison_by_pool.csv",
        output_dir / "control_performance_comparison_summary.csv",
    ]
    for frame, path in zip((detail, summary), paths):
        frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g")
    return paths


def verify_reports(paths: Iterable[Path], expected_pool_count: int) -> None:
    paths = list(paths)
    for path in paths:
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"Output report was not created: {path}")
    metrics = pd.read_csv(paths[0], encoding="utf-8-sig")
    if len(metrics) != expected_pool_count:
        raise RuntimeError(
            f"Pool report row count mismatch: {len(metrics)} != {expected_pool_count}"
        )
    expected_columns = [
        "渠池编号",
        "下游闸编号",
        "下游闸名称",
        "目标水位_m",
        "均方根误差_RMSE_m",
        "最大绝对目标偏差_m",
        "稳态识别起点_控制后min",
        "稳态水位标准差_m",
        "闸门调节次数_次",
        "闸门流量总调节量_m3s",
        "闸门最大单次调节_m3s",
    ]
    if list(metrics.columns) != expected_columns:
        raise RuntimeError(
            "Pool report columns do not match the selected six metrics: "
            f"{list(metrics.columns)}"
        )
    summary = pd.read_csv(paths[1], encoding="utf-8-sig")
    if len(summary) != 6:
        raise RuntimeError(f"Summary metric count mismatch: {len(summary)} != 6")


def verify_comparison_reports(
    paths: Iterable[Path],
    expected_pool_count: int,
) -> None:
    paths = list(paths)
    for path in paths:
        if not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f"Comparison report was not created: {path}")
    detail = pd.read_csv(paths[0], encoding="utf-8-sig")
    expected_rows = expected_pool_count * len(CORE_METRIC_DIRECTIONS)
    if len(detail) != expected_rows:
        raise RuntimeError(
            f"Comparison detail row count mismatch: {len(detail)} != {expected_rows}"
        )
    summary = pd.read_csv(paths[1], encoding="utf-8-sig")
    if len(summary) != len(CORE_METRIC_DIRECTIONS) + 1:
        raise RuntimeError("Comparison summary must contain 6 metrics plus conclusion")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="目标水位跟踪控制效果评价")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="单方案水动力结果CSV；不填写时使用代码顶部COMPARISON_CASES",
    )
    parser.add_argument(
        "--label",
        default="单方案",
        help="与--input配套的单方案名称",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=None,
        metavar="标签=CSV路径",
        help="可重复两次；填写后覆盖代码顶部COMPARISON_CASES",
    )
    parser.add_argument(
        "--parameter-file",
        type=Path,
        default=DEFAULT_PARAMETER_XLSX,
        help="包含gate_para目标水位的模型参数表",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULT_DIR, help="评价结果目录")
    return parser.parse_args()


def resolve_cases(args: argparse.Namespace) -> list[tuple[str, Path]]:
    if args.case:
        cases: list[tuple[str, Path]] = []
        for specification in args.case:
            if "=" not in specification:
                raise ValueError(
                    f"--case must be 标签=CSV路径, got {specification!r}"
                )
            label, path_text = specification.split("=", 1)
            cases.append((label.strip(), Path(path_text.strip())))
    elif args.input is not None:
        cases = [(str(args.label).strip(), args.input)]
    else:
        cases = list(COMPARISON_CASES)

    if not 1 <= len(cases) <= 2:
        raise ValueError("请在COMPARISON_CASES中配置1组或2组水动力结果。")
    normalized: list[tuple[str, Path]] = []
    labels: set[str] = set()
    safe_labels: set[str] = set()
    for label, path in cases:
        if not label:
            raise ValueError("方案名称不能为空。")
        safe_label = sanitize_label(label)
        if label in labels or safe_label in safe_labels:
            raise ValueError(f"方案名称重复或输出文件名冲突: {label!r}")
        resolved_path = path.resolve()
        if not resolved_path.exists():
            raise FileNotFoundError(
                f"Input CSV not found for case {label!r}: {resolved_path}"
            )
        labels.add(label)
        safe_labels.add(safe_label)
        normalized.append((label, resolved_path))
    return normalized


def evaluate_case(
    input_path: Path,
    parameter_path: Path,
    target_levels: dict[str, float],
) -> dict[str, object]:
    raw, encoding = read_csv_raw(input_path)
    data, time_minutes, start_index, start_label = parse_time_axis(raw)
    sample_minutes = float(np.median(np.diff(time_minutes)))
    pools = extract_pool_series(raw, data, start_index)
    metric_rows = []
    for pool in pools:
        gate_id = str(pool["gate_id"])
        if gate_id not in target_levels:
            raise ValueError(
                f"Model parameter workbook has no target level for "
                f"{gate_id} ({pool['pool_id']})"
            )
        metric_rows.append(
            evaluate_pool(
                pool,
                target_levels[gate_id],
                time_minutes,
            )
        )
    metrics = pd.DataFrame(metric_rows)
    steady_start_values = pd.to_numeric(
        metrics["稳态识别起点_控制后min"], errors="coerce"
    ).dropna()
    steady_statistics_start_minimum = (
        math.nan if steady_start_values.empty else float(steady_start_values.min())
    )
    steady_statistics_start_maximum = (
        math.nan if steady_start_values.empty else float(steady_start_values.max())
    )
    return {
        "metrics": metrics,
        "summary": build_summary(metrics),
        "parameters": build_parameters(
            input_path,
            parameter_path,
            encoding,
            len(pools),
            len(target_levels),
            sample_minutes,
            steady_statistics_start_minimum,
            steady_statistics_start_maximum,
        ),
        "time_minutes": time_minutes,
        "start_label": start_label,
        "sample_minutes": sample_minutes,
        "encoding": encoding,
        "pool_count": len(pools),
        "steady_statistics_start_minimum": steady_statistics_start_minimum,
        "steady_statistics_start_maximum": steady_statistics_start_maximum,
        "level_by_pool": {
            str(pool["pool_id"]): np.asarray(pool["level"], dtype=float)
            for pool in pools
        },
    }


def main() -> None:
    args = parse_arguments()
    parameter_path = args.parameter_file.resolve()
    output_dir = args.output_dir.resolve()
    cases = resolve_cases(args)
    if GATE_ACTION_CHANGE_TOLERANCE_M3S < 0:
        raise ValueError("闸门动作阈值不得为负数")
    if STEADY_LEVEL_STEP_CHANGE_TOLERANCE_M <= 0:
        raise ValueError("稳态逐步长水位变幅阈值必须大于0")
    if STEADY_LEVEL_TOTAL_RANGE_TOLERANCE_M <= 0:
        raise ValueError("稳态区间总水位范围阈值必须大于0")
    if STEADY_LEVEL_MINIMUM_DURATION_MINUTES <= 0:
        raise ValueError("稳态区间最短持续时间必须大于0")

    target_levels = read_target_levels(parameter_path)
    print(f"Parameter workbook: {parameter_path}")
    results: list[tuple[str, Path, dict[str, object]]] = []
    reference_time: np.ndarray | None = None
    reference_start_label: str | None = None
    for label, input_path in cases:
        result = evaluate_case(input_path, parameter_path, target_levels)
        time_minutes = np.asarray(result["time_minutes"], dtype=float)
        start_label = str(result["start_label"])
        if reference_time is None:
            reference_time = time_minutes
            reference_start_label = start_label
        elif (
            len(reference_time) != len(time_minutes)
            or not np.allclose(reference_time, time_minutes, rtol=0.0, atol=1.0e-9)
        ):
            raise ValueError(
                "The two cases must use the same evaluation duration and time grid."
            )
        elif start_label != reference_start_label:
            raise ValueError(
                "The two cases must use the same absolute evaluation start time."
            )
        results.append((label, input_path, result))

    for label, input_path, result in results:
        paths = write_reports(
            result["metrics"],
            result["summary"],
            result["parameters"],
            output_dir,
            label if len(cases) == 2 else None,
        )
        verify_reports(paths, int(result["pool_count"]))
        print(f"\nCase: {label}")
        print(f"Input: {input_path}")
        print(f"Encoding: {result['encoding']}")
        print(f"Control start: {result['start_label']}")
        print(f"Sample interval: {float(result['sample_minutes']):g} min")
        print(
            "Steady-level standard-deviation interval: automatically detected "
            "independently per pool; step change < "
            f"{STEADY_LEVEL_STEP_CHANGE_TOLERANCE_M:g} m, total range <= "
            f"{STEADY_LEVEL_TOTAL_RANGE_TOLERANCE_M:g} m, duration >= "
            f"{STEADY_LEVEL_MINIMUM_DURATION_MINUTES:g} min; detected starts "
            f"range from control start + "
            f"{float(result['steady_statistics_start_minimum']):g} to "
            f"{float(result['steady_statistics_start_maximum']):g} min"
        )
        for path in paths:
            print(f"Output: {path}")

    if len(results) == 2:
        first_label, _first_path, first_result = results[0]
        second_label, _second_path, second_result = results[1]
        detail, comparison_summary = build_comparison_reports(
            first_label,
            first_result["metrics"],
            second_label,
            second_result["metrics"],
        )
        comparison_paths = write_comparison_reports(
            detail, comparison_summary, output_dir
        )
        verify_comparison_reports(
            comparison_paths, int(first_result["pool_count"])
        )
        conclusion = comparison_summary.iloc[-1]
        print("\nComparison:")
        print(
            f"Overall winner: {conclusion['平均值更优方案']} "
            f"({first_label} wins={int(conclusion['方案1胜出渠池数'])}, "
            f"{second_label} wins={int(conclusion['方案2胜出渠池数'])}, "
            f"ties={int(conclusion['平局渠池数'])}, "
            f"unavailable={int(conclusion['无法比较渠池数'])})"
        )
        for path in comparison_paths:
            print(f"Output: {path}")


if __name__ == "__main__":
    main()
