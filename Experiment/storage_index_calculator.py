from __future__ import annotations

import pickle
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import effective_storage_range as esr

hydro = esr.hydro


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORAGE_INDEX_DIR = PROJECT_ROOT / "data" / "Processing" / "StorageIndex"
INPUT_CSV = STORAGE_INDEX_DIR / "storage_index_input.csv"
OUTPUT_CSV = STORAGE_INDEX_DIR / "storage_index_results.csv"
ERROR_CSV = STORAGE_INDEX_DIR / "storage_index_errors.csv"

# Each worker handles a moderate batch so Python startup, model-copy, and CSV
# parsing costs are shared while native crashes remain isolated and retryable.
CASES_PER_WORKER = 200
NATIVE_CRASH_RETRIES = 1
RESUME_EXISTING_RESULTS = True
# Independent batch workers run concurrently. Each worker receives its own
# hydrodynamic-model directory, so INPUTFILE/OUTPUTFILE files never overlap.
# Set this to 1 to reproduce the previous serial execution schedule.
MAX_PARALLEL_WORKERS = 8
WORKER_PROGRESS_INTERVAL = 10
WORKER_FLAG = "--storage-index-batch-worker"

# Worker processes replace this with their private model directory. The main
# process leaves it as None and never runs a hydrodynamic case directly.
ACTIVE_MODEL_DIR: Path | None = None


@dataclass(frozen=True)
class StorageIndexCase:
    case_name: str
    pool_id: str
    downstream_level_m: float
    min_downstream_operating_level_m: float
    max_downstream_operating_level_m: float
    upstream_flow_m3s: float
    diversion_flow_m3s: float
    delta_q_m3s: float
    disturbance_mode: str
    response_threshold: float
    tau_min: float
    tr_min: float
    baseline_window_min: float
    pre_disturbance_steady_range_m: float
    min_disturbance_response_m: float
    gate_section_match_tolerance_m: float
    steady_level_source: str
    steady_level_window_min: float
    post_steady_allowed_drop_m: float
    post_steady_allowed_rise_m: float
    failure_judgment_mode: str
    model_archive_mode: str


class HydrodynamicFailureWithStorageIndex(RuntimeError):
    def __init__(
        self,
        reasons: list[str],
        result: dict[str, object],
    ) -> None:
        super().__init__("; ".join(reasons))
        self.result = result


REQUIRED_COLUMNS = [
    "case_name",
    "pool_id",
    "downstream_level_m",
    "min_downstream_operating_level_m",
    "max_downstream_operating_level_m",
    "upstream_flow_m3s",
    "diversion_flow_m3s",
    "delta_q_m3s",
    "disturbance_mode",
    "response_threshold",
    "tau_min",
    "Tr_min",
    "baseline_window_min",
    "pre_disturbance_steady_range_m",
    "min_disturbance_response_m",
    "gate_section_match_tolerance_m",
    "steady_level_source",
    "steady_level_window_min",
    "post_steady_allowed_drop_m",
    "post_steady_allowed_rise_m",
    "model_archive_mode",
]


def _as_float(row: pd.Series, column: str) -> float:
    value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
    if not np.isfinite(value):
        raise ValueError(f"{column} must be a finite number")
    return float(value)


def _load_cases(path: Path) -> list[StorageIndexCase]:
    if not path.is_file():
        raise FileNotFoundError(f"Storage-index input CSV not found: {path}")
    table = pd.read_csv(path, encoding="utf-8-sig")
    missing = [column for column in REQUIRED_COLUMNS if column not in table.columns]
    if missing:
        raise ValueError("Input CSV is missing columns: " + ", ".join(missing))
    if table.empty:
        raise ValueError("Input CSV contains no experiment cases")

    cases: list[StorageIndexCase] = []
    for row_number, row in table.iterrows():
        if "enabled" in table.columns and not bool(int(row["enabled"])):
            continue
        case = StorageIndexCase(
            case_name=str(row["case_name"]).strip(),
            pool_id=str(row["pool_id"]).strip().upper(),
            downstream_level_m=_as_float(row, "downstream_level_m"),
            min_downstream_operating_level_m=_as_float(
                row, "min_downstream_operating_level_m"
            ),
            max_downstream_operating_level_m=_as_float(
                row, "max_downstream_operating_level_m"
            ),
            upstream_flow_m3s=_as_float(row, "upstream_flow_m3s"),
            diversion_flow_m3s=_as_float(row, "diversion_flow_m3s"),
            delta_q_m3s=_as_float(row, "delta_q_m3s"),
            disturbance_mode=str(row["disturbance_mode"]).strip(),
            response_threshold=_as_float(row, "response_threshold"),
            tau_min=_as_float(row, "tau_min"),
            tr_min=_as_float(row, "Tr_min"),
            baseline_window_min=_as_float(row, "baseline_window_min"),
            pre_disturbance_steady_range_m=_as_float(
                row, "pre_disturbance_steady_range_m"
            ),
            min_disturbance_response_m=_as_float(
                row, "min_disturbance_response_m"
            ),
            gate_section_match_tolerance_m=_as_float(
                row, "gate_section_match_tolerance_m"
            ),
            steady_level_source=str(row["steady_level_source"]).strip(),
            steady_level_window_min=_as_float(row, "steady_level_window_min"),
            post_steady_allowed_drop_m=_as_float(
                row, "post_steady_allowed_drop_m"
            ),
            post_steady_allowed_rise_m=_as_float(
                row, "post_steady_allowed_rise_m"
            ),
            failure_judgment_mode=str(
                row.get("failure_judgment_mode", "any_time")
            ).strip().lower(),
            model_archive_mode=str(row["model_archive_mode"]).strip().lower(),
        )
        _validate_case(case, row_number + 2)
        cases.append(case)
    if not cases:
        raise ValueError("Input CSV contains no enabled experiment cases")
    return cases


def _validate_case(case: StorageIndexCase, csv_row: int) -> None:
    prefix = f"CSV row {csv_row}: "
    if not case.case_name:
        raise ValueError(prefix + "case_name cannot be empty")
    if case.delta_q_m3s == 0:
        raise ValueError(prefix + "delta_q_m3s cannot be zero")
    if not 0 < case.response_threshold <= 1:
        raise ValueError(prefix + "response_threshold must be in (0, 1]")
    if case.tau_min <= 0:
        raise ValueError(prefix + "tau_min must be positive")
    if case.tr_min < 0:
        raise ValueError(prefix + "Tr_min cannot be negative")
    if not np.isclose(case.tr_min / 5.0, round(case.tr_min / 5.0)):
        raise ValueError(prefix + "Tr_min must be a multiple of 5 minutes")
    if case.min_downstream_operating_level_m >= case.max_downstream_operating_level_m:
        raise ValueError(prefix + "minimum operating level must be below maximum")
    if case.post_steady_allowed_drop_m < 0:
        raise ValueError(prefix + "post_steady_allowed_drop_m cannot be negative")
    if case.post_steady_allowed_rise_m < 0:
        raise ValueError(prefix + "post_steady_allowed_rise_m cannot be negative")
    if case.failure_judgment_mode not in {"any_time", "recovered_steady"}:
        raise ValueError(
            prefix
            + "failure_judgment_mode must be any_time or recovered_steady"
        )
    if not (
        case.min_downstream_operating_level_m
        <= case.downstream_level_m
        <= case.max_downstream_operating_level_m
    ):
        raise ValueError(prefix + "current downstream level is outside min/max limits")
    if case.model_archive_mode not in {"none", "results", "full"}:
        raise ValueError(prefix + "model_archive_mode must be none, results, or full")


def _configure_effective_range_module(case: StorageIndexCase) -> None:
    esr.BASELINE_WINDOW_MIN = case.baseline_window_min
    esr.PRE_DISTURBANCE_STEADY_RANGE_M = case.pre_disturbance_steady_range_m
    esr.MIN_DISTURBANCE_RESPONSE_M = case.min_disturbance_response_m
    esr.GATE_SECTION_MATCH_TOLERANCE_M = case.gate_section_match_tolerance_m
    esr.STEADY_LEVEL_SOURCE = case.steady_level_source
    esr.STEADY_LEVEL_WINDOW_MIN = case.steady_level_window_min
    esr.RESPONSE_DELAY_MIN = case.tr_min


def _linear_interpolate_or_extrapolate(
    x: float,
    x_values: np.ndarray,
    y_values: np.ndarray,
) -> float:
    order = np.argsort(x_values)
    xs = np.asarray(x_values, dtype=float)[order]
    ys = np.asarray(y_values, dtype=float)[order]
    if len(xs) < 2:
        raise ValueError("Each hydraulic-gradient flow group needs at least two levels")
    if np.any(np.diff(xs) <= 0):
        raise ValueError("Hydraulic-gradient levels must be unique")

    if x <= xs[0]:
        left, right = 0, 1
    elif x >= xs[-1]:
        left, right = len(xs) - 2, len(xs) - 1
    else:
        right = int(np.searchsorted(xs, x, side="right"))
        left = right - 1
    ratio = (x - xs[left]) / (xs[right] - xs[left])
    return float(ys[left] + ratio * (ys[right] - ys[left]))


@lru_cache(maxsize=None)
def _hydraulic_gradient_curve(parameter_table: Path) -> pd.DataFrame:
    curve = pd.read_excel(parameter_table, sheet_name="渠段水力坡降曲线")
    curve.columns = [str(column).strip() for column in curve.columns]
    return curve


def _hydraulic_head_difference_m(
    parameter_table: Path,
    pool_id: str,
    upstream_flow_m3s: float,
    downstream_level_m: float,
) -> float:
    curve = _hydraulic_gradient_curve(parameter_table)
    required = ["渠池编号", "上游起调流量", "下游初始水位", "水头差"]
    missing = [column for column in required if column not in curve.columns]
    if missing:
        raise ValueError("Hydraulic-gradient sheet is missing columns: " + ", ".join(missing))

    pool_curve = curve[
        curve["渠池编号"].astype(str).str.strip().str.upper() == pool_id.upper()
    ].copy()
    if pool_curve.empty:
        raise ValueError(f"No hydraulic-gradient curve found for pool {pool_id}")
    for column in required[1:]:
        pool_curve[column] = pd.to_numeric(pool_curve[column], errors="coerce")
    if pool_curve[required[1:]].isna().any().any():
        raise ValueError(f"Hydraulic-gradient curve for {pool_id} contains invalid values")

    flow_values: list[float] = []
    head_differences: list[float] = []
    for flow, rows in pool_curve.groupby("上游起调流量", sort=True):
        flow_values.append(float(flow))
        head_differences.append(
            _linear_interpolate_or_extrapolate(
                downstream_level_m,
                rows["下游初始水位"].to_numpy(dtype=float),
                rows["水头差"].to_numpy(dtype=float),
            )
        )

    flows = np.asarray(flow_values, dtype=float)
    differences = np.asarray(head_differences, dtype=float)
    if len(flows) == 1:
        return float(differences[0])

    # Match TribleCurve.getV2ByV0V1: clamp the first axis (flow), then
    # linearly interpolate between its two neighboring curves.
    lookup_flow = float(np.clip(upstream_flow_m3s, flows[0], flows[-1]))
    return float(np.interp(lookup_flow, flows, differences))


def _run_hydrodynamic_case(
    case: StorageIndexCase,
    downstream_level_m: float,
    delta_q_m3s: float,
) -> tuple[list[Path], hydro.PreparedCase, float, float, str | None]:
    model_dir = ACTIVE_MODEL_DIR or hydro.MODEL_DIR
    head_difference_m = _hydraulic_head_difference_m(
        hydro.PARAMETER_TABLE,
        case.pool_id,
        case.upstream_flow_m3s,
        downstream_level_m,
    )
    upstream_level_m = downstream_level_m + head_difference_m
    esr.POOL_ID = case.pool_id
    esr.UPSTREAM_LEVEL_M = upstream_level_m
    esr.DOWNSTREAM_LEVEL_M = downstream_level_m
    esr.UPSTREAM_FLOW_M3S = case.upstream_flow_m3s
    esr.DIVERSION_FLOW_M3S = case.diversion_flow_m3s
    esr.DELTA_Q_M3S = delta_q_m3s
    esr.DISTURBANCE_MODE = case.disturbance_mode
    esr.MODEL_ARCHIVE_MODE = case.model_archive_mode
    experiment = hydro.ExperimentCase(
        pool_id=case.pool_id,
        upstream_level_m=upstream_level_m,
        downstream_level_m=downstream_level_m,
        upstream_flow_m3s=case.upstream_flow_m3s,
        diversion_flow_m3s=case.diversion_flow_m3s,
        delta_q_m3s=delta_q_m3s,
        case_name=f"{case.pool_id}_effective_range",
        disturbance_mode=case.disturbance_mode,
        response_delay_min=case.tr_min,
    )
    prepared = hydro.prepare_case(
        experiment,
        model_dir=model_dir,
        archive_mode=case.model_archive_mode,
    )
    hydrodynamic_failure: str | None = None
    try:
        outputs = hydro.run_model(prepared, model_dir=model_dir)
    except hydro.HydrodynamicSimulationError as error:
        output_dir = model_dir / "OUTPUTFILE"
        expected_names = (
            "constant_result(COM).csv",
            "dynamic_gate_result(COM).csv",
            "dynamic_Q_result(COM).csv",
            "dynamic_Z_result(COM).csv",
        )
        outputs = [output_dir / name for name in expected_names]
        outputs_complete = all(
            path.is_file() and path.stat().st_size > 0
            for path in outputs
        ) and all(
            hydro._output_is_complete(path)
            for path in outputs
            if path.name.startswith("dynamic_")
        )
        if not outputs_complete:
            raise
        hydrodynamic_failure = str(error)
        if prepared.case_dir is not None:
            archived_output = prepared.case_dir / "OUTPUTFILE"
            archived_output.mkdir(parents=True, exist_ok=True)
            archived_paths: list[Path] = []
            for source in outputs:
                destination = archived_output / source.name
                shutil.copy2(source, destination)
                archived_paths.append(destination)
            (prepared.case_dir / "hydrodynamic_failure.txt").write_text(
                hydrodynamic_failure + "\n",
                encoding="utf-8",
            )
            outputs = archived_paths
    return (
        outputs,
        prepared,
        head_difference_m,
        upstream_level_m,
        hydrodynamic_failure,
    )


def _truncated_analysis_results(
    z_result_path: Path,
    gate_result_path: Path,
    case: StorageIndexCase,
    work_dir: Path,
) -> tuple[Path, Path]:
    z_raw = pd.read_csv(
        z_result_path,
        header=None,
        encoding="gbk",
        low_memory=False,
    )
    gate_raw = pd.read_csv(
        gate_result_path,
        header=None,
        encoding="gbk",
        low_memory=False,
    )
    if len(z_raw) != len(gate_raw) or len(gate_raw) < 3:
        raise ValueError(
            f"{case.case_name}: hydrodynamic result row counts do not match"
        )

    gate_names = gate_raw.iloc[0].fillna("").astype(str)
    variable_names = gate_raw.iloc[1].fillna("").astype(str)
    upstream_gate_id, downstream_gate_id = hydro._pool_gate_ids(case.pool_id)

    def gate_column(gate_id: str, variable: str) -> int:
        matches = [
            index
            for index in range(gate_raw.shape[1])
            if gate_names.iloc[index].strip().upper().startswith(
                gate_id.upper() + "-"
            )
            and variable_names.iloc[index].strip().lower() == variable.lower()
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Cannot uniquely locate {gate_id} {variable} in "
                "dynamic_gate_result"
            )
        return matches[0]

    boundary_columns = (
        gate_column(upstream_gate_id, "Zdown"),
        gate_column(downstream_gate_id, "Zup"),
    )
    time_s = pd.to_numeric(
        gate_raw.iloc[2:, 0],
        errors="coerce",
    ).to_numpy(dtype=float)
    boundary_values = gate_raw.iloc[
        2:,
        list(boundary_columns),
    ].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    response_end_s = (
        hydro.DISTURBANCE_START_SECONDS
        + (case.tau_min + case.tr_min) * 60.0
    )
    in_analysis_window = time_s <= response_end_s + 1.0e-9
    invalid = (
        ~np.isfinite(time_s)
        | ~np.isfinite(boundary_values).all(axis=1)
    ) & in_analysis_window
    invalid_positions = np.flatnonzero(invalid)
    last_position = (
        int(invalid_positions[0]) - 1
        if len(invalid_positions)
        else int(np.flatnonzero(in_analysis_window)[-1])
    )
    if (
        last_position < 0
        or time_s[last_position] < hydro.DISTURBANCE_START_SECONDS
    ):
        raise ValueError(
            f"{case.case_name}: no valid post-disturbance response remains "
            "before the hydrodynamic output becomes invalid"
        )

    retained_row_count = last_position + 3
    truncated_z = work_dir / "failed_current_dynamic_Z_result(COM).csv"
    truncated_gate = (
        work_dir / "failed_current_dynamic_gate_result(COM).csv"
    )
    z_raw.iloc[:retained_row_count].to_csv(
        truncated_z,
        header=False,
        index=False,
        encoding="gbk",
    )
    gate_raw.iloc[:retained_row_count].to_csv(
        truncated_gate,
        header=False,
        index=False,
        encoding="gbk",
    )
    return truncated_z, truncated_gate


@lru_cache(maxsize=None)
def _pool_stake_range(
    parameter_table: Path,
    pool_id: str,
) -> tuple[str, str, float]:
    gate_table = pd.read_excel(parameter_table, sheet_name="gate_para")
    required = ["闸门编号", "桩号"]
    missing = [column for column in required if column not in gate_table.columns]
    if missing:
        raise ValueError("gate_para is missing columns: " + ", ".join(missing))

    gate_ids = gate_table["闸门编号"].astype(str).str.strip().str.upper()
    upstream_gate_id, downstream_gate_id = hydro._pool_gate_ids(pool_id)

    def stake_for(gate_id: str) -> float:
        matches = pd.to_numeric(
            gate_table.loc[gate_ids == gate_id, "桩号"],
            errors="coerce",
        )
        if len(matches) != 1 or not np.isfinite(matches.iloc[0]):
            raise ValueError(
                f"Cannot uniquely determine the stake for {gate_id}"
            )
        return float(matches.iloc[0])

    upstream_stake_m = stake_for(upstream_gate_id)
    downstream_stake_m = stake_for(downstream_gate_id)
    return (
        esr._format_stake(upstream_stake_m),
        esr._format_stake(downstream_stake_m),
        abs(downstream_stake_m - upstream_stake_m),
    )


def _post_disturbance_level_flag(
    gate_result_path: Path,
    case: StorageIndexCase,
) -> tuple[int, float, float, float, float, float]:
    gate_raw, time_s, _ = esr._read_two_header_csv(gate_result_path)
    _, downstream_gate_id = hydro._pool_gate_ids(case.pool_id)
    downstream_forebay_level = esr._gate_series(
        gate_raw,
        downstream_gate_id,
        "Zup",
    )

    baseline_start_s = (
        hydro.DISTURBANCE_START_SECONDS - case.baseline_window_min * 60.0
    )
    baseline_mask = (
        (time_s >= baseline_start_s)
        & (time_s < hydro.DISTURBANCE_START_SECONDS)
    )
    if not baseline_mask.any():
        raise ValueError(
            f"{case.case_name}: insufficient downstream-forebay data for "
            "the pre-disturbance baseline"
        )
    baseline_values = downstream_forebay_level[baseline_mask]
    if not np.isfinite(baseline_values).all():
        raise ValueError(
            f"{case.case_name}: invalid downstream-forebay values in the "
            "pre-disturbance baseline"
        )
    baseline_level_m = float(np.mean(baseline_values))

    lower_limit_m = max(
        case.min_downstream_operating_level_m,
        baseline_level_m - case.post_steady_allowed_drop_m,
    )
    upper_limit_m = min(
        case.max_downstream_operating_level_m,
        baseline_level_m + case.post_steady_allowed_rise_m,
    )
    if lower_limit_m > upper_limit_m:
        raise ValueError(
            f"{case.case_name}: daily-variation and operating-level ranges "
            "have no intersection"
        )
    if (
        baseline_level_m < lower_limit_m - 1.0e-12
        or baseline_level_m > upper_limit_m + 1.0e-12
    ):
        raise ValueError(
            f"{case.case_name}: pre_disturbance_baseline_outside_limits: "
            f"baseline={baseline_level_m:.6f} m, allowed range="
            f"[{lower_limit_m:.6f}, {upper_limit_m:.6f}] m"
        )

    post_disturbance_mask = time_s >= hydro.DISTURBANCE_START_SECONDS
    if not post_disturbance_mask.any():
        raise ValueError(
            f"{case.case_name}: insufficient downstream-forebay data for "
            "the post-disturbance operating-level check"
        )

    post_disturbance_values = downstream_forebay_level[post_disturbance_mask]
    if not np.isfinite(post_disturbance_values).all():
        raise ValueError(
            f"{case.case_name}: invalid downstream-forebay values in the "
            "post-disturbance operating-level check"
        )

    if case.failure_judgment_mode == "any_time":
        evaluated_values = post_disturbance_values
    else:
        steady_end_s = float(np.max(time_s))
        steady_start_s = steady_end_s - case.steady_level_window_min * 60.0
        recovered_steady_mask = (
            (time_s > steady_start_s)
            & (time_s <= steady_end_s)
            & (time_s >= hydro.DISTURBANCE_START_SECONDS)
        )
        if not recovered_steady_mask.any():
            raise ValueError(
                f"{case.case_name}: insufficient downstream-forebay data "
                "for the recovered-steady-state check"
            )
        evaluated_values = downstream_forebay_level[recovered_steady_mask]
        if not np.isfinite(evaluated_values).all():
            raise ValueError(
                f"{case.case_name}: invalid downstream-forebay values in "
                "the recovered-steady-state window"
            )
        recovered_steady_range_m = float(
            np.max(evaluated_values) - np.min(evaluated_values)
        )
        if (
            recovered_steady_range_m
            > case.pre_disturbance_steady_range_m
        ):
            raise ValueError(
                f"{case.case_name}: post_disturbance_not_steady: final "
                f"{case.steady_level_window_min:.3f}-minute downstream-"
                f"forebay range is {recovered_steady_range_m:.6f} m, above "
                f"the configured {case.pre_disturbance_steady_range_m:.6f} "
                "m tolerance"
            )

    post_min_level_m = float(np.min(evaluated_values))
    post_max_level_m = float(np.max(evaluated_values))
    level_exceeded = np.any(
        (evaluated_values < lower_limit_m - 1.0e-12)
        | (evaluated_values > upper_limit_m + 1.0e-12)
    )
    return (
        int(level_exceeded),
        post_min_level_m,
        post_max_level_m,
        lower_limit_m,
        upper_limit_m,
        baseline_level_m,
    )


def _calculate_case(case: StorageIndexCase, work_dir: Path) -> dict[str, object]:
    _configure_effective_range_module(case)
    hydrodynamic_failures: list[str] = []

    (
        current_outputs,
        current_prepared,
        _,
        _,
        current_hydrodynamic_failure,
    ) = _run_hydrodynamic_case(
        case,
        case.downstream_level_m,
        case.delta_q_m3s,
    )
    if current_hydrodynamic_failure is not None:
        hydrodynamic_failures.append(
            "current_condition: " + current_hydrodynamic_failure
        )
    current_z = esr._find_result(current_outputs, "dynamic_Z_result(COM).csv")
    current_gate = esr._find_result(
        current_outputs, "dynamic_gate_result(COM).csv"
    )
    pool_start_stake, pool_end_stake, pool_length_m = _pool_stake_range(
        hydro.PARAMETER_TABLE,
        case.pool_id,
    )
    (
        post_steady_level_out_of_range_flag,
        post_disturbance_min_level_m,
        post_disturbance_max_level_m,
        failure_level_lower_limit_m,
        failure_level_upper_limit_m,
        pre_disturbance_baseline_level_m,
    ) = (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
    try:
        (
            post_steady_level_out_of_range_flag,
            post_disturbance_min_level_m,
            post_disturbance_max_level_m,
            failure_level_lower_limit_m,
            failure_level_upper_limit_m,
            pre_disturbance_baseline_level_m,
        ) = _post_disturbance_level_flag(current_gate, case)
    except ValueError as error:
        if current_hydrodynamic_failure is None:
            raise
        hydrodynamic_failures.append(
            "post_disturbance_level_check: " + str(error)
        )

    analysis_z = current_z
    analysis_gate = current_gate
    if current_hydrodynamic_failure is not None:
        analysis_z, analysis_gate = _truncated_analysis_results(
            current_z,
            current_gate,
            case,
            work_dir,
        )
    analysis = esr.analyze_effective_storage_range(
        z_result_path=analysis_z,
        gate_result_path=analysis_gate,
        parameter_table=hydro.PARAMETER_TABLE,
        pool_id=case.pool_id,
        response_threshold=case.response_threshold,
        disturbance_start_s=hydro.DISTURBANCE_START_SECONDS,
        requested_delta_q_m3s=case.delta_q_m3s,
        effective_delta_q_m3s=current_prepared.effective_delta_q_m3s,
        disturbance_mode=case.disturbance_mode,
        summary_path=work_dir / "effective_range.csv",
        section_response_path=work_dir / "section_response.csv",
        propagation_time_min=case.tau_min + case.tr_min,
    )
    summary = analysis.summary.iloc[0]

    # Capture the first simulation's response baseline before the subsequent
    # limit-level simulation can overwrite the shared model output directory.
    z_raw, z_time_s, z_values = esr._read_two_header_csv(current_z)
    section_ids = z_raw.iloc[0, 1:].fillna("").astype(str).to_numpy()
    section_stakes_m = pd.to_numeric(
        z_raw.iloc[1, 1:], errors="coerce"
    ).to_numpy(dtype=float)
    upstream_section = str(analysis.section_response.iloc[0]["section_id"])
    downstream_section = str(summary["disturbance_section"])
    upstream_positions = np.flatnonzero(section_ids == upstream_section)
    downstream_positions = np.flatnonzero(section_ids == downstream_section)
    if len(upstream_positions) != 1:
        raise ValueError(
            f"{case.case_name}: expected one upstream section {upstream_section}, "
            f"found {len(upstream_positions)}"
        )
    if len(downstream_positions) != 1:
        raise ValueError(
            f"{case.case_name}: expected one downstream section {downstream_section}, "
            f"found {len(downstream_positions)}"
        )
    upstream_boundary_stake_m = float(
        section_stakes_m[upstream_positions[0]]
    )
    downstream_boundary_stake_m = float(
        section_stakes_m[downstream_positions[0]]
    )
    baseline_start_s = (
        hydro.DISTURBANCE_START_SECONDS - case.baseline_window_min * 60.0
    )
    baseline_mask = (
        (z_time_s >= baseline_start_s)
        & (z_time_s < hydro.DISTURBANCE_START_SECONDS)
    )
    if not baseline_mask.any():
        raise ValueError(
            f"{case.case_name}: no control-section data in the baseline window"
        )
    current_upstream_baseline_level_m = float(
        np.nanmean(z_values[baseline_mask, upstream_positions[0]])
    )
    current_downstream_baseline_level_m = float(
        np.nanmean(z_values[baseline_mask, downstream_positions[0]])
    )
    if not np.isfinite(current_upstream_baseline_level_m) or not np.isfinite(
        current_downstream_baseline_level_m
    ):
        raise ValueError(
            f"{case.case_name}: invalid pre-disturbance pool-boundary baseline"
        )
    current_baseline_head_difference_m = (
        current_upstream_baseline_level_m - current_downstream_baseline_level_m
    )
    effective_rows = analysis.section_response[
        analysis.section_response["in_continuous_effective_range"]
    ]
    if effective_rows.empty:
        raise ValueError(f"{case.case_name}: effective storage range is empty")
    start = effective_rows.iloc[0]
    end = effective_rows.iloc[-1]

    current_volume = esr.calculate_effective_range_volume(
        z_result_path=current_z,
        effective_start_section=str(start["section_id"]),
        effective_start_stake_m=float(start["stake_m"]),
        effective_end_section=str(end["section_id"]),
        effective_end_stake_m=float(end["stake_m"]),
        disturbance_start_s=hydro.DISTURBANCE_START_SECONDS,
        section_level_path=work_dir / "current_SECTION_LEVEL.txt",
        volume_range_path=work_dir / "current_VOLUME_RANGE.txt",
        volume_output_csv=work_dir / "current_volume.csv",
    )

    effective_delta_q = float(current_prepared.effective_delta_q_m3s)
    if effective_delta_q > 0:
        direction = "positive"
        limit_kind = "minimum"
        limit_level = case.min_downstream_operating_level_m
    elif effective_delta_q < 0:
        direction = "negative"
        limit_kind = "maximum"
        limit_level = case.max_downstream_operating_level_m
    else:
        raise ValueError(f"{case.case_name}: effective deltaQ is zero")

    (
        limit_outputs,
        _,
        _,
        _,
        limit_hydrodynamic_failure,
    ) = _run_hydrodynamic_case(
        case,
        limit_level,
        case.delta_q_m3s,
    )
    if limit_hydrodynamic_failure is not None:
        hydrodynamic_failures.append(
            "limit_condition: " + limit_hydrodynamic_failure
        )
    limit_z = esr._find_result(limit_outputs, "dynamic_Z_result(COM).csv")

    limit_raw, limit_time_s, limit_z_values = esr._read_two_header_csv(limit_z)
    limit_section_ids = (
        limit_raw.iloc[0, 1:].fillna("").astype(str).to_numpy()
    )
    limit_stakes_m = pd.to_numeric(
        limit_raw.iloc[1, 1:], errors="coerce"
    ).to_numpy(dtype=float)
    (
        limit_steady_profile,
        _,
        _,
    ) = esr._steady_level_profile(
        limit_time_s,
        limit_z_values,
        hydro.DISTURBANCE_START_SECONDS,
    )
    limit_upstream_level_m, _ = esr.corresponding_profile_level(
        reference_section_ids=section_ids,
        reference_stakes_m=section_stakes_m,
        reference_section_id=upstream_section,
        reference_stake_m=upstream_boundary_stake_m,
        target_section_ids=limit_section_ids,
        target_stakes_m=limit_stakes_m,
        target_profile=limit_steady_profile,
        context=f"{case.case_name} upstream pool boundary",
    )
    limit_start_level_m, _ = esr.corresponding_profile_level(
        reference_section_ids=section_ids,
        reference_stakes_m=section_stakes_m,
        reference_section_id=str(start["section_id"]),
        reference_stake_m=float(start["stake_m"]),
        target_section_ids=limit_section_ids,
        target_stakes_m=limit_stakes_m,
        target_profile=limit_steady_profile,
        context=f"{case.case_name} effective range start",
    )
    limit_end_level_m, _ = esr.corresponding_profile_level(
        reference_section_ids=section_ids,
        reference_stakes_m=section_stakes_m,
        reference_section_id=str(end["section_id"]),
        reference_stake_m=float(end["stake_m"]),
        target_section_ids=limit_section_ids,
        target_stakes_m=limit_stakes_m,
        target_profile=limit_steady_profile,
        context=f"{case.case_name} effective range end",
    )
    limit_control_level_m, _ = esr.corresponding_profile_level(
        reference_section_ids=section_ids,
        reference_stakes_m=section_stakes_m,
        reference_section_id=downstream_section,
        reference_stake_m=downstream_boundary_stake_m,
        target_section_ids=limit_section_ids,
        target_stakes_m=limit_stakes_m,
        target_profile=limit_steady_profile,
        context=f"{case.case_name} downstream pool boundary",
    )
    if not np.isfinite(limit_control_level_m):
        raise ValueError(
            f"{case.case_name}: invalid limit-level downstream baseline"
        )
    limit_downstream_level_m = limit_control_level_m
    limit_head_difference_m = (
        limit_upstream_level_m - limit_downstream_level_m
    )

    limit_volume = esr.calculate_effective_range_volume(
        z_result_path=limit_z,
        effective_start_section=None,
        effective_start_stake_m=float(start["stake_m"]),
        effective_end_section=None,
        effective_end_stake_m=float(end["stake_m"]),
        disturbance_start_s=hydro.DISTURBANCE_START_SECONDS,
        section_level_path=work_dir / "limit_SECTION_LEVEL.txt",
        volume_range_path=work_dir / "limit_VOLUME_RANGE.txt",
        volume_output_csv=work_dir / "limit_volume.csv",
        effective_start_level_m=limit_start_level_m,
        effective_end_level_m=limit_end_level_m,
    )

    current_volume_m3 = float(current_volume["effective_volume_m3"])
    limit_volume_m3 = float(limit_volume["effective_volume_m3"])
    if effective_delta_q > 0:
        dynamic_volume_m3 = current_volume_m3 - limit_volume_m3
        formula = "V_current - V_min"
    else:
        dynamic_volume_m3 = limit_volume_m3 - current_volume_m3
        formula = "V_max - V_current"
    if dynamic_volume_m3 < -1.0e-6:
        raise ValueError(
            f"{case.case_name}: directional dynamic volume is negative "
            f"({dynamic_volume_m3:.6f} m3); check operating levels"
        )
    dynamic_volume_m3 = max(0.0, dynamic_volume_m3)

    tau_s = case.tau_min * 60.0
    tr_s = case.tr_min * 60.0
    regulation_horizon_s = tau_s + tr_s
    required_volume_m3 = abs(effective_delta_q) * regulation_horizon_s
    storage_index = dynamic_volume_m3 / required_volume_m3
    result = {
        "case_name": case.case_name,
        "pool_id": case.pool_id,
        "pool_start_stake": pool_start_stake,
        "pool_end_stake": pool_end_stake,
        "pool_length_m": pool_length_m,
        "disturbance_mode": case.disturbance_mode,
        "disturbance_direction": direction,
        "pre_disturbance_baseline_level_m": pre_disturbance_baseline_level_m,
        "failure_level_lower_limit_m": failure_level_lower_limit_m,
        "failure_level_upper_limit_m": failure_level_upper_limit_m,
        "post_disturbance_min_level_m": post_disturbance_min_level_m,
        "post_disturbance_max_level_m": post_disturbance_max_level_m,
        "post_steady_level_out_of_range_flag": (
            post_steady_level_out_of_range_flag
        ),
        "effective_delta_q_m3s": effective_delta_q,
        "tau_min": case.tau_min,
        "tau_s": tau_s,
        "Tr_min": case.tr_min,
        "Tr_s": tr_s,
        "regulation_horizon_min": case.tau_min + case.tr_min,
        "regulation_horizon_s": regulation_horizon_s,
        "response_threshold": case.response_threshold,
        "control_response_direction": summary["control_response_direction"],
        "control_max_response_m": float(summary["disturbance_response_m"]),
        "effective_start_max_response_m": float(start["max_abs_response_m"]),
        "effective_start_section": summary["effective_start_section"],
        "effective_start_stake": summary["effective_start_stake"],
        "effective_end_section": summary["effective_end_section"],
        "effective_end_stake": summary["effective_end_stake"],
        "effective_length_m": float(summary["effective_length_m"]),
        "current_upstream_level_m": current_upstream_baseline_level_m,
        "current_downstream_level_m": current_downstream_baseline_level_m,
        "current_head_difference_m": current_baseline_head_difference_m,
        "limit_level_kind": limit_kind,
        "limit_upstream_level_m": limit_upstream_level_m,
        "limit_downstream_level_m": limit_downstream_level_m,
        "limit_head_difference_m": limit_head_difference_m,
        "current_volume_m3": current_volume_m3,
        "limit_volume_m3": limit_volume_m3,
        "dynamic_volume_formula": formula,
        "dynamic_volume_m3": dynamic_volume_m3,
        "required_regulation_volume_m3": required_volume_m3,
        "storage_index": storage_index,
        "storage_index_unit": "dimensionless",
        "capacity_status": "sufficient" if storage_index >= 1.0 else "insufficient",
    }
    if hydrodynamic_failures:
        raise HydrodynamicFailureWithStorageIndex(
            hydrodynamic_failures,
            result,
        )
    return result


def _error_row(
    case: StorageIndexCase,
    error_type: str,
    error_reason: str,
    storage_index: float | None = None,
) -> dict[str, object]:
    return {
        "case_name": case.case_name,
        "pool_id": case.pool_id,
        "disturbance_mode": case.disturbance_mode,
        "upstream_flow_m3s": case.upstream_flow_m3s,
        "diversion_flow_m3s": case.diversion_flow_m3s,
        "delta_q_m3s": case.delta_q_m3s,
        "Tr_min": case.tr_min,
        "error_type": error_type,
        "error_reason": error_reason,
        "storage_index": (
            float(storage_index)
            if storage_index is not None and np.isfinite(storage_index)
            else np.nan
        ),
    }


def _ensure_error_csv_schema() -> None:
    if not ERROR_CSV.is_file() or ERROR_CSV.stat().st_size == 0:
        return
    table = pd.read_csv(ERROR_CSV, encoding="utf-8-sig")
    if "storage_index" in table.columns:
        return
    table["storage_index"] = np.nan
    table.to_csv(ERROR_CSV, index=False, encoding="utf-8-sig")


def _append_csv_row(path: Path, row: dict[str, object]) -> None:
    pd.DataFrame([row]).to_csv(
        path,
        mode="a",
        header=not path.exists(),
        index=False,
        encoding="utf-8-sig",
    )


def _existing_case_names(path: Path) -> set[str]:
    if not path.is_file() or path.stat().st_size == 0:
        return set()
    table = pd.read_csv(path, encoding="utf-8-sig", usecols=["case_name"])
    return set(table["case_name"].dropna().astype(str).str.strip())


def _format_process_return_code(return_code: int) -> str:
    unsigned_code = return_code & 0xFFFFFFFF
    return f"{return_code} (0x{unsigned_code:08X})"


def _run_batch_worker(
    manifest_path: Path,
    work_dir: Path,
    model_dir: Path,
    result_csv: Path,
    error_csv: Path,
) -> int:
    global ACTIVE_MODEL_DIR
    ACTIVE_MODEL_DIR = model_dir
    with manifest_path.open("rb") as stream:
        payload = pickle.load(stream)
    if isinstance(payload, dict) and "items" in payload:
        total_case_count = int(payload["total_case_count"])
        work_items = [
            (int(case_index), StorageIndexCase(**case_values))
            for case_index, case_values in payload["items"]
        ]
    else:
        # Backward compatibility for a temporary manifest created by an older
        # parent process. New manifests carry the cases and avoid reparsing the
        # complete input CSV in every batch worker.
        cases = _load_cases(INPUT_CSV)
        total_case_count = len(cases)
        work_items = [(int(case_index), cases[case_index]) for case_index in payload]
    work_dir.mkdir(parents=True, exist_ok=True)
    for position, (case_index, case) in enumerate(work_items, start=1):
        if not 0 <= case_index < total_case_count:
            raise IndexError(
                f"Worker case index is out of range: {case_index}"
            )
        if (
            position == 1
            or position % WORKER_PROGRESS_INTERVAL == 0
            or position == len(work_items)
        ):
            print(
                f"[{case_index + 1}/{total_case_count}] "
                f"Calculating {case.case_name}...",
                flush=True,
            )
        case_work_dir = work_dir / f"case_{case_index + 1}"
        case_work_dir.mkdir(parents=True, exist_ok=True)
        try:
            result = _calculate_case(case, case_work_dir)
        except HydrodynamicFailureWithStorageIndex as error:
            error_row = _error_row(
                case,
                "HydrodynamicSimulationError",
                str(error),
                storage_index=float(error.result["storage_index"]),
            )
            _append_csv_row(error_csv, error_row)
            print(
                "  Hydrodynamic failure; storage index retained in errors: "
                f"{error.result['storage_index']}",
                flush=True,
            )
        except Exception as error:
            error_row = _error_row(case, type(error).__name__, str(error))
            _append_csv_row(error_csv, error_row)
            print(f"  Skipped: {error}", flush=True)
        else:
            _append_csv_row(result_csv, result)
    return 0


def _prepare_isolated_model_dir(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    copied_files = 0
    for source in hydro.MODEL_DIR.iterdir():
        if not source.is_file():
            continue
        shutil.copy2(source, model_dir / source.name)
        copied_files += 1
    if copied_files == 0 or not (model_dir / "Hydrodynamic_model.exe").is_file():
        raise FileNotFoundError(
            f"Hydrodynamic executable is missing from {hydro.MODEL_DIR}"
        )


def _merge_csv_shard(shard_path: Path, destination_path: Path) -> None:
    if not shard_path.is_file() or shard_path.stat().st_size == 0:
        return
    shard = pd.read_csv(shard_path, encoding="utf-8-sig")
    if shard.empty:
        return
    shard.to_csv(
        destination_path,
        mode="a",
        header=not destination_path.exists(),
        index=False,
        encoding="utf-8-sig",
    )


def _sort_csv_by_case_order(
    path: Path,
    cases: list[StorageIndexCase],
) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        return
    table = pd.read_csv(path, encoding="utf-8-sig")
    if table.empty:
        return
    case_order = {case.case_name: index for index, case in enumerate(cases)}
    table["__case_order"] = table["case_name"].map(case_order).fillna(len(cases))
    table["__original_order"] = np.arange(len(table))
    table = table.sort_values(
        ["__case_order", "__original_order"], kind="stable"
    ).drop(columns=["__case_order", "__original_order"])
    temporary_path = path.with_name(f".{path.name}.sorting.tmp")
    table.to_csv(temporary_path, index=False, encoding="utf-8-sig")
    temporary_path.replace(path)


def _case_payload(case: StorageIndexCase) -> dict[str, object]:
    return {
        field_name: getattr(case, field_name)
        for field_name in StorageIndexCase.__dataclass_fields__
    }


def _batch_payload(
    case_indices: list[int],
    cases: list[StorageIndexCase],
) -> dict[str, object]:
    return {
        "total_case_count": len(cases),
        "items": [
            (case_index, _case_payload(cases[case_index]))
            for case_index in case_indices
        ],
    }


def _run_isolated_batch(
    case_indices: list[int],
    cases: list[StorageIndexCase],
    batch_work_dir: Path,
    result_csv: Path,
    error_csv: Path,
) -> tuple[Path, Path]:
    model_dir = batch_work_dir / "hydrodynamic_model"
    _prepare_isolated_model_dir(model_dir)
    remaining = list(case_indices)
    crash_counts: dict[int, int] = {}
    invocation = 0
    while remaining:
        invocation += 1
        manifest_path = batch_work_dir / f"manifest_{invocation}.pkl"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("wb") as stream:
            pickle.dump(
                _batch_payload(remaining, cases),
                stream,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            WORKER_FLAG,
            str(manifest_path),
            str(batch_work_dir / f"run_{invocation}"),
            str(model_dir),
            str(result_csv),
            str(error_csv),
        ]
        failure_reason = ""
        try:
            completed = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parent,
                check=False,
            )
        except OSError as error:
            completed = None
            failure_reason = f"Cannot start isolated batch worker: {error}"

        completed_names = _existing_case_names(
            result_csv
        ) | _existing_case_names(error_csv)
        unresolved = [
            index
            for index in remaining
            if cases[index].case_name not in completed_names
        ]
        if not unresolved:
            return result_csv, error_csv

        if completed is not None and completed.returncode != 0:
            failure_reason = (
                "Isolated batch worker terminated abnormally with exit code "
                + _format_process_return_code(completed.returncode)
            )
        elif completed is not None:
            failure_reason = (
                "Isolated batch worker exited normally before saving all "
                "assigned cases"
            )

        crashed_index = unresolved[0]
        crashed_case = cases[crashed_index]
        crash_counts[crashed_index] = crash_counts.get(crashed_index, 0) + 1
        if crash_counts[crashed_index] <= NATIVE_CRASH_RETRIES:
            print(
                f"  Native worker crash; retrying {crashed_case.case_name} "
                f"({crash_counts[crashed_index]}/{NATIVE_CRASH_RETRIES})..."
            )
        else:
            _append_csv_row(
                error_csv,
                _error_row(
                    crashed_case,
                    "NativeProcessCrash",
                    failure_reason,
                ),
            )
            print(f"  Skipped: {failure_reason}")
            unresolved = unresolved[1:]
        remaining = unresolved
    return result_csv, error_csv


def _worker_cli_arguments() -> tuple[Path, Path, Path, Path, Path] | None:
    if len(sys.argv) < 2 or sys.argv[1] != WORKER_FLAG:
        return None
    if len(sys.argv) != 7:
        raise ValueError(
            f"{WORKER_FLAG} requires manifest_path, work_dir, model_dir, "
            "result_csv and error_csv"
        )
    return tuple(Path(value) for value in sys.argv[2:7])


def main() -> None:
    if MAX_PARALLEL_WORKERS < 1:
        raise ValueError("MAX_PARALLEL_WORKERS must be at least 1")
    if CASES_PER_WORKER < 1:
        raise ValueError("CASES_PER_WORKER must be at least 1")
    cases = _load_cases(INPUT_CSV)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    _ensure_error_csv_schema()
    if RESUME_EXISTING_RESULTS:
        completed_case_names = _existing_case_names(
            OUTPUT_CSV
        ) | _existing_case_names(ERROR_CSV)
    else:
        completed_case_names = set()
        for path in (OUTPUT_CSV, ERROR_CSV):
            if path.exists():
                path.unlink()

    if completed_case_names:
        print(
            f"Resuming: {len(completed_case_names)} completed case(s) "
            "will be skipped."
        )

    with tempfile.TemporaryDirectory(prefix="storage_index_") as temp_dir:
        root = Path(temp_dir)
        pending_indices = [
            index
            for index, case in enumerate(cases)
            if case.case_name not in completed_case_names
        ]
        batch_jobs: list[tuple[list[int], Path, Path, Path]] = []
        for batch_number, batch_start in enumerate(
            range(0, len(pending_indices), CASES_PER_WORKER), start=1
        ):
            batch_indices = pending_indices[
                batch_start : batch_start + CASES_PER_WORKER
            ]
            batch_dir = root / f"batch_{batch_number}"
            batch_jobs.append(
                (
                    batch_indices,
                    batch_dir,
                    batch_dir / "results.csv",
                    batch_dir / "errors.csv",
                )
            )

        worker_count = min(MAX_PARALLEL_WORKERS, len(batch_jobs))
        if batch_jobs:
            print(
                f"Parallel hydrodynamic workers: {worker_count}; "
                f"cases per worker batch: {CASES_PER_WORKER}"
            )
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = [
                    executor.submit(
                        _run_isolated_batch,
                        batch_indices,
                        cases,
                        batch_dir,
                        result_csv,
                        error_csv,
                    )
                    for batch_indices, batch_dir, result_csv, error_csv in batch_jobs
                ]
                for future in futures:
                    result_shard, error_shard = future.result()
                    _merge_csv_shard(result_shard, OUTPUT_CSV)
                    _merge_csv_shard(error_shard, ERROR_CSV)

    _sort_csv_by_case_order(OUTPUT_CSV, cases)
    _sort_csv_by_case_order(ERROR_CSV, cases)

    success_count = len(_existing_case_names(OUTPUT_CSV))
    error_count = len(_existing_case_names(ERROR_CSV))
    print("Storage-index calculation completed.")
    print(f"Successful cases: {success_count}")
    print(f"Skipped/failed cases: {error_count}")
    if OUTPUT_CSV.exists():
        print(f"Output CSV: {OUTPUT_CSV.resolve()}")
    if ERROR_CSV.exists():
        print(f"Error CSV: {ERROR_CSV.resolve()}")


if __name__ == "__main__":
    worker_arguments = _worker_cli_arguments()
    if worker_arguments is None:
        main()
    else:
        raise SystemExit(_run_batch_worker(*worker_arguments))
