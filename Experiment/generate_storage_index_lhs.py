from __future__ import annotations

import argparse
import itertools
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, qmc


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPERATING_RANGES_CSV = (
    PROJECT_ROOT / "data" / "Processing" / "Output" / "pool_operating_ranges.csv"
)
STORAGE_INDEX_INPUT_CSV = (
    PROJECT_ROOT / "data" / "Processing" / "StorageIndex" / "storage_index_input.csv"
)
MODEL_PARAMETER_WORKBOOK = (
    PROJECT_ROOT / "data" / "Processing" / "Input" / "模型参数表.xlsx"
)

# Final valid LHS cases retained for each pool and disturbance direction.
# Mode quotas are proportional to the available directional delta-Q widths.
POSITIVE_SAMPLES_PER_POOL = 3000
NEGATIVE_SAMPLES_PER_POOL = 3000
NESTED_SAMPLE_SIZES = (1000, 1500, 2000, 2500, 3000)
RANDOM_SEED = 20260723
# Balance the joint low/middle/high combinations of upstream flow,
# downstream level, disturbance magnitude, and response delay.
JOINT_STRATA_LEVELS = 3
# Rejection sampling can become sparse near a physical flow constraint. Keep
# candidate batches large enough that a feasible stratum is not rejected just
# because only one retained sample remains, then expand after empty batches.
MIN_CANDIDATE_BATCH_SIZE = 100
MAX_CANDIDATE_BATCH_SIZE = 10000
MAX_CONSECUTIVE_EMPTY_BATCHES = 20
BALANCE_KS_TOLERANCE = 0.05

SAMPLING_MANIFEST_CSV = STORAGE_INDEX_INPUT_CSV.with_name(
    "storage_index_sampling_manifest.csv"
)
SAMPLING_BALANCE_AUDIT_CSV = STORAGE_INDEX_INPUT_CSV.with_name(
    "storage_index_sampling_balance_audit.csv"
)

COMMON_FIELDS = (
    "response_threshold",
    "baseline_window_min",
    "pre_disturbance_steady_range_m",
    "min_disturbance_response_m",
    "gate_section_match_tolerance_m",
    "steady_level_source",
    "steady_level_window_min",
    "post_steady_allowed_drop_m",
    "post_steady_allowed_rise_m",
    "model_archive_mode",
    "failure_judgment_mode",
)

REQUIRED_RANGE_COLUMNS = (
    "canal_id",
    "q_in_min",
    "q_in_max",
    "q_net_min",
    "q_net_max",
    "h_down_min",
    "h_down_max",
    "delta_q_out_min",
    "delta_q_out_max",
    "delta_q_diversion_min",
    "delta_q_diversion_max",
    "Tr_min",
)

REQUIRED_INPUT_COLUMNS = (
    "enabled",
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
    *COMMON_FIELDS[1:],
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate storage-index cases by Latin hypercube sampling."
    )
    parser.add_argument(
        "--ranges-csv", type=Path, default=OPERATING_RANGES_CSV
    )
    parser.add_argument(
        "--template-csv",
        type=Path,
        default=STORAGE_INDEX_INPUT_CSV,
        help="CSV supplying the output columns and common parameter values.",
    )
    parser.add_argument(
        "--output-csv", type=Path, default=STORAGE_INDEX_INPUT_CSV
    )
    parser.add_argument(
        "--model-parameter-workbook",
        type=Path,
        default=MODEL_PARAMETER_WORKBOOK,
        help="Workbook whose canal_para sheet supplies Td(min) for each pool.",
    )
    parser.add_argument(
        "--positive-samples-per-pool",
        type=int,
        default=POSITIVE_SAMPLES_PER_POOL,
        help="Final valid positive-delta-Q cases retained for each pool.",
    )
    parser.add_argument(
        "--negative-samples-per-pool",
        type=int,
        default=NEGATIVE_SAMPLES_PER_POOL,
        help="Final valid negative-delta-Q cases retained for each pool.",
    )
    parser.add_argument(
        "--nested-sample-sizes",
        default=",".join(str(value) for value in NESTED_SAMPLE_SIZES),
        help=(
            "Comma-separated nested sample sizes for each pool and direction. "
            "The maximum must equal each nonzero directional sample quota."
        ),
    )
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        default=SAMPLING_MANIFEST_CSV,
        help="Companion CSV mapping case_name to nested sampling ranks.",
    )
    parser.add_argument(
        "--balance-audit-csv",
        type=Path,
        default=SAMPLING_BALANCE_AUDIT_CSV,
        help="CSV auditing each nested prefix against the maximum library.",
    )
    parser.add_argument(
        "--balance-ks-tolerance",
        type=float,
        default=BALANCE_KS_TOLERANCE,
        help="Maximum accepted KS distance between a nested prefix and master library.",
    )
    parser.add_argument(
        "--joint-strata-levels",
        type=int,
        default=JOINT_STRATA_LEVELS,
        help=(
            "Number of strata for upstream flow, downstream level, delta-Q, "
            "and Tr. Use 1 to recover the original unstratified LHS."
        ),
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not back up an existing output CSV before replacing it.",
    )
    return parser.parse_args()


def _parse_nested_sample_sizes(value: str) -> tuple[int, ...]:
    try:
        sizes = tuple(
            sorted(
                {
                    int(item.strip())
                    for item in value.split(",")
                    if item.strip()
                }
            )
        )
    except ValueError as error:
        raise ValueError("nested sample sizes must be comma-separated integers") from error
    if not sizes or sizes[0] <= 0:
        raise ValueError("nested sample sizes must contain positive integers")
    return sizes


def _require_columns(table: pd.DataFrame, required: tuple[str, ...], name: str) -> None:
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(missing)}")


def _finite_pair(row: pd.Series, low_name: str, high_name: str) -> tuple[float, float]:
    low = pd.to_numeric(pd.Series([row[low_name]]), errors="coerce").iloc[0]
    high = pd.to_numeric(pd.Series([row[high_name]]), errors="coerce").iloc[0]
    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError(f"invalid interval {low_name}/{high_name}")
    low = float(low)
    high = float(high)
    if low > high:
        raise ValueError(f"interval lower bound exceeds upper bound: {low} > {high}")
    return low, high


def _optional_pair(
    row: pd.Series, low_name: str, high_name: str
) -> tuple[float, float] | None:
    values = pd.to_numeric(
        pd.Series([row[low_name], row[high_name]]), errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        return None
    low, high = float(values[0]), float(values[1])
    if low > high:
        raise ValueError(f"interval lower bound exceeds upper bound: {low} > {high}")
    return low, high


def _response_delay_levels(row: pd.Series) -> np.ndarray:
    value = pd.to_numeric(pd.Series([row["Tr_min"]]), errors="coerce").iloc[0]
    if not np.isfinite(value):
        raise ValueError("Tr_min must be a finite number")
    maximum_min = float(value)
    if maximum_min < 0.0:
        raise ValueError("Tr_min cannot be negative")
    rounded_steps = round(maximum_min / 5.0)
    if not np.isclose(maximum_min, rounded_steps * 5.0, atol=1.0e-9):
        raise ValueError("Tr_min must be a multiple of 5 minutes")
    return np.arange(rounded_steps + 1, dtype=float) * 5.0


def _common_template(input_table: pd.DataFrame) -> dict[str, object]:
    enabled = pd.to_numeric(input_table["enabled"], errors="coerce").fillna(0)
    source = input_table.loc[enabled != 0]
    if source.empty:
        source = input_table
    if source.empty:
        raise ValueError("storage-index input CSV contains no template row")

    for field in COMMON_FIELDS:
        values = source[field].dropna().astype(str).str.strip()
        if values.empty:
            raise ValueError(f"template field is empty: {field}")
        if values.nunique() != 1:
            raise ValueError(
                f"template field {field} is not constant; make it identical in all rows"
            )
    row = source.iloc[0]
    return {field: row[field] for field in COMMON_FIELDS}


def _load_pool_tau(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Model parameter workbook not found: {path}")
    table = pd.read_excel(path, sheet_name="canal_para")
    required = ("渠段编号", "Td(min)")
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(
            "canal_para is missing columns: " + ", ".join(missing)
        )
    pool_ids = table["渠段编号"].astype(str).str.strip().str.upper()
    tau_values = pd.to_numeric(table["Td(min)"], errors="coerce")
    valid = pool_ids.ne("") & np.isfinite(tau_values) & tau_values.gt(0.0)
    invalid_ids = pool_ids.loc[~valid].tolist()
    if invalid_ids:
        raise ValueError(
            "canal_para contains invalid pool IDs or Td(min): "
            + ", ".join(invalid_ids)
        )
    if pool_ids.duplicated().any():
        duplicates = sorted(pool_ids.loc[pool_ids.duplicated()].unique())
        raise ValueError(
            "canal_para contains duplicate pool IDs: " + ", ".join(duplicates)
        )
    return {
        pool_id: float(tau)
        for pool_id, tau in zip(pool_ids, tau_values)
    }


def _mode_intervals(row: pd.Series) -> list[tuple[str, tuple[float, float]]]:
    modes = [
        (
            "downstream_outflow",
            _finite_pair(row, "delta_q_out_min", "delta_q_out_max"),
        )
    ]
    diversion_interval = _optional_pair(
        row, "delta_q_diversion_min", "delta_q_diversion_max"
    )
    if diversion_interval is not None:
        modes.append(("diversion", diversion_interval))
    return modes


def _directional_mode_intervals(
    row: pd.Series,
) -> dict[str, list[tuple[str, tuple[float, float]]]]:
    directional: dict[str, list[tuple[str, tuple[float, float]]]] = {
        "positive": [],
        "negative": [],
    }
    for mode, (low, high) in _mode_intervals(row):
        if high > 0.0:
            directional["positive"].append((mode, (0.0, high)))
        if low < 0.0:
            directional["negative"].append((mode, (low, 0.0)))
    return directional


def _allocate_mode_targets(
    modes: list[tuple[str, tuple[float, float]]],
    total: int,
) -> list[tuple[str, tuple[float, float], int]]:
    active = [
        (mode, interval, interval[1] - interval[0])
        for mode, interval in modes
        if interval[1] - interval[0] > 1.0e-12
    ]
    if total <= 0 or not active:
        return []

    widths = np.asarray([item[2] for item in active], dtype=float)
    raw_targets = total * widths / widths.sum()
    targets = np.floor(raw_targets).astype(int)
    remainder = total - int(targets.sum())
    fractional = raw_targets - targets
    order = np.argsort(-fractional, kind="stable")
    for index in order[:remainder]:
        targets[index] += 1

    return [
        (mode, interval, int(target))
        for (mode, interval, _), target in zip(active, targets)
        if target > 0
    ]


def _subinterval(
    interval: tuple[float, float], index: int, count: int
) -> tuple[float, float]:
    low, high = interval
    edges = np.linspace(low, high, count + 1)
    return float(edges[index]), float(edges[index + 1])


def _check_stratum_feasibility(
    canal_id: str,
    mode: str,
    direction: str,
    local_q_in_interval: tuple[float, float],
    q_net_interval: tuple[float, float],
    local_delta_interval: tuple[float, float],
    stratum_label: str,
) -> None:
    """Reject only strata whose valid flow region has no positive volume."""
    tolerance = 1.0e-12
    maximum_baseline_outflow = local_q_in_interval[1] - q_net_interval[0]
    if maximum_baseline_outflow <= tolerance:
        raise ValueError(
            f"{canal_id}/{mode}/{direction}: joint stratum {stratum_label} "
            "has no positive-volume feasible baseline-outflow region; "
            f"maximum qin-diversion={maximum_baseline_outflow:.12g}"
        )

    if local_delta_interval[1] >= 0.0:
        return
    if mode == "diversion":
        maximum_disturbed_flow = q_net_interval[1] + local_delta_interval[1]
        expression = "diversion+deltaQ"
    else:
        maximum_disturbed_flow = (
            maximum_baseline_outflow + local_delta_interval[1]
        )
        expression = "qin-diversion+deltaQ"
    if maximum_disturbed_flow <= tolerance:
        raise ValueError(
            f"{canal_id}/{mode}/{direction}: joint stratum {stratum_label} "
            "has no positive-volume feasible disturbed-flow region; "
            f"maximum {expression}={maximum_disturbed_flow:.12g}"
        )


def _joint_strata(
    response_delay_levels: np.ndarray,
    levels: int,
) -> list[tuple[int, int, int, int, np.ndarray]]:
    if levels <= 0:
        raise ValueError("joint_strata_levels must be a positive integer")

    tr_group_count = min(levels, len(response_delay_levels))
    tr_groups = [
        group.astype(float)
        for group in np.array_split(response_delay_levels, tr_group_count)
        if len(group) > 0
    ]
    return [
        (q_in_stratum, h_down_stratum, delta_q_stratum, tr_stratum, tr_group)
        for q_in_stratum, h_down_stratum, delta_q_stratum, (
            tr_stratum,
            tr_group,
        ) in itertools.product(
            range(levels), range(levels), range(levels), enumerate(tr_groups)
        )
    ]


def _allocate_stratum_targets(
    strata: list[tuple[int, int, int, int, np.ndarray]],
    total: int,
    random_source: np.random.Generator,
) -> list[tuple[tuple[int, int, int, int, np.ndarray], int]]:
    if total <= 0 or not strata:
        return []

    base_target, remainder = divmod(total, len(strata))
    targets = np.full(len(strata), base_target, dtype=int)
    if remainder:
        selected = random_source.permutation(len(strata))[:remainder]
        targets[selected] += 1
    return [
        (stratum, int(target))
        for stratum, target in zip(strata, targets)
        if target > 0
    ]


SPACE_FILLING_COLUMNS = (
    "upstream_flow_m3s",
    "diversion_flow_m3s",
    "downstream_level_m",
    "delta_q_m3s",
    "Tr_min",
)


def _space_filling_order(frame: pd.DataFrame) -> np.ndarray:
    """Return a deterministic farthest-point order whose prefixes fill a stratum."""
    count = len(frame)
    if count <= 1:
        return np.arange(count, dtype=int)

    values = frame.loc[:, SPACE_FILLING_COLUMNS].to_numpy(dtype=float)
    minimum = values.min(axis=0)
    span = values.max(axis=0) - minimum
    span[span <= 1.0e-12] = 1.0
    normalized = (values - minimum) / span

    center_distance = np.sum((normalized - 0.5) ** 2, axis=1)
    first = int(np.argmin(center_distance))
    order = np.empty(count, dtype=int)
    order[0] = first
    selected = np.zeros(count, dtype=bool)
    selected[first] = True
    minimum_distance = np.sum((normalized - normalized[first]) ** 2, axis=1)
    minimum_distance[selected] = -np.inf

    for position in range(1, count):
        next_index = int(np.argmax(minimum_distance))
        order[position] = next_index
        selected[next_index] = True
        distance = np.sum((normalized - normalized[next_index]) ** 2, axis=1)
        minimum_distance = np.minimum(minimum_distance, distance)
        minimum_distance[selected] = -np.inf
    return order


def _minimum_nested_level(rank: int, nested_sizes: tuple[int, ...]) -> int:
    for size in nested_sizes:
        if rank <= size:
            return size
    raise ValueError(f"nested rank {rank} exceeds the configured maximum")


def _assign_nested_ranks(
    cases: pd.DataFrame,
    design: pd.DataFrame,
    nested_sizes: tuple[int, ...],
    random_source: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Interleave design strata so every configured prefix remains balanced."""
    if len(cases) != len(design):
        raise ValueError("case and sampling-design row counts differ")

    ranked_design = design.copy()
    ranked_design["within_stratum_order"] = 0
    ranked_design["nested_rank"] = 0
    ranked_design["nested_sample_level"] = 0
    ordered_indices: list[int] = []

    grouped = ranked_design.groupby(
        ["pool_id", "disturbance_direction"], sort=False
    )
    for (_, _), direction_design in grouped:
        direction_indices = direction_design.index.to_numpy(dtype=int)
        direction_total = len(direction_indices)
        if direction_total != nested_sizes[-1]:
            raise ValueError(
                "each pool-direction maximum library must equal the largest "
                f"nested sample size ({nested_sizes[-1]}), got {direction_total}"
            )

        stratum_queues: list[np.ndarray] = []
        stratum_sizes: list[int] = []
        for _, stratum_design in direction_design.groupby(
            "joint_stratum_id", sort=False
        ):
            indices = stratum_design.index.to_numpy(dtype=int)
            local_order = _space_filling_order(cases.loc[indices])
            queue = indices[local_order]
            stratum_queues.append(queue)
            stratum_sizes.append(len(queue))
            ranked_design.loc[queue, "within_stratum_order"] = np.arange(
                1, len(queue) + 1, dtype=int
            )

        weights = np.asarray(stratum_sizes, dtype=float) / direction_total
        used = np.zeros(len(stratum_queues), dtype=int)
        queue_positions = np.zeros(len(stratum_queues), dtype=int)
        tie_breaker = random_source.random(len(stratum_queues)) * 1.0e-12

        if nested_sizes[0] < len(stratum_queues):
            raise ValueError(
                f"smallest nested sample size {nested_sizes[0]} cannot cover all "
                f"{len(stratum_queues)} active joint strata"
            )

        # Seed every active stratum once so every configured prefix covers the
        # same physical design space. Subsequent selections restore the master
        # proportions through weighted deficit scheduling.
        initial_groups = random_source.permutation(len(stratum_queues))
        rank = 0
        for selected_group in initial_groups:
            rank += 1
            selected_index = int(stratum_queues[selected_group][0])
            queue_positions[selected_group] = 1
            used[selected_group] = 1
            ranked_design.at[selected_index, "nested_rank"] = rank
            ranked_design.at[selected_index, "nested_sample_level"] = (
                _minimum_nested_level(rank, nested_sizes)
            )
            ordered_indices.append(selected_index)

        for rank in range(len(stratum_queues) + 1, direction_total + 1):
            available = queue_positions < np.asarray(stratum_sizes, dtype=int)
            deficits = rank * weights - used + tie_breaker
            deficits[~available] = -np.inf
            selected_group = int(np.argmax(deficits))
            selected_index = int(
                stratum_queues[selected_group][queue_positions[selected_group]]
            )
            queue_positions[selected_group] += 1
            used[selected_group] += 1
            ranked_design.at[selected_index, "nested_rank"] = rank
            ranked_design.at[selected_index, "nested_sample_level"] = (
                _minimum_nested_level(rank, nested_sizes)
            )
            ordered_indices.append(selected_index)

    ordered_cases = cases.loc[ordered_indices].reset_index(drop=True)
    ordered_design = ranked_design.loc[ordered_indices].reset_index(drop=True)
    return ordered_cases, ordered_design


def _build_balance_audit(
    cases: pd.DataFrame,
    manifest: pd.DataFrame,
    nested_sizes: tuple[int, ...],
    ks_tolerance: float,
) -> pd.DataFrame:
    joined = cases.merge(
        manifest[
            [
                "case_name",
                "disturbance_direction",
                "joint_stratum_id",
                "nested_rank",
            ]
        ],
        on="case_name",
        how="inner",
        validate="one_to_one",
    )
    rows: list[dict[str, object]] = []
    for (pool_id, direction), master in joined.groupby(
        ["pool_id", "disturbance_direction"], sort=False
    ):
        master_count = len(master)
        master_mode_ratio = master["disturbance_mode"].value_counts(normalize=True)
        master_stratum_count = master["joint_stratum_id"].value_counts()
        stratum_total = len(master_stratum_count)

        for sample_size in nested_sizes:
            prefix = master.loc[master["nested_rank"] <= sample_size]
            prefix_mode_ratio = prefix["disturbance_mode"].value_counts(
                normalize=True
            )
            modes = master_mode_ratio.index.union(prefix_mode_ratio.index)
            mode_ratio_error = max(
                abs(
                    float(prefix_mode_ratio.get(mode, 0.0))
                    - float(master_mode_ratio.get(mode, 0.0))
                )
                for mode in modes
            )

            prefix_stratum_count = prefix["joint_stratum_id"].value_counts()
            expected_stratum_count = (
                sample_size * master_stratum_count / master_count
            )
            stratum_count_error = float(
                max(
                    abs(
                        float(prefix_stratum_count.get(stratum, 0))
                        - float(expected)
                    )
                    for stratum, expected in expected_stratum_count.items()
                )
            )
            covered_strata = int(prefix["joint_stratum_id"].nunique())

            ks_values = {
                column: float(
                    ks_2samp(
                        prefix[column].to_numpy(dtype=float),
                        master[column].to_numpy(dtype=float),
                        method="auto",
                    ).statistic
                )
                for column in SPACE_FILLING_COLUMNS
            }
            max_ks = max(ks_values.values())
            balance_passed = int(
                len(prefix) == sample_size
                and covered_strata == stratum_total
                and stratum_count_error <= 1.0 + 1.0e-9
                and max_ks <= ks_tolerance
            )
            rows.append(
                {
                    "pool_id": pool_id,
                    "disturbance_direction": direction,
                    "sample_size": sample_size,
                    "master_sample_size": master_count,
                    "actual_sample_size": len(prefix),
                    "disturbance_mode_ratio_max_abs_error": mode_ratio_error,
                    "joint_stratum_count": stratum_total,
                    "covered_joint_stratum_count": covered_strata,
                    "joint_stratum_max_count_error": stratum_count_error,
                    "upstream_flow_ks_vs_master": ks_values["upstream_flow_m3s"],
                    "diversion_flow_ks_vs_master": ks_values[
                        "diversion_flow_m3s"
                    ],
                    "downstream_level_ks_vs_master": ks_values[
                        "downstream_level_m"
                    ],
                    "delta_q_ks_vs_master": ks_values["delta_q_m3s"],
                    "Tr_ks_vs_master": ks_values["Tr_min"],
                    "maximum_ks_vs_master": max_ks,
                    "balance_ks_tolerance": ks_tolerance,
                    "balance_passed": balance_passed,
                }
            )
    return pd.DataFrame(rows)


def generate_cases(
    ranges: pd.DataFrame,
    input_columns: list[str],
    common: dict[str, object],
    pool_tau_min: dict[str, float],
    positive_samples_per_pool: int,
    negative_samples_per_pool: int,
    seed: int,
    joint_strata_levels: int = JOINT_STRATA_LEVELS,
    nested_sizes: tuple[int, ...] = NESTED_SAMPLE_SIZES,
    balance_ks_tolerance: float = BALANCE_KS_TOLERANCE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if positive_samples_per_pool < 0 or negative_samples_per_pool < 0:
        raise ValueError("directional sample counts cannot be negative")
    if positive_samples_per_pool + negative_samples_per_pool <= 0:
        raise ValueError("at least one directional sample count must be positive")
    if joint_strata_levels <= 0:
        raise ValueError("joint_strata_levels must be a positive integer")
    nonzero_direction_quotas = [
        value
        for value in (positive_samples_per_pool, negative_samples_per_pool)
        if value > 0
    ]
    if not nested_sizes or nested_sizes[-1] <= 0:
        raise ValueError("nested sample sizes must contain positive integers")
    if any(value != nested_sizes[-1] for value in nonzero_direction_quotas):
        raise ValueError(
            "the largest nested sample size must equal each nonzero directional "
            "sample quota"
        )
    if balance_ks_tolerance <= 0.0 or balance_ks_tolerance > 1.0:
        raise ValueError("balance KS tolerance must be in (0, 1]")

    random_source = np.random.default_rng(seed)
    generated: list[dict[str, object]] = []
    design_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []

    for range_index, range_row in ranges.iterrows():
        canal_id = str(range_row["canal_id"]).strip().upper()
        if not canal_id:
            raise ValueError(f"row {range_index + 2}: canal_id is empty")
        if canal_id not in pool_tau_min:
            raise ValueError(
                f"{canal_id}: Td(min) is missing from canal_para"
            )
        tau_min = pool_tau_min[canal_id]

        try:
            q_in_interval = _finite_pair(range_row, "q_in_min", "q_in_max")
            q_net_interval = _finite_pair(range_row, "q_net_min", "q_net_max")
            h_down_interval = _finite_pair(
                range_row, "h_down_min", "h_down_max"
            )
            directional_modes = _directional_mode_intervals(range_row)
            response_delay_levels = _response_delay_levels(range_row)
        except ValueError as error:
            raise ValueError(f"{canal_id}: {error}") from error

        direction_quotas = {
            "positive": positive_samples_per_pool,
            "negative": negative_samples_per_pool,
        }
        max_baseline_outflow = q_in_interval[1] - q_net_interval[0]
        directional_modes["negative"] = [
            (mode, delta_interval)
            for mode, delta_interval in directional_modes["negative"]
            if (
                mode == "diversion" and q_net_interval[1] > 1.0e-12
            )
            or (
                mode == "downstream_outflow"
                and max_baseline_outflow > 1.0e-12
            )
        ]
        sampling_groups: list[
            tuple[str, str, tuple[float, float], int]
        ] = []
        for direction, direction_quota in direction_quotas.items():
            if direction_quota == 0:
                continue
            modes = directional_modes[direction]
            if not modes:
                raise ValueError(
                    f"{canal_id}: no {direction} delta-Q interval is available"
                )
            allocations = _allocate_mode_targets(modes, direction_quota)
            if not allocations:
                raise ValueError(
                    f"{canal_id}: no nonzero-width {direction} "
                    "delta-Q interval is available"
                )
            for mode, delta_interval, target in allocations:
                sampling_groups.append(
                    (direction, mode, delta_interval, target)
                )

        for direction, mode, delta_interval, target_accepted in sampling_groups:
            strata = _joint_strata(
                response_delay_levels, joint_strata_levels
            )
            stratum_targets = _allocate_stratum_targets(
                strata, target_accepted, random_source
            )
            accepted = 0
            candidates = 0
            rejected_negative_baseline_outflow = 0
            rejected_negative_disturbed_flow = 0
            rejected_zero_delta = 0
            for (
                q_in_stratum,
                h_down_stratum,
                delta_q_stratum,
                tr_stratum,
                tr_group,
            ), stratum_target in stratum_targets:
                local_q_in_interval = _subinterval(
                    q_in_interval, q_in_stratum, joint_strata_levels
                )
                local_h_down_interval = _subinterval(
                    h_down_interval, h_down_stratum, joint_strata_levels
                )
                local_delta_interval = _subinterval(
                    delta_interval, delta_q_stratum, joint_strata_levels
                )
                stratum_label = (
                    f"qin={q_in_stratum + 1}, "
                    f"h={h_down_stratum + 1}, "
                    f"deltaQ={delta_q_stratum + 1}, "
                    f"Tr={tr_group.tolist()}"
                )
                _check_stratum_feasibility(
                    canal_id,
                    mode,
                    direction,
                    local_q_in_interval,
                    q_net_interval,
                    local_delta_interval,
                    stratum_label,
                )
                bounds_low = np.array(
                    [
                        local_q_in_interval[0],
                        q_net_interval[0],
                        local_h_down_interval[0],
                        local_delta_interval[0],
                    ],
                    dtype=float,
                )
                bounds_high = np.array(
                    [
                        local_q_in_interval[1],
                        q_net_interval[1],
                        local_h_down_interval[1],
                        local_delta_interval[1],
                    ],
                    dtype=float,
                )
                accepted_in_stratum = 0
                consecutive_empty_batches = 0
                stratum_candidates = 0
                while accepted_in_stratum < stratum_target:
                    remaining = stratum_target - accepted_in_stratum
                    expanded_minimum = min(
                        MAX_CANDIDATE_BATCH_SIZE,
                        MIN_CANDIDATE_BATCH_SIZE
                        * (2 ** min(consecutive_empty_batches, 7)),
                    )
                    batch_size = max(remaining, expanded_minimum)
                    sampler_seed = int(
                        random_source.integers(0, np.iinfo(np.uint32).max)
                    )
                    unit_samples = qmc.LatinHypercube(
                        d=5, seed=sampler_seed
                    ).random(batch_size)
                    samples = (
                        bounds_low
                        + unit_samples[:, :4] * (bounds_high - bounds_low)
                    )
                    response_delay_indices = np.minimum(
                        np.floor(unit_samples[:, 4] * len(tr_group)).astype(int),
                        len(tr_group) - 1,
                    )
                    accepted_before_batch = accepted_in_stratum

                    for values, response_delay_index in zip(
                        samples, response_delay_indices
                    ):
                        if accepted_in_stratum >= stratum_target:
                            break
                        candidates += 1
                        stratum_candidates += 1
                        q_in, diversion, h_down, delta_q = map(float, values)
                        tr_min = float(tr_group[response_delay_index])
                        downstream_outflow = q_in - diversion
                        if downstream_outflow < -1.0e-12:
                            rejected_negative_baseline_outflow += 1
                            continue
                        if abs(delta_q) <= 1.0e-12:
                            rejected_zero_delta += 1
                            continue
                        if delta_q < 0.0:
                            disturbed_flow = (
                                diversion + delta_q
                                if mode == "diversion"
                                else downstream_outflow + delta_q
                            )
                            if disturbed_flow < -1.0e-12:
                                rejected_negative_disturbed_flow += 1
                                continue

                        accepted += 1
                        accepted_in_stratum += 1
                        case_name = (
                            f"{canal_id}_{mode}_{direction}_lhs_{accepted:04d}"
                        )
                        result: dict[str, object] = {
                            "enabled": 1,
                            "case_name": case_name,
                            "pool_id": canal_id,
                            "downstream_level_m": h_down,
                            "min_downstream_operating_level_m": h_down_interval[0],
                            "max_downstream_operating_level_m": h_down_interval[1],
                            "upstream_flow_m3s": q_in,
                            "diversion_flow_m3s": diversion,
                            "delta_q_m3s": delta_q,
                            "disturbance_mode": mode,
                            **common,
                            "tau_min": tau_min,
                            "Tr_min": tr_min,
                        }
                        generated.append(result)
                        design_rows.append(
                            {
                                "case_name": case_name,
                                "pool_id": canal_id,
                                "disturbance_direction": direction,
                                "disturbance_mode": mode,
                                "qin_stratum": q_in_stratum + 1,
                                "h_stratum": h_down_stratum + 1,
                                "delta_q_stratum": delta_q_stratum + 1,
                                "tr_stratum": tr_stratum + 1,
                                "joint_stratum_id": (
                                    f"{mode}|qin={q_in_stratum + 1}"
                                    f"|h={h_down_stratum + 1}"
                                    f"|deltaQ={delta_q_stratum + 1}"
                                    f"|Tr={tr_stratum + 1}"
                                ),
                            }
                        )

                    if accepted_in_stratum == accepted_before_batch:
                        consecutive_empty_batches += 1
                        if (
                            consecutive_empty_batches
                            >= MAX_CONSECUTIVE_EMPTY_BATCHES
                        ):
                            raise ValueError(
                                f"{canal_id}/{mode}/{direction}: unable to "
                                "generate valid samples in joint stratum "
                                f"{stratum_label} after evaluating "
                                f"{stratum_candidates} candidates, although "
                                "the interval bounds indicate a non-empty "
                                "feasible region"
                            )
                    else:
                        consecutive_empty_batches = 0

            audit_rows.append(
                {
                    "pool_id": canal_id,
                    "disturbance_mode": mode,
                    "disturbance_direction": direction,
                    "target_accepted": target_accepted,
                    "candidates": candidates,
                    "accepted": accepted,
                    "rejected_negative_baseline_outflow": (
                        rejected_negative_baseline_outflow
                    ),
                    "rejected_negative_disturbed_flow": (
                        rejected_negative_disturbed_flow
                    ),
                    "rejected_zero_delta": rejected_zero_delta,
                    "Tr_minimum_min": float(response_delay_levels[0]),
                    "Tr_maximum_min": float(response_delay_levels[-1]),
                    "Tr_level_count": len(response_delay_levels),
                    "joint_strata_levels": joint_strata_levels,
                    "joint_stratum_count": len(stratum_targets),
                    "joint_stratum_min_target": min(
                        target for _, target in stratum_targets
                    ),
                    "joint_stratum_max_target": max(
                        target for _, target in stratum_targets
                    ),
                }
            )

    if not generated:
        raise ValueError("Latin hypercube sampling produced no valid cases")
    cases = pd.DataFrame(generated, columns=input_columns)
    design = pd.DataFrame(design_rows)
    if not cases["case_name"].is_unique or not design["case_name"].is_unique:
        raise ValueError("generated case names are not unique")
    cases, manifest = _assign_nested_ranks(
        cases,
        design,
        nested_sizes=nested_sizes,
        random_source=random_source,
    )
    balance_audit = _build_balance_audit(
        cases,
        manifest,
        nested_sizes=nested_sizes,
        ks_tolerance=balance_ks_tolerance,
    )
    return cases, pd.DataFrame(audit_rows), manifest, balance_audit


def _backup(path: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.stem}_backup_{timestamp}{path.suffix}")
    shutil.copy2(path, backup)
    return backup


def main() -> None:
    args = _parse_args()
    nested_sizes = _parse_nested_sample_sizes(args.nested_sample_sizes)
    ranges = pd.read_csv(args.ranges_csv, encoding="utf-8-sig")
    template = pd.read_csv(args.template_csv, encoding="utf-8-sig")
    if "Tr_min" not in template.columns:
        insert_at = (
            template.columns.get_loc("tau_min") + 1
            if "tau_min" in template.columns
            else len(template.columns)
        )
        template.insert(insert_at, "Tr_min", 0.0)
    _require_columns(ranges, REQUIRED_RANGE_COLUMNS, "operating-range CSV")
    _require_columns(template, REQUIRED_INPUT_COLUMNS, "storage-index input CSV")

    common = _common_template(template)
    pool_tau_min = _load_pool_tau(args.model_parameter_workbook)
    cases, audit, manifest, balance_audit = generate_cases(
        ranges=ranges,
        input_columns=template.columns.tolist(),
        common=common,
        pool_tau_min=pool_tau_min,
        positive_samples_per_pool=args.positive_samples_per_pool,
        negative_samples_per_pool=args.negative_samples_per_pool,
        seed=args.seed,
        joint_strata_levels=args.joint_strata_levels,
        nested_sizes=nested_sizes,
        balance_ks_tolerance=args.balance_ks_tolerance,
    )

    for output_path in (
        args.output_csv,
        args.manifest_csv,
        args.balance_audit_csv,
    ):
        output_path.parent.mkdir(parents=True, exist_ok=True)
    backup_paths: list[Path] = []
    if not args.no_backup:
        for output_path in (
            args.output_csv,
            args.manifest_csv,
            args.balance_audit_csv,
        ):
            if output_path.exists():
                backup_paths.append(_backup(output_path))
    cases.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    manifest.to_csv(args.manifest_csv, index=False, encoding="utf-8-sig")
    balance_audit.to_csv(
        args.balance_audit_csv, index=False, encoding="utf-8-sig"
    )

    print(f"Generated valid cases: {len(cases)}")
    print(audit.to_string(index=False))
    print(
        "Nested balance checks passed: "
        f"{int(balance_audit['balance_passed'].sum())}/{len(balance_audit)}"
    )
    for backup_path in backup_paths:
        print(f"Backup CSV: {backup_path}")
    print(f"Output CSV: {args.output_csv}")
    print(f"Sampling manifest CSV: {args.manifest_csv}")
    print(f"Sampling balance audit CSV: {args.balance_audit_csv}")


if __name__ == "__main__":
    main()
