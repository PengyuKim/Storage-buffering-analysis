from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Optional

import numpy as np
import pandas as pd

import run_hydrodynamic_case as hydro


# ====================== Editable experiment settings ======================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

POOL_ID = "JZZ55-JZZ56"
UPSTREAM_LEVEL_M = 67.40
DOWNSTREAM_LEVEL_M = 66.38
UPSTREAM_FLOW_M3S = 60.19
DIVERSION_FLOW_M3S = 3.77
DELTA_Q_M3S = 3.08
DISTURBANCE_MODE = "downstream_outflow"  # diversion / downstream_outflow
RESPONSE_DELAY_MIN = 0.0

# A section is effective when its maximum response is at least this fraction
# of the downstream disturbance-section response.
RESPONSE_THRESHOLD = 0.10

# The hydraulic model is called through run_hydrodynamic_case.py. "none"
# avoids archiving large model input/output copies during repeated runs.
RUN_HYDRODYNAMIC_MODEL = True
MODEL_ARCHIVE_MODE = "none"

# Used only when RUN_HYDRODYNAMIC_MODEL=False.
EXISTING_OUTPUT_DIR = PROJECT_ROOT / "data" / "hydrodynamic" / "OUTPUTFILE"

# These two compact analysis files are overwritten on every run.
ANALYSIS_OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "Processing" / "EffectiveStorageRange"
)
SUMMARY_CSV = ANALYSIS_OUTPUT_DIR / "effective_storage_range.csv"
SECTION_RESPONSE_CSV = ANALYSIS_OUTPUT_DIR / "section_response.csv"

# After the effective range is found, generate the COM-element water-level and
# range inputs and call Util/run_volume.py. The steady level defaults to the
# same pre-disturbance period used as the response baseline.
RUN_VOLUME_MODEL = True
STEADY_LEVEL_SOURCE = "pre_disturbance_mean"  # pre_disturbance_mean / final_mean
STEADY_LEVEL_WINDOW_MIN = 30.0
VOLUME_CAL_DIR = PROJECT_ROOT / "data" / "VolumeCal"
COM_ELEMENT_PATH = VOLUME_CAL_DIR / "COM-ELEMENT.txt"
SECTION_LEVEL_PATH = VOLUME_CAL_DIR / "SECTION_LEVEL.txt"
VOLUME_RANGE_PATH = VOLUME_CAL_DIR / "VOLUME_RANGE.txt"
VOLUME_OUTPUT_CSV = ANALYSIS_OUTPUT_DIR / "effective_storage_volume.csv"
RUN_VOLUME_MODULE_PATH = Path(__file__).with_name("run_volume.py")

BASELINE_WINDOW_MIN = 30.0
PRE_DISTURBANCE_STEADY_RANGE_M = 0.01
MIN_DISTURBANCE_RESPONSE_M = 0.001
GATE_SECTION_MATCH_TOLERANCE_M = 0.002
CROSS_CASE_STAKE_MATCH_TOLERANCE_M = 0.5
# ========================================================================


@dataclass(frozen=True)
class SectionLocation:
    column_index: int
    section_id: str
    stake_m: float
    match_error_m: float


@dataclass
class AnalysisResult:
    summary: pd.DataFrame
    section_response: pd.DataFrame
    summary_path: Path
    section_response_path: Path


@dataclass(frozen=True)
class ComElement:
    global_id: int
    type_code: int
    local_id: int
    name: str
    inlet_stake_m: float
    outlet_stake_m: float
    parameter_line_index: int


def _read_two_header_csv(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Hydrodynamic result not found: {path}")
    raw = pd.read_csv(path, header=None, encoding="gbk", low_memory=False)
    if len(raw) < 3 or raw.shape[1] < 2:
        raise ValueError(f"Unexpected hydrodynamic result format: {path}")
    time_s = pd.to_numeric(raw.iloc[2:, 0], errors="coerce").to_numpy(dtype=float)
    values = raw.iloc[2:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if np.isnan(time_s).any() or np.isnan(values).all(axis=0).any():
        raise ValueError(f"Invalid time or section values in {path}")
    return raw, time_s, values


@lru_cache(maxsize=1)
def _load_run_volume_module() -> ModuleType:
    if not RUN_VOLUME_MODULE_PATH.is_file():
        raise FileNotFoundError(f"Volume runner not found: {RUN_VOLUME_MODULE_PATH}")
    spec = importlib.util.spec_from_file_location(
        "zhongxian_run_volume", RUN_VOLUME_MODULE_PATH
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load volume runner: {RUN_VOLUME_MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=None)
def _read_com_elements(path: Path) -> tuple[list[str], list[ComElement]]:
    if not path.is_file():
        raise FileNotFoundError(f"COM element file not found: {path}")
    lines = path.read_text(encoding="gbk").splitlines()
    type_headers = {
        5: "渠道参数数组",
        7: "渐变段参数数组",
        10: "倒虹吸参数数组",
        6: "节制闸参数数组",
        4: "分水口参数数组",
    }

    map_header = next(
        (i for i, line in enumerate(lines) if line.strip().startswith("整体编号")),
        None,
    )
    if map_header is None:
        raise ValueError("Cannot find the COM global-element map header")

    refs: list[tuple[int, int, int]] = []
    for line in lines[map_header + 1 :]:
        fields = line.split()
        if len(fields) >= 3 and all(field.isdigit() for field in fields[:3]):
            refs.append(tuple(map(int, fields[:3])))
        elif refs:
            break
    if not refs or [row[0] for row in refs] != list(range(1, len(refs) + 1)):
        raise ValueError("COM global element IDs are missing or non-sequential")

    parameters: dict[tuple[int, int], tuple[str, float, float, int]] = {}
    for type_code, header in type_headers.items():
        header_index = next(
            (i for i, line in enumerate(lines) if line.strip().startswith(header)),
            None,
        )
        if header_index is None:
            raise ValueError(f"Cannot find COM parameter block: {header}")
        for line_index in range(header_index + 1, len(lines)):
            fields = lines[line_index].split()
            if len(fields) < 4 or not fields[0].isdigit():
                break
            local_id = int(fields[0])
            parameters[(type_code, local_id)] = (
                fields[1],
                float(fields[2]) * 1000.0,
                float(fields[3]) * 1000.0,
                line_index,
            )

    elements: list[ComElement] = []
    for global_id, type_code, local_id in refs:
        key = (type_code, local_id)
        if key not in parameters:
            raise ValueError(
                f"Missing COM parameters for global element {global_id}: {key}"
            )
        name, inlet_stake, outlet_stake, line_index = parameters[key]
        elements.append(
            ComElement(
                global_id,
                type_code,
                local_id,
                name,
                inlet_stake,
                outlet_stake,
                line_index,
            )
        )
    return lines, elements


def _find_stake_column(
    stakes_m: np.ndarray,
    target_stake_m: float,
    start_index: int,
) -> int:
    matches = np.flatnonzero(
        np.isclose(stakes_m[start_index:], target_stake_m, atol=0.51, rtol=0.0)
    )
    if not len(matches):
        raise ValueError(
            f"Cannot find COM boundary stake {target_stake_m:.0f} m in dynamic_Z"
        )
    return start_index + int(matches[0])


def _map_com_elements_to_z_columns(
    elements: list[ComElement],
    stakes_m: np.ndarray,
) -> list[tuple[int, int]]:
    mappings: list[tuple[int, int]] = []
    cursor = 0
    for element in elements:
        if element.type_code == 6 and mappings:
            # A gate inlet is hydraulically connected to the preceding element
            # outlet. JZZ56 is intentionally listed with a nominal stake that
            # lies 65 m upstream of the preceding channel endpoint.
            inlet_index = cursor
        elif cursor < len(stakes_m) and np.isclose(
            stakes_m[cursor], element.inlet_stake_m, atol=0.51, rtol=0.0
        ):
            inlet_index = cursor
        else:
            inlet_index = _find_stake_column(
                stakes_m, element.inlet_stake_m, cursor
            )

        if element.type_code == 6:
            try:
                outlet_index = _find_stake_column(
                    stakes_m, element.outlet_stake_m, inlet_index + 1
                )
            except ValueError:
                outlet_index = inlet_index
        elif not np.isclose(
            element.inlet_stake_m, element.outlet_stake_m, atol=0.51, rtol=0.0
        ):
            outlet_index = _find_stake_column(
                stakes_m, element.outlet_stake_m, inlet_index + 1
            )
        else:
            outlet_index = inlet_index
        mappings.append((inlet_index, outlet_index))
        cursor = outlet_index
    return mappings


def _steady_level_profile(
    time_s: np.ndarray,
    z_values: np.ndarray,
    disturbance_start_s: float,
) -> tuple[np.ndarray, float, float]:
    window_s = STEADY_LEVEL_WINDOW_MIN * 60.0
    if STEADY_LEVEL_SOURCE == "pre_disturbance_mean":
        start_s = disturbance_start_s - window_s
        end_s = disturbance_start_s
        mask = (time_s >= start_s) & (time_s < end_s)
    elif STEADY_LEVEL_SOURCE == "final_mean":
        end_s = float(np.nanmax(time_s))
        start_s = end_s - window_s
        mask = (time_s > start_s) & (time_s <= end_s)
    else:
        raise ValueError(
            "STEADY_LEVEL_SOURCE must be pre_disturbance_mean or final_mean"
        )
    if not mask.any():
        raise ValueError("No dynamic_Z rows exist in the configured steady window")
    profile = np.nanmean(z_values[mask], axis=0)
    if np.isnan(profile).any():
        raise ValueError("The selected steady window contains invalid section levels")
    return profile, start_s, end_s


def _boundary_element(
    elements: list[ComElement],
    stake_m: float,
    boundary: str,
) -> ComElement:
    volume_types = {5, 7, 10}
    candidates = []
    for element in elements:
        if element.type_code not in volume_types:
            continue
        low = min(element.inlet_stake_m, element.outlet_stake_m)
        high = max(element.inlet_stake_m, element.outlet_stake_m)
        if low - 0.51 <= stake_m <= high + 0.51:
            candidates.append(element)
    if not candidates:
        raise ValueError(f"No volume-bearing COM element contains stake {stake_m:.0f} m")

    if boundary == "start":
        exact = [
            element
            for element in candidates
            if np.isclose(element.inlet_stake_m, stake_m, atol=0.51, rtol=0.0)
        ]
        selected = min(exact or candidates, key=lambda element: element.global_id)
    elif boundary == "end":
        exact = [
            element
            for element in candidates
            if np.isclose(element.outlet_stake_m, stake_m, atol=0.51, rtol=0.0)
        ]
        selected = max(exact or candidates, key=lambda element: element.global_id)
    else:
        raise ValueError(f"Unknown boundary type: {boundary}")
    return selected


def _write_section_levels(
    path: Path,
    elements: list[ComElement],
    mappings: list[tuple[int, int]],
    steady_profile: np.ndarray,
    start_element: ComElement,
    end_element: ComElement,
    start_level_m: float,
    end_level_m: float,
) -> None:
    rows = [
        "COM element water-level count",
        str(len(elements)),
        "GlobalID InletLevel_m OutletLevel_m",
    ]
    for element, (inlet_index, outlet_index) in zip(elements, mappings):
        inlet_level = float(steady_profile[inlet_index])
        outlet_level = float(steady_profile[outlet_index])
        if element.global_id == start_element.global_id:
            inlet_level = start_level_m
        if element.global_id == end_element.global_id:
            outlet_level = end_level_m
        rows.append(f"{element.global_id} {inlet_level:.6f} {outlet_level:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="gbk")


def _write_volume_range(
    path: Path,
    start_element: ComElement,
    end_element: ComElement,
    start_stake_m: float,
    end_stake_m: float,
) -> None:
    rows = [
        "Volume range count",
        "1",
        "RangeID StartGlobalID StartStake_km EndGlobalID EndStake_km",
        (
            f"1 {start_element.global_id} {start_stake_m / 1000.0:.3f} "
            f"{end_element.global_id} {end_stake_m / 1000.0:.3f}"
        ),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="gbk")


def _section_position(
    section_ids: np.ndarray,
    section_id: str,
    context: str,
) -> int:
    positions = np.flatnonzero(section_ids == str(section_id))
    if len(positions) != 1:
        raise ValueError(
            f"{context}: expected one section {section_id}, "
            f"found {len(positions)}"
        )
    return int(positions[0])


def _stake_positions(
    stakes_m: np.ndarray,
    stake_m: float,
    context: str,
) -> np.ndarray:
    positions = np.flatnonzero(
        np.isfinite(stakes_m)
        & np.isclose(
            stakes_m,
            float(stake_m),
            atol=CROSS_CASE_STAKE_MATCH_TOLERANCE_M,
            rtol=0.0,
        )
    )
    if len(positions) == 0:
        raise ValueError(
            f"{context}: cannot find stake {float(stake_m):.3f} m"
        )
    return positions


def corresponding_profile_level(
    reference_section_ids: np.ndarray,
    reference_stakes_m: np.ndarray,
    reference_section_id: str,
    reference_stake_m: float,
    target_section_ids: np.ndarray,
    target_stakes_m: np.ndarray,
    target_profile: np.ndarray,
    context: str,
) -> tuple[float, str]:
    """Read the same physical location from a differently discretized result."""
    reference_position = _section_position(
        reference_section_ids,
        reference_section_id,
        f"{context} reference",
    )
    actual_reference_stake = float(reference_stakes_m[reference_position])
    if (
        not np.isfinite(actual_reference_stake)
        or abs(actual_reference_stake - float(reference_stake_m))
        > CROSS_CASE_STAKE_MATCH_TOLERANCE_M
    ):
        raise ValueError(
            f"{context}: reference section {reference_section_id} is at "
            f"{actual_reference_stake:.3f} m, not "
            f"{float(reference_stake_m):.3f} m"
        )

    reference_matches = _stake_positions(
        reference_stakes_m,
        reference_stake_m,
        f"{context} reference",
    )
    reference_ranks = np.flatnonzero(
        reference_matches == reference_position
    )
    if len(reference_ranks) != 1:
        raise ValueError(
            f"{context}: cannot determine the side of reference section "
            f"{reference_section_id}"
        )
    reference_rank = int(reference_ranks[0])

    target_matches = np.flatnonzero(
        np.isfinite(target_stakes_m)
        & np.isclose(
            target_stakes_m,
            float(reference_stake_m),
            atol=CROSS_CASE_STAKE_MATCH_TOLERANCE_M,
            rtol=0.0,
        )
    )
    if len(target_matches) > 0:
        if len(reference_matches) == 1 and len(target_matches) != 1:
            raise ValueError(
                f"{context}: stake {float(reference_stake_m):.3f} m is "
                "unique in the reference result but duplicated in the target "
                "result, so the physical side is ambiguous"
            )
        if len(reference_matches) > 1 and len(target_matches) == 1:
            raise ValueError(
                f"{context}: duplicated reference stake "
                f"{float(reference_stake_m):.3f} m has only one target "
                "section, so the physical side is ambiguous"
            )
        if len(reference_matches) == 1:
            target_rank = 0
        else:
            side_fraction = reference_rank / (len(reference_matches) - 1)
            target_rank = int(
                round(side_fraction * (len(target_matches) - 1))
            )
        target_position = int(target_matches[target_rank])
        level_m = float(target_profile[target_position])
        if not np.isfinite(level_m):
            raise ValueError(
                f"{context}: target section "
                f"{target_section_ids[target_position]} has invalid level"
            )
        return level_m, str(target_section_ids[target_position])

    if len(reference_matches) != 1:
        raise ValueError(
            f"{context}: duplicated gate stake "
            f"{float(reference_stake_m):.3f} m is absent from the target "
            "result, so its physical side cannot be interpolated"
        )

    lower_stakes = target_stakes_m[:-1]
    upper_stakes = target_stakes_m[1:]
    brackets = np.flatnonzero(
        np.isfinite(lower_stakes)
        & np.isfinite(upper_stakes)
        & (lower_stakes < float(reference_stake_m))
        & (float(reference_stake_m) < upper_stakes)
    )
    if len(brackets) == 0:
        raise ValueError(
            f"{context}: cannot bracket stake "
            f"{float(reference_stake_m):.3f} m in the target result"
        )
    spans = upper_stakes[brackets] - lower_stakes[brackets]
    bracket_position = int(brackets[int(np.argmin(spans))])
    lower_level = float(target_profile[bracket_position])
    upper_level = float(target_profile[bracket_position + 1])
    if not np.isfinite(lower_level) or not np.isfinite(upper_level):
        raise ValueError(
            f"{context}: interpolation bracket has invalid water levels"
        )
    fraction = (
        (float(reference_stake_m) - float(target_stakes_m[bracket_position]))
        / float(spans[int(np.argmin(spans))])
    )
    level_m = lower_level + fraction * (upper_level - lower_level)
    source = (
        f"interpolated:{target_section_ids[bracket_position]}-"
        f"{target_section_ids[bracket_position + 1]}"
    )
    return float(level_m), source


def _validated_section_level(
    section_ids: np.ndarray,
    stakes_m: np.ndarray,
    steady_profile: np.ndarray,
    section_id: str,
    expected_stake_m: float,
    context: str,
) -> float:
    position = _section_position(section_ids, section_id, context)
    actual_stake_m = float(stakes_m[position])
    if (
        not np.isfinite(actual_stake_m)
        or abs(actual_stake_m - float(expected_stake_m))
        > CROSS_CASE_STAKE_MATCH_TOLERANCE_M
    ):
        raise ValueError(
            f"{context}: section {section_id} is at {actual_stake_m:.3f} m, "
            f"not the expected {float(expected_stake_m):.3f} m"
        )
    return float(steady_profile[position])


def calculate_effective_range_volume(
    z_result_path: Path,
    effective_start_section: Optional[str],
    effective_start_stake_m: float,
    effective_end_section: Optional[str],
    effective_end_stake_m: float,
    disturbance_start_s: float,
    section_level_path: Path = SECTION_LEVEL_PATH,
    volume_range_path: Path = VOLUME_RANGE_PATH,
    volume_output_csv: Path = VOLUME_OUTPUT_CSV,
    effective_start_level_m: Optional[float] = None,
    effective_end_level_m: Optional[float] = None,
) -> dict[str, object]:
    z_raw, time_s, z_values = _read_two_header_csv(z_result_path)
    section_ids = z_raw.iloc[0, 1:].fillna("").astype(str).to_numpy()
    stakes_m = pd.to_numeric(z_raw.iloc[1, 1:], errors="coerce").to_numpy(dtype=float)
    steady_profile, steady_start_s, steady_end_s = _steady_level_profile(
        time_s, z_values, disturbance_start_s
    )
    if effective_start_level_m is None:
        if effective_start_section is None:
            raise ValueError(
                "effective_start_section is required when no start-level "
                "override is provided"
            )
        start_level = _validated_section_level(
            section_ids,
            stakes_m,
            steady_profile,
            effective_start_section,
            effective_start_stake_m,
            "effective range start",
        )
    else:
        start_level = float(effective_start_level_m)
    if effective_end_level_m is None:
        if effective_end_section is None:
            raise ValueError(
                "effective_end_section is required when no end-level "
                "override is provided"
            )
        end_level = _validated_section_level(
            section_ids,
            stakes_m,
            steady_profile,
            effective_end_section,
            effective_end_stake_m,
            "effective range end",
        )
    else:
        end_level = float(effective_end_level_m)
    if not np.isfinite(start_level) or not np.isfinite(end_level):
        raise ValueError("Effective-range boundary levels must be finite")

    _, elements = _read_com_elements(COM_ELEMENT_PATH)
    mappings = _map_com_elements_to_z_columns(elements, stakes_m)
    start_element = _boundary_element(elements, effective_start_stake_m, "start")
    end_element = _boundary_element(elements, effective_end_stake_m, "end")
    if start_element.global_id > end_element.global_id:
        raise ValueError(
            f"Invalid COM range order: {start_element.global_id} to "
            f"{end_element.global_id}"
        )
    _write_section_levels(
        section_level_path,
        elements,
        mappings,
        steady_profile,
        start_element,
        end_element,
        start_level,
        end_level,
    )
    _write_volume_range(
        volume_range_path,
        start_element,
        end_element,
        effective_start_stake_m,
        effective_end_stake_m,
    )

    volume_runner = _load_run_volume_module()
    volume_result = volume_runner.run_volume_model(
        exe_path=VOLUME_CAL_DIR / "COM_Element_Volume.exe",
        com_element_path=COM_ELEMENT_PATH,
        section_level_path=section_level_path,
        volume_range_path=volume_range_path,
        output_csv_path=volume_output_csv,
    )
    range_rows = volume_result[
        volume_result["RangeID"].astype(str) != "TotalVolume"
    ]
    if len(range_rows) != 1:
        raise ValueError(f"Expected one effective volume range, got {len(range_rows)}")
    volume_row = range_rows.iloc[0]
    return {
        "volume_start_global_id": int(start_element.global_id),
        "volume_end_global_id": int(end_element.global_id),
        "steady_level_source": STEADY_LEVEL_SOURCE,
        "steady_window_start_s": steady_start_s,
        "steady_window_end_s": steady_end_s,
        "effective_volume_m3": float(volume_row["Volume_m3"]),
        "effective_volume_10k_m3": float(volume_row["Volume_10k_m3"]),
        "volume_result_path": volume_output_csv,
    }


def _find_result(output_paths: list[Path], file_name: str) -> Path:
    matches = [Path(path) for path in output_paths if Path(path).name == file_name]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one {file_name}, found {len(matches)} in model outputs"
        )
    return matches[0]


def _gate_series(
    gate_raw: pd.DataFrame,
    gate_id: str,
    variable: str,
) -> np.ndarray:
    gate_names = gate_raw.iloc[0].fillna("").astype(str)
    variable_names = gate_raw.iloc[1].fillna("").astype(str)
    columns = [
        index
        for index in range(gate_raw.shape[1])
        if gate_names.iloc[index].strip().upper().startswith(gate_id.upper() + "-")
        and variable_names.iloc[index].strip().lower() == variable.lower()
    ]
    if len(columns) != 1:
        raise ValueError(
            f"Cannot uniquely locate {gate_id} {variable} in dynamic_gate_result; "
            f"found {len(columns)} columns"
        )
    series = pd.to_numeric(gate_raw.iloc[2:, columns[0]], errors="coerce").to_numpy(
        dtype=float
    )
    if np.isnan(series).any():
        raise ValueError(f"Invalid values in {gate_id} {variable} series")
    return series


def _match_gate_series_to_section(
    gate_series: np.ndarray,
    z_values: np.ndarray,
    section_ids: np.ndarray,
    stakes_m: np.ndarray,
) -> SectionLocation:
    if len(gate_series) != z_values.shape[0]:
        raise ValueError("Gate and section result time dimensions do not match")
    differences = np.nanmax(np.abs(z_values - gate_series[:, None]), axis=0)
    best_index = int(np.nanargmin(differences))
    best_error = float(differences[best_index])
    if best_error > GATE_SECTION_MATCH_TOLERANCE_M:
        raise ValueError(
            "Cannot map gate level series to a section: "
            f"best error is {best_error:.6f} m"
        )
    return SectionLocation(
        column_index=best_index,
        section_id=str(section_ids[best_index]),
        stake_m=float(stakes_m[best_index]),
        match_error_m=best_error,
    )


def _pool_gate_ids(pool_id: str) -> tuple[str, str]:
    parts = str(pool_id).strip().upper().split("-")
    if len(parts) != 2 or not all(part.startswith("JZZ") for part in parts):
        raise ValueError(f"Invalid pool ID: {pool_id!r}")
    return parts[0], parts[1]


def _pool_propagation_time_min(parameter_table: Path, pool_id: str) -> float:
    canal = pd.read_excel(parameter_table, sheet_name="canal_para")
    if "渠段编号" not in canal.columns or "Td(min)" not in canal.columns:
        raise ValueError("canal_para must contain 渠段编号 and Td(min)")
    rows = canal[canal["渠段编号"].astype(str).str.strip().str.upper() == pool_id.upper()]
    if len(rows) != 1:
        raise ValueError(f"Cannot uniquely find {pool_id} in canal_para")
    propagation_time = float(rows.iloc[0]["Td(min)"])
    if not np.isfinite(propagation_time) or propagation_time <= 0:
        raise ValueError(f"Invalid Td(min) for {pool_id}: {propagation_time}")
    return propagation_time


def _format_stake(stake_m: float) -> str:
    rounded = int(round(stake_m))
    kilometer, remainder = divmod(rounded, 1000)
    return f"K{kilometer}+{remainder:03d}"


def _validate_settings() -> None:
    if not 0 < RESPONSE_THRESHOLD <= 1:
        raise ValueError("RESPONSE_THRESHOLD must be in the interval (0, 1]")
    if BASELINE_WINDOW_MIN <= 0:
        raise ValueError("BASELINE_WINDOW_MIN must be positive")
    if MIN_DISTURBANCE_RESPONSE_M <= 0:
        raise ValueError("MIN_DISTURBANCE_RESPONSE_M must be positive")
    if STEADY_LEVEL_WINDOW_MIN <= 0:
        raise ValueError("STEADY_LEVEL_WINDOW_MIN must be positive")


def run_hydrodynamic_experiment() -> tuple[list[Path], hydro.PreparedCase]:
    case = hydro.ExperimentCase(
        pool_id=POOL_ID,
        upstream_level_m=UPSTREAM_LEVEL_M,
        downstream_level_m=DOWNSTREAM_LEVEL_M,
        upstream_flow_m3s=UPSTREAM_FLOW_M3S,
        diversion_flow_m3s=DIVERSION_FLOW_M3S,
        delta_q_m3s=DELTA_Q_M3S,
        case_name=f"{POOL_ID}_effective_range",
        disturbance_mode=DISTURBANCE_MODE,
        response_delay_min=RESPONSE_DELAY_MIN,
    )
    prepared = hydro.prepare_case(case, archive_mode=MODEL_ARCHIVE_MODE)
    output_paths = hydro.run_model(prepared)
    return output_paths, prepared


def analyze_effective_storage_range(
    z_result_path: Path,
    gate_result_path: Path,
    parameter_table: Path,
    pool_id: str,
    response_threshold: float,
    disturbance_start_s: float,
    requested_delta_q_m3s: float,
    effective_delta_q_m3s: float,
    disturbance_mode: str,
    summary_path: Path = SUMMARY_CSV,
    section_response_path: Path = SECTION_RESPONSE_CSV,
    propagation_time_min: Optional[float] = None,
) -> AnalysisResult:
    if not 0 < response_threshold <= 1:
        raise ValueError("response_threshold must be in the interval (0, 1]")

    z_raw, z_time_s, z_values = _read_two_header_csv(z_result_path)
    gate_raw, gate_time_s, _ = _read_two_header_csv(gate_result_path)
    if len(z_time_s) != len(gate_time_s) or not np.allclose(z_time_s, gate_time_s):
        raise ValueError("dynamic_Z and dynamic_gate result times do not match")

    section_ids = z_raw.iloc[0, 1:].fillna("").astype(str).to_numpy()
    stakes_m = pd.to_numeric(z_raw.iloc[1, 1:], errors="coerce").to_numpy(dtype=float)
    if np.isnan(stakes_m).any():
        raise ValueError("dynamic_Z contains invalid section stakes")

    upstream_gate_id, downstream_gate_id = _pool_gate_ids(pool_id)
    upstream_boundary = _match_gate_series_to_section(
        _gate_series(gate_raw, upstream_gate_id, "Zdown"),
        z_values,
        section_ids,
        stakes_m,
    )
    downstream_boundary = _match_gate_series_to_section(
        _gate_series(gate_raw, downstream_gate_id, "Zup"),
        z_values,
        section_ids,
        stakes_m,
    )
    if upstream_boundary.column_index >= downstream_boundary.column_index:
        raise ValueError(
            f"Invalid pool section order: {upstream_boundary.section_id} to "
            f"{downstream_boundary.section_id}"
        )

    if propagation_time_min is None:
        propagation_time_min = _pool_propagation_time_min(parameter_table, pool_id)
    if not np.isfinite(propagation_time_min) or propagation_time_min <= 0:
        raise ValueError(
            f"propagation_time_min must be positive: {propagation_time_min}"
        )
    response_end_s = disturbance_start_s + propagation_time_min * 60.0
    baseline_start_s = disturbance_start_s - BASELINE_WINDOW_MIN * 60.0
    baseline_mask = (z_time_s >= baseline_start_s) & (z_time_s < disturbance_start_s)
    response_mask = (z_time_s >= disturbance_start_s) & (z_time_s <= response_end_s)
    if not baseline_mask.any():
        raise ValueError("No model output exists in the pre-disturbance baseline window")
    if not response_mask.any():
        raise ValueError("No model output exists in the hydraulic propagation window")

    first = upstream_boundary.column_index
    last = downstream_boundary.column_index
    candidate_values = z_values[:, first : last + 1]
    candidate_ids = section_ids[first : last + 1]
    candidate_stakes = stakes_m[first : last + 1]

    baseline_values = candidate_values[baseline_mask]
    baseline_level = np.nanmean(baseline_values, axis=0)
    baseline_range = np.nanmax(baseline_values, axis=0) - np.nanmin(
        baseline_values, axis=0
    )
    max_pre_disturbance_range = float(np.nanmax(baseline_range))
    if max_pre_disturbance_range > PRE_DISTURBANCE_STEADY_RANGE_M:
        raise ValueError(
            "pre_disturbance_not_steady: maximum pre-disturbance "
            f"water-level range is {max_pre_disturbance_range:.4f} m, "
            f"above the configured {PRE_DISTURBANCE_STEADY_RANGE_M:.4f} m "
            "tolerance"
        )
    status = "ok"

    response_values = candidate_values[response_mask]
    deviations = response_values - baseline_level[None, :]
    absolute_deviations = np.abs(deviations)
    invalid_sections = np.isnan(absolute_deviations).all(axis=0)
    if invalid_sections.any():
        invalid_ids = ", ".join(candidate_ids[invalid_sections].astype(str))
        raise ValueError(
            "No valid water-level response exists for sections: " + invalid_ids
        )

    # Locate each section's largest response by magnitude, but retain its sign.
    # Positive means a rise relative to baseline; negative means a drawdown.
    peak_positions = np.nanargmax(absolute_deviations, axis=0)
    section_positions = np.arange(len(candidate_ids))
    signed_peak_response = deviations[peak_positions, section_positions]
    maximum_response = np.abs(signed_peak_response)

    # The disturbance section is fixed as the target pool downstream boundary.
    disturbance_position = len(candidate_ids) - 1
    disturbance_signed_response = float(
        signed_peak_response[disturbance_position]
    )
    disturbance_response = abs(disturbance_signed_response)
    if disturbance_response < MIN_DISTURBANCE_RESPONSE_M:
        raise ValueError(
            f"Disturbance-section response is only {disturbance_response:.6f} m; "
            f"minimum reliable response is {MIN_DISTURBANCE_RESPONSE_M:.6f} m"
        )

    threshold_response = response_threshold * disturbance_response
    relative_response = signed_peak_response / disturbance_signed_response
    same_direction = signed_peak_response * disturbance_signed_response > 0.0
    above_threshold = same_direction & (
        maximum_response + 1e-12 >= threshold_response
    )

    # Search only upstream from the downstream disturbance section. Stop at the
    # first section below threshold and discard any disconnected upstream hits.
    effective_start_position = disturbance_position
    for position in range(disturbance_position, -1, -1):
        if not bool(above_threshold[position]):
            break
        effective_start_position = position
    in_effective_range = np.zeros(len(candidate_ids), dtype=bool)
    in_effective_range[effective_start_position : disturbance_position + 1] = True

    effective_start_section = str(candidate_ids[effective_start_position])
    effective_end_section = str(candidate_ids[disturbance_position])
    effective_start_stake = float(candidate_stakes[effective_start_position])
    effective_end_stake = float(candidate_stakes[disturbance_position])
    effective_length = abs(effective_end_stake - effective_start_stake)

    section_response = pd.DataFrame(
        {
            "section_id": candidate_ids,
            "stake_m": candidate_stakes,
            "signed_peak_response_m": signed_peak_response,
            "max_abs_response_m": maximum_response,
            "relative_response": relative_response,
            "same_direction_as_control": same_direction,
            "above_threshold": above_threshold,
            "in_continuous_effective_range": in_effective_range,
            "is_disturbance_section": np.arange(len(candidate_ids))
            == disturbance_position,
        }
    )

    summary = pd.DataFrame(
        [
            {
                "pool_id": pool_id,
                "requested_delta_q_m3s": requested_delta_q_m3s,
                "effective_delta_q_m3s": effective_delta_q_m3s,
                "disturbance_mode": disturbance_mode,
                "propagation_time_min": propagation_time_min,
                "response_threshold": response_threshold,
                "disturbance_section": downstream_boundary.section_id,
                "disturbance_stake": _format_stake(downstream_boundary.stake_m),
                "disturbance_response_m": disturbance_response,
                "disturbance_signed_response_m": disturbance_signed_response,
                "control_response_direction": (
                    "rise" if disturbance_signed_response > 0 else "drawdown"
                ),
                "effective_start_section": effective_start_section,
                "effective_start_stake": _format_stake(effective_start_stake),
                "effective_end_section": effective_end_section,
                "effective_end_stake": _format_stake(effective_end_stake),
                "effective_range": (
                    f"{_format_stake(effective_start_stake)}-"
                    f"{_format_stake(effective_end_stake)}"
                ),
                "effective_length_m": effective_length,
                "status": status,
            }
        ]
    )

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    section_response_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    section_response.to_csv(section_response_path, index=False, encoding="utf-8-sig")
    return AnalysisResult(summary, section_response, summary_path, section_response_path)


def main() -> None:
    _validate_settings()
    prepared: Optional[hydro.PreparedCase] = None
    if RUN_HYDRODYNAMIC_MODEL:
        output_paths, prepared = run_hydrodynamic_experiment()
    else:
        output_paths = list(EXISTING_OUTPUT_DIR.glob("*.csv"))

    z_result = _find_result(output_paths, "dynamic_Z_result(COM).csv")
    gate_result = _find_result(output_paths, "dynamic_gate_result(COM).csv")
    requested_delta = DELTA_Q_M3S
    effective_delta = (
        prepared.effective_delta_q_m3s if prepared is not None else DELTA_Q_M3S
    )
    result = analyze_effective_storage_range(
        z_result_path=z_result,
        gate_result_path=gate_result,
        parameter_table=hydro.PARAMETER_TABLE,
        pool_id=POOL_ID,
        response_threshold=RESPONSE_THRESHOLD,
        disturbance_start_s=hydro.DISTURBANCE_START_SECONDS,
        requested_delta_q_m3s=requested_delta,
        effective_delta_q_m3s=effective_delta,
        disturbance_mode=DISTURBANCE_MODE,
    )

    if RUN_VOLUME_MODEL:
        effective_rows = result.section_response[
            result.section_response["in_continuous_effective_range"]
        ]
        if effective_rows.empty:
            raise ValueError("Effective range contains no sections")
        start_row = effective_rows.iloc[0]
        end_row = effective_rows.iloc[-1]
        volume_info = calculate_effective_range_volume(
            z_result_path=z_result,
            effective_start_section=str(start_row["section_id"]),
            effective_start_stake_m=float(start_row["stake_m"]),
            effective_end_section=str(end_row["section_id"]),
            effective_end_stake_m=float(end_row["stake_m"]),
            disturbance_start_s=hydro.DISTURBANCE_START_SECONDS,
        )
        for column, value in volume_info.items():
            result.summary[column] = str(value) if isinstance(value, Path) else value
        result.summary.to_csv(result.summary_path, index=False, encoding="utf-8-sig")

    row = result.summary.iloc[0]
    print("Effective storage range analysis succeeded.")
    print(
        f"Pool/section: {row['pool_id']} / {row['disturbance_section']} "
        f"({row['disturbance_stake']})"
    )
    print(
        f"Effective range: {row['effective_range']}, "
        f"length={row['effective_length_m']:.1f} m"
    )
    print(f"Summary: {result.summary_path}")
    print(f"Section details: {result.section_response_path}")
    if RUN_VOLUME_MODEL:
        print(
            f"Effective volume: {row['effective_volume_m3']:.3f} m3 "
            f"({row['effective_volume_10k_m3']:.6f} x 10,000 m3)"
        )
        print(f"SECTION_LEVEL: {SECTION_LEVEL_PATH}")
        print(f"VOLUME_RANGE: {VOLUME_RANGE_PATH}")
        print(f"Volume result: {VOLUME_OUTPUT_CSV}")


if __name__ == "__main__":
    main()
