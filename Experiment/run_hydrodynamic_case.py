from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd


# ====================== Editable experiment settings ======================
# run_hydrodynamic_case.py is stored in PROJECT_ROOT/Util.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_INPUT_DIR = (
    PROJECT_ROOT / "data" / "典型工况" / "INPUTFILE"
)
PARAMETER_TABLE = PROJECT_ROOT / "data" / "Processing" / "Input" / "模型参数表.xlsx"
MODEL_DIR = PROJECT_ROOT / "data" / "hydrodynamic"
CASE_OUTPUT_ROOT = PROJECT_ROOT / "data" / "Processing" / "HydrodynamicCases"

POOL_ID = "JZZ55-JZZ56"
UPSTREAM_LEVEL_M = 67.40
DOWNSTREAM_LEVEL_M = 66.38
UPSTREAM_FLOW_M3S = 60.19
DIVERSION_FLOW_M3S = 3.77
DELTA_Q_M3S = 30.08
CASE_NAME = "JZZ55-JZZ56_demo"
# "diversion": apply deltaQ to target diversion and all upstream gates.
# "downstream_outflow": change the target and downstream outflows, then
# synchronize upstream inflows after the configured response delay.
DISTURBANCE_MODE = "downstream_outflow" #diversion

# True: generate input files and run the EXE. False: only generate and check inputs.
RUN_MODEL = True
# Archive policy for repeated simulations:
#   "none"    - reuse MODEL_DIR/INPUTFILE and OUTPUTFILE; create no case folder.
#   "results" - archive outputs, case_config.json and flow_balance.csv only.
#   "full"    - archive outputs plus a complete INPUTFILE snapshot.
ARCHIVE_MODE = "results" #None  full
# True rejects values above design/enlarged capacity; False warns and continues.
STRICT_CAPACITY_LIMITS = False
# Minimum terminal flow retained after a downstream-outflow disturbance.
MIN_FLOW_AFTER_DISTURBANCE_M3S = 1.0e-6
# ========================================================================


ENCODING = "gbk"
INPUT_STEP_SECONDS = 60
OUTPUT_STEP_SECONDS = 300
SIMULATION_END_SECONDS = 129_600
DISTURBANCE_START_SECONDS = 43_200
EXPECTED_INPUT_ROWS = SIMULATION_END_SECONDS // INPUT_STEP_SECONDS + 1
DISTURBANCE_ROW = DISTURBANCE_START_SECONDS // INPUT_STEP_SECONDS
BALANCE_TOLERANCE = 1e-6

GATE_FILE = "SluiceGate_BY.txt"
DIVERSION_FILE = "SideOutFlow_BY.txt"
BOUNDARY_FILE = "BOUNDARY.txt"
INITIAL_STATUS_FILE = "INITIAL_STATUS.txt"
RAINFALL_FILE = "Rainfall_BY.txt"


@dataclass(frozen=True)
class ExperimentCase:
    pool_id: str
    upstream_level_m: float
    downstream_level_m: float
    upstream_flow_m3s: float
    diversion_flow_m3s: float
    delta_q_m3s: float
    case_name: str = "hydrodynamic_case"
    disturbance_mode: str = "diversion"
    response_delay_min: float = 0.0


@dataclass(frozen=True)
class Canal:
    pool_id: str
    upstream_gate_id: str
    downstream_gate_id: str
    intake_ids: tuple[str, ...]


@dataclass
class PreparedCase:
    case_dir: Optional[Path]
    runtime_input_dir: Path
    archive_mode: str
    requested_delta_q_m3s: float
    effective_delta_q_m3s: float
    baseline_gate_flow: dict[str, float]
    baseline_diversion: dict[str, float]
    disturbed_gate_flow: dict[str, float]
    disturbed_diversion: dict[str, float]


def _gate_number(gate_id: str) -> int:
    match = re.fullmatch(r"JZZ(\d+)", str(gate_id).strip(), flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Invalid gate ID: {gate_id!r}")
    return int(match.group(1))


def _pool_gate_ids(pool_id: str) -> tuple[str, str]:
    match = re.fullmatch(
        r"JZZ(\d+)\s*-\s*JZZ(\d+)", str(pool_id).strip(), flags=re.IGNORECASE
    )
    if not match:
        raise ValueError(f"Invalid pool ID: {pool_id!r}; expected JZZxx-JZZyy")
    return f"JZZ{match.group(1)}", f"JZZ{match.group(2)}"


def _split_names(value: object) -> list[str]:
    if pd.isna(value) or not str(value).strip():
        return []
    return [item.strip() for item in re.split(r"[,，]", str(value)) if item.strip()]


def _normal_name(value: object) -> str:
    text = str(value).strip().replace("（", "(").replace("）", ")")
    for token in (
        "倒虹吸出口节制闸",
        "渡槽进口节制闸",
        "隧洞进口节制闸",
        "暗渠进口节制闸",
        "节制闸",
        "分水口",
        "退水闸",
        "进口闸",
        "引水闸",
    ):
        text = text.replace(token, "")
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", text).lower()


def _match_intake_id(
    name: str, intake_names: dict[str, str], already_used: set[str]
) -> str:
    target = _normal_name(name)
    candidates = [item for item in intake_names if item not in already_used]
    exact = [item for item in candidates if _normal_name(intake_names[item]) == target]
    if len(exact) == 1:
        return exact[0]

    ranked = sorted(
        (
            SequenceMatcher(None, target, _normal_name(intake_names[item])).ratio(),
            item,
        )
        for item in candidates
    )
    if not ranked or ranked[-1][0] < 0.55:
        raise ValueError(f"Cannot map intake {name!r} to intake_para")
    return ranked[-1][1]


@lru_cache(maxsize=None)
def load_network(parameter_table: Path) -> tuple[list[Canal], pd.DataFrame, pd.DataFrame]:
    if not parameter_table.is_file():
        raise FileNotFoundError(f"Parameter table not found: {parameter_table}")

    canal_df = pd.read_excel(parameter_table, sheet_name="canal_para")
    gate_df = pd.read_excel(parameter_table, sheet_name="gate_para")
    intake_df = pd.read_excel(parameter_table, sheet_name="intake_para")

    required_canal = {"渠段编号", "上游断面", "下游断面", "渠段分水口"}
    required_gate = {"闸门编号", "闸门名称", "设计流量", "加大流量"}
    required_intake = {"分水口编号", "分水口名称", "设计分水流量"}
    for label, frame, required in (
        ("canal_para", canal_df, required_canal),
        ("gate_para", gate_df, required_gate),
        ("intake_para", intake_df, required_intake),
    ):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} is missing columns: {sorted(missing)}")

    intake_names = {
        str(row["分水口编号"]).strip(): str(row["分水口名称"]).strip()
        for _, row in intake_df.iterrows()
    }
    used_intakes: set[str] = set()
    canals: list[Canal] = []
    for _, row in canal_df.iterrows():
        pool_id = str(row["渠段编号"]).strip().upper()
        upstream_gate, downstream_gate = _pool_gate_ids(pool_id)
        intake_ids: list[str] = []
        for intake_name in _split_names(row["渠段分水口"]):
            intake_id = _match_intake_id(intake_name, intake_names, used_intakes)
            intake_ids.append(intake_id)
            used_intakes.add(intake_id)
        canals.append(Canal(pool_id, upstream_gate, downstream_gate, tuple(intake_ids)))

    canals.sort(key=lambda canal: _gate_number(canal.upstream_gate_id))
    expected = list(range(_gate_number(canals[0].upstream_gate_id),
                          _gate_number(canals[-1].downstream_gate_id)))
    actual = [_gate_number(canal.upstream_gate_id) for canal in canals]
    if actual != expected:
        raise ValueError("canal_para does not describe a continuous gate sequence")
    return canals, gate_df, intake_df


def _read_lines(path: Path) -> list[str]:
    return path.read_text(encoding=ENCODING).splitlines()


def _write_lines(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding=ENCODING, newline="") as file:
        file.write("\r\n".join(lines) + "\r\n")


def _tokens(line: str) -> list[str]:
    return re.findall(r"\S+", line)


def _format_number(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite numeric value: {value}")
    if abs(value) < 5e-12:
        value = 0.0
    return f"{value:.10g}"


def _read_series_file(path: Path) -> tuple[list[str], list[list[float]]]:
    lines = _read_lines(path)
    if len(lines) < 2:
        raise ValueError(f"No time-series data in {path}")
    header = _tokens(lines[0])
    rows = [[float(value) for value in _tokens(line)] for line in lines[1:] if line.strip()]
    if not rows or any(len(row) != len(header) for row in rows):
        raise ValueError(f"Invalid matrix shape in {path}")
    return header, rows


def _write_series_file(path: Path, header: list[str], rows: list[list[float]]) -> None:
    lines = ["\t".join(header)]
    lines.extend("\t".join(_format_number(value) for value in row) for row in rows)
    _write_lines(path, lines)


def _extract_code(header: str, pattern: str) -> str:
    match = re.search(pattern, header, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Cannot identify model column: {header!r}")
    return match.group(0).upper()


def _copy_template(template_dir: Path, runtime_input_dir: Path) -> None:
    required = {
        BOUNDARY_FILE,
        INITIAL_STATUS_FILE,
        GATE_FILE,
        DIVERSION_FILE,
        RAINFALL_FILE,
        "COM-ELEMENT.txt",
        "Config.txt",
        "GateCoefficient.txt",
    }
    missing = sorted(name for name in required if not (template_dir / name).is_file())
    if missing:
        raise FileNotFoundError(
            f"Template directory is missing files: {', '.join(missing)}\n{template_dir}"
        )
    runtime_input_dir.mkdir(parents=True, exist_ok=True)
    for name in required:
        shutil.copy2(template_dir / name, runtime_input_dir / name)


def _ensure_time_rows(input_dir: Path) -> None:
    boundary_lines = _read_lines(input_dir / BOUNDARY_FILE)
    boundary_data_lines = [line for line in boundary_lines[10:] if line.strip()]
    if len(boundary_data_lines) != EXPECTED_INPUT_ROWS:
        raise ValueError(
            f"{BOUNDARY_FILE} must contain 10 header lines and {EXPECTED_INPUT_ROWS} data rows"
        )
    metadata = [int(float(value)) for value in _tokens(boundary_lines[2])]
    if metadata[:3] != [0, SIMULATION_END_SECONDS, INPUT_STEP_SECONDS]:
        raise ValueError(
            f"{BOUNDARY_FILE} must use 0-{SIMULATION_END_SECONDS}s and "
            f"{INPUT_STEP_SECONDS}s boundary steps; found {metadata[:3]}"
        )

    for name in (GATE_FILE, DIVERSION_FILE):
        _, rows = _read_series_file(input_dir / name)
        if len(rows) != EXPECTED_INPUT_ROWS:
            raise ValueError(
                f"{name} has {len(rows)} data rows; expected {EXPECTED_INPUT_ROWS}"
            )

    rainfall_lines = [
        line for line in _read_lines(input_dir / RAINFALL_FILE)[1:] if line.strip()
    ]
    rainfall_widths = {len(_tokens(line)) for line in rainfall_lines}
    if len(rainfall_lines) != EXPECTED_INPUT_ROWS or len(rainfall_widths) != 1:
        raise ValueError(
            f"{RAINFALL_FILE} must contain {EXPECTED_INPUT_ROWS} equal-width data rows"
        )


def _baseline_diversions(
    intake_ids: list[str], first_template_row: list[float]
) -> dict[str, float]:
    if len(intake_ids) != len(first_template_row):
        raise ValueError("Diversion header and data row have different lengths")
    return dict(zip(intake_ids, first_template_row))


def _set_pool_total(
    values: dict[str, float], canal: Canal, total: float
) -> None:
    if not canal.intake_ids:
        if abs(total) > BALANCE_TOLERANCE:
            raise ValueError(f"Pool {canal.pool_id} has no intake for diversion {total}")
        return
    for intake_id in canal.intake_ids:
        values[intake_id] = 0.0
    values[canal.intake_ids[0]] = total


def _pool_total(values: dict[str, float], canal: Canal) -> float:
    return sum(values[intake_id] for intake_id in canal.intake_ids)


def _normalize_disturbance_mode(mode: str) -> str:
    normalized = str(mode).strip().lower()
    aliases = {
        "diversion": "diversion",
        "downstream_outflow": "downstream_outflow",
        "outflow": "downstream_outflow",
    }
    if normalized not in aliases:
        raise ValueError(
            f"Invalid disturbance_mode={mode!r}; use 'diversion' or 'downstream_outflow'"
        )
    return aliases[normalized]


def _build_baseline_flows(
    case: ExperimentCase,
    canals: list[Canal],
    baseline_diversion: dict[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    canal_by_id = {canal.pool_id: canal for canal in canals}
    target = canal_by_id.get(case.pool_id.upper())
    if target is None:
        raise ValueError(f"Unknown pool ID: {case.pool_id}")
    disturbance_mode = _normalize_disturbance_mode(case.disturbance_mode)
    if not target.intake_ids and (
        case.diversion_flow_m3s > BALANCE_TOLERANCE
        or (disturbance_mode == "diversion" and abs(case.delta_q_m3s) > BALANCE_TOLERANCE)
    ):
        raise ValueError(
            f"Pool {case.pool_id} has no intake for the requested diversion disturbance"
        )

    first_internal_gate = 49
    last_internal_gate = 60
    target_up = _gate_number(target.upstream_gate_id)
    target_down = _gate_number(target.downstream_gate_id)
    if not (first_internal_gate <= target_up < target_down <= last_internal_gate):
        raise ValueError(
            f"Target pool must be between JZZ{first_internal_gate} and JZZ{last_internal_gate}"
        )
    if case.upstream_flow_m3s < 0 or case.diversion_flow_m3s < 0:
        raise ValueError("Initial flow and diversion must be non-negative")

    if disturbance_mode == "downstream_outflow":
        effective_target_diversion = case.diversion_flow_m3s
    else:
        effective_target_diversion = min(
            case.diversion_flow_m3s, case.upstream_flow_m3s
        )
    if not target.intake_ids:
        effective_target_diversion = 0.0
    target_downstream_flow = case.upstream_flow_m3s - effective_target_diversion
    if (
        disturbance_mode == "downstream_outflow"
        and target_downstream_flow < -BALANCE_TOLERANCE
    ):
        raise ValueError(
            "infeasible_initial_target_outflow: upstream flow minus target "
            f"diversion is negative ({case.upstream_flow_m3s:.6f} - "
            f"{effective_target_diversion:.6f} = {target_downstream_flow:.6f} m3/s)"
        )
    target_downstream_flow = max(0.0, target_downstream_flow)
    _set_pool_total(baseline_diversion, target, effective_target_diversion)

    canal_by_upstream = {
        _gate_number(canal.upstream_gate_id): canal for canal in canals
    }
    gate_flow: dict[str, float] = {
        target.upstream_gate_id: case.upstream_flow_m3s,
        target.downstream_gate_id: target_downstream_flow,
    }

    for gate_number in range(target_up - 1, first_internal_gate - 1, -1):
        canal = canal_by_upstream[gate_number]
        gate_flow[f"JZZ{gate_number}"] = (
            gate_flow[f"JZZ{gate_number + 1}"] + _pool_total(baseline_diversion, canal)
        )

    downstream_diversion_scale = 1.0
    if disturbance_mode == "downstream_outflow":
        downstream_canals = [
            canal_by_upstream[gate_number]
            for gate_number in range(target_down, last_internal_gate + 1)
        ]
        requested_downstream_diversion = sum(
            max(_pool_total(baseline_diversion, canal), 0.0)
            for canal in downstream_canals
        )
        maximum_downstream_diversion = (
            target_downstream_flow
            + min(case.delta_q_m3s, 0.0)
            - MIN_FLOW_AFTER_DISTURBANCE_M3S
        )
        if maximum_downstream_diversion < -BALANCE_TOLERANCE:
            raise ValueError(
                "infeasible_disturbed_target_outflow: target downstream flow "
                f"{target_downstream_flow:.6f} m3/s cannot carry deltaQ "
                f"{case.delta_q_m3s:.6f} m3/s even when all downstream "
                "diversions are zero"
            )
        maximum_downstream_diversion = max(0.0, maximum_downstream_diversion)
        if (
            requested_downstream_diversion > maximum_downstream_diversion
            + BALANCE_TOLERANCE
        ):
            downstream_diversion_scale = (
                maximum_downstream_diversion / requested_downstream_diversion
                if requested_downstream_diversion > 0.0
                else 0.0
            )
            warnings.warn(
                "Downstream diversions were proportionally reduced from "
                f"{requested_downstream_diversion:.6f} to "
                f"{maximum_downstream_diversion:.6f} m3/s so the terminal "
                "gate remains positive after applying deltaQ.",
                RuntimeWarning,
            )

    for gate_number in range(target_down, last_internal_gate + 1):
        canal = canal_by_upstream[gate_number]
        upstream = gate_flow[f"JZZ{gate_number}"]
        requested_diversion = _pool_total(baseline_diversion, canal)
        if disturbance_mode == "downstream_outflow":
            effective_diversion = (
                max(requested_diversion, 0.0) * downstream_diversion_scale
            )
            if (
                downstream_diversion_scale < 1.0 - BALANCE_TOLERANCE
                or requested_diversion < 0.0
            ):
                _set_pool_total(baseline_diversion, canal, effective_diversion)
        else:
            effective_diversion = min(max(requested_diversion, 0.0), upstream)
            if effective_diversion + BALANCE_TOLERANCE < requested_diversion:
                _set_pool_total(baseline_diversion, canal, effective_diversion)
        gate_flow[f"JZZ{gate_number + 1}"] = upstream - effective_diversion

    if disturbance_mode == "downstream_outflow":
        terminal_gate = f"JZZ{last_internal_gate + 1}"
        terminal_disturbed_flow = (
            gate_flow[terminal_gate] + case.delta_q_m3s
        )
        if terminal_disturbed_flow <= 0.0:
            raise ValueError(
                "infeasible_terminal_flow: terminal gate flow after deltaQ "
                f"is {terminal_disturbed_flow:.9f} m3/s"
            )

    upstream_boundary_canal = canal_by_upstream[first_internal_gate - 1]
    gate_flow[f"JZZ{first_internal_gate - 1}"] = (
        gate_flow[f"JZZ{first_internal_gate}"]
        + _pool_total(baseline_diversion, upstream_boundary_canal)
    )
    return gate_flow, baseline_diversion


def _apply_disturbance(
    case: ExperimentCase,
    canals: list[Canal],
    baseline_gate: dict[str, float],
    baseline_diversion: dict[str, float],
) -> tuple[dict[str, float], dict[str, float], float]:
    target = next(canal for canal in canals if canal.pool_id == case.pool_id.upper())
    mode = _normalize_disturbance_mode(case.disturbance_mode)
    target_up = _gate_number(target.upstream_gate_id)
    disturbed_gate = baseline_gate.copy()
    disturbed_diversion = baseline_diversion.copy()
    effective_delta_q = case.delta_q_m3s

    if mode == "diversion":
        # Boundary JZZ48 and every internal gate through the target upstream gate
        # receive the same step, preserving all upstream-pool balances.
        for gate_number in range(48, target_up + 1):
            gate_id = f"JZZ{gate_number}"
            disturbed_gate[gate_id] = baseline_gate[gate_id] + effective_delta_q

        if not target.intake_ids:
            if abs(effective_delta_q) > BALANCE_TOLERANCE:
                raise ValueError(f"Pool {target.pool_id} has no intake for deltaQ")
        else:
            first_intake = target.intake_ids[0]
            disturbed_diversion[first_intake] += effective_delta_q
            if disturbed_diversion[first_intake] < -BALANCE_TOLERANCE:
                raise ValueError("deltaQ makes the target diversion negative")
        for gate_number in range(48, target_up + 1):
            if disturbed_gate[f"JZZ{gate_number}"] < -BALANCE_TOLERANCE:
                raise ValueError(f"deltaQ makes JZZ{gate_number} flow negative")
    else:
        # Preserve the original all-gate adjustment. Timing is handled by
        # _disturbance_onset_state: downstream gates change at disturbance
        # onset, while the target inflow and upstream gates wait for Tr.
        for gate_id in disturbed_gate:
            disturbed_gate[gate_id] = baseline_gate[gate_id] + effective_delta_q
            if disturbed_gate[gate_id] <= 0.0:
                raise ValueError(
                    f"Effective deltaQ makes {gate_id} flow non-positive"
                )

    return disturbed_gate, disturbed_diversion, effective_delta_q


def _response_adjustment_row(case: ExperimentCase) -> int:
    delay_min = float(case.response_delay_min)
    if not math.isfinite(delay_min) or delay_min < 0.0:
        raise ValueError("response_delay_min must be finite and non-negative")
    if not math.isclose(delay_min / 5.0, round(delay_min / 5.0), abs_tol=1.0e-9):
        raise ValueError("response_delay_min must be a multiple of 5 minutes")
    delay_steps = int(round(delay_min * 60.0 / INPUT_STEP_SECONDS))
    response_row = DISTURBANCE_ROW + delay_steps
    if response_row >= EXPECTED_INPUT_ROWS:
        raise ValueError(
            "response_delay_min places the upstream adjustment outside "
            "the simulation period"
        )
    return response_row


def _disturbance_onset_state(
    case: ExperimentCase,
    target: Canal,
    baseline_gate: dict[str, float],
    baseline_diversion: dict[str, float],
    disturbed_gate: dict[str, float],
    disturbed_diversion: dict[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    onset_gate = baseline_gate.copy()
    onset_diversion = baseline_diversion.copy()
    mode = _normalize_disturbance_mode(case.disturbance_mode)
    if mode == "diversion":
        onset_diversion = disturbed_diversion.copy()
    else:
        target_down = _gate_number(target.downstream_gate_id)
        last_gate = max(_gate_number(gate_id) for gate_id in baseline_gate)
        for gate_number in range(target_down, last_gate + 1):
            gate_id = f"JZZ{gate_number}"
            onset_gate[gate_id] = disturbed_gate[gate_id]
    return onset_gate, onset_diversion


def _validate_capacities(
    gate_df: pd.DataFrame,
    intake_df: pd.DataFrame,
    disturbed_gate: dict[str, float],
    disturbed_diversion: dict[str, float],
    strict: bool = STRICT_CAPACITY_LIMITS,
) -> None:
    violations: list[str] = []
    gate_limits: dict[str, float] = {}
    for _, row in gate_df.iterrows():
        gate_id = str(row["闸门编号"]).strip().upper()
        design = float(row["设计流量"])
        enlarged = float(row["加大流量"])
        gate_limits[gate_id] = enlarged if enlarged > 0 else design
    for gate_id, flow in disturbed_gate.items():
        if gate_id in gate_limits and flow > gate_limits[gate_id] + BALANCE_TOLERANCE:
            violations.append(
                f"{gate_id} disturbed flow {flow:.3f} exceeds limit {gate_limits[gate_id]:.3f} m3/s"
            )

    intake_limits = {
        str(row["分水口编号"]).strip().upper(): float(row["设计分水流量"])
        for _, row in intake_df.iterrows()
    }
    for intake_id, flow in disturbed_diversion.items():
        if flow < -BALANCE_TOLERANCE:
            raise ValueError(f"{intake_id} diversion is negative: {flow}")
        if flow > intake_limits[intake_id] + BALANCE_TOLERANCE:
            violations.append(
                f"{intake_id} disturbed diversion {flow:.3f} exceeds design "
                f"{intake_limits[intake_id]:.3f} m3/s"
            )
    if violations:
        message = "Capacity check found:\n" + "\n".join(violations)
        if strict:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning)


def _complete_boundary_gate(
    gate_flow: dict[str, float], diversion: dict[str, float], canals: list[Canal]
) -> dict[str, float]:
    result = gate_flow.copy()
    last_canal = canals[-1]
    last_upstream = _gate_number(last_canal.upstream_gate_id)
    if last_canal.downstream_gate_id not in result:
        result[last_canal.downstream_gate_id] = max(
            result[f"JZZ{last_upstream}"] - _pool_total(diversion, last_canal), 0.0
        )
    return result


def _balance_rows(
    stage: str,
    canals: list[Canal],
    gate_flow: dict[str, float],
    diversion: dict[str, float],
) -> list[dict[str, object]]:
    complete_gate = _complete_boundary_gate(gate_flow, diversion, canals)
    rows: list[dict[str, object]] = []
    for canal in canals:
        q_up = complete_gate[canal.upstream_gate_id]
        q_down = complete_gate[canal.downstream_gate_id]
        q_diversion = _pool_total(diversion, canal)
        residual = q_up - q_down - q_diversion
        rows.append(
            {
                "stage": stage,
                "pool_id": canal.pool_id,
                "upstream_gate_id": canal.upstream_gate_id,
                "downstream_gate_id": canal.downstream_gate_id,
                "q_up_m3s": q_up,
                "q_down_m3s": q_down,
                "q_diversion_m3s": q_diversion,
                "balance_residual_m3s": residual,
            }
        )
    return rows


def _write_initial_status(
    path: Path,
    case: ExperimentCase,
    target: Canal,
    upstream_boundary_flow: float,
) -> None:
    lines = _read_lines(path)
    if len(lines) < 17:
        raise ValueError(f"Unexpected format in {path}")
    initial_values = _tokens(lines[1])
    initial_values[0] = _format_number(upstream_boundary_flow)
    lines[1] = "\t".join(initial_values)

    first_gate_number = 49
    upstream_line = 3 + _gate_number(target.upstream_gate_id) - first_gate_number
    downstream_line = 3 + _gate_number(target.downstream_gate_id) - first_gate_number
    upstream_values = _tokens(lines[upstream_line])
    downstream_values = _tokens(lines[downstream_line])
    upstream_values[2] = _format_number(case.upstream_level_m)
    downstream_values[1] = _format_number(case.downstream_level_m)
    lines[upstream_line] = "\t".join(upstream_values)
    lines[downstream_line] = "\t".join(downstream_values)
    _write_lines(path, lines)


def _write_boundary(
    path: Path,
    baseline_boundary_flow: float,
    disturbed_boundary_flow: float,
    response_adjustment_row: int,
) -> None:
    lines = _read_lines(path)
    data_lines = [line for line in lines[10:] if line.strip()]
    if len(data_lines) != EXPECTED_INPUT_ROWS:
        raise ValueError(f"Unexpected row count in {path}")
    boundary_rows = [[float(value) for value in _tokens(line)] for line in data_lines]
    if any(len(row) != 2 for row in boundary_rows):
        raise ValueError(f"Unexpected boundary columns in {path}")

    output = lines[:10]
    for index, row in enumerate(boundary_rows):
        q = (
            baseline_boundary_flow
            if index < response_adjustment_row
            else disturbed_boundary_flow
        )
        output.append(f"{_format_number(q)}\t{_format_number(row[1])}")
    _write_lines(path, output)


def _write_model_series(
    input_dir: Path,
    baseline_gate: dict[str, float],
    onset_gate: dict[str, float],
    disturbed_gate: dict[str, float],
    baseline_diversion: dict[str, float],
    onset_diversion: dict[str, float],
    disturbed_diversion: dict[str, float],
    response_adjustment_row: int,
) -> None:
    gate_header, _ = _read_series_file(input_dir / GATE_FILE)
    gate_ids = [f"JZZ{number}" for number in range(49, 61)]
    if len(gate_header) != len(gate_ids):
        raise ValueError("SluiceGate_BY columns do not match JZZ49-JZZ60")
    gate_before = [baseline_gate[gate_id] for gate_id in gate_ids]
    gate_onset = [onset_gate[gate_id] for gate_id in gate_ids]
    gate_after = [disturbed_gate[gate_id] for gate_id in gate_ids]
    gate_rows = [gate_before.copy() for _ in range(DISTURBANCE_ROW)]
    gate_rows.extend(
        gate_onset.copy()
        for _ in range(response_adjustment_row - DISTURBANCE_ROW)
    )
    gate_rows.extend(
        gate_after.copy()
        for _ in range(EXPECTED_INPUT_ROWS - response_adjustment_row)
    )
    _write_series_file(input_dir / GATE_FILE, gate_header, gate_rows)

    intake_header, _ = _read_series_file(input_dir / DIVERSION_FILE)
    intake_ids = [_extract_code(header, r"[FT]\d+") for header in intake_header]
    if set(intake_ids) != set(baseline_diversion):
        missing = set(baseline_diversion).difference(intake_ids)
        extra = set(intake_ids).difference(baseline_diversion)
        raise ValueError(f"Intake columns mismatch; missing={missing}, extra={extra}")
    diversion_before = [baseline_diversion[item] for item in intake_ids]
    diversion_onset = [onset_diversion[item] for item in intake_ids]
    diversion_after = [disturbed_diversion[item] for item in intake_ids]
    diversion_rows = [diversion_before.copy() for _ in range(DISTURBANCE_ROW)]
    diversion_rows.extend(
        diversion_onset.copy()
        for _ in range(response_adjustment_row - DISTURBANCE_ROW)
    )
    diversion_rows.extend(
        diversion_after.copy()
        for _ in range(EXPECTED_INPUT_ROWS - response_adjustment_row)
    )
    _write_series_file(input_dir / DIVERSION_FILE, intake_header, diversion_rows)


def prepare_case(
    case: ExperimentCase,
    template_input_dir: Path = TEMPLATE_INPUT_DIR,
    parameter_table: Path = PARAMETER_TABLE,
    model_dir: Path = MODEL_DIR,
    case_output_root: Path = CASE_OUTPUT_ROOT,
    archive_mode: str = ARCHIVE_MODE,
) -> PreparedCase:
    archive_mode = archive_mode.strip().lower()
    if archive_mode not in {"none", "results", "full"}:
        raise ValueError(
            f"Invalid archive_mode={archive_mode!r}; use 'none', 'results', or 'full'"
        )
    case_dir: Optional[Path] = None
    runtime_input_dir = model_dir / "INPUTFILE"

    _copy_template(template_input_dir, runtime_input_dir)
    _ensure_time_rows(runtime_input_dir)
    canals, gate_df, intake_df = load_network(parameter_table)
    target = next((item for item in canals if item.pool_id == case.pool_id.upper()), None)
    if target is None:
        raise ValueError(f"Unknown target pool: {case.pool_id}")

    _, template_diversion_rows = _read_series_file(runtime_input_dir / DIVERSION_FILE)
    diversion_header, _ = _read_series_file(runtime_input_dir / DIVERSION_FILE)
    intake_ids = [_extract_code(header, r"[FT]\d+") for header in diversion_header]
    baseline_diversion = _baseline_diversions(intake_ids, template_diversion_rows[0])
    baseline_gate, baseline_diversion = _build_baseline_flows(
        case, canals, baseline_diversion
    )
    disturbed_gate, disturbed_diversion, effective_delta_q = _apply_disturbance(
        case, canals, baseline_gate, baseline_diversion
    )
    response_adjustment_row = _response_adjustment_row(case)
    onset_gate, onset_diversion = _disturbance_onset_state(
        case,
        target,
        baseline_gate,
        baseline_diversion,
        disturbed_gate,
        disturbed_diversion,
    )
    _validate_capacities(gate_df, intake_df, disturbed_gate, disturbed_diversion)

    balance_rows = _balance_rows(
        "baseline", canals, baseline_gate, baseline_diversion
    ) + _balance_rows(
        "disturbed", canals, disturbed_gate, disturbed_diversion
    )
    balance = pd.DataFrame(balance_rows)
    balance.insert(1, "disturbance_mode", _normalize_disturbance_mode(case.disturbance_mode))
    balance.insert(2, "requested_delta_q_m3s", case.delta_q_m3s)
    balance.insert(3, "effective_delta_q_m3s", effective_delta_q)
    expected_residual = pd.Series(0.0, index=balance.index)
    residual_error = balance["balance_residual_m3s"] - expected_residual
    max_residual = residual_error.abs().max()
    if max_residual > BALANCE_TOLERANCE:
        raise ValueError(
            "Flow-balance residual differs from the expected delayed-response "
            f"state by {max_residual}"
        )
    balance["expected_balance_residual_m3s"] = expected_residual

    _write_initial_status(
        runtime_input_dir / INITIAL_STATUS_FILE,
        case,
        target,
        baseline_gate["JZZ48"],
    )
    _write_boundary(
        runtime_input_dir / BOUNDARY_FILE,
        baseline_gate["JZZ48"],
        disturbed_gate["JZZ48"],
        response_adjustment_row,
    )
    _write_model_series(
        runtime_input_dir,
        baseline_gate,
        onset_gate,
        disturbed_gate,
        baseline_diversion,
        onset_diversion,
        disturbed_diversion,
        response_adjustment_row,
    )

    initial_q = float(_tokens(_read_lines(runtime_input_dir / INITIAL_STATUS_FILE)[1])[0])
    boundary_q = float(_tokens(_read_lines(runtime_input_dir / BOUNDARY_FILE)[10])[0])
    if abs(initial_q - boundary_q) > BALANCE_TOLERANCE:
        raise ValueError("INITIAL_STATUS upstream flow differs from BOUNDARY initial flow")

    config = asdict(case)
    config.update({
        "template_input_dir": str(template_input_dir),
        "parameter_table": str(parameter_table),
        "model_dir": str(model_dir),
        "disturbance_start_seconds": DISTURBANCE_START_SECONDS,
        "upstream_adjustment_start_seconds": (
            response_adjustment_row * INPUT_STEP_SECONDS
        ),
        "simulation_end_seconds": SIMULATION_END_SECONDS,
        "disturbance_mode": _normalize_disturbance_mode(case.disturbance_mode),
        "requested_delta_q_m3s": case.delta_q_m3s,
        "effective_delta_q_m3s": effective_delta_q,
        "initial_boundary_flow_m3s": baseline_gate["JZZ48"],
        "disturbed_boundary_flow_m3s": disturbed_gate["JZZ48"],
    })
    if archive_mode != "none":
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        case_dir = case_output_root / f"{case.case_name}_{timestamp}"
        case_dir.mkdir(parents=True, exist_ok=False)
        if archive_mode == "full":
            shutil.copytree(runtime_input_dir, case_dir / "INPUTFILE")
        balance.to_csv(case_dir / "flow_balance.csv", index=False, encoding="utf-8-sig")
        (case_dir / "case_config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return PreparedCase(
        case_dir,
        runtime_input_dir,
        archive_mode,
        case.delta_q_m3s,
        effective_delta_q,
        baseline_gate,
        baseline_diversion,
        disturbed_gate,
        disturbed_diversion,
    )


def _output_is_complete(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with path.open("r", encoding=ENCODING, errors="replace") as file:
            return sum(1 for _ in file) >= SIMULATION_END_SECONDS // OUTPUT_STEP_SECONDS + 2
    except OSError:
        return False


class HydrodynamicSimulationError(RuntimeError):
    """The executable ran, but its log reported a physically invalid simulation."""


def _hydrodynamic_log_failure(raw_log: bytes) -> Optional[str]:
    if not raw_log:
        return None

    decoded_logs: list[str] = []
    for encoding in ("gb18030", "utf-8"):
        try:
            decoded_logs.append(raw_log.decode(encoding))
        except UnicodeDecodeError:
            decoded_logs.append(raw_log.decode(encoding, errors="replace"))

    failure_patterns = (
        ("dry_bed", ("露底", "干涸", "dry bed", "dry-bed")),
        (
            "negative_water_depth",
            ("负水深", "negative water depth", "negative depth"),
        ),
        (
            "model_divergence",
            ("计算发散", "不收敛", "divergence", "failed to converge"),
        ),
        (
            "numerical_failure",
            ("forrtl: severe", "floating invalid", "floating overflow"),
        ),
    )
    for log_text in decoded_logs:
        lowered = log_text.lower()
        for failure_code, patterns in failure_patterns:
            matched = [pattern for pattern in patterns if pattern.lower() in lowered]
            if not matched:
                continue

            if failure_code == "dry_bed":
                warning_count = max(
                    lowered.count("露底"),
                    lowered.count("干涸"),
                    lowered.count("dry bed"),
                    lowered.count("dry-bed"),
                )
                locations = re.findall(
                    r"(?:位置|桩号)[^0-9+\-]*([+\-]?\d+(?:\.\d+)?)",
                    log_text,
                )
                location_text = ""
                if locations:
                    unique_locations = list(dict.fromkeys(locations))
                    sample = ", ".join(unique_locations[:8])
                    suffix = " ..." if len(unique_locations) > 8 else ""
                    location_text = f"; sample_stakes={sample}{suffix}"
                return (
                    "hydrodynamic_dry_bed: executable reported "
                    f"{warning_count or 1} dry-bed warning(s){location_text}"
                )

            return (
                f"hydrodynamic_{failure_code}: executable log contains "
                f"{matched[0]!r}"
            )
    return None


def run_model(
    prepared: PreparedCase,
    model_dir: Path = MODEL_DIR,
    timeout_seconds: int = 1800,
) -> list[Path]:
    exe_path = model_dir / "Hydrodynamic_model.exe"
    output_dir = model_dir / "OUTPUTFILE"
    expected_names = (
        "constant_result(COM).csv",
        "dynamic_gate_result(COM).csv",
        "dynamic_Q_result(COM).csv",
        "dynamic_Z_result(COM).csv",
    )
    if not exe_path.is_file():
        raise FileNotFoundError(f"Hydrodynamic EXE not found: {exe_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in expected_names:
        path = output_dir / name
        if path.exists():
            try:
                path.unlink()
            except PermissionError as error:
                raise PermissionError(
                    f"Cannot replace model output because it is open in another program: {path}\n"
                    "Close the CSV in Excel (and its preview window), then run again."
                ) from error

    pending_error: Optional[Exception] = None
    with tempfile.TemporaryFile() as model_log:
        process = subprocess.Popen(
            [str(exe_path)],
            cwd=model_dir,
            stdin=subprocess.PIPE,
            stdout=model_log,
            stderr=subprocess.STDOUT,
        )
        if process.stdin is not None:
            try:
                # The legacy Fortran executable ends with PAUSE and expects Enter.
                process.stdin.write(b"\n")
                process.stdin.flush()
            except BrokenPipeError:
                pass
            finally:
                process.stdin.close()
                process.stdin = None
        deadline = time.monotonic() + timeout_seconds
        stable_snapshot: tuple[tuple[int, int], ...] | None = None
        stable_count = 0
        try:
            while time.monotonic() < deadline:
                output_paths = [output_dir / name for name in expected_names]
                if all(path.is_file() and path.stat().st_size > 0 for path in output_paths):
                    snapshot = tuple(
                        (path.stat().st_size, path.stat().st_mtime_ns)
                        for path in output_paths
                    )
                    stable_count = stable_count + 1 if snapshot == stable_snapshot else 0
                    stable_snapshot = snapshot
                    if stable_count >= 3 and all(
                        _output_is_complete(path)
                        for path in output_paths
                        if path.name.startswith("dynamic_")
                    ):
                        break
                if process.poll() is not None:
                    if process.returncode != 0:
                        outputs_complete = all(
                            path.is_file() and path.stat().st_size > 0
                            for path in output_paths
                        ) and all(
                            _output_is_complete(path)
                            for path in output_paths
                            if path.name.startswith("dynamic_")
                        )
                        if outputs_complete:
                            warnings.warn(
                                "Hydrodynamic model returned code "
                                f"{process.returncode} after writing complete outputs; "
                                "accepting the result files.",
                                RuntimeWarning,
                            )
                            break
                        raise RuntimeError(
                            f"Hydrodynamic model exited with code {process.returncode}"
                        )
                    if not all(path.is_file() for path in output_paths):
                        raise RuntimeError(
                            "Hydrodynamic model exited before creating all outputs"
                        )
                time.sleep(1)
            else:
                raise TimeoutError(
                    f"Hydrodynamic model exceeded {timeout_seconds} seconds"
                )
        except Exception as error:
            pending_error = error
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            else:
                process.wait()

        model_log.seek(0)
        log_failure = _hydrodynamic_log_failure(model_log.read())

    if log_failure is not None:
        raise HydrodynamicSimulationError(log_failure) from pending_error
    if pending_error is not None:
        raise pending_error

    output_paths = [output_dir / name for name in expected_names]
    for path in output_paths:
        if not path.is_file():
            raise RuntimeError(f"Missing model output: {path}")

    if prepared.case_dir is None:
        return output_paths

    archived_output = prepared.case_dir / "OUTPUTFILE"
    archived_output.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for source in output_paths:
        destination = archived_output / source.name
        shutil.copy2(source, destination)
        copied.append(destination)
    return copied


def main() -> None:
    case = ExperimentCase(
        pool_id=POOL_ID,
        upstream_level_m=UPSTREAM_LEVEL_M,
        downstream_level_m=DOWNSTREAM_LEVEL_M,
        upstream_flow_m3s=UPSTREAM_FLOW_M3S,
        diversion_flow_m3s=DIVERSION_FLOW_M3S,
        delta_q_m3s=DELTA_Q_M3S,
        case_name=CASE_NAME,
        disturbance_mode=DISTURBANCE_MODE,
    )
    prepared = prepare_case(case)
    print(f"Input preparation succeeded: {prepared.runtime_input_dir}")
    if prepared.case_dir is None:
        print("Archive mode: none (the next run will overwrite runtime inputs/outputs)")
    else:
        print(f"Archived case: {prepared.case_dir}")
    print(
        "Initial/perturbed upstream boundary flow: "
        f"{prepared.baseline_gate_flow['JZZ48']:.3f} -> "
        f"{prepared.disturbed_gate_flow['JZZ48']:.3f} m3/s"
    )
    print(
        "Requested/effective deltaQ: "
        f"{prepared.requested_delta_q_m3s:.3f} -> "
        f"{prepared.effective_delta_q_m3s:.3f} m3/s"
    )
    if RUN_MODEL:
        outputs = run_model(prepared)
        print("Hydrodynamic simulation succeeded. Outputs:")
        for path in outputs:
            print(f"  {path}")
    else:
        print("RUN_MODEL=False; model execution was skipped.")


if __name__ == "__main__":
    main()
