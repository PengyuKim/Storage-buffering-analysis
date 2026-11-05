"""
批量调用水动力模型并拟合渠池积分时滞模型参数。

默认处理 JZZ48-JZZ49 至 JZZ59-JZZ60，不处理 JZZ60-JZZ61。

运行方式（PyCharm 直接运行本文件即可）：
    python Util/HydrodynamicParameterFitting.py

常用命令行参数：
    --pool JZZ48-JZZ49       只计算一个渠池，可重复指定
    --dry-run                只生成、检查水动力输入，不运行 EXE
    --timeout 1800           单个水动力算例最长运行秒数

核心模型沿用 ParameterfitnessMethod.py 的积分时滞形式：
    L[k] = L[k-1] + Ts / As * (Q_up[k-t] - Q_down[k] - Q_div[k])

候选输水时滞先按“水动力水位开始变化时间”的误差排序，误差相同
时再按水位拟合 RMSE 排序。As 在旧 As±5000 m2 范围内采用有界
最小二乘解析求解。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import load_workbook


# ======================== 可在 PyCharm 中直接修改 ========================
INPUT_CONDITION_NAME = "input_测试工况2.xlsx"
MODEL_PARAMETER_NAME = "模型参数表_jingshi.xlsx"
SEQUENCE_TEMPLATE_NAME = "序列参数表.xlsx"

# 水动力模型在前一天 12:00 起算；拟合所说的“零点”是当天 0:00，
# 因而它在水动力模型的 elapsed-time 轴上对应 12 h = 43200 s。
ZERO_TIME_SECONDS = 12 * 60 * 60
PULSE_DURATION_MIN = 60                # deltaQ 持续 1 小时
OUTPUT_STEP_MIN = 5                    # dynamic_gate_result 的输出步长
HISTORY_EXTRA_MIN = 20                 # 零点前除 Td 外额外保留的历史长度
LEVEL_THRESHOLD_M = 0.001              # 仅用于识别水动力水位开始变化
AS_HALF_WIDTH_M2 = 5000.0
TD_HALF_WIDTH_MIN = 5
DEFAULT_TIMEOUT_SECONDS = 1800
# ========================================================================


ENCODING = "gb18030"
INPUT_STEP_SECONDS = 60
GATE_IDS = [f"JZZ{number}" for number in range(48, 62)]
INTERNAL_GATE_IDS = [f"JZZ{number}" for number in range(49, 61)]
EXPECTED_OUTPUT_NAMES = (
    "constant_result(COM).csv",
    "dynamic_gate_result(COM).csv",
    "dynamic_Q_result(COM).csv",
    "dynamic_Z_result(COM).csv",
)


@dataclass(frozen=True)
class Pool:
    pool_id: str
    upstream_gate: str
    downstream_gate: str
    intake_ids: tuple[str, ...]
    old_as: float
    old_td_min: int
    delta_q: float


@dataclass(frozen=True)
class CasePaths:
    case_dir: Path
    model_dir: Path
    input_dir: Path
    output_dir: Path


def _project_root() -> Path:
    # 本文件最终位于 PROJECT_ROOT/Util；保留此兼容分支便于临时测试。
    here = Path(__file__).resolve()
    return here.parents[1] if here.parent.name.lower() == "util" else here.parent


def _tokens(line: str) -> list[str]:
    return re.split(r"\s+", line.strip())


def _format_number(value: float) -> str:
    return f"{float(value):.10g}"


def _read_lines(path: Path) -> list[str]:
    return path.read_text(encoding=ENCODING, errors="strict").splitlines()


def _write_lines(path: Path, lines: Iterable[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding=ENCODING)


def _split_names(value: object) -> list[str]:
    if pd.isna(value) or not str(value).strip():
        return []
    return [item.strip() for item in re.split(r"[,，]", str(value)) if item.strip()]


def _parse_pool_id(pool_id: str) -> tuple[str, str]:
    match = re.fullmatch(r"(JZZ\d+)\s*-\s*(JZZ\d+)", str(pool_id).upper())
    if not match:
        raise ValueError(f"渠池编号格式错误：{pool_id!r}")
    return match.group(1), match.group(2)


def _find_column(frame: pd.DataFrame, *keywords: str) -> str:
    for column in frame.columns:
        text = str(column).replace(" ", "")
        if all(keyword in text for keyword in keywords):
            return str(column)
    raise KeyError(f"找不到包含 {keywords} 的列，现有列：{list(frame.columns)}")


def load_conditions(input_path: Path) -> tuple[
    dict[str, float], dict[str, tuple[float, float]], dict[str, float], dict[str, str]
]:
    flow = pd.read_excel(input_path, sheet_name="boundary_IniFlow")
    flow_id = _find_column(flow, "编号")
    flow_value = _find_column(flow, "初始", "流量")
    gate_flows = {
        str(row[flow_id]).strip().upper(): float(row[flow_value])
        for _, row in flow.iterrows()
    }

    level = pd.read_excel(input_path, sheet_name="boundary_IniLevel")
    level_id = _find_column(level, "编号")
    level_up = _find_column(level, "初始", "上游", "水位")
    level_down = _find_column(level, "初始", "下游", "水位")
    gate_levels = {
        str(row[level_id]).strip().upper():
            (float(row[level_up]), float(row[level_down]))
        for _, row in level.iterrows()
    }

    intake = pd.read_excel(input_path, sheet_name="boundary_DelayIntake")
    intake_id_col = _find_column(intake, "分水口", "编号")
    intake_name_col = _find_column(intake, "分水口", "名称")
    intake_value_col = _find_column(intake, "流量")
    intake_flows = {
        str(row[intake_id_col]).strip().upper(): float(row[intake_value_col])
        for _, row in intake.iterrows()
    }
    intake_name_to_id = {
        str(row[intake_name_col]).strip(): str(row[intake_id_col]).strip().upper()
        for _, row in intake.iterrows()
    }

    missing_gates = set(GATE_IDS).difference(gate_flows)
    missing_levels = set(GATE_IDS).difference(gate_levels)
    if missing_gates or missing_levels:
        raise ValueError(
            f"工况文件缺少数据：流量={sorted(missing_gates)}，水位={sorted(missing_levels)}"
        )
    return gate_flows, gate_levels, intake_flows, intake_name_to_id


def load_pools(parameter_path: Path, intake_name_to_id: dict[str, str]) -> list[Pool]:
    frame = pd.read_excel(parameter_path, sheet_name="canal_para")
    id_col = _find_column(frame, "渠段", "编号")
    intake_col = _find_column(frame, "渠段", "分水口")
    as_col = next((str(c) for c in frame.columns if str(c).startswith("As")), None)
    td_col = next((str(c) for c in frame.columns if str(c).startswith("Td")), None)
    delta_col = _find_column(frame, "上游", "默认", "扰动")
    if as_col is None or td_col is None:
        raise KeyError("canal_para 中缺少 As 或 Td 列")

    pools: list[Pool] = []
    for _, row in frame.iterrows():
        pool_id = str(row[id_col]).strip().upper()
        upstream, downstream = _parse_pool_id(pool_id)
        if pool_id == "JZZ60-JZZ61":
            continue
        names = _split_names(row[intake_col])
        unknown = [name for name in names if name not in intake_name_to_id]
        if unknown:
            raise ValueError(f"{pool_id} 的分水口无法在工况文件中匹配：{unknown}")
        pools.append(
            Pool(
                pool_id=pool_id,
                upstream_gate=upstream,
                downstream_gate=downstream,
                intake_ids=tuple(intake_name_to_id[name] for name in names),
                old_as=float(row[as_col]),
                old_td_min=int(round(float(row[td_col]))),
                delta_q=float(row[delta_col]),
            )
        )
    return pools


def validate_steady_balance(
    pools: list[Pool], gate_flows: dict[str, float], intake_flows: dict[str, float]
) -> pd.DataFrame:
    rows = []
    for pool in pools:
        q_div = sum(intake_flows[item] for item in pool.intake_ids)
        residual = gate_flows[pool.upstream_gate] - gate_flows[pool.downstream_gate] - q_div
        rows.append(
            {
                "渠池": pool.pool_id,
                "上游流量": gate_flows[pool.upstream_gate],
                "下游流量": gate_flows[pool.downstream_gate],
                "分水合计": q_div,
                "守恒残差": residual,
            }
        )
    result = pd.DataFrame(rows)
    bad = result[result["守恒残差"].abs() > 1.0e-6]
    if not bad.empty:
        raise ValueError("工况初值不是稳态流量守恒：\n" + bad.to_string(index=False))
    return result


def _copy_model(template_model_dir: Path, case_dir: Path) -> CasePaths:
    model_dir = case_dir / "hydrodynamic"
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(template_model_dir, model_dir, dirs_exist_ok=True)
    input_dir = model_dir / "INPUTFILE"
    output_dir = model_dir / "OUTPUTFILE"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in EXPECTED_OUTPUT_NAMES:
        target = output_dir / name
        if target.exists():
            target.unlink()
    return CasePaths(case_dir, model_dir, input_dir, output_dir)


def _series_row_count(boundary_path: Path) -> int:
    lines = _read_lines(boundary_path)
    if len(lines) <= 10:
        raise ValueError(f"BOUNDARY.txt 格式异常：{boundary_path}")
    return len([line for line in lines[10:] if line.strip()])


def _write_boundary(
    path: Path,
    top_flow: float,
    bottom_level: float,
    pool: Pool,
    row_count: int,
) -> None:
    lines = _read_lines(path)
    if len(lines) < 10 + row_count:
        raise ValueError(f"BOUNDARY.txt 数据行不足：{path}")
    disturbance_row = ZERO_TIME_SECONDS // INPUT_STEP_SECONDS
    pulse_rows = PULSE_DURATION_MIN * 60 // INPUT_STEP_SECONDS
    data: list[str] = []
    for index in range(row_count):
        q = top_flow
        if pool.upstream_gate == "JZZ48" and disturbance_row <= index < disturbance_row + pulse_rows:
            q += pool.delta_q
        data.append(f"{_format_number(q)}\t{_format_number(bottom_level)}")
    _write_lines(path, lines[:10] + data)


def _write_gate_series(
    path: Path, gate_flows: dict[str, float], pool: Pool, row_count: int
) -> None:
    lines = _read_lines(path)
    if not lines:
        raise ValueError(f"闸门输入文件为空：{path}")
    headers = _tokens(lines[0])
    if len(headers) != len(INTERNAL_GATE_IDS):
        raise ValueError("SluiceGate_BY.txt 列数与 JZZ49~JZZ60 不一致")
    disturbance_row = ZERO_TIME_SECONDS // INPUT_STEP_SECONDS
    pulse_rows = PULSE_DURATION_MIN * 60 // INPUT_STEP_SECONDS
    rows = [lines[0]]
    for index in range(row_count):
        values = []
        for gate_id in INTERNAL_GATE_IDS:
            value = gate_flows[gate_id]
            if gate_id == pool.upstream_gate and disturbance_row <= index < disturbance_row + pulse_rows:
                value += pool.delta_q
            values.append(_format_number(value))
        rows.append("\t".join(values))
    _write_lines(path, rows)


def _extract_intake_id(header: str, known_ids: set[str]) -> str:
    candidates = re.findall(r"[FT]\d+", header.upper())
    for candidate in candidates:
        if candidate in known_ids:
            return candidate
    raise ValueError(f"无法从水动力分水口表头识别编号：{header!r}")


def _write_intake_series(
    path: Path, intake_flows: dict[str, float], row_count: int
) -> list[str]:
    lines = _read_lines(path)
    if not lines:
        raise ValueError(f"分水口输入文件为空：{path}")
    headers = lines[0].split("\t")
    intake_ids = [_extract_intake_id(header, set(intake_flows)) for header in headers]
    if len(set(intake_ids)) != len(intake_ids):
        raise ValueError("SideOutFlow_BY.txt 中出现重复的分水口编号")
    missing = set(intake_flows).difference(intake_ids)
    if missing:
        raise ValueError(f"SideOutFlow_BY.txt 缺少分水口：{sorted(missing)}")
    base_row = "\t".join(_format_number(intake_flows[item]) for item in intake_ids)
    _write_lines(path, [lines[0]] + [base_row] * row_count)
    return intake_ids


def _write_initial_status(
    path: Path,
    gate_flows: dict[str, float],
    gate_levels: dict[str, tuple[float, float]],
) -> None:
    lines = _read_lines(path)
    if len(lines) < 17:
        raise ValueError(f"INITIAL_STATUS.txt 格式异常：{path}")

    first = _tokens(lines[1])
    if len(first) < 2:
        raise ValueError("INITIAL_STATUS.txt 第 2 行格式异常")
    first[0] = _format_number(gate_flows["JZZ48"])
    # JZZ61 上游水位是本模型末端的水位边界。
    first[1] = _format_number(gate_levels["JZZ61"][0])
    lines[1] = "\t".join(first)

    for offset, gate_id in enumerate(INTERNAL_GATE_IDS):
        row_index = 3 + offset
        values = _tokens(lines[row_index])
        if len(values) < 3:
            raise ValueError(f"INITIAL_STATUS.txt 第 {row_index + 1} 行格式异常")
        values[0] = "1"
        values[1] = _format_number(gate_levels[gate_id][0])
        values[2] = _format_number(gate_levels[gate_id][1])
        lines[row_index] = "\t".join(values)

    lines[16] = _format_number(gate_levels["JZZ48"][0])
    _write_lines(path, lines)


def prepare_case_inputs(
    pool: Pool,
    template_model_dir: Path,
    work_root: Path,
    gate_flows: dict[str, float],
    gate_levels: dict[str, tuple[float, float]],
    intake_flows: dict[str, float],
) -> CasePaths:
    paths = _copy_model(template_model_dir, work_root / pool.pool_id)
    row_count = _series_row_count(paths.input_dir / "BOUNDARY.txt")
    required_rows = (
        ZERO_TIME_SECONDS // INPUT_STEP_SECONDS
        + PULSE_DURATION_MIN * 60 // INPUT_STEP_SECONDS
        + 1
    )
    if row_count < required_rows:
        raise ValueError(f"水动力输入时长不足以容纳零点和 1 小时扰动：{row_count} 行")

    _write_boundary(
        paths.input_dir / "BOUNDARY.txt",
        gate_flows["JZZ48"],
        gate_levels["JZZ61"][0],
        pool,
        row_count,
    )
    _write_gate_series(paths.input_dir / "SluiceGate_BY.txt", gate_flows, pool, row_count)
    _write_intake_series(paths.input_dir / "SideOutFlow_BY.txt", intake_flows, row_count)
    _write_initial_status(paths.input_dir / "INITIAL_STATUS.txt", gate_flows, gate_levels)

    config = {
        "pool_id": pool.pool_id,
        "zero_time_seconds": ZERO_TIME_SECONDS,
        "pulse_duration_min": PULSE_DURATION_MIN,
        "delta_q_m3s": pool.delta_q,
        "old_As_m2": pool.old_as,
        "old_Td_min": pool.old_td_min,
        "upstream_initial_flow_m3s": gate_flows[pool.upstream_gate],
        "downstream_initial_flow_m3s": gate_flows[pool.downstream_gate],
        "diversion_initial_total_m3s": sum(intake_flows[item] for item in pool.intake_ids),
        "bottom_boundary_level_m": gate_levels["JZZ61"][0],
    }
    (paths.case_dir / "case_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return paths


def _output_complete(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        frame = pd.read_csv(path, encoding=ENCODING, header=[0, 1])
        seconds = pd.to_numeric(frame.iloc[:, 0], errors="coerce").dropna()
        return not seconds.empty and float(seconds.iloc[-1]) >= 129_600 - 1
    except (OSError, UnicodeError, pd.errors.ParserError):
        return False


def run_hydrodynamic(paths: CasePaths, timeout_seconds: int) -> Path:
    exe = paths.model_dir / "Hydrodynamic_model.exe"
    result_path = paths.output_dir / "dynamic_gate_result(COM).csv"
    if not exe.is_file():
        raise FileNotFoundError(f"找不到水动力程序：{exe}")

    log_path = paths.case_dir / "hydrodynamic.log"
    with log_path.open("wb") as log_file:
        process = subprocess.Popen(
            [str(exe)],
            cwd=paths.model_dir,
            stdin=subprocess.PIPE,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        if process.stdin is not None:
            try:
                process.stdin.write(b"\n")
                process.stdin.flush()
            except BrokenPipeError:
                pass
            finally:
                process.stdin.close()
                process.stdin = None

        deadline = time.monotonic() + timeout_seconds
        last_snapshot: tuple[int, int] | None = None
        stable_count = 0
        try:
            while time.monotonic() < deadline:
                if result_path.is_file():
                    stat = result_path.stat()
                    snapshot = (stat.st_size, stat.st_mtime_ns)
                    stable_count = stable_count + 1 if snapshot == last_snapshot else 0
                    last_snapshot = snapshot
                    if stable_count >= 3 and _output_complete(result_path):
                        break
                if process.poll() is not None:
                    if _output_complete(result_path):
                        break
                    raise RuntimeError(f"水动力程序提前退出，返回码 {process.returncode}，见 {log_path}")
                time.sleep(1)
            else:
                raise TimeoutError(f"水动力算例超过 {timeout_seconds} 秒：{pool_id_from_path(paths)}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)

    if not _output_complete(result_path):
        raise RuntimeError(f"水动力结果不完整：{result_path}")
    return result_path


def pool_id_from_path(paths: CasePaths) -> str:
    return paths.case_dir.name


def read_gate_output(path: Path, pool: Pool) -> pd.DataFrame:
    raw = pd.read_csv(path, encoding=ENCODING, header=[0, 1])
    if raw.shape[1] < 41:
        raise ValueError(f"dynamic_gate_result 列数异常：{raw.shape[1]}")
    seconds = pd.to_numeric(raw.iloc[:, 0], errors="coerce")

    def q_index(gate_id: str) -> int:
        number = int(gate_id.replace("JZZ", ""))
        if number == 48:
            return 1
        if 49 <= number <= 60:
            return 3 + 3 * (number - 49)
        if number == 61:
            return 39
        raise ValueError(gate_id)

    down_number = int(pool.downstream_gate.replace("JZZ", ""))
    level_index = 4 + 3 * (down_number - 49)
    frame = pd.DataFrame(
        {
            "seconds": seconds,
            "Q": pd.to_numeric(raw.iloc[:, q_index(pool.upstream_gate)], errors="coerce"),
            "Qout": pd.to_numeric(raw.iloc[:, q_index(pool.downstream_gate)], errors="coerce"),
            "L": pd.to_numeric(raw.iloc[:, level_index], errors="coerce"),
        }
    ).dropna().reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"dynamic_gate_result 没有可用数值：{path}")
    if not np.allclose(np.diff(frame["seconds"]), OUTPUT_STEP_MIN * 60, atol=1.0e-6):
        raise ValueError("dynamic_gate_result 不是规则的 5 分钟序列")
    return frame


def select_response_window(frame: pd.DataFrame, old_td_min: int) -> tuple[pd.DataFrame, dict[str, object]]:
    seconds = frame["seconds"].to_numpy(dtype=float)
    level = frame["L"].to_numpy(dtype=float)
    zero_matches = np.flatnonzero(np.isclose(seconds, ZERO_TIME_SECONDS, atol=1.0e-6))
    if len(zero_matches) != 1:
        raise ValueError(f"结果中找不到唯一零点 {ZERO_TIME_SECONDS}s")
    zero_index = int(zero_matches[0])

    baseline_begin = max(0, zero_index - 30 // OUTPUT_STEP_MIN)
    baseline_level = float(np.median(level[baseline_begin:zero_index]))
    post_deviation = np.abs(level[zero_index:] - baseline_level)
    onset_candidates = np.flatnonzero(post_deviation >= LEVEL_THRESHOLD_M)
    onset_index = zero_index + int(onset_candidates[0]) if len(onset_candidates) else None

    # 用户指定：序列终点直接使用水动力模拟的最后一个输出时刻，
    # 不再根据水位连续变化阈值提前结束。
    end_index = len(frame) - 1

    history_min = old_td_min + HISTORY_EXTRA_MIN
    start_seconds = ZERO_TIME_SECONDS - history_min * 60
    start_index = int(np.searchsorted(seconds, start_seconds, side="left"))
    if start_index >= zero_index:
        raise ValueError("零点前历史序列不足")
    selected = frame.iloc[start_index:end_index + 1].copy().reset_index(drop=True)
    selected["relative_min"] = (selected["seconds"] - ZERO_TIME_SECONDS) / 60.0

    metadata: dict[str, object] = {
        "baseline_level_m": baseline_level,
        "observed_onset_min": (
            None if onset_index is None else (seconds[onset_index] - ZERO_TIME_SECONDS) / 60.0
        ),
        "end_rule": "水动力模拟末时刻",
        "window_start_min": (seconds[start_index] - ZERO_TIME_SECONDS) / 60.0,
        "window_end_min": (seconds[end_index] - ZERO_TIME_SECONDS) / 60.0,
    }
    return selected, metadata


def candidate_delays(old_td_min: int) -> list[int]:
    values = {
        max(OUTPUT_STEP_MIN, old_td_min - TD_HALF_WIDTH_MIN),
        old_td_min,
        old_td_min + TD_HALF_WIDTH_MIN,
    }
    rounded = {int(round(value / OUTPUT_STEP_MIN) * OUTPUT_STEP_MIN) for value in values}
    return sorted(value for value in rounded if value > 0)


def fit_integral_delay(
    selected: pd.DataFrame,
    q_diversion: float,
    old_as: float,
    old_td_min: int,
    observed_onset_min: float | None,
) -> tuple[dict[str, object], list[dict[str, object]], np.ndarray]:
    q = selected["Q"].to_numpy(dtype=float)
    qout_total = selected["Qout"].to_numpy(dtype=float) + q_diversion
    level = selected["L"].to_numpy(dtype=float)
    relative = selected["relative_min"].to_numpy(dtype=float)
    zero_positions = np.flatnonzero(np.isclose(relative, 0.0, atol=1.0e-9))
    if len(zero_positions) != 1 or int(zero_positions[0]) == 0:
        raise ValueError("拟合序列缺少零点或零点前初值")
    fit_start = int(zero_positions[0])
    # 用户指定：ID 模型的起点水位必须与截取序列的水动力起点完全一致。
    initial_level = float(level[0])

    as_low = max(1.0, old_as - AS_HALF_WIDTH_M2)
    as_high = old_as + AS_HALF_WIDTH_M2
    beta_low = 1.0 / as_high
    beta_high = 1.0 / as_low
    candidates: list[dict[str, object]] = []
    predictions: dict[int, np.ndarray] = {}

    for delay_min in candidate_delays(old_td_min):
        delay_steps = delay_min // OUTPUT_STEP_MIN
        if fit_start - delay_steps < 0:
            raise ValueError(f"{delay_min} min 时滞所需的前置流量数据不足")
        imbalance = np.array(
            [q[index - delay_steps] - qout_total[index] for index in range(fit_start, len(q))],
            dtype=float,
        )
        x = np.cumsum(OUTPUT_STEP_MIN * imbalance)
        y = level[fit_start:] - initial_level
        denominator = float(np.dot(x, x))
        beta = beta_low if denominator <= 1.0e-20 else float(np.dot(x, y) / denominator)
        beta = float(np.clip(beta, beta_low, beta_high))
        fitted_as = 1.0 / beta
        predicted_post = initial_level + beta * x
        predicted = np.full_like(level, initial_level)
        # 零点前水动力输入是严格恒定的稳态工况，因此 ID 模型在这段
        # 时间的预测等于截取序列第一个水动力水位；从零点开始接积分预测。
        # 这样 ID 与水动力的起点严格相同，也不会让图的开头缺一段。
        predicted[fit_start:] = predicted_post
        residual = level[fit_start:] - predicted_post
        sse = float(np.dot(residual, residual))
        rmse = float(math.sqrt(sse / len(residual)))
        onset_error = (
            float("inf") if observed_onset_min is None
            else abs(float(delay_min) - float(observed_onset_min))
        )
        candidate = {
            "Td_min": delay_min,
            "Td_steps": delay_steps,
            "As_m2": fitted_as,
            "SSE": sse,
            "RMSE_m": rmse,
            "onset_error_min": onset_error,
            "As_lower_m2": as_low,
            "As_upper_m2": as_high,
        }
        candidates.append(candidate)
        predictions[delay_min] = predicted

    best = min(candidates, key=lambda item: (float(item["onset_error_min"]), float(item["RMSE_m"])))
    return best, candidates, predictions[int(best["Td_min"])]


def save_fitting_figure(
    output_root: Path,
    selected: pd.DataFrame,
    pool: Pool,
    best: dict[str, object],
    predicted: np.ndarray,
) -> Path:
    """保存最终选中参数的水动力/积分时滞水位对比图。"""
    figure_dir = output_root / "拟合结果图"
    figure_dir.mkdir(parents=True, exist_ok=True)
    base_path = figure_dir / f"{pool.pool_id}_拟合结果"

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )

    time_min = selected["relative_min"].to_numpy(dtype=float)
    level = selected["L"].to_numpy(dtype=float)
    if len(predicted) != len(level):
        raise ValueError("拟合水位与水动力水位长度不一致，无法绘图")

    # 7.2 in 约为 183 mm，适合常见双栏宽度。
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    ax.plot(
        time_min,
        level,
        color="#2F4858",
        linewidth=1.7,
        label="水动力模拟水位",
        zorder=3,
    )
    ax.plot(
        time_min,
        predicted,
        color="#E07A5F",
        linewidth=1.5,
        linestyle="--",
        label="积分时滞模型拟合水位",
        zorder=4,
    )
    ax.axvline(0.0, color="#6C757D", linewidth=0.9, linestyle=":", label="0:00 扰动开始")
    ax.axvline(
        float(PULSE_DURATION_MIN),
        color="#9AA0A6",
        linewidth=0.9,
        linestyle=":",
        label="扰动恢复",
    )
    ax.set_xlabel("相对 0:00 时间（min）")
    ax.set_ylabel("下游闸前水位（m）")
    ax.set_title(f"{pool.pool_id} 最终参数拟合结果")
    ax.grid(True, color="#D9DEE3", linewidth=0.6, alpha=0.7)
    ax.margins(x=0.01)
    ax.text(
        0.985,
        0.975,
        (
            f"As = {float(best['As_m2']):.3f} m²\n"
            f"Td = {int(best['Td_min'])} min\n"
            f"RMSE = {float(best['RMSE_m']):.6f} m"
        ),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#C7CDD1", "alpha": 0.92},
    )
    ax.legend(loc="best", ncol=2)

    png_path = base_path.with_suffix(".png")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path


def save_combined_fitting_figure(
    output_root: Path,
    plot_records: list[tuple[Pool, pd.DataFrame, dict[str, object], np.ndarray]],
) -> Path:
    """将全部渠池最终拟合结果保存为一个 3×4 PNG 总图。"""
    if not plot_records:
        raise ValueError("没有可用于总图的拟合结果")
    figure_dir = output_root / "拟合结果图"
    figure_dir.mkdir(parents=True, exist_ok=True)
    output_path = figure_dir / "全部渠池_拟合结果总图.png"

    columns = 4
    rows = int(math.ceil(len(plot_records) / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(18, 3.5 * rows + 0.8),
        sharex=True,
        constrained_layout=True,
    )
    axes_array = np.atleast_1d(axes).ravel()
    legend_handles = None
    for index, (pool, selected, best, predicted) in enumerate(plot_records):
        ax = axes_array[index]
        time_min = selected["relative_min"].to_numpy(dtype=float)
        level = selected["L"].to_numpy(dtype=float)
        hydro_line, = ax.plot(
            time_min,
            level,
            color="#2F4858",
            linewidth=1.15,
            label="水动力模拟水位",
        )
        id_line, = ax.plot(
            time_min,
            predicted,
            color="#E07A5F",
            linewidth=1.1,
            linestyle="--",
            label="积分时滞模型拟合水位",
        )
        ax.axvline(0.0, color="#6C757D", linewidth=0.7, linestyle=":")
        ax.axvline(float(PULSE_DURATION_MIN), color="#9AA0A6", linewidth=0.7, linestyle=":")
        ax.set_title(pool.pool_id, fontsize=10, fontweight="bold")
        ax.grid(True, color="#D9DEE3", linewidth=0.45, alpha=0.65)
        ax.margins(x=0.01)
        ax.tick_params(labelsize=8)
        ax.text(
            0.98,
            0.96,
            (
                f"As={float(best['As_m2']):.1f} m²\n"
                f"Td={int(best['Td_min'])} min\n"
                f"RMSE={float(best['RMSE_m']):.4f} m"
            ),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#D4D8DB", "alpha": 0.9},
        )
        if index % columns == 0:
            ax.set_ylabel("下游闸前水位（m）", fontsize=9)
        if index >= (rows - 1) * columns:
            ax.set_xlabel("相对 0:00 时间（min）", fontsize=9)
        if legend_handles is None:
            legend_handles = [hydro_line, id_line]

    for index in range(len(plot_records), len(axes_array)):
        axes_array[index].set_visible(False)

    fig.suptitle("全部渠池积分时滞模型最终拟合结果", fontsize=16, fontweight="bold")
    if legend_handles is not None:
        fig.legend(
            legend_handles,
            ["水动力模拟水位", "积分时滞模型拟合水位"],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.975),
            ncol=2,
            fontsize=10,
            frameon=False,
        )
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def remove_legacy_figure_formats(output_root: Path) -> list[Path]:
    """删除拟合结果图目录中旧的 SVG/PDF，只保留 PNG。"""
    figure_dir = output_root / "拟合结果图"
    if not figure_dir.is_dir():
        return []
    removed: list[Path] = []
    for pattern in ("*.svg", "*.pdf"):
        for path in figure_dir.glob(pattern):
            path.unlink()
            removed.append(path)
    return removed


def write_sequence_workbook(
    template_path: Path,
    output_path: Path,
    selected: pd.DataFrame,
    pool: Pool,
    q_diversion: float,
    best: dict[str, object],
    predicted: np.ndarray,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(template_path, output_path)
    workbook = load_workbook(output_path)

    parameter = workbook["参数"]
    if parameter.max_row > 1:
        parameter.delete_rows(2, parameter.max_row - 1)
    parameter.cell(2, 1, OUTPUT_STEP_MIN)
    parameter.cell(2, 2, f"{max(1.0, pool.old_as-AS_HALF_WIDTH_M2):.6f},{pool.old_as+AS_HALF_WIDTH_M2:.6f}")
    # 与旧 ParaFittingTest.py 一致：tbounds 保存为 5 分钟采样步数，不是分钟数。
    parameter.cell(2, 3, ",".join(str(value // OUTPUT_STEP_MIN) for value in candidate_delays(pool.old_td_min)))

    series = workbook["序列值"]
    if series.max_row > 1:
        series.delete_rows(2, series.max_row - 1)
    headers = ["T", "Q", "Qout", "L", "L_fit"]
    for column, header in enumerate(headers, start=1):
        series.cell(1, column, header)
    for row_number, (_, row) in enumerate(selected.iterrows(), start=2):
        values = [
            float(row["relative_min"]),
            float(row["Q"]),
            float(row["Qout"]),
            float(row["L"]),
            None if np.isnan(predicted[row_number - 2]) else float(predicted[row_number - 2]),
        ]
        for column, value in enumerate(values, start=1):
            series.cell(row_number, column, value)

    prepared = workbook["待处理数据"]
    if prepared.max_row > 1:
        prepared.delete_rows(2, prepared.max_row - 1)
    prepared.cell(1, 1, "T(min)")
    prepared.cell(1, 2, "渠池分水流量合计(m3/s)")
    first_min = int(round(float(selected["relative_min"].iloc[0])))
    last_min = int(round(float(selected["relative_min"].iloc[-1])))
    for row_number, minute in enumerate(range(first_min, last_min + 1), start=2):
        prepared.cell(row_number, 1, minute)
        prepared.cell(row_number, 2, q_diversion)

    if "拟合结果" in workbook.sheetnames:
        del workbook["拟合结果"]
    result = workbook.create_sheet("拟合结果")
    result.append(["渠池", "拟合As(m2)", "拟合Td(min)", "RMSE(m)", "水位起变误差(min)"])
    result.append([
        pool.pool_id,
        float(best["As_m2"]),
        int(best["Td_min"]),
        float(best["RMSE_m"]),
        None if math.isinf(float(best["onset_error_min"])) else float(best["onset_error_min"]),
    ])
    workbook.save(output_path)


def _merge_by_pool(path: Path, new_rows: pd.DataFrame) -> pd.DataFrame:
    if path.is_file():
        old = pd.read_csv(path, encoding="utf-8-sig")
        key = "渠池" if "渠池" in old.columns else "pool_id"
        new_key = "渠池" if "渠池" in new_rows.columns else "pool_id"
        old = old[~old[key].astype(str).isin(new_rows[new_key].astype(str))]
        # 全部旧渠池均被本次结果替换时，直接采用新表结构，避免保留
        # 已废弃的“恢复稳定时间”等空列。
        merged = new_rows.copy() if old.empty else pd.concat([old, new_rows], ignore_index=True)
    else:
        merged = new_rows.copy()
    return merged


def save_results(
    output_root: Path,
    parameter_path: Path,
    selected_rows: list[dict[str, object]],
    candidate_rows: list[dict[str, object]],
) -> None:
    if not selected_rows:
        return
    output_root.mkdir(parents=True, exist_ok=True)
    selected_path = output_root / "输水优化参数拟合结果.csv"
    candidates_path = output_root / "输水优化参数拟合候选结果.csv"
    selected = _merge_by_pool(selected_path, pd.DataFrame(selected_rows))
    candidates = _merge_by_pool(candidates_path, pd.DataFrame(candidate_rows))
    selected.to_csv(selected_path, index=False, encoding="utf-8-sig")
    candidates.to_csv(candidates_path, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(output_root / "输水优化参数拟合结果.xlsx", engine="openpyxl") as writer:
        selected.to_excel(writer, sheet_name="最优参数", index=False)
        candidates.to_excel(writer, sheet_name="候选参数", index=False)

    # 另存一份更新后的模型参数表，原始模型参数表不覆盖。
    result_model_path = output_root / "模型参数表_水动力拟合结果.xlsx"
    shutil.copy2(parameter_path, result_model_path)
    workbook = load_workbook(result_model_path)
    sheet = workbook["canal_para"]
    headers = {str(cell.value): cell.column for cell in sheet[1]}
    id_col = next(col for name, col in headers.items() if "渠段" in name and "编号" in name)
    as_col = next(col for name, col in headers.items() if name.startswith("As"))
    td_col = next(col for name, col in headers.items() if name.startswith("Td"))
    selected_map = {str(row["渠池"]): row for _, row in selected.iterrows()}
    for row_index in range(2, sheet.max_row + 1):
        pool_id = str(sheet.cell(row_index, id_col).value).strip().upper()
        if pool_id in selected_map and str(selected_map[pool_id].get("状态", "成功")) == "成功":
            sheet.cell(row_index, as_col, float(selected_map[pool_id]["拟合As(m2)"]))
            sheet.cell(row_index, td_col, int(selected_map[pool_id]["拟合Td(min)"]))
    workbook.save(result_model_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="调用水动力模型并批量拟合积分时滞参数")
    parser.add_argument("--pool", action="append", help="只处理指定渠池，可重复提供")
    parser.add_argument("--dry-run", action="store_true", help="只准备和校验输入，不运行水动力模型")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--fail-fast", action="store_true", help="一个算例失败后立即停止")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = _project_root()
    parafitting_dir = root / "data" / "parafitting"
    input_path = parafitting_dir / INPUT_CONDITION_NAME
    parameter_path = parafitting_dir / MODEL_PARAMETER_NAME
    sequence_template = root / "data" / SEQUENCE_TEMPLATE_NAME
    hydro_template = root / "data" / "hydrodynamic"
    work_root = parafitting_dir / "水动力参数拟合算例"

    for required in (input_path, parameter_path, sequence_template, hydro_template / "Hydrodynamic_model.exe"):
        if not required.exists():
            raise FileNotFoundError(f"缺少必要文件：{required}")

    gate_flows, gate_levels, intake_flows, intake_name_to_id = load_conditions(input_path)
    pools = load_pools(parameter_path, intake_name_to_id)
    balance = validate_steady_balance(pools, gate_flows, intake_flows)
    parafitting_dir.mkdir(parents=True, exist_ok=True)
    balance.to_csv(parafitting_dir / "拟合工况稳态流量校核.csv", index=False, encoding="utf-8-sig")

    if args.pool:
        requested = {item.strip().upper() for value in args.pool for item in value.split(",")}
        known = {pool.pool_id for pool in pools}
        unknown = requested.difference(known)
        if unknown:
            raise ValueError(f"未知或不在拟合范围内的渠池：{sorted(unknown)}")
        pools = [pool for pool in pools if pool.pool_id in requested]

    print(f"工况稳态流量校核通过，共准备处理 {len(pools)} 个渠池。")
    selected_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    plot_records: list[tuple[Pool, pd.DataFrame, dict[str, object], np.ndarray]] = []
    if not args.dry_run:
        removed = remove_legacy_figure_formats(parafitting_dir)
        if removed:
            print(f"已删除旧 SVG/PDF 图片 {len(removed)} 个，仅保留 PNG。")

    for number, pool in enumerate(pools, start=1):
        print(f"[{number}/{len(pools)}] {pool.pool_id}：准备输入（deltaQ={pool.delta_q:g} m3/s）")
        try:
            paths = prepare_case_inputs(
                pool, hydro_template, work_root, gate_flows, gate_levels, intake_flows
            )
            if args.dry_run:
                print(f"  输入校验完成：{paths.input_dir}")
                continue

            print("  正在运行水动力模型……")
            output_csv = run_hydrodynamic(paths, args.timeout)
            frame = read_gate_output(output_csv, pool)
            selected, metadata = select_response_window(frame, pool.old_td_min)
            q_diversion = sum(intake_flows[item] for item in pool.intake_ids)
            best, candidates, predicted = fit_integral_delay(
                selected,
                q_diversion,
                pool.old_as,
                pool.old_td_min,
                metadata["observed_onset_min"],
            )
            workbook_path = paths.case_dir / f"序列参数表_{pool.pool_id}.xlsx"
            write_sequence_workbook(
                sequence_template, workbook_path, selected, pool, q_diversion, best, predicted
            )
            figure_png = save_fitting_figure(
                parafitting_dir, selected, pool, best, predicted
            )
            plot_records.append((pool, selected.copy(), dict(best), predicted.copy()))
            selected.to_csv(paths.case_dir / "拟合序列.csv", index=False, encoding="utf-8-sig")

            common = {
                "渠池": pool.pool_id,
                "原As(m2)": pool.old_as,
                "原Td(min)": pool.old_td_min,
                "deltaQ(m3/s)": pool.delta_q,
                "分水合计(m3/s)": q_diversion,
                "水动力起变时间(min)": metadata["observed_onset_min"],
                "序列终点规则": metadata["end_rule"],
                "序列开始时间(min)": metadata["window_start_min"],
                "序列终点时间(min)": metadata["window_end_min"],
                "状态": "成功",
            }
            selected_rows.append(
                {
                    **common,
                    "拟合As(m2)": best["As_m2"],
                    "拟合Td(min)": best["Td_min"],
                    "RMSE(m)": best["RMSE_m"],
                    "水位起变误差(min)": (
                        None if math.isinf(float(best["onset_error_min"])) else best["onset_error_min"]
                    ),
                    "序列工作簿": str(workbook_path),
                    "拟合结果图(PNG)": str(figure_png),
                }
            )
            for candidate in candidates:
                candidate_rows.append({"渠池": pool.pool_id, **candidate})
            save_results(parafitting_dir, parameter_path, selected_rows, candidate_rows)
            print(
                f"  完成：As={float(best['As_m2']):.3f} m2，"
                f"Td={int(best['Td_min'])} min，RMSE={float(best['RMSE_m']):.6f} m"
            )
        except Exception as error:  # 批量运行时记录失败，继续其余渠池
            message = f"{type(error).__name__}: {error}"
            failures.append({"渠池": pool.pool_id, "错误": message})
            print(f"  失败：{message}", file=sys.stderr)
            if args.fail_fast:
                raise

    if not args.dry_run and len(plot_records) == 12 and len(pools) == 12:
        combined_figure = save_combined_fitting_figure(parafitting_dir, plot_records)
        for row in selected_rows:
            row["拟合总图(PNG)"] = str(combined_figure)
        save_results(parafitting_dir, parameter_path, selected_rows, candidate_rows)
        print(f"总图已保存：{combined_figure}")

    if failures:
        pd.DataFrame(failures).to_csv(
            parafitting_dir / "输水优化参数拟合失败记录.csv",
            index=False,
            encoding="utf-8-sig",
        )
    if args.dry_run:
        print("Dry-run 完成：所有选定算例的输入已生成并校验，未运行 EXE。")
    else:
        print(f"批量拟合结束：成功 {len(selected_rows)} 个，失败 {len(failures)} 个。")
        print(f"结果目录：{parafitting_dir}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
