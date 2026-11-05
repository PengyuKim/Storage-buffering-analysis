"""
基于积分时滞（Integrator-Delay, ID）模型的闸前水位自适应滤波。

直接在 PyCharm 中运行本文件即可。默认文件位置均相对于项目根目录：

    data/Filter/dynamic_gate_result(COM).csv
    data/Filter/input_测试工况3.xlsx
    data/Filter/结果分析.xlsx
    data/ADMM_C1/模型参数表_jingshi.xlsx

数据优先级：边界/分水/延迟初值读取 input，闸门计划流量和 ID 模型
计划水位读取结果分析；CSV 流量仅写入诊断表用于检查插值误差，不参与
稳定判断。ID 模型用于判断流量扰动是否已经传递完毕；滤波预测采用上一时刻
滤后水位。流量达到稳态后将水位锁定为常数，以消除水动力结果中残留的水波；
该渠池再次发生流量变化时自动解除锁定并恢复动态跟踪。CSV 在
上一天 12:00 启动，而 input/结果分析从次日
00:00 启动；程序把参考序列第 0 点对齐到 CSV 中首次出现的 00:00，只从
该行开始滤波。00:00 以前没有对应参考流量，所有单元格均保持原样。程序
不覆盖原始 CSV，只替换有效对齐区间的 JZZ49~JZZ61 闸前水位。
JZZ48 是上边界水位，没有对应的上游渠段 ID 模型，因此保持原值。
同时输出逐渠段诊断 CSV，便于检查模型稳定判据和滤波强度。
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_CSV = PROJECT_ROOT / "data" / "Filter" / "dynamic_gate_result(COM).csv"
DEFAULT_MODEL = PROJECT_ROOT / "data" / "ADMM_C1" / "模型参数表_jingshi.xlsx"
DEFAULT_INPUT = PROJECT_ROOT / "data" / "Filter" / "input_测试工况3.xlsx"
DEFAULT_RESULT_ANALYSIS = PROJECT_ROOT / "data" / "Filter" / "结果分析.xlsx"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "Filter" / "dynamic_gate_result(COM)_filtered_steady.csv"
)
DEFAULT_DIAGNOSTICS = (
    PROJECT_ROOT
    / "data"
    / "Filter"
    / "dynamic_gate_result(COM)_filter_diagnostics_steady.csv"
)


@dataclass(frozen=True)
class ReachParameter:
    reach_id: str
    upstream_gate: str
    downstream_gate: str
    as_value: float
    delay_minutes: float
    intake_names: Tuple[str, ...]


@dataclass
class ReachFilterResult:
    parameter: ReachParameter
    q_in_planned_delayed: np.ndarray
    q_out_planned: np.ndarray
    q_diversion_input: np.ndarray
    q_in_csv: np.ndarray
    q_out_csv: np.ndarray
    model_balance: np.ndarray
    id_level_step: np.ndarray
    id_window_drift: np.ndarray
    planned_level: np.ndarray
    flow_change_equivalent_m: np.ndarray
    stable: np.ndarray
    raw_level: np.ndarray
    observation_level: np.ndarray
    filtered_level: np.ndarray
    gain: np.ndarray
    innovation: np.ndarray
    reanchor_active: np.ndarray
    reanchor_direction: np.ndarray


def _detect_csv_encoding(path: Path) -> str:
    """优先兼容当前数据文件使用的 GB18030，也兼容 UTF-8 CSV。"""
    sample = path.read_bytes()[:65536]
    for encoding in ("utf-8-sig", "gb18030", "utf-8"):
        try:
            sample.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    raise UnicodeError("CSV 既不是 UTF-8，也无法按 GB18030 解码: {}".format(path))


def _read_csv_rows(path: Path) -> Tuple[List[List[str]], str]:
    encoding = _detect_csv_encoding(path)
    with path.open("r", encoding=encoding, newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 3:
        raise ValueError("CSV 至少需要两行表头和一行数据: {}".format(path))
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("CSV 存在列数不一致的行，无法安全回写。")
    return rows, encoding


def _parse_datetime(value: str) -> datetime:
    formats = (
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
    )
    for fmt in formats:
        try:
            return datetime.strptime(value.strip(), fmt)
        except ValueError:
            pass
    raise ValueError("无法识别时间: {!r}".format(value))


def _sample_minutes(data_rows: Sequence[Sequence[str]]) -> float:
    # 不使用 CSV 的“时间(s)”列；该列超过 100000 后存在有效数字截断。
    times = [_parse_datetime(row[0]) for row in data_rows]
    differences = np.array(
        [(right - left).total_seconds() / 60.0 for left, right in zip(times[:-1], times[1:])],
        dtype=float,
    )
    if len(differences) == 0 or np.any(differences <= 0):
        raise ValueError("时间列必须严格递增。")
    step = float(np.median(differences))
    if not np.allclose(differences, step, atol=1e-9, rtol=0.0):
        raise ValueError("时间步长不固定，不能直接应用离散积分时滞模型。")
    return step


def _find_filter_start_index(
    data_rows: Sequence[Sequence[str]], start_clock: str
) -> int:
    try:
        target_clock = datetime.strptime(start_clock, "%H:%M").time()
    except ValueError as exc:
        raise ValueError("filter_start 必须使用 HH:MM 格式。") from exc
    times = [_parse_datetime(row[0]) for row in data_rows]
    if times[0].time() == target_clock:
        return 0
    for index, value in enumerate(times[1:], start=1):
        if value.time() == target_clock:
            return index
    raise ValueError("CSV 中找不到滤波起点 {}。".format(start_clock))


def _to_float_column(data_rows: Sequence[Sequence[str]], column: int) -> np.ndarray:
    try:
        return np.array([float(row[column]) for row in data_rows], dtype=float)
    except (ValueError, IndexError) as exc:
        raise ValueError("第 {} 列含有非数值或缺失值。".format(column + 1)) from exc


def _gate_id(text: str) -> Optional[str]:
    match = re.search(r"JZZ\d+", text or "")
    return match.group(0) if match else None


def _find_signal_columns(
    header_group: Sequence[str],
    header_signal: Sequence[str],
    reaches: Sequence[ReachParameter],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    q_columns: Dict[str, int] = {}
    zup_columns: Dict[str, int] = {}
    for column, (group, signal) in enumerate(zip(header_group, header_signal)):
        gate = _gate_id(group)
        if gate and signal.strip() == "Q":
            q_columns[gate] = column
        elif gate and signal.strip() == "Zup":
            zup_columns[gate] = column

    first_gate = reaches[0].upstream_gate
    last_gate = reaches[-1].downstream_gate
    coded_q_columns = sorted(q_columns.values())
    if not coded_q_columns:
        raise ValueError("未在 CSV 两行表头中识别到 JZZxx-Q 列。")

    if first_gate not in q_columns:
        candidates = [
            column
            for column, signal in enumerate(header_signal)
            if "Q" in signal and column < coded_q_columns[0]
        ]
        if not candidates:
            raise ValueError("未识别到上边界流量列（{}）。".format(first_gate))
        q_columns[first_gate] = candidates[-1]

    if last_gate not in q_columns:
        candidates = [
            column
            for column, signal in enumerate(header_signal)
            if "Q" in signal and column > coded_q_columns[-1]
        ]
        if not candidates:
            raise ValueError("未识别到下边界流量列（{}）。".format(last_gate))
        q_columns[last_gate] = candidates[0]

    if last_gate not in zup_columns:
        last_known_level = max(zup_columns.values()) if zup_columns else -1
        candidates = [
            column
            for column, signal in enumerate(header_signal)
            if "Z" in signal and column > last_known_level
        ]
        if not candidates:
            raise ValueError("未识别到下边界水位列（{} 闸前）。".format(last_gate))
        zup_columns[last_gate] = candidates[-1]

    required_q = {reach.upstream_gate for reach in reaches} | {
        reach.downstream_gate for reach in reaches
    }
    required_z = {reach.downstream_gate for reach in reaches}
    missing_q = sorted(required_q - set(q_columns))
    missing_z = sorted(required_z - set(zup_columns))
    if missing_q or missing_z:
        raise ValueError(
            "CSV 信号不完整。缺少流量列: {}; 缺少闸前水位列: {}".format(missing_q, missing_z)
        )
    return q_columns, zup_columns


def _read_reach_parameters(model_path: Path) -> List[ReachParameter]:
    frame = pd.read_excel(model_path, sheet_name="canal_para")
    if frame.shape[1] < 6:
        raise ValueError("模型参数表 canal_para 至少需要 6 列。")
    reaches: List[ReachParameter] = []
    for _, row in frame.iterrows():
        reach_id = str(row.iloc[0]).strip()
        parts = reach_id.split("-")
        if len(parts) != 2 or not all(re.fullmatch(r"JZZ\d+", item) for item in parts):
            raise ValueError("无法识别渠段编号: {!r}".format(reach_id))
        intake_names: Tuple[str, ...]
        if pd.isna(row.iloc[3]):
            intake_names = ()
        else:
            intake_names = tuple(
                item.strip() for item in str(row.iloc[3]).split(",") if item.strip()
            )
        reaches.append(
            ReachParameter(
                reach_id=reach_id,
                upstream_gate=parts[0],
                downstream_gate=parts[1],
                as_value=float(row.iloc[4]),
                delay_minutes=float(row.iloc[5]),
                intake_names=intake_names,
            )
        )
    if not reaches:
        raise ValueError("模型参数表 canal_para 为空。")
    for left, right in zip(reaches[:-1], reaches[1:]):
        if left.downstream_gate != right.upstream_gate:
            raise ValueError("canal_para 不是连续串联拓扑: {} -> {}".format(left.reach_id, right.reach_id))
    return reaches


def _extend_series(values: np.ndarray, size: int, mode: str) -> np.ndarray:
    if len(values) == 0:
        return np.zeros(size, dtype=float)
    if len(values) >= size:
        return values[:size].astype(float, copy=True)
    if mode == "error":
        raise ValueError("参考序列长度 {} 小于 CSV 长度 {}。".format(len(values), size))
    if mode == "hold":
        return np.pad(values.astype(float), (0, size - len(values)), mode="edge")
    if mode != "cycle":
        raise ValueError("未知的参考序列延长方式: {}".format(mode))
    return np.resize(values.astype(float), size)


def _read_initial_intakes(input_path: Path) -> Dict[str, float]:
    frame = pd.read_excel(input_path, sheet_name="boundary_DelayIntake")
    if frame.shape[1] < 3:
        raise ValueError("boundary_DelayIntake 至少需要 3 列。")
    return {
        str(row.iloc[1]).strip(): float(row.iloc[2])
        for _, row in frame.iterrows()
        if pd.notna(row.iloc[1]) and pd.notna(row.iloc[2])
    }


def _read_diversion_series(
    input_path: Path,
    reaches: Sequence[ReachParameter],
    size: int,
    extension_mode: str,
) -> Tuple[Dict[str, np.ndarray], List[str]]:
    warnings: List[str] = []
    frame = pd.read_excel(input_path, sheet_name="intake_flowSeries")
    if frame.shape[1] < 4:
        raise ValueError("intake_flowSeries 至少需要 4 列。")
    name_column = frame.columns[1]
    time_column = frame.columns[2]
    flow_column = frame.columns[3]
    frame = frame.copy()
    frame[time_column] = pd.to_datetime(frame[time_column])

    intake_series: Dict[str, np.ndarray] = {}
    for name, group in frame.groupby(name_column, sort=False):
        group = group.sort_values(time_column)
        values = pd.to_numeric(group[flow_column]).to_numpy(dtype=float)
        # 仅在用户明确选择 cycle 时去掉重复的次日 00:00 闭合点。
        if extension_mode == "cycle" and len(values) >= 2:
            span_hours = (group[time_column].iloc[-1] - group[time_column].iloc[0]).total_seconds() / 3600.0
            if math.isclose(span_hours, 24.0, abs_tol=1e-9) and math.isclose(
                values[0], values[-1], rel_tol=0.0, abs_tol=1e-9
            ):
                values = values[:-1]
        intake_series[str(name)] = _extend_series(values, size, extension_mode)

    initial_intakes = _read_initial_intakes(input_path)
    result: Dict[str, np.ndarray] = {}
    for reach in reaches:
        diversion = np.zeros(size, dtype=float)
        for name in reach.intake_names:
            if name not in intake_series:
                initial_value = initial_intakes.get(name, 0.0)
                diversion += initial_value
                warnings.append(
                    "{} 的分水口 {!r} 在 intake_flowSeries 中不存在，按 "
                    "boundary_DelayIntake 初值 {} m3/s 保持。".format(
                        reach.reach_id, name, initial_value
                    )
                )
                continue
            diversion += intake_series[name]
        result[reach.reach_id] = diversion
    return result, warnings


def _read_result_analysis(
    result_path: Path,
    model_path: Path,
    reaches: Sequence[ReachParameter],
    size: int,
    extension_mode: str,
    expected_step_minutes: float,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    gate_frame = pd.read_excel(model_path, sheet_name="gate_para")
    name_to_id = {
        str(row.iloc[1]).strip(): str(row.iloc[0]).strip()
        for _, row in gate_frame.iterrows()
    }
    frame = pd.read_excel(result_path, sheet_name="Sheet1", header=None)
    result_times = pd.to_datetime(frame.iloc[0, 1:], errors="coerce").dropna()
    if len(result_times) >= 2:
        result_steps = np.diff(result_times.to_numpy(dtype="datetime64[s]")).astype(
            "timedelta64[s]"
        ).astype(float) / 60.0
        if not np.allclose(result_steps, expected_step_minutes, atol=1e-9, rtol=0.0):
            raise ValueError("结果分析的时间步长与 CSV 不一致。")

    planned_flows: Dict[str, np.ndarray] = {}
    planned_levels: Dict[str, np.ndarray] = {}
    for row_index in range(1, len(frame)):
        gate_name = frame.iloc[row_index, 0]
        gate_id = name_to_id.get(str(gate_name).strip())
        if gate_id is None or row_index + 3 >= len(frame):
            continue
        level_values = pd.to_numeric(
            frame.iloc[row_index + 1, 1:], errors="coerce"
        ).dropna().to_numpy(dtype=float)
        flow_values = pd.to_numeric(
            frame.iloc[row_index + 3, 1:], errors="coerce"
        ).dropna().to_numpy(dtype=float)
        planned_levels[gate_id] = _extend_series(level_values, size, extension_mode)
        planned_flows[gate_id] = _extend_series(flow_values, size, extension_mode)

    required_gates = {reach.upstream_gate for reach in reaches} | {
        reach.downstream_gate for reach in reaches
    }
    missing_flow = sorted(required_gates - set(planned_flows))
    missing_level = sorted(
        {reach.downstream_gate for reach in reaches} - set(planned_levels)
    )
    if missing_flow or missing_level:
        raise ValueError(
            "结果分析信号不完整。缺少闸门流量: {}; 缺少计划闸前水位: {}".format(
                missing_flow, missing_level
            )
        )
    return planned_flows, planned_levels


def _read_end_boundary_flow(
    input_path: Path,
    end_gate: str,
    size: int,
    extension_mode: str,
) -> np.ndarray:
    frame = pd.read_excel(input_path, sheet_name="boundary_Flowseries")
    if frame.shape[1] < 4:
        raise ValueError("boundary_Flowseries 至少需要 4 列。")
    selected = frame[frame.iloc[:, 0].astype(str).str.strip() == end_gate].copy()
    if selected.empty:
        raise ValueError("boundary_Flowseries 中不存在末端边界 {}。".format(end_gate))
    selected.iloc[:, 2] = pd.to_datetime(selected.iloc[:, 2])
    selected = selected.sort_values(selected.columns[2])
    values = pd.to_numeric(selected.iloc[:, 3]).to_numpy(dtype=float)
    return _extend_series(values, size, extension_mode)


def _read_delay_flows(input_path: Path) -> Dict[str, np.ndarray]:
    frame = pd.read_excel(input_path, sheet_name="boundary_DelayFlow")
    result: Dict[str, np.ndarray] = {}
    for _, row in frame.iterrows():
        gate = str(row.iloc[0]).strip()
        values = np.array(
            [float(item) for item in str(row.iloc[2]).split(",") if str(item).strip()],
            dtype=float,
        )
        result[gate] = values
    return result


def _delayed(
    values: np.ndarray,
    steps: int,
    prehistory_recent_first: Optional[np.ndarray] = None,
) -> np.ndarray:
    if steps <= 0:
        return values.copy()
    result = np.empty_like(values)
    if prehistory_recent_first is None or len(prehistory_recent_first) == 0:
        result[:steps] = values[0]
    else:
        history = np.asarray(prehistory_recent_first, dtype=float)
        if len(history) < steps:
            history = np.pad(history, (0, steps - len(history)), mode="edge")
        result[:steps] = history[:steps][::-1]
    result[steps:] = values[:-steps]
    return result


def _rolling_sum_and_max(values: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    rolling_sum = np.full(len(values), np.nan, dtype=float)
    rolling_max = np.full(len(values), np.nan, dtype=float)
    for index in range(window - 1, len(values)):
        block = values[index - window + 1 : index + 1]
        rolling_sum[index] = float(np.sum(block))
        rolling_max[index] = float(np.max(np.abs(block)))
    return rolling_sum, rolling_max


def _confirm_stability(raw_stable: np.ndarray, confirm_steps: int) -> np.ndarray:
    stable = np.zeros(len(raw_stable), dtype=bool)
    count = 0
    for index, condition in enumerate(raw_stable):
        count = count + 1 if bool(condition) else 0
        stable[index] = count >= confirm_steps
    return stable


def _centered_median(values: np.ndarray, window: int) -> np.ndarray:
    """离线零相位中值滤波：去掉非稳态区间的单点/交替小水波。"""
    if window == 1:
        return values.copy()
    half_window = window // 2
    result = np.empty_like(values)
    for index in range(len(values)):
        start = max(0, index - half_window)
        end = min(len(values), index + half_window + 1)
        result[index] = float(np.median(values[start:end]))
    return result


def _stable_reanchor_directions(
    raw_level: np.ndarray,
    stable: np.ndarray,
    trend_window_steps: int,
    trend_min_shift_m: float,
    trend_min_monotonicity: float,
) -> np.ndarray:
    """识别稳态段是否存在长周期、近似单调的中心迁移。"""
    directions = np.zeros(len(raw_level), dtype=int)
    stable_indices = np.flatnonzero(stable)
    if len(stable_indices) == 0:
        return directions
    run_starts = stable_indices[np.r_[True, np.diff(stable_indices) > 1]]
    run_ends = stable_indices[np.r_[np.diff(stable_indices) > 1, True]]
    for start, end in zip(run_starts, run_ends):
        if end - start + 1 < trend_window_steps:
            continue
        smooth = _centered_median(
            raw_level[start : end + 1], trend_window_steps
        )
        net_shift = float(smooth[-1] - smooth[0])
        total_variation = float(np.sum(np.abs(np.diff(smooth))))
        monotonicity = (
            abs(net_shift) / total_variation if total_variation > 1e-12 else 0.0
        )
        if (
            abs(net_shift) >= trend_min_shift_m
            and monotonicity >= trend_min_monotonicity
        ):
            directions[start : end + 1] = 1 if net_shift > 0.0 else -1
    return directions


def _filter_reach(
    parameter: ReachParameter,
    q_in_planned: np.ndarray,
    q_out_planned: np.ndarray,
    q_diversion_input: np.ndarray,
    q_in_csv: np.ndarray,
    q_out_csv: np.ndarray,
    planned_level: np.ndarray,
    delay_flow_history: Optional[np.ndarray],
    raw_level: np.ndarray,
    sample_minutes: float,
    stable_drift_m: float,
    stable_step_m: float,
    stable_gain: float,
    transient_gain: float,
    stable_confirm_steps: int,
    stable_innovation_clip_m: float,
    transient_innovation_clip_m: float,
    transient_median_window: int,
    stable_reanchor_threshold_m: float,
    stable_reanchor_release_m: float,
    stable_reanchor_confirm_steps: int,
    stable_reanchor_gain: float,
    stable_trend_window_steps: int,
    stable_trend_min_shift_m: float,
    stable_trend_min_monotonicity: float,
) -> ReachFilterResult:
    delay_steps = int(round(parameter.delay_minutes / sample_minutes))
    if not math.isclose(delay_steps * sample_minutes, parameter.delay_minutes, abs_tol=1e-9):
        raise ValueError(
            "{} 的 Td={} min 不是采样步长 {} min 的整数倍。".format(
                parameter.reach_id, parameter.delay_minutes, sample_minutes
            )
        )
    q_in_planned_delayed = _delayed(
        q_in_planned, delay_steps, prehistory_recent_first=delay_flow_history
    )
    model_balance = q_in_planned_delayed - q_out_planned - q_diversion_input

    # 结果分析中的计划水位由项目 ID 状态方程计算。这里只用它的逐步变化判断
    # ID 模型是否已经进入稳态，不再把计划水位增量直接叠加到滤后水位上。
    # 否则，当 ID 模型趋势与水动力结果存在偏差时，滤波会把真实慢趋势删掉。
    id_level_step = np.zeros_like(planned_level)
    id_level_step[1:] = np.diff(planned_level)

    # Q 的单位为 m3/s，As 的单位为 m2，因此采样时间必须由 min 换算成 s。
    # 该量只用于识别各渠池自己的流量是否仍在调整，不参与水位预测。
    flow_change_equivalent_m = np.zeros_like(planned_level)
    flow_change_equivalent_m[1:] = sample_minutes * 60.0 / parameter.as_value * (
        np.abs(np.diff(q_in_planned_delayed))
        + np.abs(np.diff(q_out_planned))
        + np.abs(np.diff(q_diversion_input))
    )
    stability_window = max(6, 2 * delay_steps)
    model_drift, model_step_max = _rolling_sum_and_max(id_level_step, stability_window)
    _, flow_change_recent_max = _rolling_sum_and_max(
        flow_change_equivalent_m, stability_window
    )
    raw_stable = (
        np.isfinite(model_drift)
        & (np.abs(model_drift) <= stable_drift_m)
        & (model_step_max <= stable_step_m)
        & (flow_change_recent_max <= stable_step_m)
    )
    stable = _confirm_stability(raw_stable, stable_confirm_steps)

    filtered = np.empty_like(raw_level)
    gain = np.empty_like(raw_level)
    innovation = np.zeros_like(raw_level)
    reanchor_active = np.zeros(len(raw_level), dtype=bool)
    # 本程序处理完整的历史CSV，因此使用居中奇数窗口，不引入时间相位滞后。
    # 中值处理只负责删除孤立小波动，后续增益仍负责平滑连续水波。
    observation_level = _centered_median(raw_level, transient_median_window)
    # 先按完整稳态段审查长周期中心趋势。只有净迁移足够大且变化基本单调的
    # 稳态段才允许重锚；往返水波即使短时持续偏离，也会被保持为锁平状态。
    reanchor_direction = _stable_reanchor_directions(
        raw_level=raw_level,
        stable=stable,
        trend_window_steps=stable_trend_window_steps,
        trend_min_shift_m=stable_trend_min_shift_m,
        trend_min_monotonicity=stable_trend_min_monotonicity,
    )
    filtered[0] = raw_level[0]
    gain[0] = 1.0
    persistent_sign = 0
    persistent_steps = 0
    anchor_sign = 0
    anchor_is_moving = False
    for index in range(1, len(raw_level)):
        # 水位采用随机游走预测。ID 模型只决定当前使用“稳态强滤波”还是
        # “扰动期快速跟踪”，不强行给水动力水位施加计划水位的变化方向。
        prediction = filtered[index - 1]
        innovation[index] = observation_level[index] - prediction
        if stable[index]:
            # 通常情况下稳态增益为0。只有该完整稳态段已通过长周期单调趋势
            # 审查，并且当前偏差方向与净迁移方向一致时，才允许缓慢重锚。
            current_sign = 1 if innovation[index] > 0.0 else -1 if innovation[index] < 0.0 else 0
            allowed_direction = int(reanchor_direction[index])
            if anchor_is_moving:
                if (
                    allowed_direction == 0
                    or current_sign != anchor_sign
                    or abs(innovation[index]) <= stable_reanchor_release_m
                ):
                    anchor_is_moving = False
                    anchor_sign = 0
                    persistent_sign = 0
                    persistent_steps = 0
                    current_gain = stable_gain
                else:
                    current_gain = max(stable_gain, stable_reanchor_gain)
            else:
                if (
                    allowed_direction != 0
                    and current_sign == allowed_direction
                    and abs(innovation[index]) >= stable_reanchor_threshold_m
                ):
                    if current_sign == persistent_sign:
                        persistent_steps += 1
                    else:
                        persistent_sign = current_sign
                        persistent_steps = 1
                else:
                    persistent_sign = 0
                    persistent_steps = 0
                if persistent_steps >= stable_reanchor_confirm_steps:
                    anchor_is_moving = True
                    anchor_sign = persistent_sign
                    current_gain = max(stable_gain, stable_reanchor_gain)
                else:
                    current_gain = stable_gain
            clip = stable_innovation_clip_m
        else:
            # 新的流量扰动解除稳态锁定和重锚状态，恢复正常动态跟踪。
            anchor_is_moving = False
            anchor_sign = 0
            persistent_sign = 0
            persistent_steps = 0
            current_gain = transient_gain
            clip = transient_innovation_clip_m
        robust_innovation = float(np.clip(innovation[index], -clip, clip))
        filtered[index] = prediction + current_gain * robust_innovation
        gain[index] = current_gain
        reanchor_active[index] = anchor_is_moving

    return ReachFilterResult(
        parameter=parameter,
        q_in_planned_delayed=q_in_planned_delayed,
        q_out_planned=q_out_planned,
        q_diversion_input=q_diversion_input,
        q_in_csv=q_in_csv,
        q_out_csv=q_out_csv,
        model_balance=model_balance,
        id_level_step=id_level_step,
        id_window_drift=model_drift,
        planned_level=planned_level,
        flow_change_equivalent_m=flow_change_equivalent_m,
        stable=stable,
        raw_level=raw_level,
        observation_level=observation_level,
        filtered_level=filtered,
        gain=gain,
        innovation=innovation,
        reanchor_active=reanchor_active,
        reanchor_direction=reanchor_direction,
    )


def _write_filtered_csv(
    rows: Sequence[Sequence[str]],
    encoding: str,
    output_path: Path,
    zup_columns: Dict[str, int],
    results: Sequence[ReachFilterResult],
    data_start_index: int,
) -> None:
    output_rows = [list(row) for row in rows]
    for result in results:
        column = zup_columns[result.parameter.downstream_gate]
        for index, value in enumerate(
            result.filtered_level, start=2 + data_start_index
        ):
            # 保留亚毫米滤波结果；三位小数会重新量化成1 mm台阶，掩盖滤波效果。
            output_rows[index][column] = "{:.6f}".format(value)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding=encoding, newline="") as handle:
        csv.writer(handle).writerows(output_rows)


def _write_diagnostics(
    diagnostics_path: Path,
    data_rows: Sequence[Sequence[str]],
    results: Sequence[ReachFilterResult],
) -> None:
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    with diagnostics_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "time",
                "reach",
                "gate_level",
                "As",
                "Td_min",
                "q_in_planned_delayed",
                "q_out_planned_or_input_boundary",
                "q_diversion_input",
                "q_in_csv_diagnostic_only",
                "q_out_csv_diagnostic_only",
                "model_balance",
                "id_level_step_m",
                "id_window_drift_m",
                "planned_id_level_m",
                "flow_change_equivalent_m",
                "stable_by_id_model",
                "raw_level_m",
                "median_observation_level_m",
                "filtered_level_m",
                "gain",
                "innovation_m",
                "stable_reanchor_active",
                "stable_reanchor_direction",
            ]
        )
        for result in results:
            for index, row in enumerate(data_rows):
                writer.writerow(
                    [
                        row[0],
                        result.parameter.reach_id,
                        result.parameter.downstream_gate + "-Zup",
                        result.parameter.as_value,
                        result.parameter.delay_minutes,
                        result.q_in_planned_delayed[index],
                        result.q_out_planned[index],
                        result.q_diversion_input[index],
                        result.q_in_csv[index],
                        result.q_out_csv[index],
                        result.model_balance[index],
                        result.id_level_step[index],
                        result.id_window_drift[index],
                        result.planned_level[index],
                        result.flow_change_equivalent_m[index],
                        int(result.stable[index]),
                        result.raw_level[index],
                        result.observation_level[index],
                        result.filtered_level[index],
                        result.gain[index],
                        result.innovation[index],
                        int(result.reanchor_active[index]),
                        int(result.reanchor_direction[index]),
                    ]
                )


def filter_csv(
    csv_path: Path,
    model_path: Path,
    input_path: Path,
    result_analysis_path: Path,
    output_path: Path,
    diagnostics_path: Optional[Path],
    filter_start: str = "00:00",
    reference_extension: str = "error",
    stable_drift_mm: float = 3.0,
    stable_step_mm: float = 1.0,
    stable_gain: float = 0.0,
    transient_gain: float = 0.50,
    stable_confirm_steps: int = 3,
    stable_innovation_clip_mm: float = 10.0,
    transient_innovation_clip_mm: float = 100.0,
    transient_median_window: int = 3,
    stable_reanchor_threshold_mm: float = 0.8,
    stable_reanchor_release_mm: float = 0.2,
    stable_reanchor_confirm_steps: int = 3,
    stable_reanchor_gain: float = 0.20,
    stable_trend_window_steps: int = 13,
    stable_trend_min_shift_mm: float = 1.5,
    stable_trend_min_monotonicity: float = 0.80,
) -> List[ReachFilterResult]:
    csv_path = csv_path.resolve()
    model_path = model_path.resolve()
    input_path = input_path.resolve()
    result_analysis_path = result_analysis_path.resolve()
    output_path = output_path.resolve()
    if output_path == csv_path:
        raise ValueError("输出路径不能与原始 CSV 相同，避免覆盖原始数据。")
    if not (0.0 <= stable_gain <= 1.0 and 0.0 < transient_gain <= 1.0):
        raise ValueError("稳定期增益必须在 [0, 1]，动态期增益必须在 (0, 1]。")
    if stable_gain > transient_gain:
        raise ValueError("稳定期增益应不大于动态期增益。")
    if stable_confirm_steps < 1:
        raise ValueError("stable_confirm_steps 必须至少为 1。")
    if transient_median_window < 1 or transient_median_window % 2 == 0:
        raise ValueError("transient_median_window 必须为正奇数。")
    if stable_reanchor_confirm_steps < 1:
        raise ValueError("stable_reanchor_confirm_steps 必须至少为1。")
    if not (0.0 <= stable_reanchor_release_mm < stable_reanchor_threshold_mm):
        raise ValueError("重锚释放阈值必须非负且小于启动阈值。")
    if not (stable_gain <= stable_reanchor_gain <= transient_gain):
        raise ValueError("重锚增益必须位于稳定期增益和动态期增益之间。")
    if stable_trend_window_steps < 3 or stable_trend_window_steps % 2 == 0:
        raise ValueError("stable_trend_window_steps 必须为不小于3的奇数。")
    if stable_trend_min_shift_mm <= 0.0:
        raise ValueError("stable_trend_min_shift_mm 必须大于0。")
    if not (0.0 <= stable_trend_min_monotonicity <= 1.0):
        raise ValueError("stable_trend_min_monotonicity 必须位于[0, 1]。")

    rows, encoding = _read_csv_rows(csv_path)
    header_group, header_signal = rows[0], rows[1]
    all_data_rows = rows[2:]
    sample_minutes = _sample_minutes(all_data_rows)
    data_start_index = _find_filter_start_index(all_data_rows, filter_start)
    data_rows = all_data_rows[data_start_index:]
    reaches = _read_reach_parameters(model_path)
    q_columns, zup_columns = _find_signal_columns(header_group, header_signal, reaches)
    csv_gate_flows = {
        gate: _to_float_column(data_rows, column) for gate, column in q_columns.items()
    }
    planned_gate_flows, planned_gate_levels = _read_result_analysis(
        result_path=result_analysis_path,
        model_path=model_path,
        reaches=reaches,
        size=len(data_rows),
        extension_mode=reference_extension,
        expected_step_minutes=sample_minutes,
    )
    # 末端出流属于边界条件，按用户要求从 input/boundary_Flowseries 读取。
    end_gate = reaches[-1].downstream_gate
    planned_gate_flows[end_gate] = _read_end_boundary_flow(
        input_path=input_path,
        end_gate=end_gate,
        size=len(data_rows),
        extension_mode=reference_extension,
    )
    diversions, warnings = _read_diversion_series(
        input_path,
        reaches,
        len(data_rows),
        reference_extension,
    )
    delay_flows = _read_delay_flows(input_path)
    for message in warnings:
        print("警告: " + message, file=sys.stderr)

    results: List[ReachFilterResult] = []
    for parameter in reaches:
        raw_level = _to_float_column(data_rows, zup_columns[parameter.downstream_gate])
        results.append(
            _filter_reach(
                parameter=parameter,
                q_in_planned=planned_gate_flows[parameter.upstream_gate],
                q_out_planned=planned_gate_flows[parameter.downstream_gate],
                q_diversion_input=diversions[parameter.reach_id],
                q_in_csv=csv_gate_flows[parameter.upstream_gate],
                q_out_csv=csv_gate_flows[parameter.downstream_gate],
                planned_level=planned_gate_levels[parameter.downstream_gate],
                delay_flow_history=delay_flows.get(parameter.upstream_gate),
                raw_level=raw_level,
                sample_minutes=sample_minutes,
                stable_drift_m=stable_drift_mm / 1000.0,
                stable_step_m=stable_step_mm / 1000.0,
                stable_gain=stable_gain,
                transient_gain=transient_gain,
                stable_confirm_steps=stable_confirm_steps,
                stable_innovation_clip_m=stable_innovation_clip_mm / 1000.0,
                transient_innovation_clip_m=transient_innovation_clip_mm / 1000.0,
                transient_median_window=transient_median_window,
                stable_reanchor_threshold_m=stable_reanchor_threshold_mm / 1000.0,
                stable_reanchor_release_m=stable_reanchor_release_mm / 1000.0,
                stable_reanchor_confirm_steps=stable_reanchor_confirm_steps,
                stable_reanchor_gain=stable_reanchor_gain,
                stable_trend_window_steps=stable_trend_window_steps,
                stable_trend_min_shift_m=stable_trend_min_shift_mm / 1000.0,
                stable_trend_min_monotonicity=stable_trend_min_monotonicity,
            )
        )

    _write_filtered_csv(
        rows, encoding, output_path, zup_columns, results, data_start_index
    )
    if diagnostics_path is not None:
        _write_diagnostics(diagnostics_path.resolve(), data_rows, results)

    print("流量判定来源: input（边界/分水）+ 结果分析（闸门流量）")
    print("CSV 流量用途: 仅诊断，不参与稳定判定或滤波预测")
    print("滤波方式: 非稳态中值去波+平滑跟踪，稳态锁平并允许持续偏差重锚")
    print(
        "滤波起点: {}（CSV 数据索引 {}）；此前 {} 行保持原样".format(
            data_rows[0][0], data_start_index, data_start_index
        )
    )
    print(
        "采样步长: {:.3f} min；总数据行数: {}；滤波行数: {}".format(
            sample_minutes, len(all_data_rows), len(data_rows)
        )
    )
    print("滤波结果: {}".format(output_path))
    if diagnostics_path is not None:
        print("诊断结果: {}".format(diagnostics_path.resolve()))
    print("渠段              稳定占比    原始差分标准差(mm)  滤后差分标准差(mm)")
    for result in results:
        raw_diff_std = float(np.std(np.diff(result.raw_level)) * 1000.0)
        filtered_diff_std = float(np.std(np.diff(result.filtered_level)) * 1000.0)
        print(
            "{:<17} {:>8.1%} {:>18.3f} {:>20.3f}".format(
                result.parameter.reach_id,
                float(np.mean(result.stable)),
                raw_diff_std,
                filtered_diff_std,
            )
        )
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="基于积分时滞模型的闸前水位自适应滤波")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="原始动态结果 CSV")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="模型参数表 xlsx")
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT,
        help="边界、分水和延迟初值输入 xlsx",
    )
    parser.add_argument(
        "--result-analysis", type=Path, default=DEFAULT_RESULT_ANALYSIS,
        help="各闸计划流量和 ID 模型计划水位 xlsx",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="滤波后 CSV")
    parser.add_argument(
        "--diagnostics", type=Path, default=DEFAULT_DIAGNOSTICS, help="逐渠段诊断 CSV"
    )
    parser.add_argument(
        "--no-diagnostics", action="store_true", help="不输出逐渠段诊断 CSV"
    )
    parser.add_argument(
        "--reference-extension",
        choices=("cycle", "hold", "error"),
        default="error",
        help="对齐后参考序列短于 CSV 时的处理；默认报错，防止错配",
    )
    parser.add_argument(
        "--filter-start", default="00:00",
        help="参考序列第0点对应的CSV时刻，格式HH:MM；默认00:00",
    )
    # 以下阈值均可在 PyCharm 的运行参数中覆盖；中文说明明确其物理含义。
    parser.add_argument(
        "--stable-drift-mm", type=float, default=3.0,
        help="ID计划水位在判断窗口内允许的累计漂移，单位mm",
    )
    parser.add_argument(
        "--stable-step-mm", type=float, default=1.0,
        help="ID单步水位及流量变化等效水位的稳态阈值，单位mm",
    )
    parser.add_argument(
        "--stable-gain", type=float, default=0.0,
        help="流量稳态期观测增益；默认0表示水位完全锁定、不保留水波",
    )
    parser.add_argument(
        "--transient-gain", type=float, default=0.50,
        help="流量扰动期观测增益；越大越快跟踪真实水位变化",
    )
    parser.add_argument(
        "--stable-confirm-steps", type=int, default=3,
        help="连续满足多少个采样点后确认该渠池流量稳态",
    )
    parser.add_argument(
        "--stable-innovation-clip-mm", type=float, default=10.0,
        help="稳态期单步观测修正的最大偏差输入，单位mm",
    )
    parser.add_argument(
        "--transient-innovation-clip-mm", type=float, default=100.0,
        help="扰动期单步观测修正的最大偏差输入，单位mm",
    )
    parser.add_argument(
        "--transient-median-window", type=int, default=3,
        help="非稳态水位中值去波窗口；必须为正奇数，默认3点且不产生相位偏移",
    )
    parser.add_argument(
        "--stable-reanchor-threshold-mm", type=float, default=0.8,
        help="允许重锚的稳态段中，持续同方向观测偏差阈值，单位mm",
    )
    parser.add_argument(
        "--stable-reanchor-release-mm", type=float, default=0.2,
        help="重锚后偏差收敛到该值即再次完全锁平，单位mm",
    )
    parser.add_argument(
        "--stable-reanchor-confirm-steps", type=int, default=3,
        help="稳态偏差连续同方向达到多少点后确认稳态中心迁移",
    )
    parser.add_argument(
        "--stable-reanchor-gain", type=float, default=0.20,
        help="稳态中心迁移期间的缓慢纠偏增益",
    )
    parser.add_argument(
        "--stable-trend-window-steps", type=int, default=13,
        help="审查稳态中心趋势的中值窗口点数；默认13点即65分钟",
    )
    parser.add_argument(
        "--stable-trend-min-shift-mm", type=float, default=1.5,
        help="整个稳态段允许重锚所需的最小净水位迁移，单位mm",
    )
    parser.add_argument(
        "--stable-trend-min-monotonicity", type=float, default=0.80,
        help="稳态中心迁移的最小单调率，1表示完全单向变化",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    diagnostics_path = None if args.no_diagnostics else args.diagnostics
    try:
        filter_csv(
            csv_path=args.csv,
            model_path=args.model,
            input_path=args.input,
            result_analysis_path=args.result_analysis,
            output_path=args.output,
            diagnostics_path=diagnostics_path,
            filter_start=args.filter_start,
            reference_extension=args.reference_extension,
            stable_drift_mm=args.stable_drift_mm,
            stable_step_mm=args.stable_step_mm,
            stable_gain=args.stable_gain,
            transient_gain=args.transient_gain,
            stable_confirm_steps=args.stable_confirm_steps,
            stable_innovation_clip_mm=args.stable_innovation_clip_mm,
            transient_innovation_clip_mm=args.transient_innovation_clip_mm,
            transient_median_window=args.transient_median_window,
            stable_reanchor_threshold_mm=args.stable_reanchor_threshold_mm,
            stable_reanchor_release_mm=args.stable_reanchor_release_mm,
            stable_reanchor_confirm_steps=args.stable_reanchor_confirm_steps,
            stable_reanchor_gain=args.stable_reanchor_gain,
            stable_trend_window_steps=args.stable_trend_window_steps,
            stable_trend_min_shift_mm=args.stable_trend_min_shift_mm,
            stable_trend_min_monotonicity=args.stable_trend_min_monotonicity,
        )
    except Exception as exc:
        print("滤波失败: {}".format(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
