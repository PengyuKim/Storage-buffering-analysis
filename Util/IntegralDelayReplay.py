"""用水动力 CSV 中的过闸流量驱动积分时滞模型，回放并输出水位与流量。

本脚本只调用工程现有的积分时滞状态方程，不执行优化、ADMM 或水动力计算。
默认输入均相对于 ZhongxianProject_Storage 工程根目录，可直接在 PyCharm 中运行。
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import re
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def _discover_project_root() -> Path:
    """兼容从 Util、工程根目录或外部测试目录直接运行。"""
    candidates = [Path(__file__).resolve().parent.parent, Path.cwd().resolve()]
    for candidate in candidates:
        if (candidate / "RealtimeScheduling").is_dir() and (candidate / "Util").is_dir():
            return candidate
    raise RuntimeError(
        "无法定位 ZhongxianProject_Storage 工程根目录；请在工程根目录运行本脚本。"
    )


PROJECT_ROOT = _discover_project_root()
for import_root in (PROJECT_ROOT, PROJECT_ROOT.parent):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from RealtimeScheduling.IdStateEquCalculation import (  # noqa: E402
    calOptimalEquResult,
    orgInputMatrix,
    storageStateEquResult,
    writeOutput,
)
from Util.BoundaryType import BoundaryType  # noqa: E402
from Util.ProjectUtil import readInputfile, readParafile  # noqa: E402


DEFAULT_CSV = PROJECT_ROOT / "data" / "Filter" / "dynamic_gate_result(COM).csv"
DEFAULT_MODEL = PROJECT_ROOT / "data" / "MPC_C1" / "模型参数表_jingshi.xlsx"
DEFAULT_INPUT = PROJECT_ROOT / "data" / "MPC_C1" / "input_测试工况3_MPC_48h.xlsx"


def _detect_csv_encoding(path: Path) -> str:
    sample = path.read_bytes()[:65536]
    for encoding in ("utf-8-sig", "gb18030", "gbk", "utf-8"):
        try:
            sample.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    raise UnicodeError("CSV 既不是 UTF-8，也无法按 GB18030/GBK 解码: {}".format(path))


def _parse_datetime(value: str) -> datetime:
    for fmt in (
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
    ):
        try:
            return datetime.strptime(value.strip(), fmt)
        except ValueError:
            pass
    raise ValueError("无法识别 CSV 时间: {!r}".format(value))


def _gate_id(value: str) -> Optional[str]:
    match = re.search(r"JZZ\d+", value or "")
    return match.group(0) if match else None


def _read_hydrodynamic_csv(
    path: Path,
) -> Tuple[List[datetime], Dict[str, np.ndarray], float]:
    encoding = _detect_csv_encoding(path)
    with path.open("r", encoding=encoding, newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 3:
        raise ValueError("水动力 CSV 至少需要两行表头和一行数据。")
    width = len(rows[0])
    if width < 5 or any(len(row) != width for row in rows):
        raise ValueError("水动力 CSV 列数不足或存在列数不一致的行。")

    group_header, signal_header = rows[0], rows[1]
    data_rows = rows[2:]
    times = [_parse_datetime(row[0]) for row in data_rows]
    if len(times) < 2:
        raise ValueError("水动力 CSV 至少需要两个时间点。")
    step_minutes = np.array(
        [(right - left).total_seconds() / 60.0 for left, right in zip(times[:-1], times[1:])],
        dtype=float,
    )
    if np.any(step_minutes <= 0.0):
        raise ValueError("水动力 CSV 时间必须严格递增。")
    timestep = float(np.median(step_minutes))
    if not np.allclose(step_minutes, timestep, atol=1.0e-9, rtol=0.0):
        raise ValueError("水动力 CSV 的时间步长不固定。")
    if not math.isclose(timestep, round(timestep), abs_tol=1.0e-9):
        raise ValueError("现有工程模型要求整数分钟时间步长，CSV 实际为 {} min。".format(timestep))

    q_columns: Dict[str, int] = {}
    for column, (group, signal) in enumerate(zip(group_header, signal_header)):
        gate = _gate_id(group)
        if gate and signal.strip().upper() == "Q":
            q_columns[gate] = column
    coded_columns = sorted(q_columns.values())
    if not coded_columns:
        raise ValueError("未在 CSV 两行表头中识别到 JZZxx-Q 列。")

    upstream_q_candidates = [
        column
        for column, signal in enumerate(signal_header)
        if "Q" in signal.upper() and column < coded_columns[0]
    ]
    downstream_q_candidates = [
        column
        for column, signal in enumerate(signal_header)
        if "Q" in signal.upper() and column > coded_columns[-1]
    ]
    if not upstream_q_candidates or not downstream_q_candidates:
        raise ValueError("未识别到 CSV 上、下游边界流量列。")
    q_columns["JZZ48"] = upstream_q_candidates[-1]
    q_columns["JZZ61"] = downstream_q_candidates[0]

    required_gates = ["JZZ{}".format(index) for index in range(48, 62)]
    missing = [gate for gate in required_gates if gate not in q_columns]
    if missing:
        raise ValueError("CSV 缺少过闸流量列: {}".format(missing))

    def numeric_column(column: int, label: str) -> np.ndarray:
        try:
            values = np.array([float(row[column]) for row in data_rows], dtype=float)
        except (ValueError, IndexError) as exc:
            raise ValueError("CSV 的 {} 列含非数值或缺失值。".format(label)) from exc
        if not np.all(np.isfinite(values)):
            raise ValueError("CSV 的 {} 列含非有限值。".format(label))
        return values

    flows = {
        gate: numeric_column(q_columns[gate], gate + "-Q") for gate in required_gates
    }
    return times, flows, timestep


def _slice_from_clock(
    times: Sequence[datetime],
    flows: Dict[str, np.ndarray],
    start_clock: str,
) -> Tuple[List[datetime], Dict[str, np.ndarray], int]:
    try:
        target = datetime.strptime(start_clock, "%H:%M").time()
    except ValueError as exc:
        raise ValueError("start_clock 必须使用 HH:MM 格式。") from exc
    start_index = next(
        (index for index, value in enumerate(times) if value.time() == target), None
    )
    if start_index is None:
        raise ValueError("CSV 中找不到模拟起点 {}。".format(start_clock))
    sliced_times = list(times[start_index:])
    sliced_flows = {
        gate_id: np.asarray(values[start_index:], dtype=float)
        for gate_id, values in flows.items()
    }
    if len(sliced_times) < 2:
        raise ValueError("从 {} 截取后不足两个时间点。".format(start_clock))
    return sliced_times, sliced_flows, start_index


def _find_scenario_start(csv_times: Sequence[datetime], input_start: datetime) -> datetime:
    """按时刻对齐：CSV 可含前一日预热，input 的 00:00 从 CSV 首个 00:00 开始。"""
    for value in csv_times:
        if value.time() == input_start.time():
            return value
    raise ValueError(
        "CSV 中找不到与 input 起始时刻 {} 相同的钟表时刻。".format(
            input_start.strftime("%H:%M:%S")
        )
    )


def _align_input_series(
    frame: pd.DataFrame,
    csv_times: Sequence[datetime],
    scenario_start: datetime,
) -> Dict[str, np.ndarray]:
    if frame.shape[1] < 4:
        raise ValueError("输入序列表至少需要 4 列。")
    id_column, time_column, value_column = frame.columns[0], frame.columns[2], frame.columns[3]
    frame = frame.copy()
    frame[time_column] = pd.to_datetime(frame[time_column], errors="coerce")
    frame[value_column] = pd.to_numeric(frame[value_column], errors="coerce")
    if frame[time_column].isna().any() or frame[value_column].isna().any():
        raise ValueError("输入序列表的时间或数值列含空值/非法值。")

    input_start = frame[time_column].min().to_pydatetime()
    result: Dict[str, np.ndarray] = {}
    for entity_id, group in frame.groupby(id_column, sort=False):
        group = group.sort_values(time_column)
        source_minutes = (
            (group[time_column] - pd.Timestamp(input_start)).dt.total_seconds().to_numpy(dtype=float)
            / 60.0
        )
        source_values = group[value_column].to_numpy(dtype=float)
        target_minutes = np.array(
            [(value - scenario_start).total_seconds() / 60.0 for value in csv_times],
            dtype=float,
        )
        # 预热段保持 input 第一个值；进入工况后按上一已知时刻阶梯保持。
        positions = np.searchsorted(source_minutes, target_minutes, side="right") - 1
        positions = np.clip(positions, 0, len(source_values) - 1)
        result[str(entity_id).strip()] = source_values[positions]
    return result


def _load_project(
    model_path: Path,
    input_path: Path,
    csv_times: Sequence[datetime],
    timestep: int,
    flows: Dict[str, np.ndarray],
):
    project = readParafile(
        csv_times[0].strftime("%Y-%m-%d %H:%M:%S"),
        csv_times[-1].strftime("%Y-%m-%d %H:%M:%S"),
        timestep,
        timestep,
        timestep,
        str(model_path),
    )
    # 时变分水和上边界水位按 input 的起点与 CSV 的 00:00 对齐；末端
    # 边界流量完全采用 CSV。所有初始/延迟状态均由 input 读取。
    skipped = {
        BoundaryType.intake_flowSeries,
        BoundaryType.boundary_Level,
        BoundaryType.boundary_Flow,
    }
    for boundary_type in vars(BoundaryType).values():
        if isinstance(boundary_type, int) and boundary_type not in skipped:
            readInputfile(str(input_path), boundary_type, project)

    intake_frame = pd.read_excel(input_path, sheet_name="intake_flowSeries")
    input_start = pd.to_datetime(intake_frame.iloc[:, 2], errors="coerce").min()
    if pd.isna(input_start):
        raise ValueError("intake_flowSeries 没有有效时间。")
    scenario_start = _find_scenario_start(csv_times, input_start.to_pydatetime())
    aligned_intakes = _align_input_series(intake_frame, csv_times, scenario_start)
    for intake in project.intakeEntitys:
        if intake.id in aligned_intakes:
            intake.intake_FlowSeries = aligned_intakes[intake.id].tolist()
        else:
            # 与现有输入读取逻辑一致：未给出时变过程的分水口按
            # boundary_DelayIntake 初值保持，而不是误当成 0。
            intake.intake_FlowSeries = [float(intake.ini_intakeDelay)] * len(csv_times)

    boundary_level_frame = pd.read_excel(input_path, sheet_name="boundary_Level")
    aligned_boundary_levels = _align_input_series(
        boundary_level_frame, csv_times, scenario_start
    )

    gate_map = {gate.id: gate for gate in project.gateEntitys}
    missing_project_gates = sorted(set(flows) - set(gate_map))
    if missing_project_gates:
        raise ValueError("模型参数表缺少 CSV 闸门: {}".format(missing_project_gates))
    for gate_id, values in flows.items():
        # 当前时刻绝对流量由 CSV 决定，延迟历史仍使用 input 中的
        # boundary_DelayFlow，保证积分时滞初态完整。
        gate_map[gate_id].flowseries = [float(values[0])]

    for gate_id, values in aligned_boundary_levels.items():
        if gate_id not in gate_map:
            raise ValueError("boundary_Level 含模型中不存在的闸门 {}。".format(gate_id))
        gate_map[gate_id].level_Upstream = values.tolist()
    gate_map["JZZ61"].flowseries = flows["JZZ61"].tolist()
    # input 仅给出末端闸初始闸后水位；该值不是 ID 模型状态，输出时按
    # 边界常值保持，不读取水动力 CSV 中的水位结果。
    if not gate_map["JZZ61"].level_Downstream:
        raise ValueError("boundary_IniLevel 缺少 JZZ61 初始闸后水位。")
    gate_map["JZZ61"].level_Downstream = [
        float(gate_map["JZZ61"].level_Downstream[0])
    ] * len(csv_times)
    return project, scenario_start


def replay(
    csv_path: Path,
    model_path: Path,
    input_path: Path,
    start_clock: str = "00:00",
) -> Tuple[object, float, datetime, int]:
    for path, label in (
        (csv_path, "水动力 CSV"),
        (model_path, "模型参数表"),
        (input_path, "工况输入"),
    ):
        if not path.exists():
            raise FileNotFoundError("找不到{}：{}".format(label, path))

    all_times, all_flows, timestep_value = _read_hydrodynamic_csv(csv_path)
    times, flows, skipped_points = _slice_from_clock(
        all_times, all_flows, start_clock
    )
    timestep = int(round(timestep_value))
    project, scenario_start = _load_project(
        model_path,
        input_path,
        times,
        timestep,
        flows,
    )
    (
        matrices,
        x_matrix,
        d_offtake,
        reference,
        matrix_q,
        matrix_r,
        _level_limits,
        upstream_level_initial,
        _boundary_level,
        _flow_limits,
        initial_flow,
        _selection_matrix,
    ) = orgInputMatrix(project)

    # calOptimalEquResult 在 t 时刻施加控制增量，生成 t+1 的绝对流量，
    # 因此 CSV 相邻两点之差正好对应本步控制量。
    control_rows: List[List[float]] = []
    upstream_gates = [project.canalMap[canal_id].upEntity.id for canal_id in project.calSequence]
    for step in range(project.timestepsize):
        control_rows.append(
            [
                float(flows[gate_id][step + 1] - flows[gate_id][step])
                for gate_id in upstream_gates
            ]
        )

    flow_series, x_matrix, upstream_levels = calOptimalEquResult(
        control_rows,
        upstream_level_initial,
        initial_flow,
        project,
        matrices,
        x_matrix,
        d_offtake,
        reference,
        matrix_q,
        matrix_r,
    )
    storageStateEquResult(flow_series, x_matrix, upstream_levels, project)

    gate_map = {gate.id: gate for gate in project.gateEntitys}
    gate_map["JZZ61"].flowseries = flows["JZZ61"].tolist()

    max_flow_error = 0.0
    for gate_id, expected in flows.items():
        actual = np.asarray(gate_map[gate_id].flowseries, dtype=float).reshape(-1)
        if len(actual) != len(expected):
            raise RuntimeError(
                "{} 输出流量长度错误：期望 {}，实际 {}。".format(
                    gate_id, len(expected), len(actual)
                )
            )
        max_flow_error = max(max_flow_error, float(np.max(np.abs(actual - expected))))

    for gate in project.gateEntitys:
        for label, values in (
            ("上游水位", gate.level_Upstream),
            ("下游水位", gate.level_Downstream),
            ("过闸流量", gate.flowseries),
        ):
            array = np.asarray(values, dtype=float).reshape(-1)
            if len(array) != len(times):
                raise RuntimeError(
                    "{}/{} 输出长度错误：期望 {}，实际 {}。".format(
                        gate.id, label, len(times), len(array)
                    )
                )
            if not np.all(np.isfinite(array)):
                raise RuntimeError("{}/{} 含 NaN 或无穷值。".format(gate.id, label))
    return project, max_flow_error, scenario_start, skipped_points


def _format_output(project) -> str:
    stream = io.StringIO()
    with redirect_stdout(stream):
        writeOutput(project)
    return stream.getvalue()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用水动力 CSV 过闸流量驱动积分时滞模型，并按现有优化回放格式输出。"
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="水动力输出 CSV")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="模型参数表 xlsx")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="工况输入 xlsx")
    parser.add_argument(
        "--start-clock",
        default="00:00",
        help="CSV 中开始模拟的钟表时刻，默认 00:00；之前预热段全部跳过",
    )
    parser.add_argument(
        "--output-text",
        type=Path,
        default=None,
        help="可选：把与控制台相同的制表符文本另存到文件",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    project, max_flow_error, scenario_start, skipped_points = replay(
        args.csv.resolve(),
        args.model.resolve(),
        args.input.resolve(),
        args.start_clock,
    )
    table = _format_output(project)
    print("=" * 88)
    print("积分时滞模型水位回放（不执行 ADMM/优化/水动力计算）")
    print("水动力流量文件: {}".format(args.csv.resolve()))
    print("模型参数文件: {}".format(args.model.resolve()))
    print("工况输入文件: {}".format(args.input.resolve()))
    print(
        "时间范围: {} -> {}, 步长={}min, 点数={}".format(
            project.time_range[0],
            project.time_range[-1],
            project.timestep,
            len(project.time_range),
        )
    )
    print("input 工况起点对齐到 CSV: {}".format(scenario_start.strftime("%Y-%m-%d %H:%M:%S")))
    print("已跳过 CSV 预热点数: {}（不参与模拟）".format(skipped_points))
    print("输出流量与 CSV 最大绝对误差: {:.3e} m3/s".format(max_flow_error))
    print("=" * 88)
    print("完整积分时滞模型回放结果")
    print(table, end="")
    if args.output_text is not None:
        output_path = args.output_text.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(table, encoding="utf-8-sig")
        print("结果文本已保存: {}".format(output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
