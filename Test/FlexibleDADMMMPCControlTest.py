"""基于 FlexibleDADMMControlTest 的水动力闭环滚动 MPC 入口。

每个 MPC 周期执行：
1. 由当前水动力状态和未来边界预测生成独立的临时输入窗口；
2. 调用原 FlexibleDADMMController 求解该窗口内的 ADMM 问题；
3. 只执行第一个控制周期的闸门流量；
4. 调用水动力模型，并把下一时刻实测/仿真水位作为下一轮初始状态；
5. 时域前移后重复上述过程。

本文件不修改原 ADMM 求解文件和原始工况 Excel。每次启动 MPC 时，
先备份并按原始工况重建水动力 INPUTFILE；单次运行内不再重置，
使各个滚动周期的已执行控制指令能够累积生效。
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import copy
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import openpyxl
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_PARENT = PROJECT_ROOT.parent
for import_root in (PROJECT_PARENT, PROJECT_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from ZhongxianProject_Storage.RealtimeScheduling.IdStateEquCalculation import (  # noqa: E402
    calOptimalEquResult,
    storageEndResult,
    storageStateEquResult,
)
from ZhongxianProject_Storage.Test.FlexibleDADMMControlTest import (  # noqa: E402
    FlexibleDADMMController,
)
TIME_SERIES_SHEETS = {
    "gate_levellimit": 2,
    "gate_flowlimit": 2,
    "intake_flowSeries": 3,
    "boundary_Level": 3,
    "boundary_Flowseries": 3,
}
DEFAULT_MPC_CONFIG_PATH = (
    PROJECT_ROOT / "data" / "MPC_C1" / "flexible_admm_config.json"
)


def _number(value) -> float:
    if isinstance(value, np.ndarray):
        return float(np.asarray(value).reshape(-1)[0])
    return float(value)


def _timestamp(value) -> pd.Timestamp:
    result = pd.Timestamp(value)
    if result.tzinfo is not None:
        result = result.tz_localize(None)
    return result


@dataclass
class MPCState:
    gate_flow: Dict[str, float] = field(default_factory=dict)
    gate_up_level: Dict[str, float] = field(default_factory=dict)
    gate_down_level: Dict[str, float] = field(default_factory=dict)
    gate_previous_up_level: Dict[str, float] = field(default_factory=dict)
    # 增量时滞模型在当前MPC执行末端预测的水位增量 x[1]。
    # 下一窗口用它和水动力反馈的绝对水位共同重构 DelayLevel，避免把
    # 水动力相邻采样差直接当成辨识模型的内部增量状态。
    gate_model_level_increment: Dict[str, float] = field(default_factory=dict)
    gate_delay_flow: Dict[str, List[float]] = field(default_factory=dict)
    intake_previous_flow: Dict[str, float] = field(default_factory=dict)


@dataclass
class ClosedLoopSample:
    time: pd.Timestamp
    flow: Dict[str, float]
    upstream_level: Dict[str, float]
    downstream_level: Dict[str, float]


@dataclass
class ADMMCycleTiming:
    cycle: int
    window_begin: pd.Timestamp
    iteration_count: int
    final_iteration: int
    iteration_seconds: float
    primal: float
    dual: float
    eps_primal: float
    eps_dual: float
    max_disagreement: float
    solve_status: str


class FlexibleDADMMMPCController:
    """以水动力反馈状态驱动原 D-ADMM 的滚动时域控制器。"""

    def __init__(
        self,
        config_path: Path,
        prediction_minutes: Optional[int] = None,
        execution_minutes: Optional[int] = None,
        mpc_end: Optional[str] = None,
        forecast_end: Optional[str] = None,
        hydro_root: Optional[Path] = None,
        hydro_input_start_row: Optional[int] = None,
        hydro_feedback_start_index: Optional[int] = None,
        max_cycles: Optional[int] = None,
        preflight: bool = False,
    ) -> None:
        self.config_path = config_path.resolve()
        with self.config_path.open("r", encoding="utf-8") as stream:
            self.base_config = json.load(stream)

        mpc = self.base_config.get("mpc", {})
        self.begin_time = _timestamp(self.base_config["begin_time"])
        base_end = _timestamp(self.base_config["end_time"])
        self.mpc_end = _timestamp(
            mpc_end
            or mpc.get("closed_loop_end_time", mpc.get("end_time", base_end))
        )
        self.forecast_end = _timestamp(
            forecast_end or mpc.get("forecast_end_time", base_end)
        )
        self.model_step_minutes = int(self.base_config.get("time_step_minutes", 5))
        self.control_step_minutes = int(
            self.base_config.get("control_step_minutes", 15)
        )
        self.prediction_minutes = int(
            prediction_minutes
            or mpc.get("prediction_horizon_minutes", 1440)
        )
        self.execution_minutes = int(
            execution_minutes
            or mpc.get("execution_step_minutes", self.model_step_minutes)
        )
        self.max_cycles = max_cycles
        self.preflight = preflight
        self.require_convergence = bool(mpc.get("require_convergence", True))
        copy_tolerance = mpc.get("max_copy_deviation_tolerance")
        self.max_copy_deviation_tolerance = (
            None if copy_tolerance is None else float(copy_tolerance)
        )
        self.solve_failure_policy = str(
            mpc.get("solve_failure_policy", "hold_last")
        ).lower()
        self.max_consecutive_solve_failures = int(
            mpc.get("max_consecutive_solve_failures", 1)
        )
        self.stop_on_feedback_constraint_violation = bool(
            mpc.get("stop_on_feedback_constraint_violation", True)
        )
        self.feedback_constraint_tolerance = float(
            mpc.get("feedback_constraint_tolerance", 1.0e-6)
        )
        self.feedback_flow_tolerance = float(
            mpc.get("feedback_flow_tolerance", 0.05)
        )
        self.steady_flow_infeasible_retry = bool(
            mpc.get("steady_flow_infeasible_retry", True)
        )
        self.steady_flow_retry_slack_weight = float(
            mpc.get("steady_flow_retry_slack_weight", 1.0)
        )
        self.steady_flow_retry_max_iterations = int(
            mpc.get("steady_flow_retry_max_iterations", 650)
        )
        self.steady_flow_retry_rho = float(
            mpc.get("steady_flow_retry_rho", self.base_config.get("rho", 1.0))
        )
        self.steady_flow_retry_disable_quadratic_target = bool(
            mpc.get("steady_flow_retry_disable_quadratic_target", True)
        )
        self.steady_flow_retry_rho_balance_enabled = bool(
            mpc.get("steady_flow_retry_rho_balance_enabled", True)
        )
        self.cold_retry_on_warm_start_nonconvergence = bool(
            mpc.get("cold_retry_on_warm_start_nonconvergence", True)
        )
        self.worker_timeout_retries = int(
            mpc.get("worker_timeout_retries", 1)
        )
        print_admm_result_value = mpc.get("print_each_admm_result", False)
        if not isinstance(print_admm_result_value, bool):
            raise ValueError("mpc.print_each_admm_result 必须是 true 或 false。")
        self.print_each_admm_result = print_admm_result_value
        # 仅累计每代ADMM记录中的elapsed_seconds，不包含窗口文件生成、
        # 控制器/QP缓存构建、局部可行初始化、回放或水动力计算。
        self.admm_cycle_timings: List[ADMMCycleTiming] = []
        self._active_admm_cycle = 0
        self._active_admm_iteration_count = 0
        self._active_admm_iteration_seconds = 0.0
        self._active_admm_attempt_count = 0
        self._first_mpc_admm_attempts: List[Tuple[str, List[object]]] = []

        if self.execution_minutes <= 0 or self.prediction_minutes <= 0:
            raise ValueError("MPC 预测时域和执行时长必须为正数。")
        if self.solve_failure_policy not in {"stop", "hold_last"}:
            raise ValueError("mpc.solve_failure_policy 只能是 stop 或 hold_last。")
        if self.max_consecutive_solve_failures < 1:
            raise ValueError("mpc.max_consecutive_solve_failures 必须至少为1。")
        if min(
            self.feedback_constraint_tolerance,
            self.feedback_flow_tolerance,
        ) < 0:
            raise ValueError("MPC反馈诊断阈值不能小于0。")
        if self.steady_flow_retry_slack_weight <= 0:
            raise ValueError("MPC稳态流量回退松弛权重必须大于0。")
        if self.steady_flow_retry_max_iterations < 1:
            raise ValueError("MPC稳态流量回退最大迭代数必须至少为1。")
        if self.steady_flow_retry_rho <= 0:
            raise ValueError("MPC稳态流量回退rho必须大于0。")
        if self.worker_timeout_retries < 0:
            raise ValueError("mpc.worker_timeout_retries 不能小于0。")
        if (
            self.max_copy_deviation_tolerance is not None
            and self.max_copy_deviation_tolerance < 0
        ):
            raise ValueError("MPC最大副本偏差有效性阈值不能小于0。")
        if self.execution_minutes % self.model_step_minutes:
            raise ValueError("MPC 执行时长必须是模型时间步长的整数倍。")
        if self.execution_minutes > self.control_step_minutes:
            raise ValueError("MPC执行时长不能超过ADMM控制步长。")
        if self.prediction_minutes < self.control_step_minutes:
            raise ValueError("MPC 预测时域不能短于一个控制步长。")
        if self.mpc_end <= self.begin_time:
            raise ValueError("MPC 结束时刻必须晚于开始时刻。")
        if self.forecast_end < self.mpc_end:
            raise ValueError("预测数据结束时刻不能早于 MPC 闭环结束时刻。")
        last_window_begin = self.mpc_end - pd.Timedelta(
            minutes=self.execution_minutes
        )
        self.required_forecast_end = last_window_begin + pd.Timedelta(
            minutes=self.prediction_minutes
        )
        if self.forecast_end < self.required_forecast_end:
            raise ValueError(
                "固定预测时域的数据覆盖不足：闭环运行至 "
                f"{self.mpc_end}、每轮预测 {self.prediction_minutes} min、"
                f"每轮执行 {self.execution_minutes} min 时，预测数据至少需要覆盖至 "
                f"{self.required_forecast_end}；当前只配置到 {self.forecast_end}。"
                "请扩展输入 Excel，并设置 mpc.forecast_end_time。"
            )

        data_dir = self.base_config.get("data_directory")
        if data_dir:
            data_dir_path = Path(data_dir)
            if not data_dir_path.is_absolute():
                data_dir_path = self.config_path.parent / data_dir_path
        else:
            data_dir_path = PROJECT_ROOT / "data" / "ADMM_C1"
        self.data_dir = data_dir_path.resolve()
        input_path = Path(self.base_config["input_file"])
        if not input_path.is_absolute():
            input_path = self.data_dir / input_path
        self.master_input_path = input_path.resolve()

        temp_root_value = mpc.get("temporary_directory", PROJECT_ROOT / "data" / "temp")
        temp_root_path = Path(temp_root_value)
        if not temp_root_path.is_absolute():
            temp_root_path = PROJECT_ROOT / temp_root_path
        self.temp_root = temp_root_path.resolve()

        self.hydro_root = (
            hydro_root
            or Path(mpc.get("hydrodynamic_root", PROJECT_ROOT / "data" / "hydrodynamic"))
        ).resolve()
        hydro = mpc.get("hydrodynamic", {})
        self.hydro_exe = self.hydro_root / hydro.get(
            "executable", "Hydrodynamic_model.exe"
        )
        self.hydro_input_dir = self.hydro_root / hydro.get(
            "input_directory", "INPUTFILE"
        )
        self.reset_hydrodynamic_inputs_on_start = bool(
            hydro.get("reset_from_scenario_on_start", False)
        )
        scenario_input_value = hydro.get("scenario_input_file")
        self.hydrodynamic_scenario_input_path: Optional[Path] = None
        if scenario_input_value:
            scenario_input_path = Path(scenario_input_value)
            if not scenario_input_path.is_absolute():
                scenario_input_path = self.data_dir / scenario_input_path
            self.hydrodynamic_scenario_input_path = scenario_input_path.resolve()
        if (
            self.reset_hydrodynamic_inputs_on_start
            and self.hydrodynamic_scenario_input_path is None
        ):
            raise ValueError(
                "已启用水动力输入自动重建，但未配置 "
                "mpc.hydrodynamic.scenario_input_file。"
            )
        self.hydro_output_csv = self.hydro_root / hydro.get(
            "output_csv", "OUTPUTFILE/dynamic_gate_result(COM).csv"
        )
        self.hydro_input_start_row = int(
            hydro_input_start_row
            if hydro_input_start_row is not None
            else hydro.get("input_start_row", 722)
        )
        # SluiceGate/SideOutFlow 只有1行表头，而 BOUNDARY 有10行说明。
        # input_start_row 以 SluiceGate_BY.txt 的物理行索引为基准。
        self.boundary_input_start_row = int(
            hydro.get(
                "boundary_input_start_row",
                self.hydro_input_start_row + int(hydro.get("boundary_row_offset", 9)),
            )
        )
        self.side_input_start_row = int(
            hydro.get("side_input_start_row", self.hydro_input_start_row)
        )
        self.hydro_input_step_seconds = int(hydro.get("input_step_seconds", 60))
        self.hydro_output_step_minutes = int(hydro.get("output_step_minutes", 5))
        feedback_stride = self.execution_minutes / self.hydro_output_step_minutes
        if not float(feedback_stride).is_integer():
            raise ValueError("MPC执行时长必须是水动力输出步长的整数倍。")
        if hydro_feedback_start_index is not None:
            # 兼容旧命令行参数：它表示“本轮第一次反馈行”。
            self.hydro_state_start_index = int(
                hydro_feedback_start_index - int(feedback_stride)
            )
        else:
            self.hydro_state_start_index = int(
                hydro.get("state_start_index", 144)
            )
        self.sluice_header_lines = int(hydro.get("sluice_header_lines", 1))
        self.side_header_lines = int(hydro.get("side_header_lines", 1))
        self.boundary_header_lines = int(hydro.get("boundary_header_lines", 10))
        self.boundary_type_row = int(hydro.get("boundary_type_row", 4))
        self.force_flow_boundaries = bool(
            hydro.get("force_flow_boundaries", True)
        )
        self.hydro_timeout_seconds = float(hydro.get("timeout_seconds", 600.0))
        self.hydro_poll_seconds = float(hydro.get("poll_seconds", 0.5))
        self.hydro_stable_checks = int(hydro.get("stable_checks", 2))
        if self.hydro_timeout_seconds <= 0 or self.hydro_poll_seconds <= 0:
            raise ValueError("水动力超时和轮询间隔必须大于0。")
        if self.hydro_stable_checks < 1:
            raise ValueError("水动力输出稳定检查次数必须至少为1。")
        self.sluice_encoding = str(hydro.get("text_encoding", "ansi"))
        self.sluice_gate_map = {
            str(key): str(value)
            for key, value in hydro.get("sluice_gate_map", {}).items()
        }
        self.fixed_hydro_gates = set(
            hydro.get("preserve_gates", self.base_config.get("fixed_gates", []))
        )
        self.samples: List[ClosedLoopSample] = []
        phase_switching = self.base_config.get("water_level_objective", {}).get(
            "phase_switching", {}
        )
        self.stable_adjustment_minutes = float(
            phase_switching.get("stable_adjustment_minutes", 0.0)
        )
        if self.stable_adjustment_minutes < 0:
            raise ValueError(
                "water_level_objective.phase_switching."
                "stable_adjustment_minutes 不能小于0。"
            )
        # 跨窗口保存水位阶段，只用于0.025/0.03 m进入-退出滞环；
        # 不改变水动力反馈状态、ADMM热启动或固定边界序列。
        self.water_level_stable_phase_active = False
        # 一次稳态阶段只建立一个绝对截止时刻。后续滚动窗口传递剩余
        # 时间，不再把stable_adjustment_minutes从头计算。
        self.stable_adjustment_deadline: Optional[pd.Timestamp] = None
        self.stable_hold_active = False
        self._backup_path: Optional[Path] = None
        self._pre_reset_backup_path: Optional[Path] = None
        self._last_feedback_level_trajectory: List[
            Tuple[int, Dict[str, float]]
        ] = []
        # 水动力流量只用于核对执行值，不能覆盖ID模型的流量状态。
        # 否则ID模型的deltaH与IniFlow/DelayFlow来自不同轨迹，会破坏
        # 增量守恒闭合并在稳态流量后留下非零水位增长率。
        self._last_feedback_gate_flow: Dict[str, float] = {}
        self._last_model_level_increment: Dict[str, float] = {}
        self.admm_prediction_diagnostics: List[Dict[str, object]] = []

    def _validate_hydrodynamic_layout(self) -> None:
        duration_minutes = int(
            (self.mpc_end - self.begin_time).total_seconds() // 60
        )
        if duration_minutes % self.execution_minutes:
            raise ValueError("MPC闭环时长必须是执行时长的整数倍。")
        cycle_count = duration_minutes // self.execution_minutes
        if cycle_count < 1:
            raise ValueError("MPC闭环周期数必须至少为1。")

        starts_and_headers = (
            ("SluiceGate_BY.txt", self.hydro_input_start_row, self.sluice_header_lines),
            ("SideOutFlow_BY.txt", self.side_input_start_row, self.side_header_lines),
            ("BOUNDARY.txt", self.boundary_input_start_row, self.boundary_header_lines),
        )
        physical_starts = {
            name: start - header_lines
            for name, start, header_lines in starts_and_headers
        }
        if len(set(physical_starts.values())) != 1:
            raise ValueError(
                "水动力输入起始时刻未对齐："
                + ", ".join(
                    f"{name}={minute}min"
                    for name, minute in physical_starts.items()
                )
            )

        for name, start, _ in starts_and_headers:
            path = self.hydro_input_dir / name
            if not path.exists():
                raise FileNotFoundError(f"找不到水动力输入文件：{path}")
            lines, _encoding = self._read_ansi_lines(path, self.sluice_encoding)
            final_rows = self._execution_rows(cycle_count - 1, start)
            if final_rows.stop > len(lines):
                raise ValueError(
                    f"{name} 长度不足：末轮需要到物理行索引 "
                    f"{final_rows.stop - 1}，文件只有 {len(lines)} 行。"
                )

        print(
            "水动力时间轴检查: 三类输入均从仿真第 "
            f"{next(iter(physical_starts.values()))} 分钟开始，"
            f"可覆盖 {cycle_count} 个MPC周期；反馈索引 "
            f"{self.hydro_state_start_index + self.execution_minutes // self.hydro_output_step_minutes}"
            f"→{self.hydro_state_start_index + cycle_count * self.execution_minutes // self.hydro_output_step_minutes}"
        )

    def _window_end(self, current: pd.Timestamp) -> pd.Timestamp:
        window_end = current + pd.Timedelta(minutes=self.prediction_minutes)
        if window_end > self.forecast_end:
            raise ValueError(
                f"{current} 对应的24小时预测窗口超过预测数据终点 "
                f"{self.forecast_end}。"
            )
        return window_end

    @staticmethod
    def _rows_by_id(sheet) -> Dict[str, int]:
        result: Dict[str, int] = {}
        for row in range(2, sheet.max_row + 1):
            value = sheet.cell(row, 1).value
            if value is not None:
                result[str(value).strip()] = row
        return result

    def _filter_time_sheet(
        self,
        sheet,
        time_column: int,
        begin: pd.Timestamp,
        end: pd.Timestamp,
    ) -> None:
        # 输入表的时间通常是“上一行 + TIME(0, 5, 0)”公式。openpyxl 不负责
        # 计算公式，而且删除窗口外行后公式引用还可能失效。因此先按每个对象的
        # 固定模型步长把时间固化为 datetime，再统一删除窗口外行。
        previous_by_entity: Dict[str, pd.Timestamp] = {}
        retained_rows: List[List[object]] = []
        for row in range(2, sheet.max_row + 1):
            entity = str(sheet.cell(row, 1).value or "").strip()
            raw = sheet.cell(row, time_column).value
            if not entity or raw is None:
                continue
            if isinstance(raw, str) and raw.startswith("="):
                if entity not in previous_by_entity:
                    raise ValueError(
                        f"{sheet.title} 第 {row} 行以时间公式开始，无法确定基准时刻。"
                    )
                moment = previous_by_entity[entity] + pd.Timedelta(
                    minutes=self.model_step_minutes
                )
            else:
                moment = _timestamp(raw)
            previous_by_entity[entity] = moment
            if begin <= moment <= end:
                values = [
                    sheet.cell(row, column).value
                    for column in range(1, sheet.max_column + 1)
                ]
                values[time_column - 1] = moment.to_pydatetime()
                retained_rows.append(values)
        # 一次性重建数据区，避免逐行 delete_rows 在大型 Excel 上呈平方级变慢。
        if sheet.max_row > 1:
            sheet.delete_rows(2, sheet.max_row - 1)
        for values in retained_rows:
            sheet.append(values)

    def _write_state_to_workbook(self, workbook, state: MPCState) -> None:
        # 闭环增量状态必须严格延续旧MPC的校正定义：
        # IniLevel(k)-DelayLevel(k)=deltaH_ID(k)。先在内存状态层校验，
        # 防止错误索引被静默写入下一ADMM窗口。
        for gate_id, model_increment in state.gate_model_level_increment.items():
            current_level = state.gate_up_level.get(gate_id)
            delay_level = state.gate_previous_up_level.get(gate_id)
            if current_level is None or delay_level is None:
                raise RuntimeError(
                    f"闸门 {gate_id} 缺少增量状态校正所需的水位。"
                )
            reconstructed = float(current_level) - float(delay_level)
            if not math.isclose(
                reconstructed,
                float(model_increment),
                rel_tol=1.0e-9,
                abs_tol=1.0e-10,
            ):
                raise RuntimeError(
                    f"闸门 {gate_id} 的增量状态错位："
                    f"IniLevel-DelayLevel={reconstructed:.12e}，"
                    f"deltaH_ID={float(model_increment):.12e}。"
                )

        if "boundary_IniFlow" in workbook.sheetnames:
            sheet = workbook["boundary_IniFlow"]
            for gate_id, value in state.gate_flow.items():
                row = self._rows_by_id(sheet).get(gate_id)
                if row:
                    sheet.cell(row, 3).value = float(value)

        if "boundary_DelayFlow" in workbook.sheetnames:
            sheet = workbook["boundary_DelayFlow"]
            rows = self._rows_by_id(sheet)
            for gate_id, values in state.gate_delay_flow.items():
                row = rows.get(gate_id)
                if row and values:
                    sheet.cell(row, 3).value = ",".join(
                        f"{float(value):.12g}" for value in values
                    )

        if "boundary_IniLevel" in workbook.sheetnames:
            sheet = workbook["boundary_IniLevel"]
            rows = self._rows_by_id(sheet)
            for gate_id, row in rows.items():
                if gate_id in state.gate_up_level:
                    sheet.cell(row, 3).value = float(state.gate_up_level[gate_id])
                if gate_id in state.gate_down_level:
                    sheet.cell(row, 4).value = float(state.gate_down_level[gate_id])

        if "boundary_DelayLevel" in workbook.sheetnames:
            sheet = workbook["boundary_DelayLevel"]
            rows = self._rows_by_id(sheet)
            for gate_id, value in state.gate_previous_up_level.items():
                row = rows.get(gate_id)
                if row:
                    sheet.cell(row, 3).value = float(value)

        if "boundary_DelayIntake" in workbook.sheetnames:
            sheet = workbook["boundary_DelayIntake"]
            rows = self._rows_by_id(sheet)
            for intake_id, value in state.intake_previous_flow.items():
                row = rows.get(intake_id)
                if row:
                    sheet.cell(row, 3).value = float(value)

    def _zero_initial_level_increment(self, workbook) -> None:
        """首个MPC窗口令DelayLevel等于同一初始时刻的IniLevel。"""

        if not {
            "boundary_IniLevel",
            "boundary_DelayLevel",
        }.issubset(workbook.sheetnames):
            return
        initial_sheet = workbook["boundary_IniLevel"]
        delay_sheet = workbook["boundary_DelayLevel"]
        initial_rows = self._rows_by_id(initial_sheet)
        delay_rows = self._rows_by_id(delay_sheet)
        for gate_id, delay_row in delay_rows.items():
            initial_row = initial_rows.get(gate_id)
            if initial_row is None:
                continue
            initial_level = initial_sheet.cell(initial_row, 3).value
            if initial_level is not None:
                delay_sheet.cell(delay_row, 3).value = initial_level

    def _make_window_files(
        self,
        directory: Path,
        current: pd.Timestamp,
        window_end: pd.Timestamp,
        state: Optional[MPCState],
    ) -> Tuple[Path, Path]:
        workbook = openpyxl.load_workbook(self.master_input_path)
        for sheet_name, time_column in TIME_SERIES_SHEETS.items():
            if sheet_name in workbook.sheetnames:
                self._filter_time_sheet(
                    workbook[sheet_name], time_column, current, window_end
                )
        if state is None:
            # 第一个窗口没有上一轮水动力反馈。按初始状态约定，00:00的
            # DelayLevel与IniLevel使用同一水位，使初始水位增量为零。
            self._zero_initial_level_increment(workbook)
        else:
            self._write_state_to_workbook(workbook, state)

        input_path = directory / f"mpc_input_{current:%Y%m%d_%H%M%S}.xlsx"
        workbook.save(input_path)
        workbook.close()

        config = copy.deepcopy(self.base_config)
        config["begin_time"] = current.strftime("%Y-%m-%d %H:%M:%S")
        config["end_time"] = window_end.strftime("%Y-%m-%d %H:%M:%S")
        config["input_file"] = str(input_path)
        parameter_path = Path(config["parameter_file"])
        if not parameter_path.is_absolute():
            parameter_path = self.data_dir / parameter_path
        config["parameter_file"] = str(parameter_path.resolve())
        config["data_directory"] = str(self.data_dir)
        phase_switching = config.setdefault("water_level_objective", {}).setdefault(
            "phase_switching", {}
        )
        phase_switching["previous_stable_phase"] = bool(
            self.water_level_stable_phase_active
        )
        if self.stable_adjustment_deadline is None:
            remaining_minutes = self.stable_adjustment_minutes
            hold_active = False
        else:
            remaining_minutes = max(
                0.0,
                (
                    self.stable_adjustment_deadline - current
                ).total_seconds()
                / 60.0,
            )
            hold_active = bool(
                self.stable_hold_active or remaining_minutes <= 1.0e-9
            )
        # 运行时字段只写入自动生成的临时JSON，基础JSON格式保持不变。
        phase_switching["stable_adjustment_remaining_minutes"] = float(
            remaining_minutes
        )
        phase_switching["stable_hold_active"] = hold_active
        config.pop("mpc", None)
        if self.max_copy_deviation_tolerance is not None:
            # 最大副本偏差与原始/对偶残差共同组成严格停止条件。
            config["early_stop_max_disagreement"] = float(
                self.max_copy_deviation_tolerance
            )

        config_path = directory / f"mpc_config_{current:%Y%m%d_%H%M%S}.json"
        config_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return config_path, input_path

    def _update_stable_adjustment_state(
        self,
        controller: FlexibleDADMMController,
        current: pd.Timestamp,
    ) -> None:
        """根据本轮真实反馈水位维护一次性稳态调整截止时间。"""

        was_stable = self.water_level_stable_phase_active
        is_stable = bool(
            controller.water_level_phase_switching_enabled
            and not controller.water_level_recovery_active
        )

        if not is_stable:
            if self.stable_adjustment_deadline is not None:
                reason = (
                    "预测窗口内检测到流量扰动"
                    if controller.last_disturbance_step is not None
                    else (
                        "当前最大水位目标偏差"
                        f"={controller.initial_max_target_error:.6f} m "
                        f"超过±{controller.active_phase_deadband:g} m"
                    )
                )
                print(
                    "  稳态调整计时取消: "
                    f"{reason}；原截止时刻={self.stable_adjustment_deadline}"
                )
            self.stable_adjustment_deadline = None
            self.stable_hold_active = False
        elif not was_stable or self.stable_adjustment_deadline is None:
            self.stable_adjustment_deadline = current + pd.Timedelta(
                minutes=self.stable_adjustment_minutes
            )
            self.stable_hold_active = self.stable_adjustment_minutes <= 1.0e-9
            print(
                "  进入稳态流量调整阶段: "
                f"起点={current}, 一次性调整时长="
                f"{self.stable_adjustment_minutes:g} min, "
                f"固定截止时刻={self.stable_adjustment_deadline}"
            )
        elif current >= self.stable_adjustment_deadline:
            if not self.stable_hold_active:
                print(
                    "  一次性稳态调整时间结束，进入流量保持阶段: "
                    f"截止时刻={self.stable_adjustment_deadline}"
                )
            self.stable_hold_active = True

        self.water_level_stable_phase_active = is_stable

    def _replay(self, controller: FlexibleDADMMController) -> None:
        # 固定边界闸（例如 JZZ61）的 flowseries 已由 boundary_Flowseries
        # 读取为完整的绝对流量序列。storageEndResult 面向普通控制闸，
        # 会把 control_matrix 中的增量再次累加到基值上；若用于固定边界，
        # 就会把同一次边界阶跃重复施加。回放水位状态后必须恢复原始的
        # 绝对边界序列。
        fixed_absolute_series = {
            gate_id: list(controller.gate_by_id[gate_id].flowseries)
            for gate_id in controller.fixed_gates
            if gate_id in controller.gate_by_id
        }
        try:
            control_matrix = controller._global_control_matrix()
            flow_series, x_matrix, upstream_levels = calOptimalEquResult(
                control_matrix,
                controller.upstream_level_initial,
                controller.initial_flow,
                controller.project,
                controller.matrices,
                controller.x_initial,
                controller.d_offtake,
                controller.reference,
                controller.matrix_q,
                controller.matrix_r,
            )
            storageStateEquResult(
                flow_series, x_matrix, upstream_levels, controller.project
            )
            end_gate = controller.project.gateEntitys[-1]
            storageEndResult(
                end_gate, control_matrix, end_gate.flowseries[0], controller.project
            )
        finally:
            for gate_id, values in fixed_absolute_series.items():
                controller.gate_by_id[gate_id].flowseries = values

    def _diagnose_admm_prediction(
        self,
        controller: FlexibleDADMMController,
        current: pd.Timestamp,
    ) -> None:
        """直接检查ADMM完整模型回放的24小时预测水位是否末端漂移。"""

        horizon_steps = controller.project.timestepsize
        tail_steps = max(2, int(round(360 / self.model_step_minutes)))
        tail_start = max(0, horizon_steps - tail_steps)
        worst: Optional[Dict[str, object]] = None
        for canal_index, canal_id in enumerate(controller.project.calSequence):
            history = controller.x_initial[canal_index]
            if len(history) < horizon_steps + 1:
                raise RuntimeError(
                    f"渠池 {canal_id} 的ADMM回放状态长度不足："
                    f"需要{horizon_steps + 1}，实际{len(history)}。"
                )
            levels = np.asarray(
                [_number(state[0, 0]) for state in history[: horizon_steps + 1]],
                dtype=float,
            )
            increments = np.asarray(
                [_number(state[1, 0]) for state in history[: horizon_steps + 1]],
                dtype=float,
            )
            tail_levels = levels[tail_start:]
            hours = np.arange(tail_levels.size, dtype=float) * (
                self.model_step_minutes / 60.0
            )
            slope = float(np.polyfit(hours, tail_levels, 1)[0])
            record: Dict[str, object] = {
                "window": current,
                "canal": canal_id,
                "tail_drift": float(tail_levels[-1] - tail_levels[0]),
                "tail_slope": slope,
                "terminal_increment": float(increments[-1]),
                "max_tail_increment": float(
                    np.max(np.abs(increments[tail_start:]))
                ),
            }
            if worst is None or abs(slope) > abs(float(worst["tail_slope"])):
                worst = record
        if worst is not None:
            self.admm_prediction_diagnostics.append(worst)
            print(
                "  ADMM预测末6小时漂移检查: 最不利渠池="
                f"{worst['canal']}, 水位首末差="
                f"{float(worst['tail_drift']):+.6e}m, 线性斜率="
                f"{float(worst['tail_slope']):+.6e}m/h, 终端deltaH="
                f"{float(worst['terminal_increment']):+.6e}m"
            )

    def _initial_state(self, controller: FlexibleDADMMController) -> MPCState:
        state = MPCState()
        for gate in controller.project.gateEntitys:
            state.gate_flow[gate.id] = _number(gate.flowseries[0])
            if gate.level_Upstream:
                state.gate_up_level[gate.id] = _number(gate.level_Upstream[0])
                # 首个窗口的DelayLevel已在临时输入中与IniLevel对齐；这里
                # 再保持同一约定，避免闭环状态与实际求解输入不一致。
                state.gate_previous_up_level[gate.id] = _number(
                    gate.level_Upstream[0]
                )
            if gate.level_Downstream:
                state.gate_down_level[gate.id] = _number(gate.level_Downstream[0])
            state.gate_delay_flow[gate.id] = [
                _number(value) for value in getattr(gate, "ini_FlowDelay", [])
            ]
        for intake in controller.project.intakeEntitys:
            state.intake_previous_flow[intake.id] = _number(
                getattr(intake, "ini_intakeDelay", 0.0)
            )
        return state

    def _predicted_next_state(
        self,
        controller: FlexibleDADMMController,
        old_state: MPCState,
    ) -> MPCState:
        step_count = self.execution_minutes // self.model_step_minutes
        next_state = MPCState()
        for gate in controller.project.gateEntitys:
            index = min(step_count, len(gate.flowseries) - 1)
            next_state.gate_flow[gate.id] = _number(gate.flowseries[index])
            if gate.level_Upstream:
                level_index = min(index, len(gate.level_Upstream) - 1)
                next_state.gate_up_level[gate.id] = _number(
                    gate.level_Upstream[level_index]
                )
            if gate.level_Downstream:
                level_index = min(index, len(gate.level_Downstream) - 1)
                next_state.gate_down_level[gate.id] = _number(
                    gate.level_Downstream[level_index]
                )
            next_state.gate_previous_up_level[gate.id] = old_state.gate_up_level.get(
                gate.id, next_state.gate_up_level.get(gate.id, math.nan)
            )

            history = list(old_state.gate_delay_flow.get(gate.id, []))
            # 新窗口当前时刻是旧窗口的 k=step_count。DelayFlow[0]
            # 表示当前时刻的前一模型步流量 q(k-1)，不能写成当前流量
            # q(k)。30 min保持控制时二者经常相等，会掩盖这个一拍错位；
            # 15 min滚动时则会在每个窗口边界周期性注入错误增量。
            executed = [
                _number(gate.flowseries[min(i, len(gate.flowseries) - 1)])
                for i in range(0, step_count)
            ]
            for value in executed:
                history.insert(0, value)
            original_length = len(old_state.gate_delay_flow.get(gate.id, []))
            next_state.gate_delay_flow[gate.id] = history[:original_length]

        for intake in controller.project.intakeEntitys:
            values = getattr(intake, "intake_FlowSeries", [])
            if values:
                # ini_intakeDelay同样表示当前时刻之前一拍的分水流量。
                index = min(max(step_count - 1, 0), len(values) - 1)
                next_state.intake_previous_flow[intake.id] = _number(values[index])
            else:
                next_state.intake_previous_flow[intake.id] = (
                    old_state.intake_previous_flow.get(intake.id, 0.0)
                )

        # x_matrix按“渠池i、时刻k”存储，x[1]是该渠池下游闸前
        # 水位的单步增量。执行时长为execution_minutes、模型步长为
        # model_step_minutes时取k=step_count；5 min滚动时即取x[1]。
        # 映射目标必须是渠池的
        # downEntity，不能按gate_order直接平移，否则会错一个闸门。
        for canal_index, canal_id in enumerate(controller.project.calSequence):
            canal = controller.project.canalMap[canal_id]
            state_history = controller.x_initial[canal_index]
            state_index = min(step_count, len(state_history) - 1)
            if state_index < 1:
                continue
            increment = _number(state_history[state_index][1, 0])
            if not math.isfinite(increment):
                raise RuntimeError(
                    f"渠池 {canal_id} 在执行末端的模型水位增量不是有限数。"
                )
            next_state.gate_model_level_increment[canal.downEntity.id] = increment
        return next_state

    def _held_next_state(
        self,
        controller: FlexibleDADMMController,
        old_state: MPCState,
    ) -> MPCState:
        """求解失败时保持所有闸流量，仅推进延迟历史和外部分水过程。"""

        step_count = self.execution_minutes // self.model_step_minutes
        next_state = copy.deepcopy(old_state)
        # 本轮没有新的优化轨迹时，不能把ID增量状态强行清零；否则下一
        # 窗口会退化成 DelayLevel=IniLevel，破坏闭环增量状态连续性。
        # 保持上一拍已经执行并校正过的模型增量，水动力反馈后仍按
        # DelayLevel=H_hydro-deltaH_ID 重构下一窗口初始状态。
        next_state.gate_model_level_increment = dict(
            old_state.gate_model_level_increment
        )
        for gate_id, flow in old_state.gate_flow.items():
            history = list(old_state.gate_delay_flow.get(gate_id, []))
            for _ in range(step_count):
                history.insert(0, float(flow))
            original_length = len(old_state.gate_delay_flow.get(gate_id, []))
            next_state.gate_delay_flow[gate_id] = history[:original_length]
            current_level = old_state.gate_up_level.get(
                gate_id, old_state.gate_previous_up_level.get(gate_id, math.nan)
            )
            model_increment = next_state.gate_model_level_increment.get(gate_id)
            if model_increment is not None and math.isfinite(current_level):
                next_state.gate_previous_up_level[gate_id] = (
                    float(current_level) - float(model_increment)
                )
            else:
                next_state.gate_previous_up_level[gate_id] = current_level

        for intake in controller.project.intakeEntitys:
            values = getattr(intake, "intake_FlowSeries", [])
            if values:
                index = min(max(step_count - 1, 0), len(values) - 1)
                next_state.intake_previous_flow[intake.id] = _number(values[index])
        return next_state

    def _diagnose_feedback_state(
        self,
        controller: FlexibleDADMMController,
        state: MPCState,
        cycle_index: int,
    ) -> float:
        """检查水动力反馈的数值有效性及下一时刻水位硬约束违规。"""

        for label, mapping in (
            ("流量", state.gate_flow),
            ("闸前水位", state.gate_up_level),
            ("闸后水位", state.gate_down_level),
        ):
            invalid = [key for key, value in mapping.items() if not math.isfinite(value)]
            if invalid:
                raise RuntimeError(
                    f"第 {cycle_index + 1} 轮水动力反馈含非有限{label}：{invalid}"
                )

        violations: List[Tuple[float, str]] = []
        step_count = self.execution_minutes // self.model_step_minutes
        trajectory = self._last_feedback_level_trajectory or [
            (step_count, dict(state.gate_up_level))
        ]
        # 检查本轮执行区间内的每一个模型时刻，而不只检查30分钟末端。
        # 水位硬约束对应各渠池末端闸的闸前水位，因此首闸不参与检查。
        for model_index, levels in trajectory:
            for gate in controller.project.gateEntitys[1:]:
                if gate.id not in levels or not gate.level_limit:
                    continue
                value = levels[gate.id]
                if not math.isfinite(value):
                    raise RuntimeError(
                        f"第 {cycle_index + 1} 轮水动力反馈在模型步 "
                        f"{model_index} 含非有限闸前水位：{gate.id}={value}"
                    )
                limit_index = min(model_index, len(gate.level_limit) - 1)
                lower, upper = gate.level_limit[limit_index]
                violation = max(
                    _number(lower) - value,
                    value - _number(upper),
                    0.0,
                )
                if violation > self.feedback_constraint_tolerance:
                    moment = controller.project.time_range[
                        min(model_index, len(controller.project.time_range) - 1)
                    ]
                    violations.append(
                        (violation, f"{gate.id}@{moment}")
                    )
        violations.sort(reverse=True)
        max_violation = violations[0][0] if violations else 0.0
        if violations:
            details = ", ".join(
                f"{gate_id}:{violation:.4f}m"
                for violation, gate_id in violations[:5]
            )
            print(
                f"  警告: 水动力反馈在本轮执行区间内超出水位硬约束，"
                f"最大违规={max_violation:.6f}m；{details}"
            )
        else:
            print("  水动力反馈约束检查: 无水位硬约束违规")

        flow_deviations: List[Tuple[float, str, float, float]] = []
        for gate in controller.project.gateEntitys:
            if gate.id not in self._last_feedback_gate_flow or not gate.flowseries:
                continue
            index = min(step_count, len(gate.flowseries) - 1)
            commanded = _number(gate.flowseries[index])
            actual = self._last_feedback_gate_flow[gate.id]
            deviation = abs(actual - commanded)
            if deviation > self.feedback_flow_tolerance:
                flow_deviations.append(
                    (deviation, gate.id, commanded, actual)
                )
        flow_deviations.sort(reverse=True)
        if flow_deviations:
            details = ", ".join(
                f"{gate_id}:指令={commanded:.4f},实际={actual:.4f},"
                f"偏差={deviation:.4f}"
                for deviation, gate_id, commanded, actual in flow_deviations[:5]
            )
            print(f"  警告: 水动力实际流量与MPC执行值不一致；{details}")
        else:
            print("  水动力流量反馈检查: 实际Q与MPC执行值一致")
        return max_violation

    def _snapshot_hydrodynamic_inputs(self, prefix: str) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup = self.hydro_root / f"{prefix}_{stamp}"
        backup.mkdir(parents=True, exist_ok=False)
        for name in (
            "INITIAL_STATUS.txt",
            "SluiceGate_BY.txt",
            "SideOutFlow_BY.txt",
            "BOUNDARY.txt",
        ):
            source = self.hydro_input_dir / name
            if source.exists():
                shutil.copy2(source, backup / name)
        return backup

    def _backup_hydrodynamic_inputs(self) -> None:
        if self._backup_path is not None:
            return
        backup = self._snapshot_hydrodynamic_inputs("mpc_input_backup")
        self._backup_path = backup
        print(f"水动力输入备份: {backup}")

    @staticmethod
    def _read_ansi_lines(path: Path, preferred: str) -> Tuple[List[str], str]:
        candidates = [preferred, "mbcs", "gb18030", "utf-8-sig"]
        for encoding in candidates:
            try:
                return path.read_text(encoding=encoding).splitlines(True), encoding
            except (UnicodeDecodeError, LookupError):
                continue
        raise UnicodeError(f"无法识别水动力文本编码：{path}")

    @staticmethod
    def _scenario_values_by_id(
        workbook, sheet_name: str, value_columns: Sequence[int]
    ) -> Dict[str, Tuple[float, ...]]:
        if sheet_name not in workbook.sheetnames:
            raise KeyError(f"原始工况缺少工作表：{sheet_name}")
        sheet = workbook[sheet_name]
        result: Dict[str, Tuple[float, ...]] = {}
        for row_index, row_values in enumerate(
            sheet.iter_rows(min_row=2, values_only=True), start=2
        ):
            entity = str(row_values[0] or "").strip()
            if not entity:
                continue
            values = []
            for column in value_columns:
                value = row_values[column - 1]
                if value is None:
                    raise ValueError(
                        f"{sheet_name} 第 {row_index} 行第 {column} 列为空。"
                    )
                values.append(float(value))
            result[entity] = tuple(values)
        if not result:
            raise ValueError(f"原始工况工作表 {sheet_name} 没有有效数据。")
        return result

    def _scenario_time_series(
        self,
        workbook,
        sheet_name: str,
        time_column: int,
        value_column: int,
    ) -> Dict[str, Tuple[List[pd.Timestamp], List[float]]]:
        if sheet_name not in workbook.sheetnames:
            raise KeyError(f"原始工况缺少工作表：{sheet_name}")
        sheet = workbook[sheet_name]
        previous_by_entity: Dict[str, pd.Timestamp] = {}
        points: Dict[str, List[Tuple[pd.Timestamp, float]]] = {}
        for row_index, row_values in enumerate(
            sheet.iter_rows(min_row=2, values_only=True), start=2
        ):
            entity = str(row_values[0] or "").strip()
            raw_time = row_values[time_column - 1]
            raw_value = row_values[value_column - 1]
            if not entity or raw_time is None or raw_value is None:
                continue
            if isinstance(raw_time, str) and raw_time.startswith("="):
                if entity not in previous_by_entity:
                    raise ValueError(
                        f"{sheet_name} 第 {row_index} 行以时间公式开始，"
                        "无法确定基准时刻。"
                    )
                moment = previous_by_entity[entity] + pd.Timedelta(
                    minutes=self.model_step_minutes
                )
            else:
                if isinstance(raw_time, (int, float)):
                    raw_time = openpyxl.utils.datetime.from_excel(
                        raw_time, workbook.epoch
                    )
                moment = _timestamp(raw_time)
            previous = previous_by_entity.get(entity)
            if previous is not None and moment <= previous:
                raise ValueError(
                    f"{sheet_name}/{entity} 的时间序列在第 {row_index} 行"
                    "未严格递增。"
                )
            previous_by_entity[entity] = moment
            points.setdefault(entity, []).append((moment, float(raw_value)))

        result: Dict[str, Tuple[List[pd.Timestamp], List[float]]] = {}
        for entity, entity_points in points.items():
            result[entity] = (
                [point[0] for point in entity_points],
                [point[1] for point in entity_points],
            )
        if not result:
            raise ValueError(f"原始工况工作表 {sheet_name} 没有有效时间序列。")
        return result

    @staticmethod
    def _scenario_series_value(
        series: Tuple[List[pd.Timestamp], List[float]], moment: pd.Timestamp
    ) -> float:
        moments, values = series
        index = bisect_right(moments, moment) - 1
        if index < 0:
            return float(values[0])
        return float(values[min(index, len(values) - 1)])

    @staticmethod
    def _format_hydrodynamic_value(value: float) -> str:
        if abs(value) < 1.0e-14:
            value = 0.0
        return f"{float(value):.12g}"

    def _build_hydrodynamic_baseline(
        self,
    ) -> Dict[Path, Tuple[List[str], str]]:
        scenario_path = self.hydrodynamic_scenario_input_path
        if scenario_path is None or not scenario_path.exists():
            raise FileNotFoundError(f"找不到水动力原始工况 Excel：{scenario_path}")

        required_files = (
            "INITIAL_STATUS.txt",
            "SluiceGate_BY.txt",
            "SideOutFlow_BY.txt",
            "BOUNDARY.txt",
        )
        paths = {name: self.hydro_input_dir / name for name in required_files}
        for name, path in paths.items():
            if not path.exists():
                raise FileNotFoundError(f"找不到待重建的水动力输入文件：{path}")

        workbook = openpyxl.load_workbook(
            scenario_path, data_only=False, read_only=True
        )
        try:
            initial_flows = self._scenario_values_by_id(
                workbook, "boundary_IniFlow", (3,)
            )
            initial_levels = self._scenario_values_by_id(
                workbook, "boundary_IniLevel", (3, 4)
            )
            initial_intakes = self._scenario_values_by_id(
                workbook, "boundary_DelayIntake", (3,)
            )
            intake_series = self._scenario_time_series(
                workbook, "intake_flowSeries", 3, 4
            )
            boundary_series = self._scenario_time_series(
                workbook, "boundary_Flowseries", 3, 4
            )
        finally:
            workbook.close()

        gate_order = list(initial_flows)
        if len(gate_order) < 2:
            raise ValueError("boundary_IniFlow 至少需要包含首、末两座闸门。")
        head_gate = gate_order[0]
        tail_gate = gate_order[-1]
        internal_gates = [
            gate_id
            for gate_id in gate_order[1:]
            if gate_id not in set(self.base_config.get("fixed_gates", []))
        ]
        if tail_gate not in boundary_series:
            raise KeyError(
                f"boundary_Flowseries 缺少固定末端闸门 {tail_gate}。"
            )

        rows_per_model_step = (
            self.model_step_minutes * 60 // self.hydro_input_step_seconds
        )
        if rows_per_model_step <= 0 or (
            self.model_step_minutes * 60
        ) % self.hydro_input_step_seconds:
            raise ValueError("模型步长必须是水动力输入步长的整数倍。")

        rebuilt: Dict[Path, Tuple[List[str], str]] = {}

        # INITIAL_STATUS：首边界流量/末边界水位、内部闸前后水位、首边界水位。
        status_path = paths["INITIAL_STATUS.txt"]
        status_lines, status_encoding = self._read_ansi_lines(
            status_path, self.sluice_encoding
        )
        expected_status_lines = 5 + len(internal_gates)
        if len(status_lines) < expected_status_lines:
            raise ValueError(
                f"INITIAL_STATUS.txt 行数不足：需要至少 {expected_status_lines} 行，"
                f"实际 {len(status_lines)} 行。"
            )
        boundary_values = status_lines[1].rstrip("\r\n").split("\t")
        while len(boundary_values) < 2:
            boundary_values.append("")
        boundary_values[0] = self._format_hydrodynamic_value(
            initial_flows[head_gate][0]
        )
        boundary_values[1] = self._format_hydrodynamic_value(
            initial_levels[tail_gate][0]
        )
        status_lines[1] = "\t".join(boundary_values) + "\n"
        for offset, gate_id in enumerate(internal_gates):
            if gate_id not in initial_levels:
                raise KeyError(f"boundary_IniLevel 缺少闸门 {gate_id}。")
            row_index = 3 + offset
            values = status_lines[row_index].rstrip("\r\n").split("\t")
            while len(values) < 3:
                values.append("")
            values[1] = self._format_hydrodynamic_value(
                initial_levels[gate_id][0]
            )
            values[2] = self._format_hydrodynamic_value(
                initial_levels[gate_id][1]
            )
            status_lines[row_index] = "\t".join(values) + "\n"
        upstream_row = 4 + len(internal_gates)
        values = status_lines[upstream_row].rstrip("\r\n").split("\t")
        if not values:
            values = [""]
        values[0] = self._format_hydrodynamic_value(
            initial_levels[head_gate][0]
        )
        status_lines[upstream_row] = "\t".join(values) + "\n"
        rebuilt[status_path] = (status_lines, status_encoding)

        # 所有闸门在预热段和尚未执行的控制段均恢复为原始初始流量。
        sluice_path = paths["SluiceGate_BY.txt"]
        sluice_lines, sluice_encoding = self._read_ansi_lines(
            sluice_path, self.sluice_encoding
        )
        sluice_headers = sluice_lines[0].rstrip("\r\n").split("\t")
        if len(sluice_headers) != len(internal_gates):
            raise ValueError(
                "SluiceGate_BY.txt 列数与原始工况内部可控闸门数不一致："
                f"{len(sluice_headers)} != {len(internal_gates)}。"
            )
        initial_internal_values = [
            self._format_hydrodynamic_value(initial_flows[gate_id][0])
            for gate_id in internal_gates
        ]
        for row_index in range(self.sluice_header_lines, len(sluice_lines)):
            sluice_lines[row_index] = "\t".join(initial_internal_values) + "\n"
        rebuilt[sluice_path] = (sluice_lines, sluice_encoding)

        # 分水：预热段取 DelayIntake；00:00 锚点及以后取原始5分钟过程，
        # 按当前控制写入约定展开为1分钟分段常值，序列结束后保持末值。
        intake_path = paths["SideOutFlow_BY.txt"]
        intake_lines, intake_encoding = self._read_ansi_lines(
            intake_path, self.sluice_encoding
        )
        intake_headers = intake_lines[0].rstrip("\r\n").split("\t")
        intake_columns: Dict[str, int] = {}
        for intake_id in initial_intakes:
            column = self._match_header(intake_headers, intake_id)
            if column is not None:
                intake_columns[intake_id] = column
        if len(intake_columns) != len(intake_headers):
            missing_headers = [
                header
                for column, header in enumerate(intake_headers)
                if column not in set(intake_columns.values())
            ]
            raise ValueError(
                "SideOutFlow_BY.txt 存在无法与原始工况匹配的列："
                + ", ".join(missing_headers)
            )
        intake_anchor_row = self.side_input_start_row - 1
        for row_index in range(self.side_header_lines, len(intake_lines)):
            values = intake_lines[row_index].rstrip("\r\n").split("\t")
            while len(values) < len(intake_headers):
                values.append("")
            if row_index < intake_anchor_row:
                moment = None
            elif row_index == intake_anchor_row:
                moment = self.begin_time
            else:
                model_index = (
                    (row_index - self.side_input_start_row)
                    // rows_per_model_step
                    + 1
                )
                moment = self.begin_time + pd.Timedelta(
                    minutes=model_index * self.model_step_minutes
                )
            for intake_id, column in intake_columns.items():
                if moment is None:
                    flow = initial_intakes[intake_id][0]
                else:
                    series = intake_series.get(intake_id)
                    flow = (
                        self._scenario_series_value(series, moment)
                        if series is not None
                        else initial_intakes[intake_id][0]
                    )
                values[column] = self._format_hydrodynamic_value(flow)
            intake_lines[row_index] = "\t".join(values) + "\n"
        rebuilt[intake_path] = (intake_lines, intake_encoding)

        # 上游边界保持原始首闸流量；下游边界预热取初始值，控制阶段
        # 使用 boundary_Flowseries，并保持与5分钟模型/1分钟水动力的锚点一致。
        boundary_path = paths["BOUNDARY.txt"]
        boundary_lines, boundary_encoding = self._read_ansi_lines(
            boundary_path, self.sluice_encoding
        )
        boundary_types = boundary_lines[self.boundary_type_row].rstrip(
            "\r\n"
        ).split("\t")
        while len(boundary_types) < 2:
            boundary_types.append("")
        boundary_types[0] = "0"
        boundary_types[1] = "0"
        boundary_lines[self.boundary_type_row] = (
            "\t".join(boundary_types) + "\n"
        )
        boundary_anchor_row = self.boundary_input_start_row - 1
        for row_index in range(self.boundary_header_lines, len(boundary_lines)):
            values = boundary_lines[row_index].rstrip("\r\n").split("\t")
            while len(values) < 2:
                values.append("")
            if row_index < boundary_anchor_row:
                tail_flow = initial_flows[tail_gate][0]
            elif row_index == boundary_anchor_row:
                tail_flow = self._scenario_series_value(
                    boundary_series[tail_gate], self.begin_time
                )
            else:
                model_index = (
                    (row_index - self.boundary_input_start_row)
                    // rows_per_model_step
                    + 1
                )
                moment = self.begin_time + pd.Timedelta(
                    minutes=model_index * self.model_step_minutes
                )
                tail_flow = self._scenario_series_value(
                    boundary_series[tail_gate], moment
                )
            values[0] = self._format_hydrodynamic_value(
                initial_flows[head_gate][0]
            )
            values[1] = self._format_hydrodynamic_value(tail_flow)
            boundary_lines[row_index] = "\t".join(values) + "\n"
        rebuilt[boundary_path] = (boundary_lines, boundary_encoding)
        return rebuilt

    def _reset_hydrodynamic_inputs_from_scenario(self) -> None:
        rebuilt = self._build_hydrodynamic_baseline()
        self._pre_reset_backup_path = self._snapshot_hydrodynamic_inputs(
            "mpc_input_pre_reset_backup"
        )
        for path, (lines, encoding) in rebuilt.items():
            path.write_text("".join(lines), encoding=encoding)
        print(
            "水动力输入已从原始工况自动重建: "
            f"{self.hydrodynamic_scenario_input_path}"
        )
        print(f"重建前水动力输入备份: {self._pre_reset_backup_path}")

    def _execution_rows(
        self, cycle_index: int, start_row: Optional[int] = None
    ) -> range:
        seconds = self.execution_minutes * 60
        if seconds % self.hydro_input_step_seconds:
            raise ValueError("MPC 执行时长必须是水动力输入时间步长的整数倍。")
        count = seconds // self.hydro_input_step_seconds
        start = (
            self.hydro_input_start_row if start_row is None else int(start_row)
        ) + cycle_index * count
        return range(start, start + count)

    @staticmethod
    def _match_header(headers: Sequence[str], requested: str) -> Optional[int]:
        requested = requested.strip()
        for index, header in enumerate(headers):
            if header.strip() == requested:
                return index
        for index, header in enumerate(headers):
            if header.strip().startswith(requested + "-"):
                return index
        return None

    def _write_hydro_controls(
        self,
        controller: FlexibleDADMMController,
        next_state: MPCState,
        cycle_index: int,
    ) -> None:
        self._backup_hydrodynamic_inputs()
        seconds_per_model_step = self.model_step_minutes * 60
        if seconds_per_model_step % self.hydro_input_step_seconds:
            raise ValueError("模型时间步长必须是水动力输入步长的整数倍。")
        rows_per_model_step = seconds_per_model_step // self.hydro_input_step_seconds

        def scheduled_gate_flow(gate_id: str, row_offset: int) -> float:
            """按离散模型步长向水动力写入本轮实际执行的绝对流量。"""

            model_index = row_offset // rows_per_model_step + 1
            gate = controller.gate_by_id.get(gate_id)
            series = getattr(gate, "flowseries", []) if gate is not None else []
            if series:
                return _number(series[min(model_index, len(series) - 1)])
            return float(next_state.gate_flow[gate_id])

        sluice_rows = self._execution_rows(
            cycle_index, self.hydro_input_start_row
        )

        sluice_path = self.hydro_input_dir / "SluiceGate_BY.txt"
        lines, encoding = self._read_ansi_lines(sluice_path, self.sluice_encoding)
        headers = lines[0].rstrip("\r\n").split("\t")
        gate_map = dict(self.sluice_gate_map)
        if not gate_map:
            # 首闸 JZZ48 由 BOUNDARY.txt 接收；固定末端边界（如 JZZ61）
            # 不属于 SluiceGate_BY 的可控闸列。
            controlled = [
                gate_id
                for gate_id in controller.gate_order[1:]
                if gate_id not in self.fixed_hydro_gates
            ]
            if len(controlled) != len(headers):
                raise ValueError(
                    "无法自动建立 JZZ49... 与 SluiceGate_BY 表头的对应关系；"
                    "请在配置 mpc.hydrodynamic.sluice_gate_map 中显式配置。"
                )
            gate_map = dict(zip(controlled, headers))
        for row_offset, row_index in enumerate(sluice_rows):
            if row_index >= len(lines):
                raise IndexError(f"SluiceGate_BY.txt 不含第 {row_index} 行。")
            values = lines[row_index].rstrip("\r\n").split("\t")
            for gate_id, header in gate_map.items():
                if gate_id in self.fixed_hydro_gates or gate_id not in next_state.gate_flow:
                    continue
                column = self._match_header(headers, header)
                if column is None:
                    raise KeyError(f"SluiceGate_BY.txt 中找不到列：{header}")
                values[column] = f"{scheduled_gate_flow(gate_id, row_offset):.12g}"
            lines[row_index] = "\t".join(values) + "\n"
        sluice_path.write_text("".join(lines), encoding=encoding)

        boundary_path = self.hydro_input_dir / "BOUNDARY.txt"
        lines, encoding = self._read_ansi_lines(boundary_path, self.sluice_encoding)
        head_gate = controller.gate_order[0]
        tail_gate = controller.gate_order[-1]
        if self.force_flow_boundaries:
            if self.boundary_type_row >= len(lines):
                raise IndexError(
                    f"BOUNDARY.txt 不含边界类型行 {self.boundary_type_row}。"
                )
            boundary_types = lines[self.boundary_type_row].rstrip("\r\n").split("\t")
            if len(boundary_types) < 2:
                boundary_types = lines[self.boundary_type_row].split()
            if len(boundary_types) < 2:
                raise ValueError("BOUNDARY.txt 边界类型行至少需要两列。")
            boundary_types[0] = "0"
            boundary_types[1] = "0"
            lines[self.boundary_type_row] = "\t".join(boundary_types) + "\n"
        boundary_rows = self._execution_rows(
            cycle_index, self.boundary_input_start_row
        )
        for row_offset, row_index in enumerate(boundary_rows):
            if row_index >= len(lines):
                raise IndexError(f"BOUNDARY.txt 不含第 {row_index} 行。")
            values = lines[row_index].rstrip("\r\n").split("\t")
            if len(values) < 2:
                values = lines[row_index].split()
            values[0] = f"{scheduled_gate_flow(head_gate, row_offset):.12g}"
            values[1] = f"{scheduled_gate_flow(tail_gate, row_offset):.12g}"
            lines[row_index] = "\t".join(values) + "\n"
        boundary_path.write_text("".join(lines), encoding=encoding)

        intake_path = self.hydro_input_dir / "SideOutFlow_BY.txt"
        lines, encoding = self._read_ansi_lines(intake_path, self.sluice_encoding)
        headers = lines[0].rstrip("\r\n").split("\t")
        intake_by_id = {
            intake.id: intake for intake in controller.project.intakeEntitys
        }
        side_rows = self._execution_rows(cycle_index, self.side_input_start_row)
        for row_offset, row_index in enumerate(side_rows):
            if row_index >= len(lines):
                raise IndexError(f"SideOutFlow_BY.txt 不含第 {row_index} 行。")
            values = lines[row_index].rstrip("\r\n").split("\t")
            model_index = row_offset // rows_per_model_step + 1
            for intake_id, fallback_flow in next_state.intake_previous_flow.items():
                column = self._match_header(headers, intake_id)
                if column is not None:
                    intake = intake_by_id.get(intake_id)
                    series = getattr(intake, "intake_FlowSeries", []) if intake else []
                    flow = (
                        _number(series[min(model_index, len(series) - 1)])
                        if series
                        else fallback_flow
                    )
                    values[column] = f"{flow:.12g}"
            lines[row_index] = "\t".join(values) + "\n"
        intake_path.write_text("".join(lines), encoding=encoding)

    def _run_hydrodynamic(self, cycle_index: int) -> None:
        if not self.hydro_exe.exists():
            raise FileNotFoundError(f"找不到水动力程序：{self.hydro_exe}")
        self.hydro_output_csv.parent.mkdir(parents=True, exist_ok=True)
        if self.hydro_output_csv.exists():
            self.hydro_output_csv.unlink()

        process = subprocess.Popen(
            [str(self.hydro_exe)],
            cwd=str(self.hydro_exe.parent),
        )
        deadline = time.monotonic() + self.hydro_timeout_seconds
        previous_size: Optional[int] = None
        stable_count = 0
        feedback_stride = self.execution_minutes // self.hydro_output_step_minutes
        required_data_index = (
            self.hydro_state_start_index + (cycle_index + 1) * feedback_stride
        )

        def output_contains_required_feedback() -> bool:
            if not self.hydro_output_csv.exists():
                return False
            # CSV有两行复合表头；required_data_index是pandas数据区的零基索引。
            required_physical_lines = required_data_index + 3
            with self.hydro_output_csv.open("rb") as stream:
                return sum(1 for _line in stream) >= required_physical_lines

        try:
            while time.monotonic() < deadline:
                if self.hydro_output_csv.exists():
                    current_size = self.hydro_output_csv.stat().st_size
                    if current_size > 0 and current_size == previous_size:
                        stable_count += 1
                    else:
                        stable_count = 0
                    previous_size = current_size
                    if (
                        stable_count >= self.hydro_stable_checks
                        and output_contains_required_feedback()
                    ):
                        return
                exit_code = process.poll()
                if exit_code is not None:
                    if exit_code != 0:
                        raise RuntimeError(
                            f"水动力程序异常退出，exit_code={exit_code}。"
                        )
                    if not output_contains_required_feedback():
                        raise RuntimeError(
                            "水动力程序已退出，但输出没有覆盖本轮所需反馈行 "
                            f"{required_data_index}。"
                        )
                    return
                time.sleep(self.hydro_poll_seconds)
            raise TimeoutError(
                f"水动力计算超过 {self.hydro_timeout_seconds:.1f}s，"
                f"仍未得到稳定输出：{self.hydro_output_csv}"
            )
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10.0)

    @staticmethod
    def _find_column(frame: pd.DataFrame, gate_id: str, quantity: str):
        for column in frame.columns:
            top = str(column[0]).strip()
            lower = str(column[1]).strip()
            if top.startswith(gate_id + "-") and lower == quantity:
                return column
        return None

    @staticmethod
    def _find_boundary_column(frame: pd.DataFrame, token: str):
        for column in frame.columns:
            if token in str(column[1]):
                return column
        return None

    def _hydrodynamic_feedback(
        self,
        controller: FlexibleDADMMController,
        predicted: MPCState,
        cycle_index: int,
    ) -> MPCState:
        frame = None
        for encoding in (self.sluice_encoding, "mbcs", "gb18030", "utf-8-sig"):
            try:
                frame = pd.read_csv(
                    self.hydro_output_csv, header=[0, 1], encoding=encoding
                )
                break
            except (UnicodeDecodeError, LookupError):
                continue
        if frame is None:
            raise UnicodeError(f"无法识别水动力输出编码：{self.hydro_output_csv}")
        stride = self.execution_minutes / self.hydro_output_step_minutes
        if not float(stride).is_integer():
            raise ValueError("MPC 执行时长必须是水动力输出步长的整数倍。")
        window_start_index = self.hydro_state_start_index + cycle_index * int(stride)
        current_index = window_start_index + int(stride)
        if current_index >= len(frame):
            raise IndexError(
                f"水动力输出只有 {len(frame)} 行，无法读取第 {current_index} 行反馈。"
            )
        level_delay_stride = self.model_step_minutes / self.hydro_output_step_minutes
        if not float(level_delay_stride).is_integer():
            raise ValueError("模型步长必须是水动力输出步长的整数倍。")
        previous_level_index = current_index - int(level_delay_stride)
        if previous_level_index < 0:
            raise IndexError("水动力输出缺少当前反馈时刻之前的一个水位时刻。")

        state = copy.deepcopy(predicted)
        upper_flow = self._find_boundary_column(frame, "上边界Q")
        upper_boundary = self._find_boundary_column(frame, "上边界Z")
        lower_flow = self._find_boundary_column(frame, "下边界Q")
        lower_boundary = self._find_boundary_column(frame, "下边界Z")

        gate_feedback_columns = {
            gate_id: (
                self._find_column(frame, gate_id, "Q"),
                self._find_column(frame, gate_id, "Zup"),
                self._find_column(frame, gate_id, "Zdown"),
            )
            for gate_id in controller.gate_order
        }
        output_rows_per_model_step = int(level_delay_stride)
        step_count = self.execution_minutes // self.model_step_minutes
        feedback_trajectory: List[Tuple[int, Dict[str, float]]] = []
        for model_index in range(1, step_count + 1):
            row_index = window_start_index + model_index * output_rows_per_model_step
            if row_index >= len(frame):
                raise IndexError(
                    f"水动力输出只有 {len(frame)} 行，无法读取本轮模型步 "
                    f"{model_index} 对应的第 {row_index} 行。"
                )
            levels: Dict[str, float] = {}
            for gate_id, (_flow_column, up_column, _down_column) in (
                gate_feedback_columns.items()
            ):
                if up_column is not None:
                    levels[gate_id] = float(frame.iloc[row_index][up_column])
            if lower_boundary is not None:
                levels[controller.gate_order[-1]] = float(
                    frame.iloc[row_index][lower_boundary]
                )
            feedback_trajectory.append((model_index, levels))
        self._last_feedback_level_trajectory = feedback_trajectory

        # 保持旧MPC的状态校正原则：水动力Q仅用于执行偏差诊断；下一
        # ADMM窗口的IniFlow和DelayFlow继续使用ID模型已经执行的轨迹。
        # 这样H_hydro、deltaH_ID和ID流量历史构成一致的增量状态。
        actual_gate_flow: Dict[str, float] = {}

        for gate_id in controller.gate_order:
            flow_column, up_column, down_column = gate_feedback_columns[gate_id]
            if flow_column is not None:
                actual_gate_flow[gate_id] = float(
                    frame.iloc[current_index][flow_column]
                )
            if up_column is not None:
                state.gate_up_level[gate_id] = float(frame.iloc[current_index][up_column])
                # 暂存实际前一采样水位。对属于渠池下游端的闸门，将在所有
                # 边界反馈写完后，用模型预测增量重构DelayLevel。
                state.gate_previous_up_level[gate_id] = float(
                    frame.iloc[previous_level_index][up_column]
                )
            if down_column is not None:
                state.gate_down_level[gate_id] = float(
                    frame.iloc[current_index][down_column]
                )

        head = controller.gate_order[0]
        tail = controller.gate_order[-1]
        if upper_flow is not None:
            actual_gate_flow[head] = float(frame.iloc[current_index][upper_flow])
        if upper_boundary is not None:
            value = float(frame.iloc[current_index][upper_boundary])
            previous = float(frame.iloc[previous_level_index][upper_boundary])
            # 上边界Z对应首渠池上游，即JZZ48闸后/下游侧水位；不能同时
            # 当成JZZ48闸前水位。
            state.gate_down_level[head] = value
            state.gate_previous_up_level[head] = previous
        if lower_flow is not None:
            actual_gate_flow[tail] = float(frame.iloc[current_index][lower_flow])
        if lower_boundary is not None:
            value = float(frame.iloc[current_index][lower_boundary])
            previous = float(frame.iloc[previous_level_index][lower_boundary])
            # 下边界Z用于最后渠池末端状态，即JZZ61闸前/上游侧水位；
            # JZZ61闸后水位没有独立测量时保留预测值，不能强行令两侧相等。
            state.gate_up_level[tail] = value
            state.gate_previous_up_level[tail] = previous

        # 可控闸继续沿用ID模型已执行轨迹，避免把水动力数值误差混入
        # 增量模型；但固定流量边界是外生输入，下一窗口的 IniFlow 必须
        # 使用水动力实际执行的绝对边界值，不能保留上一窗口的旧值。
        for gate_id in self.fixed_hydro_gates:
            if gate_id in actual_gate_flow:
                state.gate_flow[gate_id] = float(actual_gate_flow[gate_id])

        # 采用旧MPC中已经验证过的增量状态校正思路：
        #   IniLevel(k)   = H_hydro(k)
        #   DelayLevel(k) = H_hydro(k) - deltaH_model(k)
        # 因而新窗口的初始增量仍为deltaH_model(k)，同时绝对水位锚定到
        # 水动力反馈。只处理各渠池downEntity；首闸若不是任何渠池的
        # 下游端，则保留实际前一采样值，且不会进入这些渠池的x[1]状态。
        for gate_id, model_increment in state.gate_model_level_increment.items():
            current_level = state.gate_up_level.get(gate_id)
            if current_level is None or not math.isfinite(current_level):
                continue
            state.gate_previous_up_level[gate_id] = (
                float(current_level) - float(model_increment)
            )
        self._last_model_level_increment = dict(
            state.gate_model_level_increment
        )
        self._last_feedback_gate_flow = actual_gate_flow
        return state

    def _preheated_initial_state(
        self,
        controller: FlexibleDADMMController,
    ) -> MPCState:
        """读取预热结束0:00水位，首窗IniLevel和DelayLevel取同一时刻。"""

        initial = self._initial_state(controller)
        feedback = self._hydrodynamic_feedback(controller, initial, -1)

        # 预热只校正首次MPC的水位状态。闸门初始流量、流量延迟历史和
        # 分水延迟仍使用原始工况Excel，避免把水动力数值误差混入调度输入。
        initial.gate_up_level = dict(feedback.gate_up_level)
        initial.gate_down_level = dict(feedback.gate_down_level)
        initial.gate_previous_up_level = dict(feedback.gate_up_level)
        initial.gate_model_level_increment = {}
        return initial

    def _record(self, time_value: pd.Timestamp, state: MPCState) -> None:
        self.samples.append(
            ClosedLoopSample(
                time=time_value,
                flow=dict(state.gate_flow),
                upstream_level=dict(state.gate_up_level),
                downstream_level=dict(state.gate_down_level),
            )
        )

    @staticmethod
    def _shift_admm_vector(values: np.ndarray, slots: int) -> np.ndarray:
        vector = np.asarray(values, dtype=float).reshape(-1)
        if vector.size == 0 or slots <= 0:
            return vector.copy()
        if slots >= vector.size:
            return np.full_like(vector, vector[-1])
        return np.concatenate(
            [vector[slots:], np.full(slots, vector[-1], dtype=float)]
        )

    def _shift_admm_warm_start(self, snapshot: Optional[dict]) -> Optional[dict]:
        """把上一窗口的ADMM序列向前移动本轮已执行的控制槽。"""

        if snapshot is None:
            return None
        if self.execution_minutes % self.control_step_minutes:
            return None
        slots = self.execution_minutes // self.control_step_minutes
        return {
            "copy_values": {
                key: self._shift_admm_vector(values, slots)
                for key, values in snapshot["copy_values"].items()
            },
            "edge_consensus": {
                key: self._shift_admm_vector(values, slots)
                for key, values in snapshot["edge_consensus"].items()
            },
            "scaled_dual": {
                key: self._shift_admm_vector(values, slots)
                for key, values in snapshot["scaled_dual"].items()
            },
            "rho": float(snapshot["rho"]),
        }

    def _next_admm_warm_start(
        self, controller: FlexibleDADMMController
    ) -> Optional[dict]:
        if self.execution_minutes % self.control_step_minutes:
            return None
        snapshot = {
            "copy_values": {
                key: values.copy() for key, values in controller.copy_values.items()
            },
            "edge_consensus": {
                key: values.copy()
                for key, values in controller.edge_consensus.items()
            },
            "scaled_dual": {
                key: values.copy() for key, values in controller.scaled_dual.items()
            },
            "rho": float(
                controller.history[-1].rho if controller.history else controller.rho
            ),
        }
        return self._shift_admm_warm_start(snapshot)

    def _print_cycle_result(
        self,
        cycle: int,
        current: pd.Timestamp,
        controller: FlexibleDADMMController,
        state: MPCState,
        solve_status: str,
    ) -> None:
        if controller.history:
            last = controller.history[-1]
            admm_text = (
                f"ADMM迭代={last.iteration}, r={last.primal:.3e}, "
                f"s={last.dual:.3e}"
            )
        else:
            admm_text = "ADMM未产生残差记录"
        print(
            f"MPC周期 {cycle + 1}: {current} -> "
            f"{current + pd.Timedelta(minutes=self.execution_minutes)}, "
            f"{admm_text}, 策略={solve_status}"
        )
        print(
            "  执行流量: "
            + ", ".join(
                f"{gate_id}={state.gate_flow[gate_id]:.4f}"
                for gate_id in controller.gate_order
            )
        )
        print(
            "  水动力反馈闸前水位: "
            + ", ".join(
                f"{gate_id}={state.gate_up_level.get(gate_id, float('nan')):.4f}"
                for gate_id in controller.gate_order
            )
        )
        if self._last_model_level_increment:
            gate_id, increment = max(
                self._last_model_level_increment.items(),
                key=lambda item: abs(item[1]),
            )
            print(
                "  增量状态校正: DelayLevel=当前水动力水位-模型预测增量; "
                f"本轮最大|deltaH_model|={abs(increment):.6e}m ({gate_id})"
            )

    def print_closed_loop_result(self) -> None:
        if not self.samples:
            return
        gate_order = list(self.samples[0].flow)
        print("\nMPC闭环结果")
        print("名称\t" + "\t".join(str(sample.time) for sample in self.samples))
        for gate_id in gate_order:
            print(gate_id)
            print(
                "上游水位\t"
                + "\t".join(
                    f"{sample.upstream_level.get(gate_id, float('nan')):.8f}"
                    for sample in self.samples
                )
            )
            print(
                "下游水位\t"
                + "\t".join(
                    f"{sample.downstream_level.get(gate_id, float('nan')):.8f}"
                    for sample in self.samples
                )
            )
            print(
                "过闸流量\t"
                + "\t".join(
                    f"{sample.flow.get(gate_id, float('nan')):.8f}"
                    for sample in self.samples
                )
            )

    def _steady_flow_retry_config(self, config_path: Path) -> Path:
        """仅放松稳态流量等式；水位和控制硬约束保持不变。"""

        with config_path.open("r", encoding="utf-8") as stream:
            config = json.load(stream)
        control = config.setdefault("control_objective", {})
        control["steady_flow_allow_slack"] = True
        control["steady_flow_slack_weight"] = (
            self.steady_flow_retry_slack_weight
        )
        if self.steady_flow_retry_disable_quadratic_target:
            # 松弛变量已经度量末端稳态误差；回退阶段不再同时叠加
            # steady_flow_weight * error^2，避免流量误差被重复惩罚并
            # 在数值尺度上压过水位稳定目标。
            control["steady_flow_weight"] = 0.0
        control.pop("steady_flow_max_slack", None)
        # 回退阶段使用独立初始rho；是否继续残差平衡由配置明确控制。
        # 不能无条件把rho锁在较小值，否则两侧水位目标冲突较强时，
        # 公共边副本可能长期拉不齐。
        config["rho"] = self.steady_flow_retry_rho
        config["dual_step_size"] = self.steady_flow_retry_rho
        consensus = config.setdefault("consensus_admm", {})
        rho_balance = consensus.setdefault("rho_balance", {})
        rho_balance["enabled"] = self.steady_flow_retry_rho_balance_enabled
        config["max_iterations"] = max(
            int(config.get("max_iterations", 1)),
            self.steady_flow_retry_max_iterations,
        )
        retry_path = config_path.with_name(
            f"{config_path.stem}_steady_flow_retry.json"
        )
        retry_path.write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return retry_path

    @staticmethod
    def _warm_start_at_rho(
        warm_start: Optional[dict], target_rho: float
    ) -> Optional[dict]:
        """切换rho时保持未缩放对偶 lambda=rho*y 不变。"""

        if warm_start is None:
            return None
        adjusted = copy.deepcopy(warm_start)
        source_rho = float(adjusted.get("rho", target_rho))
        if source_rho <= 0 or target_rho <= 0:
            raise ValueError("ADMM热启动rho必须为正数。")
        dual_scale = source_rho / target_rho
        adjusted["scaled_dual"] = {
            key: np.asarray(values, dtype=float) * dual_scale
            for key, values in adjusted["scaled_dual"].items()
        }
        adjusted["rho"] = float(target_rho)
        return adjusted

    @staticmethod
    def _is_steady_flow_infeasibility(error: Exception) -> bool:
        message = str(error).lower()
        return "infeasible" in message or "不存在满足当前硬约束" in str(error)

    def _begin_admm_cycle_timing(self, cycle: int) -> None:
        self._active_admm_cycle = cycle
        self._active_admm_iteration_count = 0
        self._active_admm_iteration_seconds = 0.0
        self._active_admm_attempt_count = 0

    def _record_admm_attempt(
        self,
        controller: FlexibleDADMMController,
        history_start: int,
    ) -> None:
        records = list(controller.history[history_start:])
        self._active_admm_attempt_count += 1
        self._active_admm_iteration_count += len(records)
        self._active_admm_iteration_seconds += sum(
            float(record.elapsed_seconds) for record in records
        )
        if self._active_admm_cycle == 1:
            self._first_mpc_admm_attempts.append(
                (f"求解尝试 {self._active_admm_attempt_count}", records)
            )

    def _finish_admm_cycle_timing(
        self,
        cycle: int,
        current: pd.Timestamp,
        controller: FlexibleDADMMController,
        solve_status: str,
    ) -> None:
        last = controller.history[-1] if controller.history else None
        self.admm_cycle_timings.append(
            ADMMCycleTiming(
                cycle=cycle,
                window_begin=current,
                iteration_count=self._active_admm_iteration_count,
                final_iteration=int(last.iteration) if last is not None else 0,
                iteration_seconds=self._active_admm_iteration_seconds,
                primal=float(last.primal) if last is not None else math.nan,
                dual=float(last.dual) if last is not None else math.nan,
                eps_primal=(
                    float(last.eps_primal) if last is not None else math.nan
                ),
                eps_dual=float(last.eps_dual) if last is not None else math.nan,
                max_disagreement=(
                    float(last.max_disagreement) if last is not None else math.nan
                ),
                solve_status=solve_status,
            )
        )

    def _print_admm_iteration_timing_summary(self) -> None:
        print("\nMPC滚动窗口ADMM纯迭代耗时统计")
        print(
            "窗口 | 窗口起始时刻        | 累计迭代次数 | 最终代数 | "
            "ADMM纯迭代耗时/s |   原始残差 r   |   对偶残差 s   | "
            " eps_pri  | eps_dual  | 最大副本偏差 | 策略"
        )
        for item in self.admm_cycle_timings:
            print(
                f"{item.cycle:4d} | {item.window_begin} | "
                f"{item.iteration_count:12d} | {item.final_iteration:8d} | "
                f"{item.iteration_seconds:16.6f} | "
                f"{item.primal:14.6e} | {item.dual:14.6e} | "
                f"{item.eps_primal:9.3e} | {item.eps_dual:9.3e} | "
                f"{item.max_disagreement:12.6e} | {item.solve_status}"
            )
        total_iterations = sum(
            item.iteration_count for item in self.admm_cycle_timings
        )
        total_seconds = sum(
            item.iteration_seconds for item in self.admm_cycle_timings
        )
        cycle_count = len(self.admm_cycle_timings)
        average_seconds = total_seconds / cycle_count if cycle_count else 0.0
        print(
            f"合计: MPC窗口数={cycle_count}, ADMM迭代总次数={total_iterations}, "
            f"ADMM纯迭代总耗时={total_seconds:.6f}s, "
            f"平均每窗口={average_seconds:.6f}s"
        )

    def _print_first_mpc_admm_residuals(self) -> None:
        print("\n第一次MPC窗口的ADMM完整迭代残差")
        print(
            "迭代 |   原始残差 r   |   对偶残差 s   |  eps_pri  |  eps_dual "
            "| 最大副本偏差 |    rho    | 水位权重 | 重算 | 用时/s"
        )
        printed = False
        show_attempt_labels = len(self._first_mpc_admm_attempts) > 1
        for label, records in self._first_mpc_admm_attempts:
            if not records:
                continue
            if show_attempt_labels:
                print(f"[{label}]")
            for record in records:
                FlexibleDADMMController._print_residual(record)
            printed = True
        if not printed:
            print("第一次MPC窗口未产生ADMM残差记录。")

    def _solve_with_worker_timeout_retries(
        self,
        controller: FlexibleDADMMController,
        config_path: Path,
        warm_start: Optional[dict],
    ) -> FlexibleDADMMController:
        """工作进程失联时重建整组QP缓存，并完整重算当前ADMM窗口。"""

        for retry in range(self.worker_timeout_retries + 1):
            attempted_controller = controller
            history_start = len(attempted_controller.history)
            try:
                attempted_controller.solve(warm_start=warm_start)
                return attempted_controller
            except TimeoutError as error:
                if retry >= self.worker_timeout_retries:
                    raise
                print(
                    "  警告: ADMM并行工作进程返回超时；原工作进程已终止，"
                    f"正在重建QP缓存并完整重算当前窗口（{retry + 1}/"
                    f"{self.worker_timeout_retries}）。原因: {error}"
                )
                controller = FlexibleDADMMController(config_path)
            finally:
                self._record_admm_attempt(attempted_controller, history_start)
        raise RuntimeError("ADMM工作进程超时重试流程异常结束。")

    def run(self) -> None:
        print("=" * 88)
        print("水动力反馈 D-ADMM-MPC")
        print(f"基础配置: {self.config_path}")
        print(f"基础输入: {self.master_input_path}")
        print(f"MPC临时文件根目录: {self.temp_root}")
        print(
            f"预测时域={self.prediction_minutes} min, "
            f"执行时长={self.execution_minutes} min, "
            f"闭环区间={self.begin_time} 至 {self.mpc_end}"
        )
        print(
            f"预测数据区间终点={self.forecast_end}, "
            f"末轮窗口至少需要至={self.required_forecast_end}"
        )
        print(
            f"水动力输入起始行: sluice/side={self.hydro_input_start_row}/"
            f"{self.side_input_start_row}, boundary={self.boundary_input_start_row}; "
            f"求解失败策略={self.solve_failure_policy}"
        )
        print(
            f"连续求解失败上限={self.max_consecutive_solve_failures}, "
            "水动力反馈越界即停止="
            f"{self.stop_on_feedback_constraint_violation}"
        )
        print(
            "每个MPC窗口的ADMM完整预测结果输出="
            f"{self.print_each_admm_result}"
        )
        print(
            "稳态流量调整计时: 跨窗口一次性倒计时, "
            f"总时长={self.stable_adjustment_minutes:g} min；"
            "水位退出死区或检测到新扰动时取消并重新等待进入"
        )
        print(
            "稳态流量不可行自动回退="
            f"{self.steady_flow_infeasible_retry}, "
            f"slack_weight={self.steady_flow_retry_slack_weight:g}, "
            f"初始rho={self.steady_flow_retry_rho:g}, "
            "rho残差平衡="
            f"{self.steady_flow_retry_rho_balance_enabled}, "
            "取消重复稳态二次项="
            f"{self.steady_flow_retry_disable_quadratic_target}, "
            f"回退最大迭代数={self.steady_flow_retry_max_iterations}"
        )
        print(f"水动力模型: {self.hydro_exe}")
        print(
            "MPC解有效性: 原始残差、对偶残差"
            + (
                "和最大副本偏差同时满足；最大副本偏差 <= "
                f"{self.max_copy_deviation_tolerance:.6g}"
                if self.max_copy_deviation_tolerance is not None
                else "（未额外限制最大副本偏差）"
            )
        )
        if self.reset_hydrodynamic_inputs_on_start:
            if self.preflight:
                self._build_hydrodynamic_baseline()
                print(
                    "水动力原始工况重建预检: 通过（预检模式未写入文件）, "
                    f"来源={self.hydrodynamic_scenario_input_path}"
                )
            else:
                self._reset_hydrodynamic_inputs_from_scenario()
        else:
            print("水动力输入启动重建: 未启用")
        self._validate_hydrodynamic_layout()
        print("=" * 88)

        state: Optional[MPCState] = None
        current = self.begin_time
        cycle = 0
        consecutive_solve_failures = 0
        admm_warm_start: Optional[dict] = None
        self.temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="flexible_dadmm_mpc_", dir=self.temp_root
        ) as temp:
            temp_dir = Path(temp)
            while current < self.mpc_end:
                if self.max_cycles is not None and cycle >= self.max_cycles:
                    break
                window_end = self._window_end(current)
                if window_end - current < pd.Timedelta(
                    minutes=self.control_step_minutes
                ):
                    print("剩余预测时域不足一个控制步，MPC结束。")
                    break

                window_config, window_input = self._make_window_files(
                    temp_dir, current, window_end, state
                )
                print(
                    f"\n构建MPC窗口 {cycle + 1}: {current} 至 {window_end} "
                    f"({window_input.name})"
                )
                controller = FlexibleDADMMController(window_config)
                if state is None:
                    if not self.preflight:
                        print(
                            "首次MPC前水动力预热: 运行原始工况并读取0:00水位..."
                        )
                        self._run_hydrodynamic(-1)
                        state = self._preheated_initial_state(controller)
                        # 第一次临时输入最初由原始Excel生成；获得真实0:00
                        # 预热水位后重新生成，使IniLevel与DelayLevel均取0:00。
                        window_config, window_input = self._make_window_files(
                            temp_dir, current, window_end, state
                        )
                        controller = FlexibleDADMMController(window_config)
                        print(
                            "首次MPC初始水位已更新: "
                            "boundary_IniLevel=boundary_DelayLevel=预热0:00水位"
                        )
                    else:
                        state = self._initial_state(controller)
                    self._record(current, state)
                if self.preflight:
                    print("预检通过：窗口输入、状态矩阵和 ADMM 子系统均可正常构建。")
                    return

                # controller 已使用本轮真实反馈水位完成阶段判定。MPC在此
                # 保存固定截止时刻；下一窗口只传递剩余时间，不重新计时。
                # 流量是否到稳态仍仅用于诊断，不参与阶段切换或提前保持。
                self._update_stable_adjustment_state(controller, current)

                solve_status = "optimized"
                next_admm_warm_start = admm_warm_start
                active_config_path = window_config
                self._begin_admm_cycle_timing(cycle + 1)
                try:
                    try:
                        controller = self._solve_with_worker_timeout_retries(
                            controller, window_config, admm_warm_start
                        )
                    except RuntimeError as primary_error:
                        if not (
                            self.steady_flow_infeasible_retry
                            and self._is_steady_flow_infeasibility(primary_error)
                        ):
                            raise
                        print(
                            "  当前窗口精确稳态流量等式不可行，"
                            "保持全部水位/控制硬约束，改用最小稳态流量"
                            "松弛重新求解。"
                        )
                        retry_config = self._steady_flow_retry_config(
                            window_config
                        )
                        active_config_path = retry_config
                        controller = FlexibleDADMMController(retry_config)
                        retry_warm_start = self._warm_start_at_rho(
                            admm_warm_start, self.steady_flow_retry_rho
                        )
                        controller = self._solve_with_worker_timeout_retries(
                            controller, retry_config, retry_warm_start
                        )
                        solve_status = "optimized(steady-flow-slack-retry)"
                    if (
                        self.require_convergence
                        and not controller.converged
                        and admm_warm_start is not None
                        and self.cold_retry_on_warm_start_nonconvergence
                    ):
                        print(
                            "  当前窗口带热启动ADMM未收敛，保持模型、约束、"
                            "rho和停止标准不变，清空跨窗口热启动重算一次。"
                        )
                        controller = FlexibleDADMMController(active_config_path)
                        controller = self._solve_with_worker_timeout_retries(
                            controller, active_config_path, None
                        )
                        solve_status += "+cold-start-retry"
                    last = controller.history[-1] if controller.history else None
                    if controller.converged:
                        if solve_status == "optimized":
                            solve_status = "optimized(admm-converged)"
                    if self.require_convergence and not controller.converged:
                        if last is None:
                            raise RuntimeError("当前 MPC 窗口 ADMM 未产生残差记录。")
                        last = controller.history[-1]
                        raise RuntimeError(
                            "当前 MPC 窗口 ADMM 未收敛："
                            f"r={last.primal:.6e}, s={last.dual:.6e}, "
                            f"最大副本偏差={last.max_disagreement:.6e}。"
                        )
                    if self.print_each_admm_result:
                        fixed_absolute_series = {
                            gate_id: list(controller.gate_by_id[gate_id].flowseries)
                            for gate_id in controller.fixed_gates
                            if gate_id in controller.gate_by_id
                        }
                        print(
                            f"\n第 {cycle + 1} 个MPC窗口的ADMM完整预测结果"
                        )
                        controller.print_control_increments()
                        try:
                            controller.replay_and_print()
                        finally:
                            # replay_and_print 内部同样调用 storageEndResult；
                            # 即使回放输出异常，也必须恢复固定边界绝对序列。
                            for gate_id, values in fixed_absolute_series.items():
                                controller.gate_by_id[gate_id].flowseries = values
                    else:
                        self._replay(controller)
                    self._diagnose_admm_prediction(controller, current)
                    predicted = self._predicted_next_state(controller, state)
                    next_admm_warm_start = self._next_admm_warm_start(controller)
                    consecutive_solve_failures = 0
                except Exception as error:
                    if self.solve_failure_policy == "stop":
                        raise
                    consecutive_solve_failures += 1
                    if (
                        consecutive_solve_failures
                        > self.max_consecutive_solve_failures
                    ):
                        raise RuntimeError(
                            "MPC连续求解失败次数超过配置上限 "
                            f"{self.max_consecutive_solve_failures}；"
                            "为避免保持旧流量导致状态继续恶化，停止闭环。"
                        ) from error
                    solve_status = f"hold_last({type(error).__name__})"
                    print(
                        f"  警告: 第 {cycle + 1} 个MPC窗口求解失败，"
                        f"本轮保持上一闸门流量并继续水动力推进。原因: {error}"
                    )
                    predicted = self._held_next_state(controller, state)
                    next_admm_warm_start = None
                self._finish_admm_cycle_timing(
                    cycle + 1, current, controller, solve_status
                )
                self._write_hydro_controls(controller, predicted, cycle)
                self._run_hydrodynamic(cycle)
                state = self._hydrodynamic_feedback(
                    controller, predicted, cycle
                )
                feedback_violation = self._diagnose_feedback_state(
                    controller, state, cycle
                )
                if (
                    self.stop_on_feedback_constraint_violation
                    and feedback_violation > self.feedback_constraint_tolerance
                ):
                    raise RuntimeError(
                        "水动力反馈在本轮执行区间内违反水位硬约束，"
                        f"最大违规={feedback_violation:.6f}m；"
                        "已按配置停止闭环，避免继续执行不可行策略。"
                    )
                executed_begin = current
                current += pd.Timedelta(minutes=self.execution_minutes)
                self._record(current, state)
                self._print_cycle_result(
                    cycle, executed_begin, controller, state, solve_status
                )
                admm_warm_start = next_admm_warm_start
                cycle += 1

        self.print_closed_loop_result()
        if self._backup_path is not None:
            print(f"\n本次运行前的水动力输入备份保存在: {self._backup_path}")
        if self._pre_reset_backup_path is not None:
            print(
                "自动重建前的旧水动力输入备份保存在: "
                f"{self._pre_reset_backup_path}"
            )
        self._print_admm_iteration_timing_summary()
        self._print_first_mpc_admm_residuals()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="基于 Flexible D-ADMM 和水动力反馈的滚动 MPC"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_MPC_CONFIG_PATH)
    parser.add_argument("--prediction-minutes", type=int)
    parser.add_argument("--execution-minutes", type=int)
    parser.add_argument("--mpc-end")
    parser.add_argument("--forecast-end")
    parser.add_argument("--hydro-root", type=Path)
    parser.add_argument("--hydro-input-start-row", type=int)
    parser.add_argument("--hydro-feedback-start-index", type=int)
    parser.add_argument("--max-cycles", type=int)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="只构建首个滚动窗口并校验输入，不求解、不调用水动力模型",
    )
    return parser.parse_args()


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    arguments = parse_arguments()
    FlexibleDADMMMPCController(
        config_path=arguments.config,
        prediction_minutes=arguments.prediction_minutes,
        execution_minutes=arguments.execution_minutes,
        mpc_end=arguments.mpc_end,
        forecast_end=arguments.forecast_end,
        hydro_root=arguments.hydro_root,
        hydro_input_start_row=arguments.hydro_input_start_row,
        hydro_feedback_start_index=arguments.hydro_feedback_start_index,
        max_cycles=arguments.max_cycles,
        preflight=arguments.preflight,
    ).run()
