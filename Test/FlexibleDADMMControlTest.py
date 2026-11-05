"""
配置驱动的分布式 ADMM 调度入口。

与 D-ADMMControlTest.py 的区别：
1. 子系统数量、名称和渠池组成由 JSON 配置定义；
2. 自动构造边共识变量 z 和两侧缩放对偶 y，采用标准并行共识 ADMM；
3. 子系统固定绑定常驻进程，每个子系统的全部闸门在一个联合 QP 中求解；
4. 每代更新 z/y 后，将最下游控制副本仅作为上游下一代热启动；
5. 每轮打印原始残差、对偶残差、停止阈值和最大副本偏差；
6. 收敛后仍调用原有完整模型完成状态回放和结果打印。

本文件实现的是 ADMM 开环调度，不包含滚动时域 MPC。
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import time
import traceback
from dataclasses import dataclass
from multiprocessing import freeze_support, get_context
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cvxpy as cp
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_PARENT = PROJECT_ROOT.parent
for import_root in (PROJECT_PARENT, PROJECT_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from ZhongxianProject_Storage.RealtimeScheduling.IdStateEquCalculation import (  # noqa: E402
    calOptimalEquResult,
    orgInputMatrix,
    storageEndResult,
    storageStateEquResult,
    writeOutput,
)
from ZhongxianProject_Storage.Util.BoundaryType import BoundaryType  # noqa: E402
from ZhongxianProject_Storage.Util.EntityType import EntityType  # noqa: E402
from ZhongxianProject_Storage.Util.ProjectUtil import (  # noqa: E402
    readInputfile,
    readParafile,
    series_read,
)


DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "ADMM_C1"
DEFAULT_CONFIG_PATH = DEFAULT_DATA_DIR / "flexible_admm_config.json"


@dataclass(frozen=True)
class SubsystemDefinition:
    """一个子系统包含的渠池及可选目标权重。"""

    name: str
    canals: Tuple[str, ...]
    objective_weights: Mapping[str, float]


@dataclass
class LocalSolution:
    """一次局部二次规划的结果。"""

    values: Dict[str, np.ndarray]
    objective: float
    status: str
    solver: str
    elapsed_seconds: float
    parameter_seconds: float
    solve_seconds: float
    solver_reported_seconds: float


@dataclass
class ResidualRecord:
    iteration: int
    primal: float
    dual: float
    eps_primal: float
    eps_dual: float
    max_disagreement: float
    elapsed_seconds: float
    rho: float
    state_weight: float
    retries: int


@dataclass(frozen=True)
class ConsensusEdge:
    """同一闸门在相邻上下游子系统副本之间的一条一致性边。"""

    name: str
    gate_id: str
    upstream: str
    downstream: str


@dataclass
class CachedSubsystemProblem:
    """一个子系统只构造一次、每代联合求解全部非固定闸门的 QP。"""

    problem: cp.Problem
    gate_deltas: Dict[str, cp.Variable]
    consensus_parameters: Dict[str, cp.Parameter]
    scaled_dual_parameters: Dict[str, cp.Parameter]
    rho_parameter: cp.Parameter
    state_weight_parameter: cp.Parameter


@dataclass(frozen=True)
class LiftedCanalModel:
    """渠池目标时刻水位对上下游控制增量的预计算线性响应。"""

    constant_level: np.ndarray
    upstream_response: np.ndarray
    downstream_response: np.ndarray
    constant_increment: np.ndarray
    upstream_increment_response: np.ndarray
    downstream_increment_response: np.ndarray
    lower_level: np.ndarray
    upper_level: np.ndarray
    reference_level: np.ndarray


@dataclass
class SubsystemInitialization:
    """ADMM迭代前一个子系统的局部可行控制初值。"""

    values: Dict[str, np.ndarray]
    source: str
    status: str
    solver: str
    elapsed_seconds: float
    zero_max_violation: float
    inherited_gates: Tuple[str, ...] = ()


class FlexibleDADMMController:
    """支持任意数量子系统的边式 D-ADMM 调度器。"""

    def __init__(self, config_path: Path):
        self.config_path = config_path.resolve()
        self.config = self._load_config(self.config_path)
        self.data_dir = self._resolve_data_dir()

        self.rho = float(self.config.get("rho", 1.0e-7))
        # 使用标准缩放形式 ADMM；beta 与 rho 始终是同一个参数。
        configured_beta = float(
            self.config.get("dual_step_size", self.config.get("beta", self.rho))
        )
        if not math.isclose(configured_beta, self.rho, rel_tol=1.0e-12):
            raise ValueError("标准共识 ADMM 要求 dual_step_size（beta）与 rho 相等。")
        self.dual_step_size = self.rho
        self.max_iterations = int(self.config.get("max_iterations", 10))
        self.min_iterations = int(self.config.get("min_iterations", 2))
        self.abs_tolerance = float(self.config.get("absolute_tolerance", 1.0e-4))
        self.rel_tolerance = float(self.config.get("relative_tolerance", 1.0e-3))
        early_copy_tolerance = self.config.get("early_stop_max_disagreement")
        self.early_stop_max_disagreement = (
            None if early_copy_tolerance is None else float(early_copy_tolerance)
        )
        self.state_weight = float(self.config.get("state_weight", 1.0))
        water_level_objective_config = self.config.get(
            "water_level_objective", {}
        )
        self.water_level_objective_mode = str(
            water_level_objective_config.get("mode", "target_tracking")
        )
        self.level_stability_weight = float(
            water_level_objective_config.get("stability_weight", 0.0)
        )
        phase_switching_config = water_level_objective_config.get(
            "phase_switching", {}
        )
        self.water_level_phase_switching_enabled = bool(
            phase_switching_config.get("enabled", False)
        )
        self.water_level_target_deadband = float(
            phase_switching_config.get("target_deadband", 0.03)
        )
        self.stable_entry_deadband = float(
            phase_switching_config.get(
                "stable_entry_deadband", self.water_level_target_deadband
            )
        )
        self.steady_flow_ready_tolerance = float(
            phase_switching_config.get("steady_flow_ready_tolerance", 0.5)
        )
        self.recovery_state_weight = float(
            phase_switching_config.get("recovery_state_weight", self.state_weight)
        )
        self.recovery_stability_weight = float(
            phase_switching_config.get(
                "recovery_stability_weight", self.level_stability_weight
            )
        )
        self.stable_state_weight = float(
            phase_switching_config.get("stable_state_weight", self.state_weight)
        )
        self.stable_stability_weight = float(
            phase_switching_config.get(
                "stable_stability_weight", self.level_stability_weight
            )
        )
        self.use_target_deadband_in_stable_phase = bool(
            phase_switching_config.get(
                "use_target_deadband_in_stable_phase", True
            )
        )
        self.stable_center_tracking_weight = float(
            phase_switching_config.get("stable_center_tracking_weight", 0.0)
        )
        self.stable_adjustment_minutes = float(
            phase_switching_config.get("stable_adjustment_minutes", 0.0)
        )
        remaining_minutes_value = phase_switching_config.get(
            "stable_adjustment_remaining_minutes"
        )
        # 这两个字段由MPC窗口文件自动注入，不要求用户在基础JSON中配置。
        # 没有注入时继续沿用原来的单次ADMM窗口语义。
        self.stable_adjustment_remaining_minutes = (
            None
            if remaining_minutes_value is None
            else float(remaining_minutes_value)
        )
        self.stable_hold_active = bool(
            phase_switching_config.get("stable_hold_active", False)
        )
        self.previous_stable_phase = bool(
            phase_switching_config.get("previous_stable_phase", False)
        )
        recovery_flow_weight = phase_switching_config.get(
            "recovery_steady_flow_weight"
        )
        stable_flow_weight = phase_switching_config.get(
            "stable_steady_flow_weight"
        )
        self.recovery_steady_flow_weight = (
            None if recovery_flow_weight is None else float(recovery_flow_weight)
        )
        self.stable_steady_flow_weight = (
            None if stable_flow_weight is None else float(stable_flow_weight)
        )
        self.stable_flow_tracking_all_horizon = bool(
            phase_switching_config.get(
                "stable_flow_tracking_all_horizon", False
            )
        )
        self.steady_flow_constraint_stable_phase_only = bool(
            phase_switching_config.get(
                "steady_flow_constraint_stable_phase_only", False
            )
        )
        stable_rho_value = phase_switching_config.get("stable_admm_rho")
        self.stable_admm_rho = (
            None if stable_rho_value is None else float(stable_rho_value)
        )
        self.water_level_recovery_active = False
        self.water_level_ready_for_stable_phase = False
        self.steady_flow_ready_for_stable_phase = False
        self.active_phase_deadband = self.stable_entry_deadband
        self.initial_max_target_error = 0.0
        self.initial_max_steady_flow_error = 0.0
        plateau_tolerance_value = water_level_objective_config.get(
            "plateau_tolerance"
        )
        self.level_plateau_tolerance = (
            None
            if plateau_tolerance_value is None
            else float(plateau_tolerance_value)
        )
        self.level_plateau_settling_delay_minutes = float(
            water_level_objective_config.get(
                "settling_delay_minutes", 0.0
            )
        )
        terminal_increment_value = water_level_objective_config.get(
            "terminal_increment_tolerance"
        )
        self.terminal_level_increment_tolerance = (
            None
            if terminal_increment_value is None
            else float(terminal_increment_value)
        )
        self.terminal_increment_window_minutes = float(
            water_level_objective_config.get(
                "terminal_increment_window_minutes", 360.0
            )
        )
        self.water_level_safety_margin = float(
            self.config.get("water_level_safety_margin", 0.0)
        )
        self.control_weight = float(self.config.get("control_weight", 0.0))
        control_objective_config = self.config.get("control_objective", {})
        self.control_safety_weight = float(
            control_objective_config.get("safety_weight", 0.0)
        )
        self.control_rate_weight = float(
            control_objective_config.get("rate_weight", 0.0)
        )
        self.control_total_variation_weight = float(
            control_objective_config.get("total_variation_weight", 0.0)
        )
        self.steady_flow_weight = float(
            control_objective_config.get("steady_flow_weight", 0.0)
        )
        steady_flow_tolerance_value = control_objective_config.get(
            "steady_flow_target_tolerance"
        )
        self.steady_flow_target_tolerance = (
            None
            if steady_flow_tolerance_value is None
            else float(steady_flow_tolerance_value)
        )
        self.steady_flow_allow_slack = bool(
            control_objective_config.get("steady_flow_allow_slack", False)
        )
        self.steady_flow_slack_weight = float(
            control_objective_config.get("steady_flow_slack_weight", 0.0)
        )
        steady_flow_max_slack_value = control_objective_config.get(
            "steady_flow_max_slack"
        )
        self.steady_flow_max_slack = (
            None
            if steady_flow_max_slack_value is None
            else float(steady_flow_max_slack_value)
        )
        settled_step_value = control_objective_config.get(
            "settled_max_step_change"
        )
        self.settled_control_max_step_change = (
            None
            if settled_step_value is None
            else float(settled_step_value)
        )
        self.control_settling_delay_minutes = float(
            control_objective_config.get("settling_delay_minutes", 0.0)
        )
        self.post_disturbance_recovery_minutes = float(
            control_objective_config.get(
                "post_disturbance_recovery_minutes", 0.0
            )
        )
        self.settle_without_future_disturbance = bool(
            control_objective_config.get(
                "settle_without_future_disturbance", False
            )
        )
        max_step_change_value = control_objective_config.get("max_step_change")
        self.max_control_step_change = (
            None
            if max_step_change_value is None
            else float(max_step_change_value)
        )
        max_abs_increment_value = control_objective_config.get(
            "max_abs_increment"
        )
        self.max_control_abs_increment = (
            None
            if max_abs_increment_value is None
            else float(max_abs_increment_value)
        )
        dispatch_rule_config = self.config.get("dispatch_rule", {})
        self.dispatch_rule_enabled = bool(
            dispatch_rule_config.get("enabled", False)
        )
        self.dispatch_rule_weight = float(
            dispatch_rule_config.get("weight", 0.0)
        )
        self.control_objective_mode = str(
            control_objective_config.get("mode", "all_horizon")
        ).lower()
        self.control_objective_include_disturbance_end = bool(
            control_objective_config.get("include_disturbance_end", False)
        )
        self.disturbance_detection_tolerance = float(
            control_objective_config.get("disturbance_tolerance", 1.0e-9)
        )
        self.normalize_duplicate_objectives = bool(
            self.config.get("normalize_duplicate_objectives", False)
        )
        self.requested_solver = str(self.config.get("solver", "MOSEK")).upper()
        self.verbose_solver = bool(self.config.get("verbose_solver", False))
        self.parallel_workers = int(self.config.get("parallel_workers", 0))
        self.solver_threads_per_worker = int(
            self.config.get("solver_threads_per_worker", 1)
        )
        self.print_subsystem_timings = bool(
            self.config.get("print_subsystem_timings", True)
        )
        consensus_config = self.config.get("consensus_admm", {})
        self.over_relaxation = float(
            consensus_config.get("over_relaxation", 1.6)
        )
        self.copy_polishing_over_relaxation = float(
            consensus_config.get("copy_polishing_over_relaxation", 1.0)
        )
        self.copy_polishing_patience_iterations = int(
            consensus_config.get("copy_polishing_patience_iterations", 20)
        )
        rho_balance = consensus_config.get("rho_balance", {})
        self.rho_balance_enabled = bool(rho_balance.get("enabled", True))
        self.rho_update_interval = int(rho_balance.get("update_interval", 5))
        self.rho_balance_mu = float(rho_balance.get("mu", 10.0))
        self.rho_increase_factor = float(
            rho_balance.get("increase_factor", 2.0)
        )
        self.rho_decrease_factor = float(
            rho_balance.get("decrease_factor", 2.0)
        )
        self.rho_balance_min = float(rho_balance.get("rho_min", 1.0e-7))
        self.rho_balance_max = float(rho_balance.get("rho_max", 1.0e-1))
        self.copy_polishing_rho = float(
            consensus_config.get("copy_polishing_rho", self.rho_balance_max)
        )
        self.worker_start_timeout_seconds = float(
            self.config.get("worker_start_timeout_seconds", 300.0)
        )
        self.worker_result_timeout_seconds = float(
            self.config.get("worker_result_timeout_seconds", 3600.0)
        )
        initialization_config = self.config.get("initialization", {})
        self.initialization_mode = str(
            initialization_config.get("mode", "local_feasible")
        ).lower()
        self.initialization_try_zero_first = bool(
            initialization_config.get("try_zero_first", True)
        )
        self.initialization_feasibility_tolerance = float(
            initialization_config.get("feasibility_tolerance", 1.0e-7)
        )
        self.initialization_order = str(
            initialization_config.get("order", "downstream_to_upstream")
        ).lower()
        backward_config = self.config.get("backward_transfer", {})
        self.backward_transfer_enabled = bool(backward_config.get("enabled", True))
        self.backward_source_overrides = {
            str(gate_id): str(subsystem_name)
            for gate_id, subsystem_name in backward_config.get(
                "source_by_gate", {}
            ).items()
        }
        adaptive_config = self.config.get("adaptive_weights", {})
        self.adaptive_weights_enabled = bool(
            adaptive_config.get("enabled", False)
        )
        self.adaptive_iterations = int(
            adaptive_config.get("adaptive_iterations", 10)
        )
        self.consensus_priority_iterations = int(
            adaptive_config.get("consensus_priority_iterations", 5)
        )
        self.weight_transition_iterations = int(
            adaptive_config.get("transition_iterations", 10)
        )
        self.adaptive_state_weight_initial = float(
            adaptive_config.get("state_weight_initial", self.state_weight)
        )
        self.adaptive_state_weight_final = float(
            adaptive_config.get("state_weight_final", self.state_weight)
        )
        self.adaptive_state_weight_min = float(
            adaptive_config.get(
                "state_weight_min",
                min(self.adaptive_state_weight_initial, self.state_weight),
            )
        )
        self.adaptive_state_weight_increase_factor = float(
            adaptive_config.get("state_weight_increase_factor", 1.5)
        )
        self.adaptive_state_weight_decrease_factor = float(
            adaptive_config.get("state_weight_decrease_factor", 0.5)
        )
        self.adaptive_rho_initial = float(
            adaptive_config.get("rho_initial", self.rho)
        )
        self.adaptive_rho_final = float(
            adaptive_config.get("rho_final", self.rho)
        )
        self.adaptive_rho_min = float(
            adaptive_config.get(
                "rho_min", min(self.adaptive_rho_initial, self.rho)
            )
        )
        self.adaptive_rho_max = float(
            adaptive_config.get(
                "rho_max", max(self.adaptive_rho_initial, self.rho)
            )
        )
        self.adaptive_rho_relax_factor = float(
            adaptive_config.get("rho_increase_factor", 2.0)
        )
        self.adaptive_rho_retry_factor = float(
            adaptive_config.get("rho_retry_factor", 10.0)
        )
        self.copy_acceptance_tolerance = float(
            adaptive_config.get("copy_acceptance_tolerance", math.inf)
        )
        self.copy_emergency_tolerance = float(
            adaptive_config.get(
                "copy_emergency_tolerance", self.copy_acceptance_tolerance
            )
        )
        self.max_retries_per_iteration = int(
            adaptive_config.get("max_retries_per_iteration", 0)
        )
        default_convergence_start = (
            self.consensus_priority_iterations
            + self.weight_transition_iterations
            + 1
        )
        self.convergence_check_start_iteration = int(
            adaptive_config.get(
                "convergence_check_start_iteration", default_convergence_start
            )
        )

        if self.rho <= 0:
            raise ValueError("rho 必须大于 0。")
        if self.water_level_objective_mode not in {
            "target_tracking",
            "steady_plateau",
            "target_tracking_stable",
        }:
            raise ValueError(
                "water_level_objective.mode 只能是 target_tracking、"
                "steady_plateau 或 target_tracking_stable。"
            )
        if self.level_stability_weight < 0:
            raise ValueError(
                "water_level_objective.stability_weight 不能小于 0。"
            )
        if (
            self.water_level_objective_mode in {
                "steady_plateau",
                "target_tracking_stable",
            }
            and self.level_stability_weight <= 0
        ):
            raise ValueError(
                "steady_plateau/target_tracking_stable 模式下 "
                "stability_weight 必须大于 0。"
            )
        if self.water_level_target_deadband <= 0:
            raise ValueError(
                "water_level_objective.phase_switching.target_deadband 必须大于0。"
            )
        if not 0 < self.stable_entry_deadband <= self.water_level_target_deadband:
            raise ValueError(
                "water_level_objective.phase_switching.stable_entry_deadband "
                "必须位于 (0, target_deadband]。"
            )
        if self.steady_flow_ready_tolerance < 0:
            raise ValueError(
                "water_level_objective.phase_switching."
                "steady_flow_ready_tolerance 不能小于0。"
            )
        for label, value in (
            ("recovery_state_weight", self.recovery_state_weight),
            ("recovery_stability_weight", self.recovery_stability_weight),
            ("stable_state_weight", self.stable_state_weight),
            ("stable_stability_weight", self.stable_stability_weight),
        ):
            if value < 0:
                raise ValueError(
                    f"water_level_objective.phase_switching.{label}不能小于0。"
                )
        for label, value in (
            ("recovery_steady_flow_weight", self.recovery_steady_flow_weight),
            ("stable_steady_flow_weight", self.stable_steady_flow_weight),
            ("stable_center_tracking_weight", self.stable_center_tracking_weight),
            ("stable_adjustment_minutes", self.stable_adjustment_minutes),
            (
                "stable_adjustment_remaining_minutes",
                self.stable_adjustment_remaining_minutes,
            ),
        ):
            if value is not None and value < 0:
                raise ValueError(
                    f"water_level_objective.phase_switching.{label}不能小于0。"
                )
        if self.stable_admm_rho is not None and self.stable_admm_rho <= 0:
            raise ValueError(
                "water_level_objective.phase_switching.stable_admm_rho"
                "必须大于0。"
            )
        if (
            self.terminal_level_increment_tolerance is not None
            and self.terminal_level_increment_tolerance < 0
        ):
            raise ValueError(
                "water_level_objective.terminal_increment_tolerance不能小于0。"
            )
        if self.terminal_increment_window_minutes <= 0:
            raise ValueError(
                "water_level_objective.terminal_increment_window_minutes必须大于0。"
            )
        if self.control_weight < 0:
            raise ValueError("control_weight 不能小于 0。")
        if self.water_level_safety_margin < 0:
            raise ValueError("water_level_safety_margin 不能小于 0。")
        if self.control_safety_weight < 0:
            raise ValueError("control_objective.safety_weight 不能小于 0。")
        if self.control_rate_weight < 0:
            raise ValueError("control_objective.rate_weight 不能小于 0。")
        if self.control_total_variation_weight < 0:
            raise ValueError(
                "control_objective.total_variation_weight 不能小于 0。"
            )
        if self.steady_flow_weight < 0:
            raise ValueError(
                "control_objective.steady_flow_weight 不能小于 0。"
            )
        if (
            self.steady_flow_target_tolerance is not None
            and self.steady_flow_target_tolerance <= 0
        ):
            raise ValueError(
                "control_objective.steady_flow_target_tolerance 必须大于 0。"
            )
        if self.steady_flow_slack_weight < 0:
            raise ValueError(
                "control_objective.steady_flow_slack_weight 不能小于 0。"
            )
        if self.steady_flow_allow_slack and self.steady_flow_slack_weight <= 0:
            raise ValueError(
                "steady_flow_allow_slack=true 时 steady_flow_slack_weight "
                "必须大于 0。"
            )
        if (
            self.steady_flow_max_slack is not None
            and self.steady_flow_max_slack <= 0
        ):
            raise ValueError(
                "control_objective.steady_flow_max_slack 必须大于 0。"
            )
        if (
            self.settled_control_max_step_change is not None
            and self.settled_control_max_step_change < 0
        ):
            raise ValueError(
                "control_objective.settled_max_step_change 不能小于 0。"
            )
        if self.control_settling_delay_minutes < 0:
            raise ValueError(
                "control_objective.settling_delay_minutes 不能小于 0。"
            )
        if self.post_disturbance_recovery_minutes < 0:
            raise ValueError(
                "control_objective.post_disturbance_recovery_minutes不能小于0。"
            )
        if (
            self.level_plateau_tolerance is not None
            and self.level_plateau_tolerance <= 0
        ):
            raise ValueError(
                "water_level_objective.plateau_tolerance 必须大于 0。"
            )
        if self.level_plateau_settling_delay_minutes < 0:
            raise ValueError(
                "water_level_objective.settling_delay_minutes 不能小于 0。"
            )
        if (
            self.max_control_step_change is not None
            and self.max_control_step_change <= 0
        ):
            raise ValueError("control_objective.max_step_change 必须大于 0。")
        if (
            self.max_control_abs_increment is not None
            and self.max_control_abs_increment <= 0
        ):
            raise ValueError("control_objective.max_abs_increment 必须大于 0。")
        if self.dispatch_rule_weight < 0:
            raise ValueError("dispatch_rule.weight 不能小于 0。")
        if (
            self.early_stop_max_disagreement is not None
            and self.early_stop_max_disagreement < 0
        ):
            raise ValueError("early_stop_max_disagreement 不能小于 0。")
        if self.control_objective_mode not in {
            "all_horizon",
            "after_disturbance",
        }:
            raise ValueError(
                "control_objective.mode 只能是 all_horizon 或 "
                "after_disturbance。"
            )
        if self.disturbance_detection_tolerance < 0:
            raise ValueError(
                "control_objective.disturbance_tolerance 不能小于 0。"
            )
        if not 0.0 < self.over_relaxation < 2.0:
            raise ValueError("consensus_admm.over_relaxation 必须位于 (0, 2)。")
        if not 0.0 < self.copy_polishing_over_relaxation < 2.0:
            raise ValueError(
                "consensus_admm.copy_polishing_over_relaxation 必须位于 (0, 2)。"
            )
        if self.copy_polishing_rho <= 0:
            raise ValueError("consensus_admm.copy_polishing_rho 必须大于0。")
        if self.copy_polishing_patience_iterations < 1:
            raise ValueError(
                "consensus_admm.copy_polishing_patience_iterations必须至少为1。"
            )
        if self.rho_update_interval < 1:
            raise ValueError("rho_balance.update_interval 必须至少为 1。")
        if self.rho_balance_mu <= 1.0:
            raise ValueError("rho_balance.mu 必须大于 1。")
        if self.rho_increase_factor <= 1.0 or self.rho_decrease_factor <= 1.0:
            raise ValueError("rho_balance 的增大/减小系数必须大于 1。")
        if not 0.0 < self.rho_balance_min <= self.rho_balance_max:
            raise ValueError("rho_balance 的 rho_min/rho_max 配置错误。")
        if self.max_iterations < 1:
            raise ValueError("max_iterations 必须至少为 1。")
        if self.min_iterations < 1 or self.min_iterations > self.max_iterations:
            raise ValueError("min_iterations 必须位于 [1, max_iterations]。")
        if self.parallel_workers < 0:
            raise ValueError("parallel_workers 不能小于 0。")
        if self.solver_threads_per_worker < 1:
            raise ValueError("solver_threads_per_worker 必须至少为 1。")
        if self.worker_start_timeout_seconds <= 0:
            raise ValueError("worker_start_timeout_seconds 必须大于 0。")
        if self.worker_result_timeout_seconds <= 0:
            raise ValueError("worker_result_timeout_seconds 必须大于 0。")
        if self.initialization_mode not in {"zero", "local_feasible"}:
            raise ValueError(
                "initialization.mode 只能是 zero 或 local_feasible。"
            )
        if self.initialization_feasibility_tolerance < 0:
            raise ValueError(
                "initialization.feasibility_tolerance 不能小于 0。"
            )
        if self.initialization_order not in {
            "independent",
            "downstream_to_upstream",
        }:
            raise ValueError(
                "initialization.order 只能是 independent 或 "
                "downstream_to_upstream。"
            )
        if self.consensus_priority_iterations < 0:
            raise ValueError(
                "adaptive_weights.consensus_priority_iterations 不能小于 0。"
            )
        if self.adaptive_iterations < 1:
            raise ValueError(
                "adaptive_weights.adaptive_iterations 必须至少为 1。"
            )
        if self.weight_transition_iterations < 0:
            raise ValueError(
                "adaptive_weights.transition_iterations 不能小于 0。"
            )
        if min(
            self.adaptive_state_weight_initial,
            self.adaptive_state_weight_final,
            self.adaptive_state_weight_min,
        ) < 0:
            raise ValueError("adaptive_weights 的水位权重不能小于 0。")
        if not (
            0 < self.adaptive_state_weight_decrease_factor <= 1
            and self.adaptive_state_weight_increase_factor >= 1
        ):
            raise ValueError(
                "adaptive_weights 的水位权重增减系数范围不正确。"
            )
        if min(
            self.adaptive_rho_initial,
            self.adaptive_rho_final,
            self.adaptive_rho_min,
            self.adaptive_rho_max,
        ) <= 0:
            raise ValueError("adaptive_weights 的 rho 必须大于 0。")
        if not (
            self.adaptive_rho_min
            <= min(self.adaptive_rho_initial, self.adaptive_rho_final)
            <= max(self.adaptive_rho_initial, self.adaptive_rho_final)
            <= self.adaptive_rho_max
        ):
            raise ValueError("adaptive_weights 的 rho 上下界配置不正确。")
        if self.adaptive_rho_relax_factor < 1:
            raise ValueError(
                "adaptive_weights.rho_increase_factor 必须至少为 1。"
            )
        if self.adaptive_rho_retry_factor <= 1:
            raise ValueError(
                "adaptive_weights.rho_retry_factor 必须大于 1。"
            )
        if self.copy_acceptance_tolerance < 0:
            raise ValueError(
                "adaptive_weights.copy_acceptance_tolerance 不能小于 0。"
            )
        if self.copy_emergency_tolerance < self.copy_acceptance_tolerance:
            raise ValueError(
                "adaptive_weights.copy_emergency_tolerance 不能小于接受阈值。"
            )
        if self.max_retries_per_iteration < 0:
            raise ValueError(
                "adaptive_weights.max_retries_per_iteration 不能小于 0。"
            )

        self._available_solver_candidates: Optional[List[str]] = None

        self.parameter_path = self._resolve_input_path(
            self.config.get("parameter_file", "模型参数表_完整.xlsx")
        )
        self.input_path = self._resolve_input_path(
            self.config.get("input_file", "input_完整.xlsx")
        )

        self.project = self._build_project()
        (
            self.matrices,
            self.x_initial,
            self.d_offtake,
            self.reference,
            self.matrix_q,
            self.matrix_r,
            self.level_limits,
            self.upstream_level_initial,
            self.boundary_level,
            self.flow_limits,
            self.initial_flow,
            self.selection_matrix,
        ) = orgInputMatrix(self.project)

        self.canal_index = {
            canal_id: index for index, canal_id in enumerate(self.project.calSequence)
        }
        self.gate_by_id = {gate.id: gate for gate in self.project.gateEntitys}
        self.gate_order = [gate.id for gate in self.project.gateEntitys]
        self.subsystems = self._parse_subsystems()
        self.fixed_gates = set(self.config.get("fixed_gates", []))
        self._validate_topology()
        self.control_steps = [
            t
            for t in range(self.project.timestepsize)
            if t * self.project.timestep % self.project.contimestep == 0
        ]
        self.target_steps = {
            t
            for t in range(self.project.timestepsize)
            if (t + 1) * self.project.timestep % self.project.tartimestep == 0
        }
        self.control_position = {step: i for i, step in enumerate(self.control_steps)}
        self.n_controls = len(self.control_steps)
        # 先读取固定边界绝对流量，目标时段识别才能覆盖更换后的
        # boundary_Flowseries，而不是只看分水口扰动。
        self.initial_delta = self._read_initial_delta_series()
        self.fixed_delta = {
            gate_id: self.initial_delta[gate_id].copy()
            for gate_id in self.fixed_gates
        }
        self.steady_flow_targets = self._build_steady_flow_targets()
        self.dispatch_rule_reference = self._build_dispatch_rule_reference()
        (
            self.control_objective_mask,
            self.last_disturbance_step,
        ) = self._build_control_objective_mask()
        # 阶段判定必须在扰动时刻识别之后进行：预测窗内仍有分水或固定
        # 边界流量变化时，即使初始水位在死区内，也不能提前进入扰动后
        # 稳定阶段。
        self._configure_water_level_phase()
        self.lifted_canal_models = self._build_lifted_canal_models()

        self.subsystem_gates = {
            subsystem.name: self._gates_for_canals(subsystem.canals)
            for subsystem in self.subsystems
        }
        self.gate_members = self._build_gate_membership()
        self.canal_members = self._build_canal_membership()
        self.consensus_gates = [
            gate_id
            for gate_id in self.gate_order
            if len(self.gate_members[gate_id]) > 1
        ]
        self.ordered_gate_members = {
            gate_id: self._ordered_members(gate_id) for gate_id in self.gate_order
        }
        self.backward_sources = self._build_backward_sources()
        self.fixed_gate_owners = {
            gate_id: self.ordered_gate_members[gate_id][-1]
            for gate_id in self.fixed_gates
        }
        self.consensus_edges = self._build_consensus_edges()
        self.edges_by_copy = self._build_edges_by_copy()

        self.edge_consensus = {
            edge.name: np.zeros(self.n_controls, dtype=float)
            for edge in self.consensus_edges
        }
        self.scaled_dual = {
            (edge.name, subsystem_name): np.zeros(self.n_controls, dtype=float)
            for edge in self.consensus_edges
            for subsystem_name in (edge.upstream, edge.downstream)
        }
        self.copy_values = {
            (subsystem.name, gate_id): self.initial_delta[gate_id].copy()
            for subsystem in self.subsystems
            for gate_id in self.subsystem_gates[subsystem.name]
        }
        self.local_values = {
            subsystem.name: {
                gate_id: self.initial_delta[gate_id].copy()
                for gate_id in self.subsystem_gates[subsystem.name]
            }
            for subsystem in self.subsystems
        }
        self.history: List[ResidualRecord] = []
        self.converged = False

    @staticmethod
    def _load_config(path: Path) -> dict:
        if not path.exists():
            raise FileNotFoundError(f"找不到配置文件：{path}")
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def _resolve_data_dir(self) -> Path:
        configured = self.config.get("data_directory")
        if configured is None:
            return DEFAULT_DATA_DIR
        path = Path(configured)
        if not path.is_absolute():
            path = self.config_path.parent / path
        return path.resolve()

    def _resolve_input_path(self, value: str) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = self.data_dir / path
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"找不到模型输入文件：{path}")
        return path

    def _configure_water_level_phase(self) -> None:
        """按当前窗口初始水位偏差选择恢复阶段或稳定阶段权重。"""

        errors = []
        for canal_index, _canal_id in enumerate(self.project.calSequence):
            initial_state = np.asarray(
                self.x_initial[canal_index][0], dtype=float
            ).reshape(-1)
            reference = np.asarray(
                self.reference[canal_index], dtype=float
            ).reshape(-1)
            if initial_state.size == 0 or reference.size == 0:
                continue
            error = abs(float(initial_state[0]) - float(reference[0]))
            if math.isfinite(error):
                errors.append(error)

        self.initial_max_target_error = max(errors, default=0.0)
        flow_errors = [
            abs(
                float(self.gate_by_id[gate_id].flowseries[0])
                - float(self.steady_flow_targets[gate_id][0])
            )
            for gate_id in self.gate_order
            if gate_id not in self.fixed_gates
            and gate_id in self.steady_flow_targets
            and self.gate_by_id[gate_id].flowseries
        ]
        self.initial_max_steady_flow_error = max(flow_errors, default=0.0)
        if not self.water_level_phase_switching_enabled:
            self.water_level_recovery_active = False
            return

        # 进入稳定阶段使用较窄阈值，已经进入后只在超过目标死区时退出，
        # 防止滚动窗口在两个阶段之间来回抖动。
        active_deadband = (
            self.water_level_target_deadband
            if self.previous_stable_phase
            else self.stable_entry_deadband
        )
        self.active_phase_deadband = active_deadband
        self.water_level_ready_for_stable_phase = (
            self.initial_max_target_error <= active_deadband
        )
        self.steady_flow_ready_for_stable_phase = (
            self.initial_max_steady_flow_error
            <= self.steady_flow_ready_tolerance
        )
        # 水位是否已经稳定只由水位判断。流量尚未回到稳态时，不应强迫
        # 水位继续追逐目标中心；稳定阶段由独立流量目标逐步消除流量误差。
        self.water_level_recovery_active = bool(
            self.last_disturbance_step is not None
            or not self.water_level_ready_for_stable_phase
        )
        if self.water_level_recovery_active:
            self.state_weight = self.recovery_state_weight
            self.level_stability_weight = self.recovery_stability_weight
            if self.recovery_steady_flow_weight is not None:
                self.steady_flow_weight = self.recovery_steady_flow_weight
        else:
            self.state_weight = self.stable_state_weight
            self.level_stability_weight = self.stable_stability_weight
            if self.stable_steady_flow_weight is not None:
                self.steady_flow_weight = self.stable_steady_flow_weight
            if self.stable_admm_rho is not None:
                # 流量平衡阶段的公共边目标更强，直接使用精修阶段rho，
                # 避免每个MPC窗口都从较小rho逐级爬升数百代。
                self.rho = self.stable_admm_rho
                self.dual_step_size = self.stable_admm_rho
                self.rho_balance_enabled = False

    def _settled_control_start_step(self) -> int:
        """统一返回初始化QP和正式QP开始锁定后续控制动作的模型步。"""

        if self.last_disturbance_step is not None:
            return self.last_disturbance_step + int(
                round(
                    self.control_settling_delay_minutes
                    / self.project.timestep
                )
            )

        # 扰动已经离开预测窗后，若水位仍在目标死区之外，必须给优化器
        # 一段有限恢复时间；进入目标死区后只保留一段更短的稳定调整
        # 时间，随后动作归零，避免滚动时域不断把动作向后推移。
        recovery_active = (
            not self.water_level_phase_switching_enabled
            or self.water_level_recovery_active
        )
        recovery_minutes = (
            self.post_disturbance_recovery_minutes
            if recovery_active
            else (
                self.stable_adjustment_remaining_minutes
                if self.stable_adjustment_remaining_minutes is not None
                else self.stable_adjustment_minutes
            )
        )
        return int(round(recovery_minutes / self.project.timestep))

    def _settled_control_indices(self) -> List[int]:
        """返回本窗口必须锁定为零的控制动作索引。"""

        stable_runtime_window = bool(
            self.water_level_phase_switching_enabled
            and not self.water_level_recovery_active
            and self.last_disturbance_step is None
            and self.stable_adjustment_remaining_minutes is not None
        )
        if stable_runtime_window and self.stable_hold_active:
            return list(range(self.n_controls))

        settled_start_step = self._settled_control_start_step()
        if stable_runtime_window:
            # MPC传入的是距绝对截止时刻的剩余分钟数。截止时刻本身已经
            # 属于保持阶段，因此使用 >=；基础JSON旧路径仍保持原来的 >。
            return [
                index
                for index, step in enumerate(self.control_steps)
                if step >= settled_start_step
            ]
        return [
            index
            for index, step in enumerate(self.control_steps)
            if step > settled_start_step
        ]

    def _build_project(self):
        project = readParafile(
            self.config.get("begin_time", "2024-12-24 00:00:00"),
            self.config.get("end_time", "2024-12-24 08:00:00"),
            int(self.config.get("time_step_minutes", 5)),
            int(self.config.get("control_step_minutes", 15)),
            int(self.config.get("target_step_minutes", 15)),
            str(self.parameter_path),
        )
        for _, boundary_type in vars(BoundaryType).items():
            if isinstance(boundary_type, int):
                if boundary_type == BoundaryType.boundary_Flow:
                    continue
                readInputfile(str(self.input_path), boundary_type, project)
        return project

    def _parse_subsystems(self) -> List[SubsystemDefinition]:
        raw_subsystems = self.config.get("subsystems", [])
        if not raw_subsystems:
            raise ValueError("配置中的 subsystems 不能为空。")

        result: List[SubsystemDefinition] = []
        seen_names = set()
        for raw in raw_subsystems:
            name = str(raw["name"])
            if name in seen_names:
                raise ValueError(f"子系统名称重复：{name}")
            seen_names.add(name)
            canals = tuple(str(item) for item in raw.get("canals", []))
            if not canals:
                raise ValueError(f"子系统 {name} 没有定义任何渠池。")
            objective_weights = {
                str(key): float(value)
                for key, value in raw.get("objective_weights", {}).items()
            }
            result.append(SubsystemDefinition(name, canals, objective_weights))
        return result

    def _validate_topology(self) -> None:
        known_canals = set(self.project.calSequence)
        known_gates = set(self.gate_order)
        covered_canals = set()

        for subsystem in self.subsystems:
            unknown = set(subsystem.canals) - known_canals
            if unknown:
                raise ValueError(
                    f"子系统 {subsystem.name} 包含未知渠池：{sorted(unknown)}"
                )
            unknown_weights = set(subsystem.objective_weights) - set(subsystem.canals)
            if unknown_weights:
                raise ValueError(
                    f"子系统 {subsystem.name} 的 objective_weights 包含非本子系统渠池："
                    f"{sorted(unknown_weights)}"
                )
            covered_canals.update(subsystem.canals)

        missing_canals = known_canals - covered_canals
        if missing_canals:
            raise ValueError(f"以下渠池未被任何子系统覆盖：{sorted(missing_canals)}")

        unknown_fixed = self.fixed_gates - known_gates
        if unknown_fixed:
            raise ValueError(f"fixed_gates 包含未知闸门：{sorted(unknown_fixed)}")

    def _gates_for_canals(self, canal_ids: Sequence[str]) -> List[str]:
        selected = set()
        for canal_id in canal_ids:
            canal = self.project.canalMap[canal_id]
            selected.add(canal.upEntity.id)
            selected.add(canal.downEntity.id)
        return [gate_id for gate_id in self.gate_order if gate_id in selected]

    def _build_gate_membership(self) -> Dict[str, List[str]]:
        membership = {gate_id: [] for gate_id in self.gate_order}
        for subsystem in self.subsystems:
            for gate_id in self.subsystem_gates[subsystem.name]:
                membership[gate_id].append(subsystem.name)
        missing = [gate_id for gate_id, members in membership.items() if not members]
        if missing:
            raise ValueError(f"以下闸门未被任何子系统包含：{missing}")
        return membership

    def _build_canal_membership(self) -> Dict[str, int]:
        membership = {canal_id: 0 for canal_id in self.project.calSequence}
        for subsystem in self.subsystems:
            for canal_id in subsystem.canals:
                membership[canal_id] += 1
        return membership

    def _subsystem_ranks(self) -> Dict[str, Tuple[int, int, int]]:
        ranks = {}
        for order, subsystem in enumerate(self.subsystems):
            indices = [self.canal_index[canal_id] for canal_id in subsystem.canals]
            ranks[subsystem.name] = (min(indices), max(indices), order)
        return ranks

    def _subsystems_downstream_to_upstream(self) -> List[SubsystemDefinition]:
        """按照渠池物理位置，将子系统从最下游排到最上游。"""

        ranks = self._subsystem_ranks()
        return sorted(
            self.subsystems,
            key=lambda subsystem: ranks[subsystem.name],
            reverse=True,
        )

    def _sequential_initialization_plan(
        self,
    ) -> List[Tuple[SubsystemDefinition, Optional[str], Optional[str]]]:
        """构造“下游首闸 -> 相邻上游同名副本”的顺序初始化链。"""

        ordered = self._subsystems_downstream_to_upstream()
        plan: List[Tuple[SubsystemDefinition, Optional[str], Optional[str]]] = []
        downstream: Optional[SubsystemDefinition] = None
        for subsystem in ordered:
            if downstream is None:
                plan.append((subsystem, None, None))
            else:
                downstream_first_gate = self.subsystem_gates[downstream.name][0]
                if downstream_first_gate not in self.subsystem_gates[subsystem.name]:
                    raise ValueError(
                        "顺序初始化要求相邻子系统共享下游子系统的首闸："
                        f"{downstream.name} 的首闸 {downstream_first_gate} "
                        f"不属于上游子系统 {subsystem.name}。请检查 subsystems 的渠池重叠。"
                    )
                plan.append(
                    (subsystem, downstream.name, downstream_first_gate)
                )
            downstream = subsystem
        return plan

    def _ordered_members(self, gate_id: str) -> List[str]:
        """按照物理位置从上游到下游排列包含同一闸门的子系统。"""

        ranks = self._subsystem_ranks()
        return sorted(self.gate_members[gate_id], key=lambda name: ranks[name])

    def _build_backward_sources(self) -> Dict[str, str]:
        """为每个共享闸门选择物理位置最靠下游的子系统副本。"""

        configurable_gates = set(self.consensus_gates) - self.fixed_gates
        unknown_override_gates = set(self.backward_source_overrides) - configurable_gates
        if unknown_override_gates:
            raise ValueError(
                "backward_transfer.source_by_gate 只能配置共享且非固定的闸门："
                f"{sorted(unknown_override_gates)}"
            )

        sources = {}
        for gate_id in self.consensus_gates:
            if gate_id in self.fixed_gates:
                # 固定边界必须由最下游子系统持有，不能被方向配置覆盖。
                source_name = self.ordered_gate_members[gate_id][-1]
            elif gate_id in self.backward_source_overrides:
                source_name = self.backward_source_overrides[gate_id]
                if source_name not in self.gate_members[gate_id]:
                    raise ValueError(
                        f"闸门 {gate_id} 指定的下游源子系统 {source_name} "
                        "并不包含该闸门。"
                    )
            else:
                source_name = self.ordered_gate_members[gate_id][-1]
            sources[gate_id] = source_name
        return sources

    def _build_consensus_edges(self) -> List[ConsensusEdge]:
        edges = []
        for gate_id in self.consensus_gates:
            members = self.ordered_gate_members[gate_id]
            for upstream, downstream in zip(members[:-1], members[1:]):
                edges.append(
                    ConsensusEdge(
                        name=f"{gate_id}:{upstream}->{downstream}",
                        gate_id=gate_id,
                        upstream=upstream,
                        downstream=downstream,
                    )
                )
        return edges

    def _build_edges_by_copy(self) -> Dict[Tuple[str, str], List[ConsensusEdge]]:
        result = {
            (subsystem.name, gate_id): []
            for subsystem in self.subsystems
            for gate_id in self.subsystem_gates[subsystem.name]
        }
        for edge in self.consensus_edges:
            result[(edge.upstream, edge.gate_id)].append(edge)
            result[(edge.downstream, edge.gate_id)].append(edge)
        return result

    def _is_fixed_copy(self, subsystem_name: str, gate_id: str) -> bool:
        return (
            gate_id in self.fixed_gates
            and self.fixed_gate_owners[gate_id] == subsystem_name
        )

    def _read_initial_delta_series(self) -> Dict[str, np.ndarray]:
        """非固定闸门从初始流量零增量启动；固定闸门读取绝对流量边界。"""

        result: Dict[str, np.ndarray] = {
            gate_id: np.zeros(self.n_controls, dtype=float)
            for gate_id in self.gate_order
        }
        if not self.fixed_gates:
            return result

        frame = pd.read_excel(self.input_path, sheet_name="boundary_Flowseries")
        absolute_series = series_read(frame)

        for gate_id in self.gate_order:
            if gate_id not in self.fixed_gates:
                continue
            if gate_id not in absolute_series:
                raise ValueError(
                    f"boundary_Flowseries 中缺少固定闸门 {gate_id}。"
                )
            values = np.asarray(absolute_series[gate_id], dtype=float)
            required_length = self.project.timestepsize + 1
            if values.size < required_length:
                raise ValueError(
                    f"闸门 {gate_id} 的 boundary_Flowseries 长度不足："
                    f"需要 {required_length}，实际 {values.size}。"
                )
            boundary_values = values[:required_length].copy()
            if not np.all(np.isfinite(boundary_values)):
                raise ValueError(
                    f"固定闸门 {gate_id} 的 boundary_Flowseries "
                    "包含 NaN 或无穷值。"
                )

            # ADMM 使用控制时刻的边界增量；完整模型回放则按 5 分钟
            # 时间步读取 downEntity.flowseries[t:t+2]。二者必须来自同一
            # 条绝对流量序列，否则求解能完成但回放会因序列只有初值而越界。
            gate = self.gate_by_id[gate_id]
            initial_absolute = float(gate.flowseries[0])
            gate.flowseries = boundary_values.tolist()

            # 控制变量表示控制时刻相对上一控制时刻的流量增量。
            # 先在控制时刻采样绝对流量，再求差，避免把恰好发生在控制
            # 时刻的边界变化错位到前一个 5 分钟时段而被漏掉。
            sampled_absolute = boundary_values[self.control_steps]
            result[gate_id] = np.diff(
                np.concatenate(([initial_absolute], sampled_absolute))
            )
        return result

    def _build_steady_flow_targets(self) -> Dict[str, np.ndarray]:
        """逐控制时刻按边界和分水，自下游向上游计算准稳态绝对流量。"""

        if not self.project.calSequence:
            return {}
        targets: Dict[str, np.ndarray] = {}
        canals = [
            self.project.canalMap[canal_id]
            for canal_id in self.project.calSequence
        ]
        for upstream_canal, downstream_canal in zip(canals, canals[1:]):
            if upstream_canal.downEntity.id != downstream_canal.upEntity.id:
                raise ValueError(
                    "稳态流量目标当前要求子系统总体拓扑为单一串联渠道；"
                    f"{upstream_canal.id} 与 {downstream_canal.id} 未首尾相接。"
                )

        tail_gate = canals[-1].downEntity
        if not tail_gate.flowseries:
            raise ValueError(
                f"末端闸门 {tail_gate.id} 缺少预测窗边界流量序列。"
            )
        tail_series = np.asarray(tail_gate.flowseries, dtype=float).reshape(-1)
        if tail_series.size < self.project.timestepsize:
            raise ValueError(
                f"末端闸门 {tail_gate.id} 的预测流量序列长度不足："
                f"需要至少 {self.project.timestepsize}，实际 {tail_series.size}。"
            )
        control_step_indices = np.asarray(self.control_steps, dtype=int)
        targets[tail_gate.id] = tail_series[control_step_indices].copy()

        downstream_flow = targets[tail_gate.id].copy()
        for canal in reversed(canals):
            control_offtake = np.zeros(self.n_controls, dtype=float)
            for intake in canal.intakeEntitys:
                series = np.asarray(
                    list(getattr(intake, "intake_FlowSeries", [])),
                    dtype=float,
                ).reshape(-1)
                if series.size:
                    sampled_indices = np.minimum(
                        control_step_indices, series.size - 1
                    )
                    control_offtake += series[sampled_indices]
            upstream_flow = downstream_flow + control_offtake
            targets[canal.upEntity.id] = upstream_flow.copy()
            downstream_flow = upstream_flow
        return targets

    def _build_lifted_canal_models(self) -> Dict[str, LiftedCanalModel]:
        """将逐时状态递推预计算成目标水位关于控制增量的仿射映射。"""

        target_steps = sorted(self.target_steps)
        result: Dict[str, LiftedCanalModel] = {}

        for canal_global_index, canal_id in enumerate(self.project.calSequence):
            matrix_a, matrix_b, matrix_d = self.matrices[canal_global_index]
            matrix_a = np.asarray(matrix_a, dtype=float)
            upstream_vector = np.asarray(matrix_b, dtype=float).reshape(-1)
            downstream_vector = np.asarray(matrix_d, dtype=float).reshape(-1)
            downstream_gate_id = self.project.canalMap[canal_id].downEntity.id
            fixed_downstream_boundary = downstream_gate_id in self.fixed_gates
            fixed_boundary_series = None
            if fixed_downstream_boundary:
                fixed_boundary_series = np.asarray(
                    self.gate_by_id[downstream_gate_id].flowseries,
                    dtype=float,
                ).reshape(-1)
                required_length = self.project.timestepsize + 1
                if fixed_boundary_series.size < required_length:
                    raise ValueError(
                        f"固定下游边界闸门 {downstream_gate_id} 的流量序列长度不足："
                        f"需要 {required_length}，实际 {fixed_boundary_series.size}。"
                    )
            constant_state = np.asarray(
                self.x_initial[canal_global_index][0], dtype=float
            ).reshape(-1)

            state_dimension = constant_state.size
            if matrix_a.shape != (state_dimension, state_dimension):
                raise ValueError(
                    f"渠池 {canal_id} 的 A 矩阵形状错误：{matrix_a.shape}。"
                )
            if upstream_vector.shape != (state_dimension,):
                raise ValueError(
                    f"渠池 {canal_id} 的 B 矩阵长度错误："
                    f"{upstream_vector.size}。"
                )
            if downstream_vector.shape != (state_dimension,):
                raise ValueError(
                    f"渠池 {canal_id} 的 D 矩阵长度错误："
                    f"{downstream_vector.size}。"
                )

            upstream_response = np.zeros(
                (state_dimension, self.n_controls), dtype=float
            )
            downstream_response = np.zeros(
                (state_dimension, self.n_controls), dtype=float
            )
            constant_levels = []
            upstream_rows = []
            downstream_rows = []
            constant_increments = []
            upstream_increment_rows = []
            downstream_increment_rows = []
            lower_levels = []
            upper_levels = []
            reference_levels = []
            target_index = 0

            for t in range(self.project.timestepsize):
                constant_state = matrix_a @ constant_state
                upstream_response = matrix_a @ upstream_response
                downstream_response = matrix_a @ downstream_response

                if t in self.control_position:
                    control_index = self.control_position[t]
                    upstream_response[:, control_index] += upstream_vector
                    # 普通下游闸是控制变量，按控制步长进入响应矩阵；固定
                    # 下游边界则是5分钟外部已知扰动，必须在下方逐步加入
                    # constant_state，不能再次作为控制变量计入。
                    if not fixed_downstream_boundary:
                        downstream_response[:, control_index] += downstream_vector

                offtake_delta = float(
                    np.asarray(
                        self.d_offtake[canal_global_index][t + 1]
                    ).reshape(-1)[0]
                )
                downstream_disturbance = offtake_delta
                if fixed_downstream_boundary:
                    # 与完整模型回放 IdStateEquCalculation.calOptimalEquResult
                    # 完全相同：边界在 t+1 时刻发生的变化作用于 t -> t+1
                    # 的5分钟状态转移，避免控制步长采样造成一拍错位。
                    downstream_disturbance += float(
                        fixed_boundary_series[t + 1]
                        - fixed_boundary_series[t]
                    )
                constant_state += downstream_vector * downstream_disturbance

                if target_index < len(target_steps) and t == target_steps[target_index]:
                    constant_levels.append(float(constant_state[0]))
                    upstream_rows.append(upstream_response[0].copy())
                    downstream_rows.append(downstream_response[0].copy())
                    constant_increments.append(float(constant_state[1]))
                    upstream_increment_rows.append(upstream_response[1].copy())
                    downstream_increment_rows.append(
                        downstream_response[1].copy()
                    )
                    lower_levels.append(
                        float(self.level_limits[canal_global_index][t + 1][0])
                    )
                    upper_levels.append(
                        float(self.level_limits[canal_global_index][t + 1][1])
                    )
                    reference_levels.append(
                        float(self.reference[canal_global_index][t + 1])
                    )
                    target_index += 1

            if target_index != len(target_steps):
                raise RuntimeError(
                    f"渠池 {canal_id} 的提升模型目标时刻数量错误："
                    f"期望 {len(target_steps)}，实际 {target_index}。"
                )

            lower_array = np.asarray(lower_levels, dtype=float)
            upper_array = np.asarray(upper_levels, dtype=float)
            if self.water_level_safety_margin > 0:
                lower_array = lower_array + self.water_level_safety_margin
                upper_array = upper_array - self.water_level_safety_margin
                if np.any(lower_array > upper_array):
                    raise ValueError(
                        f"渠池 {canal_id} 的水位安全裕度 "
                        f"{self.water_level_safety_margin:g}m 大于可用约束区间。"
                    )
            arrays = {
                "constant_level": np.asarray(constant_levels, dtype=float),
                "upstream_response": np.asarray(upstream_rows, dtype=float),
                "downstream_response": np.asarray(downstream_rows, dtype=float),
                "constant_increment": np.asarray(
                    constant_increments, dtype=float
                ),
                "upstream_increment_response": np.asarray(
                    upstream_increment_rows, dtype=float
                ),
                "downstream_increment_response": np.asarray(
                    downstream_increment_rows, dtype=float
                ),
                "lower_level": lower_array,
                "upper_level": upper_array,
                "reference_level": np.asarray(reference_levels, dtype=float),
            }
            if not all(np.all(np.isfinite(values)) for values in arrays.values()):
                raise ValueError(f"渠池 {canal_id} 的提升模型包含 NaN 或无穷值。")
            result[canal_id] = LiftedCanalModel(**arrays)

        return result

    def _subsystem_initial_values(
        self, subsystem: SubsystemDefinition
    ) -> Dict[str, np.ndarray]:
        """构造本子系统的默认初值：非固定闸门为零，固定闸门取边界增量。"""

        return {
            gate_id: (
                self.fixed_delta[gate_id].copy()
                if self._is_fixed_copy(subsystem.name, gate_id)
                else np.zeros(self.n_controls, dtype=float)
            )
            for gate_id in self.subsystem_gates[subsystem.name]
        }

    def _subsystem_feasibility_violations(
        self,
        subsystem: SubsystemDefinition,
        values: Mapping[str, np.ndarray],
    ) -> List[Tuple[float, str]]:
        """以纯数值方式检查局部控制是否满足原有流量和水位硬约束。"""

        violations: List[Tuple[float, str]] = []
        expected_gates = set(self.subsystem_gates[subsystem.name])
        if set(values) != expected_gates:
            raise ValueError(
                f"子系统 {subsystem.name} 初始化闸门集合错误："
                f"缺少={sorted(expected_gates - set(values))}, "
                f"多余={sorted(set(values) - expected_gates)}"
            )
        checked_values = {
            gate_id: self._validated_control_vector(
                values[gate_id], f"{subsystem.name} 初始化闸门 {gate_id}"
            )
            for gate_id in self.subsystem_gates[subsystem.name]
        }

        for gate_id, control in checked_values.items():
            if self._is_fixed_copy(subsystem.name, gate_id):
                continue
            gate = self.gate_by_id[gate_id]
            lower = np.asarray(
                [gate.flow_limit[t][0] for t in self.control_steps], dtype=float
            )
            upper = np.asarray(
                [gate.flow_limit[t][1] for t in self.control_steps], dtype=float
            )
            lower_violation = lower - control
            upper_violation = control - upper
            lower_index = int(np.argmax(lower_violation))
            upper_index = int(np.argmax(upper_violation))
            if lower_violation[lower_index] > 0:
                time_step = self.control_steps[lower_index]
                violations.append(
                    (
                        float(lower_violation[lower_index]),
                        f"闸门 {gate_id} 在 {self.project.time_range[time_step]} "
                        "低于流量增量下限",
                    )
                )
            if upper_violation[upper_index] > 0:
                time_step = self.control_steps[upper_index]
                violations.append(
                    (
                        float(upper_violation[upper_index]),
                        f"闸门 {gate_id} 在 {self.project.time_range[time_step]} "
                        "超过流量增量上限",
                    )
                )

        target_steps = sorted(self.target_steps)
        for canal_id in subsystem.canals:
            canal = self.project.canalMap[canal_id]
            lifted = self.lifted_canal_models[canal_id]
            predicted = (
                lifted.constant_level
                + lifted.upstream_response @ checked_values[canal.upEntity.id]
                + lifted.downstream_response @ checked_values[canal.downEntity.id]
            )
            lower_violation = lifted.lower_level - predicted
            upper_violation = predicted - lifted.upper_level
            lower_index = int(np.argmax(lower_violation))
            upper_index = int(np.argmax(upper_violation))
            if lower_violation[lower_index] > 0:
                time_step = target_steps[lower_index] + 1
                violations.append(
                    (
                        float(lower_violation[lower_index]),
                        f"渠池 {canal_id} 在 {self.project.time_range[time_step]} "
                        f"水位 {predicted[lower_index]:.6f} 低于下限 "
                        f"{lifted.lower_level[lower_index]:.6f}",
                    )
                )
            if upper_violation[upper_index] > 0:
                time_step = target_steps[upper_index] + 1
                violations.append(
                    (
                        float(upper_violation[upper_index]),
                        f"渠池 {canal_id} 在 {self.project.time_range[time_step]} "
                        f"水位 {predicted[upper_index]:.6f} 超过上限 "
                        f"{lifted.upper_level[upper_index]:.6f}",
                    )
                )

        return sorted(violations, key=lambda item: item[0], reverse=True)

    def _diagnose_initialization_infeasibility(
        self,
        subsystem: SubsystemDefinition,
        controls: Mapping[str, object],
        flow_constraints: Sequence[cp.Constraint],
        norm_terms: Sequence[cp.Expression],
    ) -> str:
        """仅在硬约束不可行时求最小水位松弛，生成可操作诊断。"""

        target_steps = sorted(self.target_steps)
        soft_constraints = list(flow_constraints)
        slack_records = []
        slack_terms = []
        for canal_id in subsystem.canals:
            canal = self.project.canalMap[canal_id]
            lifted = self.lifted_canal_models[canal_id]
            predicted = (
                lifted.constant_level
                + lifted.upstream_response @ controls[canal.upEntity.id]
                + lifted.downstream_response @ controls[canal.downEntity.id]
            )
            lower_slack = cp.Variable(
                lifted.constant_level.size,
                nonneg=True,
                name=f"initial_lower_slack_{subsystem.name}_{canal_id}",
            )
            upper_slack = cp.Variable(
                lifted.constant_level.size,
                nonneg=True,
                name=f"initial_upper_slack_{subsystem.name}_{canal_id}",
            )
            soft_constraints.extend(
                [
                    predicted >= lifted.lower_level - lower_slack,
                    predicted <= lifted.upper_level + upper_slack,
                ]
            )
            slack_terms.extend([cp.sum(lower_slack), cp.sum(upper_slack)])
            slack_records.extend(
                [
                    (canal_id, "低于下限", lower_slack),
                    (canal_id, "超过上限", upper_slack),
                ]
            )

        soft_problem = cp.Problem(
            cp.Minimize(
                sum(slack_terms, cp.Constant(0.0))
                + 1.0e-8 * sum(norm_terms, cp.Constant(0.0))
            ),
            soft_constraints,
        )
        try:
            soft_solver = self._solve_problem(
                soft_problem, f"{subsystem.name}/可行初始化诊断"
            )
        except RuntimeError as exc:
            return f"最小松弛诊断也失败：{exc}"

        details = []
        for canal_id, side, slack in slack_records:
            slack_values = np.asarray(slack.value, dtype=float).reshape(-1)
            index = int(np.argmax(slack_values))
            value = float(slack_values[index])
            if value <= self.initialization_feasibility_tolerance:
                continue
            time_step = target_steps[index] + 1
            details.append(
                (
                    value,
                    f"渠池 {canal_id} 在 {self.project.time_range[time_step]} "
                    f"{side}至少 {value:.6f} m",
                )
            )
        details.sort(key=lambda item: item[0], reverse=True)
        detail_text = "; ".join(text for _, text in details[:5])
        return (
            f"最小松弛诊断 solver={soft_solver}, "
            f"总松弛={float(soft_problem.value):.6f}; {detail_text}"
        )

    def _initialize_subsystem_feasibly(
        self,
        subsystem: SubsystemDefinition,
        inherited_values: Optional[Mapping[str, np.ndarray]] = None,
    ) -> SubsystemInitialization:
        """固定下游传入接口后，联合其余本地闸门寻找可行初值。"""

        start = time.perf_counter()
        inherited_values = inherited_values or {}
        expected_gates = set(self.subsystem_gates[subsystem.name])
        unknown_inherited = set(inherited_values) - expected_gates
        if unknown_inherited:
            raise ValueError(
                f"子系统 {subsystem.name} 收到非本地初始化闸门："
                f"{sorted(unknown_inherited)}"
            )
        inherited = {
            gate_id: self._validated_control_vector(
                values,
                f"{subsystem.name} 从下游继承的闸门 {gate_id}",
            ).copy()
            for gate_id, values in inherited_values.items()
        }
        for gate_id, values in inherited.items():
            if self._is_fixed_copy(subsystem.name, gate_id) and not np.allclose(
                values,
                self.fixed_delta[gate_id],
                atol=self.initialization_feasibility_tolerance,
                rtol=0.0,
            ):
                raise ValueError(
                    f"子系统 {subsystem.name} 继承的闸门 {gate_id} "
                    "与固定边界控制不一致。"
                )

        zero_values = self._subsystem_initial_values(subsystem)
        for gate_id, values in inherited.items():
            zero_values[gate_id] = values.copy()
        zero_violations = self._subsystem_feasibility_violations(
            subsystem, zero_values
        )
        zero_max_violation = zero_violations[0][0] if zero_violations else 0.0

        if self.initialization_mode == "zero":
            return SubsystemInitialization(
                values=zero_values,
                source="zero",
                status="unchecked",
                solver="none",
                elapsed_seconds=time.perf_counter() - start,
                zero_max_violation=zero_max_violation,
                inherited_gates=tuple(inherited),
            )
        if (
            self.initialization_try_zero_first
            and zero_max_violation <= self.initialization_feasibility_tolerance
        ):
            return SubsystemInitialization(
                values=zero_values,
                source="zero-feasible",
                status="feasible",
                solver="none",
                elapsed_seconds=time.perf_counter() - start,
                zero_max_violation=zero_max_violation,
                inherited_gates=tuple(inherited),
            )

        variables = {}
        controls = {}
        flow_constraints = []
        level_constraints = []
        norm_terms = []
        for gate_id in self.subsystem_gates[subsystem.name]:
            if gate_id in inherited:
                controls[gate_id] = inherited[gate_id]
                continue
            if self._is_fixed_copy(subsystem.name, gate_id):
                controls[gate_id] = self.fixed_delta[gate_id]
                continue
            variable = cp.Variable(
                self.n_controls,
                name=f"initial_{subsystem.name}_{gate_id}",
            )
            variables[gate_id] = variable
            controls[gate_id] = variable
            gate = self.gate_by_id[gate_id]
            lower = np.asarray(
                [gate.flow_limit[t][0] for t in self.control_steps], dtype=float
            )
            upper = np.asarray(
                [gate.flow_limit[t][1] for t in self.control_steps], dtype=float
            )
            flow_constraints.extend([variable >= lower, variable <= upper])
            if self.max_control_abs_increment is not None:
                flow_constraints.extend(
                    [
                        variable >= -self.max_control_abs_increment,
                        variable <= self.max_control_abs_increment,
                    ]
                )
            control_rate = cp.hstack(
                [variable[0], variable[1:] - variable[:-1]]
            )
            if self.max_control_step_change is not None:
                flow_constraints.extend(
                    [
                        control_rate >= -self.max_control_step_change,
                        control_rate <= self.max_control_step_change,
                    ]
                )
            if (
                self.settled_control_max_step_change is not None
                and (
                    self.last_disturbance_step is not None
                    or self.settle_without_future_disturbance
                )
            ):
                settled_indices = self._settled_control_indices()
                if settled_indices:
                    settled_action = variable[settled_indices]
                    if self.settled_control_max_step_change == 0:
                        flow_constraints.append(settled_action == 0)
                    else:
                        flow_constraints.extend(
                            [
                                settled_action
                                >= -self.settled_control_max_step_change,
                                settled_action
                                <= self.settled_control_max_step_change,
                            ]
                        )
            if (
                self.steady_flow_target_tolerance is not None
                and not self.steady_flow_allow_slack
            ):
                steady_error = (
                    float(gate.flowseries[0])
                    + cp.sum(variable)
                    - self.steady_flow_targets[gate_id][-1]
                )
                flow_constraints.extend(
                    [
                        steady_error >= -self.steady_flow_target_tolerance,
                        steady_error <= self.steady_flow_target_tolerance,
                    ]
                )
            norm_terms.append(cp.sum_squares(variable))

        for canal_id in subsystem.canals:
            canal = self.project.canalMap[canal_id]
            lifted = self.lifted_canal_models[canal_id]
            predicted = (
                lifted.constant_level
                + lifted.upstream_response @ controls[canal.upEntity.id]
                + lifted.downstream_response @ controls[canal.downEntity.id]
            )
            if not isinstance(predicted, cp.Expression):
                predicted = cp.Constant(predicted)
            level_constraints.extend(
                [
                    predicted >= lifted.lower_level,
                    predicted <= lifted.upper_level,
                ]
            )

        problem = cp.Problem(
            cp.Minimize(sum(norm_terms, cp.Constant(0.0))),
            flow_constraints + level_constraints,
        )
        try:
            solver = self._solve_problem(
                problem, f"{subsystem.name}/联合可行初始化"
            )
        except RuntimeError as exc:
            diagnosis = self._diagnose_initialization_infeasibility(
                subsystem, controls, flow_constraints, norm_terms
            )
            zero_detail = (
                zero_violations[0][1] if zero_violations else "零初值未发现数值违规"
            )
            raise RuntimeError(
                f"子系统 {subsystem.name} 不存在满足当前硬约束的局部初值。"
                f"零初值最大违规={zero_max_violation:.6f}: {zero_detail}。"
                f"硬约束求解结果：{exc}。{diagnosis}"
            ) from exc

        values = {
            gate_id: (
                inherited[gate_id].copy()
                if gate_id in inherited
                else self.fixed_delta[gate_id].copy()
                if self._is_fixed_copy(subsystem.name, gate_id)
                else self._validated_control_vector(
                    variables[gate_id].value,
                    f"{subsystem.name} 联合可行初始化闸门 {gate_id}",
                ).copy()
            )
            for gate_id in self.subsystem_gates[subsystem.name]
        }
        remaining = self._subsystem_feasibility_violations(subsystem, values)
        max_remaining = remaining[0][0] if remaining else 0.0
        if max_remaining > max(
            self.initialization_feasibility_tolerance, 1.0e-6
        ):
            raise RuntimeError(
                f"子系统 {subsystem.name} 联合初始化返回值仍违反硬约束 "
                f"{max_remaining:.6e}: {remaining[0][1]}。"
            )

        return SubsystemInitialization(
            values=values,
            source=("sequential-feasible" if inherited else "local-feasible"),
            status=problem.status,
            solver=solver,
            elapsed_seconds=time.perf_counter() - start,
            zero_max_violation=zero_max_violation,
            inherited_gates=tuple(inherited),
        )

    def _initialize_subsystems(self) -> Dict[str, SubsystemInitialization]:
        """按配置生成全部初值；正式 ADMM 迭代仍由工作进程并行执行。"""

        if self.initialization_order == "independent":
            return {
                subsystem.name: self._initialize_subsystem_feasibly(subsystem)
                for subsystem in self.subsystems
            }

        results: Dict[str, SubsystemInitialization] = {}
        for subsystem, downstream_name, inherited_gate in (
            self._sequential_initialization_plan()
        ):
            inherited = {}
            if downstream_name is not None and inherited_gate is not None:
                inherited[inherited_gate] = results[downstream_name].values[
                    inherited_gate
                ].copy()
            results[subsystem.name] = self._initialize_subsystem_feasibly(
                subsystem,
                inherited,
            )
        return results

    def _canal_objective_weight(
        self, subsystem: SubsystemDefinition, canal_id: str
    ) -> float:
        if canal_id in subsystem.objective_weights:
            return subsystem.objective_weights[canal_id]
        if self.normalize_duplicate_objectives:
            return 1.0 / self.canal_members[canal_id]
        return 1.0

    def _gate_control_weight(self, gate_id: str) -> float:
        if not self.normalize_duplicate_objectives:
            return self.control_weight
        return self.control_weight / len(self.gate_members[gate_id])

    def _gate_control_safety_weight(self, gate_id: str) -> float:
        if not self.normalize_duplicate_objectives:
            return self.control_safety_weight
        return self.control_safety_weight / len(self.gate_members[gate_id])

    def _gate_dispatch_rule_weight(self, gate_id: str) -> float:
        # 调度参考属于物理闸门目标。公共闸在两个子系统中各有一个副本，
        # 若两侧都使用完整权重，会把同一物理目标重复计算并削弱共识项的
        # 相对作用；因此只对该新增项按副本数均分，不改变原有目标的计权。
        return self.dispatch_rule_weight / len(self.gate_members[gate_id])

    def _build_dispatch_rule_reference(self) -> Dict[str, np.ndarray]:
        """按扰动时刻减去累计渠池输水滞时，生成各闸控制增量参考。"""

        references = {
            gate_id: np.zeros(self.n_controls, dtype=float)
            for gate_id in self.gate_order
        }
        if not self.dispatch_rule_enabled or self.dispatch_rule_weight <= 0:
            return references

        timestep = float(self.project.timestep)
        control_minutes = float(self.project.contimestep)
        canal_delays = [
            float(self.project.canalMap[canal_id].T_d)
            for canal_id in self.project.calSequence
        ]

        def add_reference(
            upstream_gate_index: int,
            source_canal_index: int,
            event_model_step: int,
            flow_delta: float,
        ) -> None:
            if abs(flow_delta) <= self.disturbance_detection_tolerance:
                return
            lead_minutes = sum(
                canal_delays[upstream_gate_index : source_canal_index + 1]
            )
            desired_minutes = event_model_step * timestep - lead_minutes
            if desired_minutes < 0:
                return
            control_index = int(math.floor(desired_minutes / control_minutes + 1.0e-12))
            if 0 <= control_index < self.n_controls:
                gate_id = self.gate_order[upstream_gate_index]
                references[gate_id][control_index] += float(flow_delta)

        # 固定下游边界闸流量变化：其上游所有闸按累计渠池滞时逐级提前。
        for fixed_gate_id in self.fixed_gates:
            if fixed_gate_id not in self.gate_order:
                continue
            fixed_index = self.gate_order.index(fixed_gate_id)
            for control_index, flow_delta in enumerate(
                self.fixed_delta[fixed_gate_id]
            ):
                event_step = self.control_steps[control_index]
                for upstream_index in range(fixed_index):
                    add_reference(
                        upstream_index,
                        fixed_index - 1,
                        event_step,
                        float(flow_delta),
                    )

        # 各渠池分水变化：只驱动该分水位置及其上游闸门。
        for canal_index, disturbance_series in enumerate(self.d_offtake):
            values = np.asarray(disturbance_series, dtype=float).reshape(-1)
            for event_step, flow_delta in enumerate(values):
                for upstream_index in range(canal_index + 1):
                    add_reference(
                        upstream_index,
                        canal_index,
                        event_step,
                        float(flow_delta),
                    )
        return references

    def _build_control_objective_mask(self) -> Tuple[np.ndarray, Optional[int]]:
        """按本次输入自动构造控制动作目标时段，不写死扰动结束时间。"""

        mask = np.ones(self.n_controls, dtype=float)
        self.last_disturbance_sources: Tuple[str, ...] = ()
        if self.control_objective_mode == "all_horizon":
            return mask, None

        changed_by_source: Dict[str, List[int]] = {}
        for canal_disturbance in self.d_offtake:
            values = np.asarray(canal_disturbance, dtype=float).reshape(-1)
            nonzero = np.flatnonzero(
                np.abs(values) > self.disturbance_detection_tolerance
            )
            # 第0项描述初始状态相对历史延迟状态的差值，不属于本时域内
            # 新发生的扰动，因此只检测第1项及之后的分水流量变化量。
            steps = [int(step) for step in nonzero if step > 0]
            if steps:
                changed_by_source.setdefault("分水口流量", []).extend(steps)

        # 固定下游闸的完整5分钟绝对流量序列已由
        # _read_initial_delta_series 从本次 boundary_Flowseries 写入。
        for gate_id in sorted(self.fixed_gates):
            values = np.asarray(
                self.gate_by_id[gate_id].flowseries, dtype=float
            ).reshape(-1)
            changes = np.flatnonzero(
                np.abs(np.diff(values)) > self.disturbance_detection_tolerance
            )
            steps = [int(index + 1) for index in changes]
            if steps:
                changed_by_source.setdefault(
                    f"固定边界流量 {gate_id}", []
                ).extend(steps)

        if not changed_by_source:
            return mask, None

        last_step = max(max(steps) for steps in changed_by_source.values())
        self.last_disturbance_sources = tuple(
            source
            for source, steps in changed_by_source.items()
            if max(steps) == last_step
        )
        if self.control_objective_include_disturbance_end:
            mask = np.asarray(
                [step >= last_step for step in self.control_steps], dtype=float
            )
        else:
            mask = np.asarray(
                [step > last_step for step in self.control_steps], dtype=float
            )
        return mask, last_step

    def _solver_candidates(self) -> List[str]:
        if self._available_solver_candidates is not None:
            return self._available_solver_candidates

        installed = set(cp.installed_solvers())
        candidates = [self.requested_solver, "MOSEK", "CLARABEL", "OSQP", "SCS"]
        available = []
        for solver in candidates:
            if solver in installed and solver not in available:
                available.append(solver)
        if not available:
            raise RuntimeError(
                "未找到可用的 CVXPY 求解器。建议安装 MOSEK、CLARABEL 或 OSQP。"
            )
        self._available_solver_candidates = available
        return self._available_solver_candidates

    def _solve_problem(self, problem: cp.Problem, subsystem_name: str) -> str:
        failures = []
        for solver in self._solver_candidates():
            try:
                solve_options = {
                    "solver": solver,
                    "verbose": self.verbose_solver,
                    "warm_start": True,
                    "enforce_dpp": True,
                }
                if solver == "MOSEK":
                    # 多个子系统进程同时运行时，避免每个 MOSEK 任务再占满全部核心。
                    solve_options["mosek_params"] = {
                        "MSK_IPAR_NUM_THREADS": self.solver_threads_per_worker
                    }
                problem.solve(**solve_options)
                if problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                    return solver
                failures.append(f"{solver}: status={problem.status}")
            except cp.error.SolverError as exc:
                failures.append(f"{solver}: {exc}")
        raise RuntimeError(
            f"子系统 {subsystem_name} 的所有可用求解器均失败："
            + "; ".join(failures)
        )

    def _build_subsystem_problem_cache(
        self, subsystem: SubsystemDefinition
    ) -> CachedSubsystemProblem:
        """在固定工作进程中建立一个可复用的子系统联合 QP。"""

        return self._build_subsystem_problem(subsystem)

    def _build_subsystem_problem(
        self, subsystem: SubsystemDefinition
    ) -> CachedSubsystemProblem:
        """联合优化本子系统全部闸门；代间数据全部通过 Parameter 注入。"""

        gate_deltas = {
            gate_id: cp.Variable(
                self.n_controls, name=f"delta_{subsystem.name}_{gate_id}"
            )
            for gate_id in self.subsystem_gates[subsystem.name]
            if not self._is_fixed_copy(subsystem.name, gate_id)
        }
        controls = {
            gate_id: (
                self.fixed_delta[gate_id]
                if self._is_fixed_copy(subsystem.name, gate_id)
                else gate_deltas[gate_id]
            )
            for gate_id in self.subsystem_gates[subsystem.name]
        }
        consensus_parameters = {}
        scaled_dual_parameters = {}
        rho_parameter = cp.Parameter(
            nonneg=True,
            value=math.sqrt(self.rho / 2.0),
            name=f"rho_scale_{subsystem.name}",
        )
        state_weight_parameter = cp.Parameter(
            nonneg=True,
            value=math.sqrt(self.state_weight),
            name=f"state_scale_{subsystem.name}",
        )
        constraints = []
        objective_terms = []

        for gate_id, gate_delta in gate_deltas.items():
            gate = self.gate_by_id[gate_id]
            if len(gate.flow_limit) < self.project.timestepsize:
                raise ValueError(f"闸门 {gate_id} 的 gate_flowlimit 长度不足。")
            lower = np.asarray(
                [gate.flow_limit[t][0] for t in self.control_steps], dtype=float
            )
            upper = np.asarray(
                [gate.flow_limit[t][1] for t in self.control_steps], dtype=float
            )
            constraints.extend([gate_delta >= lower, gate_delta <= upper])
            if self.max_control_abs_increment is not None:
                constraints.extend(
                    [
                        gate_delta >= -self.max_control_abs_increment,
                        gate_delta <= self.max_control_abs_increment,
                    ]
                )

            # 相邻控制时刻的流量增量差。第一个控制点相对于当前实际流量
            # （delta=0）计算，使首次动作和后续动作使用同一变幅约束。
            control_rate = cp.hstack(
                [gate_delta[0], gate_delta[1:] - gate_delta[:-1]]
            )
            if self.max_control_step_change is not None:
                constraints.extend(
                    [
                        control_rate >= -self.max_control_step_change,
                        control_rate <= self.max_control_step_change,
                    ]
                )
            if (
                self.settled_control_max_step_change is not None
                and (
                    self.last_disturbance_step is not None
                    or self.settle_without_future_disturbance
                )
            ):
                settled_indices = self._settled_control_indices()
                if settled_indices:
                    # gate_delta 本身就是在该控制时刻继续叠加到绝对流量
                    # 上的动作。稳态要求后续动作归零，而不是相邻动作相等。
                    settled_action = gate_delta[settled_indices]
                    if self.settled_control_max_step_change == 0:
                        constraints.append(settled_action == 0)
                    else:
                        constraints.extend(
                            [
                                settled_action
                                >= -self.settled_control_max_step_change,
                                settled_action
                                <= self.settled_control_max_step_change,
                            ]
                        )
            if self.control_rate_weight > 0:
                objective_terms.append(
                    self.control_rate_weight * cp.sum_squares(control_rate)
                )
            if self.control_total_variation_weight > 0:
                # L1 总变差使必要流量调整集中在少数控制时刻完成，避免
                # L2 变化率目标把一次动作摊成贯穿整天的缓慢漂移。
                absolute_control_rate = cp.Variable(
                    self.n_controls,
                    nonneg=True,
                    name=f"absolute_control_rate_{subsystem.name}_{gate_id}",
                )
                constraints.extend(
                    [
                        absolute_control_rate >= control_rate,
                        absolute_control_rate >= -control_rate,
                    ]
                )
                objective_terms.append(
                    self.control_total_variation_weight
                    * cp.sum(absolute_control_rate)
                )

            apply_steady_flow_constraint = (
                self.steady_flow_target_tolerance is not None
                and (
                    not self.steady_flow_constraint_stable_phase_only
                    or not self.water_level_recovery_active
                )
            )
            if self.steady_flow_weight > 0 or apply_steady_flow_constraint:
                initial_absolute_flow = float(gate.flowseries[0])
                absolute_flow_trajectory = (
                    initial_absolute_flow + cp.cumsum(gate_delta)
                )
                terminal_absolute_flow = (
                    absolute_flow_trajectory[-1]
                )
                steady_flow_error = (
                    terminal_absolute_flow
                    - self.steady_flow_targets[gate_id][-1]
                )
                if self.steady_flow_weight > 0:
                    if (
                        self.stable_flow_tracking_all_horizon
                        and not self.water_level_recovery_active
                    ):
                        # 流量平衡阶段不再只盯预测末端。对整个绝对流量
                        # 轨迹持续逼近稳态值，消除滚动时域每次都把调整
                        # 推迟到窗口后段而导致的长期小幅动作。
                        trajectory_error = (
                            absolute_flow_trajectory
                            - self.steady_flow_targets[gate_id]
                        )
                        objective_terms.append(
                            self.steady_flow_weight
                            * cp.sum_squares(trajectory_error)
                        )
                    else:
                        objective_terms.append(
                            self.steady_flow_weight
                            * cp.square(steady_flow_error)
                        )
                if apply_steady_flow_constraint:
                    if self.steady_flow_allow_slack:
                        steady_flow_slack = cp.Variable(
                            nonneg=True,
                            name=(
                                f"steady_flow_slack_"
                                f"{subsystem.name}_{gate_id}"
                            ),
                        )
                        constraints.extend(
                            [
                                steady_flow_error
                                >= -self.steady_flow_target_tolerance
                                - steady_flow_slack,
                                steady_flow_error
                                <= self.steady_flow_target_tolerance
                                + steady_flow_slack,
                            ]
                        )
                        if self.steady_flow_max_slack is not None:
                            constraints.append(
                                steady_flow_slack
                                <= self.steady_flow_max_slack
                            )
                        objective_terms.append(
                            self.steady_flow_slack_weight
                            * cp.square(steady_flow_slack)
                        )
                    else:
                        constraints.extend(
                            [
                                steady_flow_error
                                >= -self.steady_flow_target_tolerance,
                                steady_flow_error
                                <= self.steady_flow_target_tolerance,
                            ]
                        )

            action_weight = self._gate_control_weight(gate_id)
            if action_weight > 0:
                weighted_action = cp.multiply(
                    self.control_objective_mask, gate_delta
                )
                objective_terms.append(
                    action_weight * cp.sum_squares(weighted_action)
                )
            safety_weight = self._gate_control_safety_weight(gate_id)
            if safety_weight > 0:
                # 独立于“扰动结束后控制动作最小化”的全时域安全项，避免
                # 无惩罚阶段把控制增量直接推到上下限。
                objective_terms.append(
                    safety_weight * cp.sum_squares(gate_delta)
                )
            rule_weight = self._gate_dispatch_rule_weight(gate_id)
            if self.dispatch_rule_enabled and rule_weight > 0:
                objective_terms.append(
                    rule_weight
                    * cp.sum_squares(
                        gate_delta - self.dispatch_rule_reference[gate_id]
                    )
                )

            # 标准缩放形式共识 ADMM：每个局部边界副本只向公共边变量 z
            # 拉近，并使用本副本独立的缩放对偶变量 y。
            for edge_index, edge in enumerate(
                self.edges_by_copy[(subsystem.name, gate_id)]
            ):
                consensus = cp.Parameter(
                    self.n_controls,
                    name=f"consensus_{subsystem.name}_{gate_id}_{edge_index}",
                )
                scaled_dual = cp.Parameter(
                    self.n_controls,
                    name=f"scaled_dual_{subsystem.name}_{gate_id}_{edge_index}",
                )
                consensus_parameters[edge.name] = consensus
                scaled_dual_parameters[edge.name] = scaled_dual
                difference_variable = cp.Variable(
                    self.n_controls,
                    name=(
                        f"consensus_error_{subsystem.name}_"
                        f"{gate_id}_{edge_index}"
                    ),
                )
                constraints.append(
                    difference_variable
                    == gate_delta - consensus + scaled_dual
                )
                objective_terms.append(
                    cp.sum_squares(rho_parameter * difference_variable)
                )

        for canal_id in subsystem.canals:
            canal = self.project.canalMap[canal_id]
            lifted = self.lifted_canal_models[canal_id]
            objective_weight = self._canal_objective_weight(subsystem, canal_id)
            upstream_delta = controls[canal.upEntity.id]
            downstream_delta = controls[canal.downEntity.id]
            predicted_level = (
                lifted.constant_level
                + lifted.upstream_response @ upstream_delta
                + lifted.downstream_response @ downstream_delta
            )
            predicted_increment = (
                lifted.constant_increment
                + lifted.upstream_increment_response @ upstream_delta
                + lifted.downstream_increment_response @ downstream_delta
            )
            constraints.extend(
                [
                    predicted_level >= lifted.lower_level,
                    predicted_level <= lifted.upper_level,
                ]
            )
            if self.terminal_level_increment_tolerance is not None:
                target_steps = sorted(self.target_steps)
                terminal_start_step = max(
                    0,
                    self.project.timestepsize
                    - int(
                        round(
                            self.terminal_increment_window_minutes
                            / self.project.timestep
                        )
                    ),
                )
                terminal_indices = [
                    index
                    for index, step in enumerate(target_steps)
                    if step >= terminal_start_step
                ]
                if not terminal_indices:
                    raise ValueError("终端水位增量约束窗口没有覆盖目标时刻。")
                terminal_increment = predicted_increment[terminal_indices]
                constraints.extend(
                    [
                        terminal_increment
                        >= -self.terminal_level_increment_tolerance,
                        terminal_increment
                        <= self.terminal_level_increment_tolerance,
                    ]
                )
            if objective_weight != 0 and (
                self.water_level_objective_mode == "target_tracking"
            ):
                level_error = cp.Variable(
                    lifted.reference_level.shape[0],
                    name=f"level_error_{subsystem.name}_{canal_id}",
                )
                constraints.append(
                    level_error == predicted_level - lifted.reference_level
                )
                objective_terms.append(
                    objective_weight
                    * cp.sum_squares(
                        state_weight_parameter * level_error
                    )
                )
            elif objective_weight != 0 and (
                self.water_level_objective_mode == "target_tracking_stable"
            ):
                if (
                    not self.water_level_recovery_active
                    and self.use_target_deadband_in_stable_phase
                ):
                    # 水位进入目标死区后，死区内部不再追逐目标中心；只惩罚
                    # 越界量，再由水位增量项优先把轨迹稳定住。
                    upper_violation = cp.Variable(
                        lifted.reference_level.shape[0],
                        nonneg=True,
                        name=f"level_upper_violation_{subsystem.name}_{canal_id}",
                    )
                    lower_violation = cp.Variable(
                        lifted.reference_level.shape[0],
                        nonneg=True,
                        name=f"level_lower_violation_{subsystem.name}_{canal_id}",
                    )
                    constraints.extend(
                        [
                            upper_violation
                            >= predicted_level
                            - lifted.reference_level
                            - self.water_level_target_deadband,
                            lower_violation
                            >= lifted.reference_level
                            - predicted_level
                            - self.water_level_target_deadband,
                        ]
                    )
                    tracking_error = cp.hstack(
                        [upper_violation, lower_violation]
                    )
                    level_error = cp.Variable(
                        lifted.reference_level.shape[0],
                        name=f"stable_level_error_{subsystem.name}_{canal_id}",
                    )
                    constraints.append(
                        level_error == predicted_level - lifted.reference_level
                    )
                    if self.stable_center_tracking_weight > 0:
                        # 极小的中心正则只用于消除死区内多解，避免相邻
                        # 子系统在平坦目标上选择不同公共闸副本。它不替代
                        # 死区越界目标，也不承担主要水位跟踪作用。
                        objective_terms.append(
                            objective_weight
                            * self.stable_center_tracking_weight
                            * cp.sum_squares(level_error)
                        )
                else:
                    # 恢复阶段仍逐时追踪目标中心，使超出死区的水位尽快
                    # 返回允许范围。
                    level_error = cp.Variable(
                        lifted.reference_level.shape[0],
                        name=f"level_error_{subsystem.name}_{canal_id}",
                    )
                    constraints.append(
                        level_error == predicted_level - lifted.reference_level
                    )
                    tracking_error = level_error
                objective_terms.append(
                    objective_weight
                    * cp.sum_squares(
                        state_weight_parameter * tracking_error
                    )
                )
                objective_terms.append(
                    objective_weight
                    * self.level_stability_weight
                    * cp.sum_squares(predicted_increment)
                )
            elif objective_weight != 0:
                # 第一优先级：预测水位尽快收敛到一个由优化器自行选择的
                # 稳定平台，而不是在整个时域逐点追逐目标水位。
                steady_level = cp.Variable(
                    name=f"steady_level_{subsystem.name}_{canal_id}"
                )
                plateau_error = predicted_level - steady_level
                if self.level_plateau_tolerance is not None:
                    # 这是稳定性的点对点硬标准：整个预测时域的每个水位
                    # 都必须位于同一优化平台的窄带内，不能用均方误差掩盖
                    # 持续的单向慢漂移。
                    plateau_start_step = 0
                    if self.last_disturbance_step is not None:
                        delay_steps = int(
                            round(
                                self.level_plateau_settling_delay_minutes
                                / self.project.timestep
                            )
                        )
                        plateau_start_step = (
                            self.last_disturbance_step + delay_steps
                        )
                    target_steps = sorted(self.target_steps)
                    plateau_indices = [
                        index
                        for index, step in enumerate(target_steps)
                        if step >= plateau_start_step
                    ]
                    if not plateau_indices:
                        raise ValueError(
                            "平台硬窄带起始时刻超出预测时域。"
                        )
                    constrained_plateau_error = plateau_error[
                        plateau_indices
                    ]
                    constraints.extend(
                        [
                            constrained_plateau_error
                            >= -self.level_plateau_tolerance,
                            constrained_plateau_error
                            <= self.level_plateau_tolerance,
                        ]
                    )
                objective_terms.append(
                    objective_weight
                    * self.level_stability_weight
                    * cp.sum_squares(plateau_error)
                )

                # 第二优先级：只在不破坏平台稳定性的前提下，把选出的
                # 平台水位拉向本预测时域的目标水位中心。
                reference_center = float(np.mean(lifted.reference_level))
                objective_terms.append(
                    objective_weight
                    * cp.square(
                        state_weight_parameter
                        * (steady_level - reference_center)
                    )
                )

        objective = sum(objective_terms, cp.Constant(0.0))
        problem = cp.Problem(cp.Minimize(objective), constraints)
        if not problem.is_dpp():
            raise RuntimeError(
                f"子系统 {subsystem.name} 的联合参数化问题不满足 DPP，"
                "不能安全复用 CVXPY 编译结果。"
            )
        return CachedSubsystemProblem(
            problem=problem,
            gate_deltas=gate_deltas,
            consensus_parameters=consensus_parameters,
            scaled_dual_parameters=scaled_dual_parameters,
            rho_parameter=rho_parameter,
            state_weight_parameter=state_weight_parameter,
        )

    def _validated_control_vector(self, values, label: str) -> np.ndarray:
        array = np.asarray(values, dtype=float).reshape(-1)
        if array.shape != (self.n_controls,):
            raise ValueError(
                f"{label} 控制向量长度错误：期望 {self.n_controls}，"
                f"实际 {array.size}。"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{label} 控制向量包含 NaN 或无穷值。")
        return array

    def _validate_subsystem_payload(
        self,
        subsystem: SubsystemDefinition,
        local_snapshot: Mapping[str, np.ndarray],
        consensus_snapshot: Mapping[str, np.ndarray],
        scaled_dual_snapshot: Mapping[str, np.ndarray],
        problem_cache: CachedSubsystemProblem,
    ) -> None:
        expected_local = set(self.subsystem_gates[subsystem.name])
        expected_variable_gates = {
            gate_id
            for gate_id in expected_local
            if not self._is_fixed_copy(subsystem.name, gate_id)
        }
        expected_edges = {
            edge.name
            for gate_id in expected_variable_gates
            for edge in self.edges_by_copy[(subsystem.name, gate_id)]
        }
        checks = (
            ("本地副本", set(local_snapshot), expected_local),
            ("边共识 z", set(consensus_snapshot), expected_edges),
            ("缩放对偶 y", set(scaled_dual_snapshot), expected_edges),
            ("联合 QP 变量", set(problem_cache.gate_deltas), expected_variable_gates),
            ("联合 QP 共识参数", set(problem_cache.consensus_parameters), expected_edges),
            ("联合 QP 对偶参数", set(problem_cache.scaled_dual_parameters), expected_edges),
        )
        for label, actual, expected in checks:
            if actual != expected:
                raise ValueError(
                    f"子系统 {subsystem.name} 的{label}键不一致："
                    f"缺少={sorted(expected - actual)}, 多余={sorted(actual - expected)}"
                )

    def _solve_cached_subsystem_problem(
        self,
        subsystem: SubsystemDefinition,
        cache: CachedSubsystemProblem,
        local_snapshot: Mapping[str, np.ndarray],
        consensus_snapshot: Mapping[str, np.ndarray],
        scaled_dual_snapshot: Mapping[str, np.ndarray],
        rho_value: float,
        state_weight_value: float,
    ) -> Tuple[Dict[str, np.ndarray], float, str, str, float, float, float]:
        """更新 Parameter 后一次联合求解整个子系统的全部控制序列。"""

        parameter_start = time.perf_counter()
        cache.rho_parameter.value = math.sqrt(rho_value / 2.0)
        cache.state_weight_parameter.value = math.sqrt(state_weight_value)

        for edge_name, consensus_parameter in cache.consensus_parameters.items():
            consensus = self._validated_control_vector(
                consensus_snapshot[edge_name],
                f"{subsystem.name} 共识边 {edge_name}",
            )
            scaled_dual = self._validated_control_vector(
                scaled_dual_snapshot[edge_name],
                f"{subsystem.name} 缩放对偶 {edge_name}",
            )
            consensus_parameter.value = consensus
            cache.scaled_dual_parameters[edge_name].value = scaled_dual

        # 每一代都用 copy_values 刷新热启动；其中已经包含上一代的
        # “下游首闸 -> 上游末闸”真实副本替换结果。
        for gate_id, gate_delta in cache.gate_deltas.items():
            gate_delta.value = self._validated_control_vector(
                local_snapshot[gate_id],
                f"{subsystem.name}/{gate_id} 联合 QP 热启动值",
            ).copy()
        parameter_seconds = time.perf_counter() - parameter_start

        solve_start = time.perf_counter()
        solver = self._solve_problem(
            cache.problem, f"{subsystem.name}/joint"
        )
        solve_seconds = time.perf_counter() - solve_start
        solver_reported = getattr(cache.problem.solver_stats, "solve_time", 0.0)
        solver_reported_seconds = (
            float(solver_reported) if solver_reported is not None else 0.0
        )

        if cache.problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            raise RuntimeError(
                f"子系统 {subsystem.name} 联合求解失败："
                f"status={cache.problem.status}, solver={solver}"
            )
        solved_values = {}
        for gate_id in self.subsystem_gates[subsystem.name]:
            if self._is_fixed_copy(subsystem.name, gate_id):
                solved_values[gate_id] = self.fixed_delta[gate_id].copy()
                continue
            gate_value = cache.gate_deltas[gate_id].value
            if gate_value is None:
                raise RuntimeError(
                    f"子系统 {subsystem.name} 的闸门 {gate_id} 没有返回控制变量。"
                )
            solved_values[gate_id] = self._validated_control_vector(
                gate_value, f"{subsystem.name}/{gate_id} 联合求解结果"
            ).copy()
        objective_value = float(cache.problem.value)
        if not math.isfinite(objective_value):
            raise RuntimeError(
                f"子系统 {subsystem.name}/joint 返回非有限目标值。"
            )

        return (
            solved_values,
            objective_value,
            cache.problem.status,
            solver,
            parameter_seconds,
            solve_seconds,
            solver_reported_seconds,
        )

    def _solve_subsystem(
        self,
        subsystem: SubsystemDefinition,
        local_snapshot: Mapping[str, np.ndarray],
        consensus_snapshot: Mapping[str, np.ndarray],
        scaled_dual_snapshot: Mapping[str, np.ndarray],
        problem_cache: CachedSubsystemProblem,
        rho_value: float,
        state_weight_value: float,
    ) -> LocalSolution:
        """区域内所有闸门联合更新；子系统之间仍采用同代快照并行求解。"""

        self._validate_subsystem_payload(
            subsystem,
            local_snapshot,
            consensus_snapshot,
            scaled_dual_snapshot,
            problem_cache,
        )
        start = time.perf_counter()
        (
            solved_values,
            objective,
            status,
            solver,
            parameter_seconds,
            solve_seconds,
            solver_reported_seconds,
        ) = self._solve_cached_subsystem_problem(
            subsystem,
            problem_cache,
            local_snapshot,
            consensus_snapshot,
            scaled_dual_snapshot,
            rho_value,
            state_weight_value,
        )

        return LocalSolution(
            values=solved_values,
            objective=objective,
            status=status,
            solver=solver,
            elapsed_seconds=time.perf_counter() - start,
            parameter_seconds=parameter_seconds,
            solve_seconds=solve_seconds,
            solver_reported_seconds=solver_reported_seconds,
        )

    def _update_consensus_and_scaled_duals(
        self,
        previous_consensus: Mapping[str, np.ndarray],
        alpha_override: Optional[float] = None,
    ) -> None:
        """使用过松弛后的局部副本更新公共 z 和两侧缩放对偶 y。"""

        alpha = (
            self.over_relaxation
            if alpha_override is None
            else float(alpha_override)
        )
        for edge in self.consensus_edges:
            old_z = previous_consensus[edge.name]
            relaxed = {}
            for subsystem_name in (edge.upstream, edge.downstream):
                local_value = self.local_values[subsystem_name][edge.gate_id]
                relaxed[subsystem_name] = (
                    alpha * local_value + (1.0 - alpha) * old_z
                )

            new_z = 0.5 * sum(
                (
                    relaxed[subsystem_name]
                    + self.scaled_dual[(edge.name, subsystem_name)]
                    for subsystem_name in (edge.upstream, edge.downstream)
                ),
                np.zeros(self.n_controls, dtype=float),
            )
            self.edge_consensus[edge.name] = new_z
            for subsystem_name in (edge.upstream, edge.downstream):
                self.scaled_dual[(edge.name, subsystem_name)] += (
                    relaxed[subsystem_name] - new_z
                )

    def _propagate_downstream_copies(self) -> None:
        """对偶更新后，将最下游副本写入下一代上游热启动副本。"""

        # 未启用反向复制时，每个子系统保留自己的最新局部结果。
        for subsystem in self.subsystems:
            for gate_id, values in self.local_values[subsystem.name].items():
                self.copy_values[(subsystem.name, gate_id)] = values.copy()

        if not self.backward_transfer_enabled:
            return

        for gate_id, source_name in self.backward_sources.items():
            if self._is_fixed_copy(source_name, gate_id):
                source_value = self.fixed_delta[gate_id]
            else:
                source_value = self.local_values[source_name][gate_id]
            for target_name in self.gate_members[gate_id]:
                self.copy_values[(target_name, gate_id)] = source_value.copy()

    def _calculate_residuals(
        self,
        iteration: int,
        previous_consensus: Mapping[str, np.ndarray],
        elapsed: float,
        rho_value: float,
        state_weight_value: float,
        retries: int,
    ) -> ResidualRecord:
        primal_squared = 0.0
        dual_squared = 0.0
        norm_local_squared = 0.0
        norm_consensus_squared = 0.0
        norm_unscaled_dual_squared = 0.0
        max_disagreement = 0.0

        for edge in self.consensus_edges:
            upstream = self.local_values[edge.upstream][edge.gate_id]
            downstream = self.local_values[edge.downstream][edge.gate_id]
            consensus = self.edge_consensus[edge.name]
            for subsystem_name, local_value in (
                (edge.upstream, upstream),
                (edge.downstream, downstream),
            ):
                local_difference = local_value - consensus
                primal_squared += float(local_difference @ local_difference)
                norm_local_squared += float(local_value @ local_value)
                unscaled_dual = (
                    rho_value * self.scaled_dual[(edge.name, subsystem_name)]
                )
                norm_unscaled_dual_squared += float(
                    unscaled_dual @ unscaled_dual
                )
            consensus_change = consensus - previous_consensus[edge.name]
            dual_squared += 2.0 * rho_value**2 * float(
                consensus_change @ consensus_change
            )
            norm_consensus_squared += 2.0 * float(consensus @ consensus)
            max_disagreement = max(
                max_disagreement,
                float(np.max(np.abs(upstream - downstream))),
            )

        residual_dimension = 2 * len(self.consensus_edges) * self.n_controls
        primal = math.sqrt(primal_squared)
        dual = math.sqrt(dual_squared)
        eps_primal = math.sqrt(residual_dimension) * self.abs_tolerance + (
            self.rel_tolerance
            * max(
                math.sqrt(norm_local_squared),
                math.sqrt(norm_consensus_squared),
            )
        )
        eps_dual = math.sqrt(residual_dimension) * self.abs_tolerance + (
            self.rel_tolerance * math.sqrt(norm_unscaled_dual_squared)
        )

        return ResidualRecord(
            iteration=iteration,
            primal=primal,
            dual=dual,
            eps_primal=eps_primal,
            eps_dual=eps_dual,
            max_disagreement=max_disagreement,
            elapsed_seconds=elapsed,
            rho=rho_value,
            state_weight=state_weight_value,
            retries=retries,
        )

    def _balance_rho(self, iteration: int, record: ResidualRecord) -> float:
        """按残差平衡更新 rho，并缩放 y 以保持 lambda=rho*y 不变。"""

        current_rho = record.rho
        if (
            not self.rho_balance_enabled
            or iteration % self.rho_update_interval != 0
        ):
            return current_rho

        next_rho = current_rho
        if record.primal > self.rho_balance_mu * record.dual:
            next_rho = min(
                self.rho_balance_max,
                current_rho * self.rho_increase_factor,
            )
        elif record.dual > self.rho_balance_mu * record.primal:
            next_rho = max(
                self.rho_balance_min,
                current_rho / self.rho_decrease_factor,
            )

        if next_rho != current_rho:
            scale = current_rho / next_rho
            for key in self.scaled_dual:
                self.scaled_dual[key] *= scale
            print(
                f"      rho残差平衡: {current_rho:.3e}->{next_rho:.3e} "
                f"(r={record.primal:.3e}, s={record.dual:.3e})"
            )
        return next_rho

    def _scheduled_weights(self, iteration: int) -> Tuple[float, float]:
        """返回本代基础权重：前期一致性优先，随后平滑转向水位目标。"""

        if not self.adaptive_weights_enabled:
            return self.rho, self.state_weight
        if iteration <= self.consensus_priority_iterations:
            return (
                self.adaptive_rho_initial,
                self.adaptive_state_weight_initial,
            )
        if self.weight_transition_iterations == 0:
            return self.adaptive_rho_final, self.adaptive_state_weight_final

        transition_index = iteration - self.consensus_priority_iterations
        ratio = min(1.0, transition_index / self.weight_transition_iterations)
        rho_value = self.adaptive_rho_initial * (
            self.adaptive_rho_final / self.adaptive_rho_initial
        ) ** ratio
        state_weight_value = (
            self.adaptive_state_weight_initial
            + ratio
            * (
                self.adaptive_state_weight_final
                - self.adaptive_state_weight_initial
            )
        )
        return rho_value, state_weight_value

    def _candidate_max_disagreement(
        self, local_solutions: Mapping[str, LocalSolution]
    ) -> Tuple[float, str, int]:
        """在提交 lambda 和硬替换前检查本次候选副本的一致性。"""

        maximum = 0.0
        maximum_edge = ""
        maximum_index = -1
        for edge in self.consensus_edges:
            difference = (
                local_solutions[edge.upstream].values[edge.gate_id]
                - local_solutions[edge.downstream].values[edge.gate_id]
            )
            index = int(np.argmax(np.abs(difference)))
            value = float(abs(difference[index]))
            if value > maximum:
                maximum = value
                maximum_edge = edge.name
                maximum_index = index
        return maximum, maximum_edge, maximum_index

    def _current_max_disagreement_location(self) -> Tuple[float, str, int]:
        """返回当前已接受局部副本的最大点态偏差、边和控制序号。"""

        maximum = 0.0
        maximum_edge = ""
        maximum_index = -1
        for edge in self.consensus_edges:
            difference = (
                self.local_values[edge.upstream][edge.gate_id]
                - self.local_values[edge.downstream][edge.gate_id]
            )
            index = int(np.argmax(np.abs(difference)))
            value = float(abs(difference[index]))
            if value > maximum:
                maximum = value
                maximum_edge = edge.name
                maximum_index = index
        return maximum, maximum_edge, maximum_index

    def _print_model_summary(self) -> None:
        print("=" * 88)
        print("配置驱动 D-ADMM 调度")
        print(f"配置文件: {self.config_path}")
        print(f"参数文件: {self.parameter_path}")
        print(f"边界文件: {self.input_path}")
        print(
            f"子系统数: {len(self.subsystems)}, rho: {self.rho:g}, "
            "beta=rho（标准缩放形式）, "
            f"最大迭代数: {self.max_iterations}, 控制时刻数: {self.n_controls}, "
            f"并行进程数: "
            f"{min(self.parallel_workers or len(self.subsystems), len(self.subsystems))}, "
            f"每个求解器线程数: {self.solver_threads_per_worker}"
        )
        print(
            "局部初值模式: "
            f"{self.initialization_mode}, "
            f"先检查零初值={self.initialization_try_zero_first}, "
            f"顺序={self.initialization_order}"
        )
        if self.water_level_safety_margin > 0:
            print(
                "QP水位约束安全裕度: "
                f"上下限各内收 {self.water_level_safety_margin:g} m"
            )
        if self.water_level_objective_mode == "steady_plateau":
            plateau_tolerance_text = (
                "未启用"
                if self.level_plateau_tolerance is None
                else f"±{self.level_plateau_tolerance:g} m"
            )
            print(
                "水位目标模式: 稳定平台优先, "
                f"stability_weight={self.level_stability_weight:g}, "
                f"平台逼近目标权重={self.state_weight:g}, "
                f"平台硬窄带={plateau_tolerance_text}, "
                f"扰动后稳定等待="
                f"{self.level_plateau_settling_delay_minutes:g} min"
            )
        elif self.water_level_objective_mode == "target_tracking_stable":
            phase_name = (
                "水位恢复阶段"
                if self.water_level_recovery_active
                else "死区内流量平衡阶段"
            )
            print(
                "水位目标模式: 目标跟踪+增量平稳, "
                f"阶段={phase_name}, 初始最大目标偏差="
                f"{self.initial_max_target_error:.6f} m, "
                f"本窗口切换阈值=±{self.active_phase_deadband:g} m, "
                f"初始最大稳态流量偏差="
                f"{self.initial_max_steady_flow_error:.6f} m3/s, "
                f"流量就绪阈值={self.steady_flow_ready_tolerance:g} m3/s, "
                f"水位就绪={self.water_level_ready_for_stable_phase}, "
                f"流量就绪={self.steady_flow_ready_for_stable_phase}, "
                f"稳定阶段死区目标={self.use_target_deadband_in_stable_phase}, "
                f"死区内中心正则={self.stable_center_tracking_weight:g}, "
                f"稳定阶段全时域流量跟踪="
                f"{self.stable_flow_tracking_all_horizon}, "
                f"阶段rho={self.rho:g}, "
                f"state_weight={self.state_weight:g}, "
                f"stability_weight={self.level_stability_weight:g}, "
                f"稳定阶段调整时间={self.stable_adjustment_minutes:g} min, "
                f"扰动后恢复时间={self.post_disturbance_recovery_minutes:g} min"
            )
        else:
            print(
                "水位目标模式: 逐时刻目标跟踪, "
                f"state_weight={self.state_weight:g}"
            )
        if self.terminal_level_increment_tolerance is not None:
            print(
                "终端稳态水位增量约束: 预测末"
                f"{self.terminal_increment_window_minutes:g} min内 "
                f"|deltaH| <= {self.terminal_level_increment_tolerance:g} m/"
                f"{self.project.timestep:g}min"
            )
        if self.control_objective_mode == "all_horizon":
            print(
                "控制动作目标: 全时域, "
                f"control_weight={self.control_weight:g}"
            )
        elif self.last_disturbance_step is None:
            print(
                "控制动作目标: 未检测到时域内扰动变化，按全时域处理, "
                f"control_weight={self.control_weight:g}"
            )
        else:
            relation = ">=" if self.control_objective_include_disturbance_end else ">"
            active_count = int(np.count_nonzero(self.control_objective_mask))
            print(
                "控制动作目标: 仅扰动结束后, "
                f"最后扰动时刻={self.project.time_range[self.last_disturbance_step]}, "
                f"来源={list(self.last_disturbance_sources)}, "
                f"惩罚时刻{relation}该时刻, 有效控制时刻数={active_count}, "
                f"control_weight={self.control_weight:g}"
            )
        if self.control_safety_weight > 0:
            print(
                "全时域控制安全权重: "
                f"safety_weight={self.control_safety_weight:g}"
            )
        if self.control_rate_weight > 0:
            print(
                "控制流量变化率权重: "
                f"rate_weight={self.control_rate_weight:g}"
            )
        if self.control_total_variation_weight > 0:
            print(
                "控制流量稀疏调整权重: "
                f"total_variation_weight="
                f"{self.control_total_variation_weight:g}"
            )
        if self.steady_flow_weight > 0:
            target_summary = ", ".join(
                f"{gate}: {values[0]:.4f}->{values[-1]:.4f}"
                for gate, values in self.steady_flow_targets.items()
            )
            print(
                "逐时准稳态绝对流量目标: "
                f"weight={self.steady_flow_weight:g}, "
                f"targets(start->end)={{{target_summary}}}"
            )
        if self.steady_flow_target_tolerance is not None:
            if self.steady_flow_allow_slack:
                max_slack_text = (
                    "不设硬上限"
                    if self.steady_flow_max_slack is None
                    else f"{self.steady_flow_max_slack:g} m3/s"
                )
                print(
                    "末端稳态绝对流量软等式: "
                    f"死区=±{self.steady_flow_target_tolerance:g} m3/s, "
                    f"slack_weight={self.steady_flow_slack_weight:g}, "
                    f"最大松弛={max_slack_text}"
                )
            else:
                print(
                    "末端稳态绝对流量硬容差: "
                    f"±{self.steady_flow_target_tolerance:g} m3/s"
                )
        if self.max_control_step_change is not None:
            print(
                "单个控制步最大流量变幅: "
                f"{self.max_control_step_change:g} m3/s"
            )
        if self.settled_control_max_step_change is not None:
            no_disturbance_text = ""
            if (
                self.settle_without_future_disturbance
                and self.last_disturbance_step is None
            ):
                if (
                    self.water_level_phase_switching_enabled
                    and not self.water_level_recovery_active
                ):
                    if self.stable_hold_active:
                        no_disturbance_text = (
                            "；一次性稳态调整已到截止时刻，"
                            "本窗口全部控制增量锁定为0"
                        )
                    elif self.stable_adjustment_remaining_minutes is not None:
                        no_disturbance_text = (
                            "；距固定稳态调整截止时刻剩余 "
                            f"{self.stable_adjustment_remaining_minutes:g} min"
                        )
                    elif self._settled_control_start_step() > 0:
                        no_disturbance_text = (
                            "；无未来扰动且水位已进目标死区时保留 "
                            f"{self.stable_adjustment_minutes:g} min稳定调整动作"
                        )
                    else:
                        no_disturbance_text = (
                            "；无未来扰动且水位进入目标死区后"
                            "仅当前控制点可校正"
                        )
                elif self._settled_control_start_step() > 0:
                    no_disturbance_text = (
                        "；无未来扰动且水位在目标死区外时保留 "
                        f"{self.post_disturbance_recovery_minutes:g} min恢复动作"
                    )
                else:
                    no_disturbance_text = (
                        "；无未来扰动且水位在目标死区外时"
                        "仅当前控制点可校正"
                    )
            print(
                "扰动后流量稳定约束: "
                f"等待 {self.control_settling_delay_minutes:g} min 后，"
                f"单步变化不超过 "
                f"{self.settled_control_max_step_change:g} m3/s"
                f"{no_disturbance_text}"
            )
        if self.max_control_abs_increment is not None:
            print(
                "相对当前流量最大调整幅度: "
                f"{self.max_control_abs_increment:g} m3/s"
            )
        if self.dispatch_rule_enabled and self.dispatch_rule_weight > 0:
            nonzero = {
                gate_id: int(np.count_nonzero(np.abs(values) > 1.0e-12))
                for gate_id, values in self.dispatch_rule_reference.items()
                if np.any(np.abs(values) > 1.0e-12)
            }
            print(
                "输水延迟软调度参考: 已启用, "
                f"weight={self.dispatch_rule_weight:g}, 非零控制点={nonzero}"
            )
        print("局部迭代模式: 子系统内全部非固定闸门联合 QP（每代一次）")
        print(
            "边界协调模式: 公共边共识变量 z + 两侧缩放对偶 y, "
            f"过松弛 alpha={self.over_relaxation:g}"
        )
        if self.early_stop_max_disagreement is not None:
            print(
                "副本精修模式: r/s满足而最大副本偏差未满足时，"
                f"alpha={self.copy_polishing_over_relaxation:g}, "
                f"连续{self.copy_polishing_patience_iterations}代后rho="
                f"{self.copy_polishing_rho:g}（精修阶段锁定）"
            )
        if self.rho_balance_enabled:
            print(
                "rho残差平衡: 已启用, "
                f"每{self.rho_update_interval}代检查, mu={self.rho_balance_mu:g}, "
                f"范围=[{self.rho_balance_min:g}, {self.rho_balance_max:g}]"
            )
        else:
            print("rho残差平衡: 未启用")
        if self.initialization_order == "downstream_to_upstream":
            initialization_chain = []
            for subsystem, downstream_name, inherited_gate in (
                self._sequential_initialization_plan()
            ):
                if downstream_name is None:
                    initialization_chain.append(f"{subsystem.name}(最下游先求)")
                else:
                    initialization_chain.append(
                        f"{downstream_name}.{inherited_gate}"
                        f"->{subsystem.name}.{inherited_gate}"
                    )
            print("顺序初始化链: " + ", ".join(initialization_chain))
        for subsystem in self.subsystems:
            print(
                f"  - {subsystem.name}: canals={list(subsystem.canals)}, "
                f"gates={self.subsystem_gates[subsystem.name]}"
            )
        print(f"一致性闸门: {self.consensus_gates}")
        print("一致性边:")
        for edge in self.consensus_edges:
            print(f"  - {edge.name}")
        print(f"固定边界闸门: {sorted(self.fixed_gates)}")
        if self.backward_transfer_enabled:
            print(
                "下游向上游热启动传递: 已启用（不进入一致性邻居项）, "
                f"sources={self.backward_sources}"
            )
        else:
            print("下游向上游传递: 未启用")
        if self.adaptive_weights_enabled:
            print(
                "自适应权重: 已启用, "
                f"仅前{self.adaptive_iterations}代启用, "
                f"一致性优先={self.consensus_priority_iterations}代, "
                f"过渡={self.weight_transition_iterations}代, "
                f"rho={self.adaptive_rho_initial:g}->{self.adaptive_rho_final:g}, "
                "水位权重="
                f"{self.adaptive_state_weight_initial:g}"
                f"->{self.adaptive_state_weight_final:g}, "
                f"硬替换接受阈值={self.copy_acceptance_tolerance:g}, "
                f"单代最多重算={self.max_retries_per_iteration}次"
            )
            print(
                "固定阶段: 水位/控制权重恢复原始值, rho 锁定为"
                f"第{self.adaptive_iterations}代实际接受值"
            )
        else:
            print("自适应权重: 未启用")
        print("=" * 88)
        print(
            "迭代 |   原始残差 r   |   对偶残差 s   |  eps_pri  |  eps_dual "
            "| 最大副本偏差 |    rho    | 水位权重 | 重算 | 用时/s"
        )

    @staticmethod
    def _print_residual(record: ResidualRecord) -> None:
        print(
            f"{record.iteration:4d} | {record.primal:14.6e} | "
            f"{record.dual:14.6e} | {record.eps_primal:9.3e} | "
            f"{record.eps_dual:9.3e} | {record.max_disagreement:12.6e} | "
            f"{record.rho:9.2e} | {record.state_weight:8.2e} | "
            f"{record.retries:4d} | {record.elapsed_seconds:6.2f}"
        )

    def _worker_assignments(self, worker_count: int) -> List[List[str]]:
        """稳定地把子系统绑定到工作进程，并尽量均衡闸门求解数量。"""

        assignments: List[List[str]] = [[] for _ in range(worker_count)]
        loads = [0] * worker_count
        weighted_subsystems = []
        for order, subsystem in enumerate(self.subsystems):
            solve_count = sum(
                not self._is_fixed_copy(subsystem.name, gate_id)
                for gate_id in self.subsystem_gates[subsystem.name]
            )
            weighted_subsystems.append((-solve_count, order, subsystem.name))

        for negative_count, _, subsystem_name in sorted(weighted_subsystems):
            worker_id = min(range(worker_count), key=lambda index: loads[index])
            assignments[worker_id].append(subsystem_name)
            loads[worker_id] += -negative_count
        return assignments

    def _build_subsystem_payload(
        self,
        subsystem: SubsystemDefinition,
        warm_start_snapshot: Mapping[Tuple[str, str], np.ndarray],
        edge_consensus_snapshot: Mapping[str, np.ndarray],
        scaled_dual_snapshot: Mapping[Tuple[str, str], np.ndarray],
        rho_value: float,
        state_weight_value: float,
    ) -> dict:
        """只打包本子系统局部副本及其直接相邻边，避免跨区域数据混用。"""

        local_snapshot = {
            gate_id: self._validated_control_vector(
                warm_start_snapshot[(subsystem.name, gate_id)],
                f"主进程/{subsystem.name} 本地闸门 {gate_id}",
            ).copy()
            for gate_id in self.subsystem_gates[subsystem.name]
        }
        local_consensus = {}
        local_scaled_dual = {}
        for gate_id in self.subsystem_gates[subsystem.name]:
            if self._is_fixed_copy(subsystem.name, gate_id):
                continue
            for edge in self.edges_by_copy[(subsystem.name, gate_id)]:
                local_consensus[edge.name] = self._validated_control_vector(
                    edge_consensus_snapshot[edge.name],
                    f"主进程/{subsystem.name} 共识边 {edge.name}",
                ).copy()
                local_scaled_dual[edge.name] = self._validated_control_vector(
                    scaled_dual_snapshot[(edge.name, subsystem.name)],
                    f"主进程/{subsystem.name} 缩放对偶 {edge.name}",
                ).copy()

        return {
            "subsystem_name": subsystem.name,
            "local_snapshot": local_snapshot,
            "consensus_snapshot": local_consensus,
            "scaled_dual_snapshot": local_scaled_dual,
            "rho_value": rho_value,
            "state_weight_value": state_weight_value,
        }

    def _solve_parallel_attempt(
        self,
        assignments: Sequence[Sequence[str]],
        input_queues,
        output_queue,
        message_token: int,
        logical_iteration: int,
        warm_start_snapshot: Mapping[Tuple[str, str], np.ndarray],
        edge_consensus_snapshot: Mapping[str, np.ndarray],
        scaled_dual_snapshot: Mapping[Tuple[str, str], np.ndarray],
        rho_value: float,
        state_weight_value: float,
    ) -> Dict[str, LocalSolution]:
        """并行求解一次候选解；调用者决定是否提交该候选解。"""

        subsystem_by_name = {
            subsystem.name: subsystem for subsystem in self.subsystems
        }
        for worker_id, subsystem_names in enumerate(assignments):
            subsystem_payloads = [
                self._build_subsystem_payload(
                    subsystem_by_name[subsystem_name],
                    warm_start_snapshot,
                    edge_consensus_snapshot,
                    scaled_dual_snapshot,
                    rho_value,
                    state_weight_value,
                )
                for subsystem_name in subsystem_names
            ]
            input_queues[worker_id].put(
                ("solve", message_token, subsystem_payloads)
            )

        received_workers = set()
        result_by_name = {}
        for _ in assignments:
            try:
                message = output_queue.get(
                    timeout=self.worker_result_timeout_seconds
                )
            except queue.Empty as exc:
                raise TimeoutError(
                    f"等待第 {logical_iteration} 代子系统结果超时。"
                ) from exc
            kind, returned_token, worker_id, payload = message
            if returned_token != message_token:
                raise RuntimeError(
                    "工作进程消息标识混淆："
                    f"期望={message_token}, 实际={returned_token}, "
                    f"worker={worker_id}"
                )
            if kind == "error":
                raise RuntimeError(
                    f"第 {logical_iteration} 代工作进程 {worker_id} 失败：\n"
                    f"{payload}"
                )
            if kind != "result":
                raise RuntimeError(f"收到异常工作进程消息：{message}")
            if worker_id in received_workers:
                raise RuntimeError(
                    f"第 {logical_iteration} 代工作进程 {worker_id} 重复返回。"
                )
            received_workers.add(worker_id)
            for subsystem_name, result in payload.items():
                if subsystem_name in result_by_name:
                    raise RuntimeError(
                        f"第 {logical_iteration} 代子系统 {subsystem_name} "
                        "被多个进程重复返回。"
                    )
                result_by_name[subsystem_name] = result

        expected_names = set(subsystem_by_name)
        if set(result_by_name) != expected_names:
            raise RuntimeError(
                f"第 {logical_iteration} 代子系统结果集合错误："
                f"缺少={sorted(expected_names - set(result_by_name))}, "
                f"多余={sorted(set(result_by_name) - expected_names)}"
            )

        return {
            subsystem_name: LocalSolution(
                values=result[0],
                objective=result[1],
                status=result[2],
                solver=result[3],
                elapsed_seconds=result[4],
                parameter_seconds=result[5],
                solve_seconds=result[6],
                solver_reported_seconds=result[7],
            )
            for subsystem_name, result in result_by_name.items()
        }

    @staticmethod
    def _terminate_workers(worker_processes, input_queues, output_queue) -> None:
        for process in worker_processes:
            if process.is_alive():
                process.terminate()
        for process in worker_processes:
            process.join(timeout=10.0)
        for input_queue in input_queues:
            input_queue.cancel_join_thread()
            input_queue.close()
        output_queue.cancel_join_thread()
        output_queue.close()

    @staticmethod
    def _close_workers(worker_processes, input_queues, output_queue) -> None:
        for input_queue in input_queues:
            input_queue.put(None)
        for process in worker_processes:
            process.join(timeout=30.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=10.0)
        for input_queue in input_queues:
            input_queue.close()
            input_queue.join_thread()
        output_queue.close()
        output_queue.join_thread()

    def _apply_external_warm_start(self, warm_start: Mapping[str, object]) -> float:
        """应用上一个MPC窗口移位后的副本、z、y和rho。"""

        copy_snapshot = warm_start.get("copy_values", {})
        consensus_snapshot = warm_start.get("edge_consensus", {})
        dual_snapshot = warm_start.get("scaled_dual", {})
        if not isinstance(copy_snapshot, Mapping):
            raise ValueError("MPC热启动 copy_values 格式错误。")
        if set(consensus_snapshot) != set(self.edge_consensus):
            raise ValueError("MPC热启动的共识边集合与当前窗口不一致。")
        if set(dual_snapshot) != set(self.scaled_dual):
            raise ValueError("MPC热启动的对偶边集合与当前窗口不一致。")

        applied_copies = 0
        for key in self.copy_values:
            if key not in copy_snapshot:
                continue
            subsystem_name, gate_id = key
            if self._is_fixed_copy(subsystem_name, gate_id):
                continue
            self.copy_values[key] = self._validated_control_vector(
                copy_snapshot[key], f"MPC热启动副本 {subsystem_name}/{gate_id}"
            ).copy()
            applied_copies += 1
        for edge_name in self.edge_consensus:
            self.edge_consensus[edge_name] = self._validated_control_vector(
                consensus_snapshot[edge_name], f"MPC热启动共识 {edge_name}"
            ).copy()
        for key in self.scaled_dual:
            self.scaled_dual[key] = self._validated_control_vector(
                dual_snapshot[key], f"MPC热启动对偶 {key}"
            ).copy()

        warm_rho = float(warm_start.get("rho", self.rho))
        if not math.isfinite(warm_rho) or warm_rho <= 0:
            raise ValueError("MPC热启动 rho 必须是有限正数。")
        warm_rho = min(max(warm_rho, self.rho_balance_min), self.rho_balance_max)
        print(
            f"MPC跨窗口移位热启动: 副本={applied_copies}, "
            f"共识边={len(self.edge_consensus)}, rho={warm_rho:.3e}"
        )
        return warm_rho

    def solve(
        self, warm_start: Optional[Mapping[str, object]] = None
    ) -> List[ResidualRecord]:
        self._print_model_summary()
        self.converged = False
        converged = False
        worker_count = self.parallel_workers or len(self.subsystems)
        worker_count = min(worker_count, len(self.subsystems))
        assignments = self._worker_assignments(worker_count)
        context = get_context("spawn")
        output_queue = context.Queue()
        input_queues = []
        worker_processes = []

        # 每个子系统稳定绑定到同一进程，使 QP 编译缓存和 warm start 不会串用。
        for worker_id, subsystem_names in enumerate(assignments):
            input_queue = context.Queue(maxsize=2)
            process = context.Process(
                target=_dedicated_subsystem_worker,
                args=(
                    worker_id,
                    subsystem_names,
                    str(self.config_path),
                    input_queue,
                    output_queue,
                ),
                name=f"admm-worker-{worker_id}",
            )
            process.start()
            input_queues.append(input_queue)
            worker_processes.append(process)

        try:
            ready_workers = {}
            for _ in worker_processes:
                try:
                    message = output_queue.get(
                        timeout=self.worker_start_timeout_seconds
                    )
                except queue.Empty as exc:
                    raise TimeoutError("等待子系统工作进程初始化超时。") from exc
                kind, message_iteration, worker_id, payload = message
                if kind == "error":
                    raise RuntimeError(
                        f"工作进程 {worker_id} 初始化失败：\n{payload}"
                    )
                if kind != "ready" or message_iteration != 0:
                    raise RuntimeError(f"收到异常工作进程初始化消息：{message}")
                if worker_id in ready_workers:
                    raise RuntimeError(f"工作进程 {worker_id} 重复报告初始化完成。")
                expected_names = assignments[worker_id]
                if payload["subsystem_names"] != expected_names:
                    raise RuntimeError(
                        f"工作进程 {worker_id} 子系统绑定混淆："
                        f"期望={expected_names}, 实际={payload['subsystem_names']}"
                    )
                ready_workers[worker_id] = payload

            initialization_text = ", ".join(
                f"worker_{worker_id}({','.join(payload['subsystem_names'])})="
                f"{payload['build_seconds']:.2f}s"
                for worker_id, payload in sorted(ready_workers.items())
            )
            print(f"工作进程/联合QP缓存初始化: {initialization_text}")

            # 初值必须按物理位置串行生成，不能由各工作进程独立求解后再拼接。
            # QP 缓存仍在工作进程中并行构建，正式 ADMM 迭代也仍然并行。
            initialization_results = self._initialize_subsystems()
            initialized_by_name = {
                subsystem_name: initialization.values
                for subsystem_name, initialization in initialization_results.items()
            }
            initialization_info_by_name = {
                subsystem_name: {
                    "source": initialization.source,
                    "status": initialization.status,
                    "solver": initialization.solver,
                    "elapsed_seconds": initialization.elapsed_seconds,
                    "zero_max_violation": initialization.zero_max_violation,
                    "inherited_gates": list(initialization.inherited_gates),
                }
                for subsystem_name, initialization in initialization_results.items()
            }

            expected_subsystems = {
                subsystem.name for subsystem in self.subsystems
            }
            if set(initialized_by_name) != expected_subsystems:
                raise RuntimeError(
                    "局部初始化子系统集合错误："
                    f"缺少={sorted(expected_subsystems - set(initialized_by_name))}, "
                    f"多余={sorted(set(initialized_by_name) - expected_subsystems)}"
                )

            validated_initial_values = {}
            for subsystem in self.subsystems:
                raw_values = initialized_by_name[subsystem.name]
                expected_gates = set(self.subsystem_gates[subsystem.name])
                if set(raw_values) != expected_gates:
                    raise RuntimeError(
                        f"子系统 {subsystem.name} 初始化闸门集合错误："
                        f"缺少={sorted(expected_gates - set(raw_values))}, "
                        f"多余={sorted(set(raw_values) - expected_gates)}"
                    )
                values = {
                    gate_id: self._validated_control_vector(
                        raw_values[gate_id],
                        f"主进程/{subsystem.name} 初始化闸门 {gate_id}",
                    ).copy()
                    for gate_id in self.subsystem_gates[subsystem.name]
                }
                info = initialization_info_by_name[subsystem.name]
                if info["source"] != "zero":
                    violations = self._subsystem_feasibility_violations(
                        subsystem, values
                    )
                    max_violation = violations[0][0] if violations else 0.0
                    if max_violation > max(
                        self.initialization_feasibility_tolerance, 1.0e-6
                    ):
                        raise RuntimeError(
                            f"子系统 {subsystem.name} 回传的局部初值不可行："
                            f"{max_violation:.6e}, {violations[0][1]}。"
                        )
                validated_initial_values[subsystem.name] = values

            self.local_values = validated_initial_values
            for subsystem in self.subsystems:
                for gate_id, values in self.local_values[
                    subsystem.name
                ].items():
                    self.copy_values[(subsystem.name, gate_id)] = values.copy()

            initialization_details = ", ".join(
                f"{subsystem.name}:{initialization_info_by_name[subsystem.name]['source']}"
                f"/{initialization_info_by_name[subsystem.name]['solver']}"
                f"/{initialization_info_by_name[subsystem.name]['elapsed_seconds']:.2f}s"
                f"/继承={initialization_info_by_name[subsystem.name]['inherited_gates']}"
                for subsystem in self.subsystems
            )
            print(f"顺序局部可行初值: {initialization_details}")

            # 由两侧可行初值建立第一代公共边变量，缩放对偶从零开始。
            for edge in self.consensus_edges:
                self.edge_consensus[edge.name] = 0.5 * (
                    self.local_values[edge.upstream][edge.gate_id]
                    + self.local_values[edge.downstream][edge.gate_id]
                )
                self.scaled_dual[(edge.name, edge.upstream)].fill(0.0)
                self.scaled_dual[(edge.name, edge.downstream)].fill(0.0)

            rho_value = self.rho
            if warm_start is not None:
                try:
                    rho_value = self._apply_external_warm_start(warm_start)
                except (KeyError, TypeError, ValueError) as error:
                    print(f"警告: MPC跨窗口热启动无效，本窗口改用冷启动：{error}")
            state_weight_value = self.state_weight
            copy_polishing = False
            copy_polishing_candidate_count = 0
            for iteration in range(1, self.max_iterations + 1):
                start = time.perf_counter()
                warm_start_snapshot = {
                    key: values.copy() for key, values in self.copy_values.items()
                }
                previous_consensus = {
                    name: values.copy()
                    for name, values in self.edge_consensus.items()
                }
                scaled_dual_snapshot = {
                    key: values.copy() for key, values in self.scaled_dual.items()
                }
                message_token = iteration * 100000
                local_solutions = self._solve_parallel_attempt(
                    assignments,
                    input_queues,
                    output_queue,
                    message_token,
                    iteration,
                    warm_start_snapshot,
                    previous_consensus,
                    scaled_dual_snapshot,
                    rho_value,
                    state_weight_value,
                )

                self.local_values = {
                    name: solution.values
                    for name, solution in local_solutions.items()
                }
                self._update_consensus_and_scaled_duals(
                    previous_consensus,
                    self.copy_polishing_over_relaxation
                    if copy_polishing
                    else None,
                )
                record = self._calculate_residuals(
                    iteration,
                    previous_consensus,
                    time.perf_counter() - start,
                    rho_value,
                    state_weight_value,
                    0,
                )
                # 下游结果只作为下一代热启动，不参与 z/y 更新或残差。
                self._propagate_downstream_copies()
                self.history.append(record)
                self._print_residual(record)
                if self.print_subsystem_timings:
                    timings = ", ".join(
                        f"{subsystem.name}:total="
                        f"{local_solutions[subsystem.name].elapsed_seconds:.2f}s,"
                        f"param={local_solutions[subsystem.name].parameter_seconds:.3f}s,"
                        f"solve_call={local_solutions[subsystem.name].solve_seconds:.2f}s,"
                        f"solver={local_solutions[subsystem.name].solver_reported_seconds:.2f}s"
                        for subsystem in self.subsystems
                    )
                    print(f"      子系统耗时(接受尝试): {timings}")

                if (
                    iteration >= self.min_iterations
                    and record.primal <= record.eps_primal
                    and record.dual <= record.eps_dual
                    and (
                        self.early_stop_max_disagreement is None
                        or record.max_disagreement
                        <= self.early_stop_max_disagreement
                    )
                ):
                    converged = True
                    break
                copy_only_blocked = (
                    self.early_stop_max_disagreement is not None
                    and record.primal <= record.eps_primal
                    and record.dual <= record.eps_dual
                    and record.max_disagreement
                    > self.early_stop_max_disagreement
                )
                if not copy_polishing:
                    copy_polishing_candidate_count = (
                        copy_polishing_candidate_count + 1
                        if copy_only_blocked
                        else 0
                    )
                if (
                    not copy_polishing
                    and copy_polishing_candidate_count
                    >= self.copy_polishing_patience_iterations
                ):
                    copy_polishing = True
                    maximum, edge_name, control_index = (
                        self._current_max_disagreement_location()
                    )
                    time_index = self.control_steps[control_index]
                    print(
                        "      进入副本精修: 标准r/s已满足，仅点态副本偏差"
                        f"连续{copy_polishing_candidate_count}代未满足；"
                        f"{edge_name}, 控制时刻="
                        f"{self.project.time_range[time_index]}, "
                        f"偏差={maximum:.6e}, alpha "
                        f"{self.over_relaxation:g}->"
                        f"{self.copy_polishing_over_relaxation:g}, rho "
                        f"{rho_value:.3e}->{self.copy_polishing_rho:.3e}"
                    )
                    if self.copy_polishing_rho != rho_value:
                        dual_scale = rho_value / self.copy_polishing_rho
                        for key in self.scaled_dual:
                            self.scaled_dual[key] *= dual_scale
                        rho_value = self.copy_polishing_rho
                if not copy_polishing:
                    rho_value = self._balance_rho(iteration, record)
        except BaseException:
            self._terminate_workers(
                worker_processes, input_queues, output_queue
            )
            raise
        else:
            self._close_workers(worker_processes, input_queues, output_queue)

        if converged:
            print(f"ADMM 在第 {self.history[-1].iteration} 代达到停止条件。")
        else:
            maximum, edge_name, control_index = (
                self._current_max_disagreement_location()
            )
            location_text = ""
            if control_index >= 0:
                time_index = self.control_steps[control_index]
                location_text = (
                    f" 最大偏差位置={edge_name}/"
                    f"{self.project.time_range[time_index]}, "
                    f"偏差={maximum:.6e}。"
                )
            print(
                f"ADMM 达到最大迭代数 {self.max_iterations}；"
                "请结合残差判断是否需要增加迭代数或调整 rho。"
                + location_text
            )
        self.converged = converged
        return self.history

    def _global_control_matrix(self) -> List[List[float]]:
        by_gate = {}
        for gate_id in self.gate_order:
            if gate_id in self.fixed_gates:
                by_gate[gate_id] = self.fixed_delta[gate_id]
            elif gate_id in self.backward_sources:
                source_name = self.backward_sources[gate_id]
                by_gate[gate_id] = self.copy_values[(source_name, gate_id)]
            else:
                only_member = self.gate_members[gate_id][0]
                by_gate[gate_id] = self.copy_values[(only_member, gate_id)]

        return [
            [float(by_gate[gate_id][control_index]) for gate_id in self.gate_order]
            for control_index in range(self.n_controls)
        ]

    def print_control_increments(self) -> None:
        control_matrix = self._global_control_matrix()
        print("\n最终控制增量 ΔQ（仅列出控制时刻）")
        print("时间\t" + "\t".join(self.gate_order))
        for index, values in enumerate(control_matrix):
            time_index = self.control_steps[index]
            print(self.project.time_range[time_index], end="\t")
            print("\t".join(f"{value:.8f}" for value in values))

    def replay_and_print(self) -> None:
        """沿用原完整模型，将 ADMM 增量还原为绝对流量和水位并打印。"""

        # 固定边界闸的 flowseries 是 boundary_Flowseries 给出的完整绝对
        # 流量序列。storageEndResult 面向由控制增量重构的普通末端闸；
        # 若保留它对固定边界的写入，会把同一次边界阶跃再次累加。
        fixed_absolute_series = {
            gate_id: list(self.gate_by_id[gate_id].flowseries)
            for gate_id in self.fixed_gates
            if gate_id in self.gate_by_id
        }
        control_matrix = self._global_control_matrix()
        flow_series, x_matrix, upstream_levels = calOptimalEquResult(
            control_matrix,
            self.upstream_level_initial,
            self.initial_flow,
            self.project,
            self.matrices,
            self.x_initial,
            self.d_offtake,
            self.reference,
            self.matrix_q,
            self.matrix_r,
        )
        storageStateEquResult(
            flow_series, x_matrix, upstream_levels, self.project
        )

        end_gate = self.project.gateEntitys[-1]
        try:
            storageEndResult(
                end_gate,
                control_matrix,
                end_gate.flowseries[0],
                self.project,
            )
        finally:
            # 必须在 writeOutput 前恢复，使打印、MPC执行和输入文件使用
            # 同一条固定边界绝对流量序列。
            for gate_id, values in fixed_absolute_series.items():
                self.gate_by_id[gate_id].flowseries = values
        print("\n完整模型回放结果")
        writeOutput(self.project)

    def run(self) -> None:
        self.solve()
        if not self.converged:
            last = self.history[-1]
            raise RuntimeError(
                "ADMM 未满足停止条件，禁止将未收敛控制序列作为最终结果"
                "回放。"
                f"最后一代 r={last.primal:.6e} (eps={last.eps_primal:.6e}), "
                f"s={last.dual:.6e} (eps={last.eps_dual:.6e})。"
            )
        self.print_control_increments()
        self.replay_and_print()


def _dedicated_subsystem_worker(
    worker_id: int,
    subsystem_names: Sequence[str],
    config_path: str,
    input_queue,
    output_queue,
) -> None:
    """固定工作进程：永久持有指定子系统的 QP 缓存和 warm-start 状态。"""

    try:
        build_start = time.perf_counter()
        controller = FlexibleDADMMController(Path(config_path))
        subsystem_by_name = {
            subsystem.name: subsystem for subsystem in controller.subsystems
        }
        unknown = set(subsystem_names) - set(subsystem_by_name)
        if unknown:
            raise KeyError(f"worker {worker_id} 绑定了未知子系统：{sorted(unknown)}")
        problem_caches = {
            subsystem_name: controller._build_subsystem_problem_cache(
                subsystem_by_name[subsystem_name]
            )
            for subsystem_name in subsystem_names
        }
        output_queue.put(
            (
                "ready",
                0,
                worker_id,
                {
                    "subsystem_names": list(subsystem_names),
                    "build_seconds": time.perf_counter() - build_start,
                },
            )
        )
    except BaseException:
        output_queue.put(("error", 0, worker_id, traceback.format_exc()))
        return

    while True:
        message = input_queue.get()
        if message is None:
            return
        kind, iteration, subsystem_payloads = message
        if kind != "solve":
            output_queue.put(
                (
                    "error",
                    iteration,
                    worker_id,
                    f"未知工作进程命令：{kind}",
                )
            )
            return

        try:
            payload_by_name = {}
            for payload in subsystem_payloads:
                subsystem_name = payload["subsystem_name"]
                if subsystem_name in payload_by_name:
                    raise ValueError(
                        f"worker {worker_id} 收到重复子系统数据：{subsystem_name}"
                    )
                payload_by_name[subsystem_name] = payload
            if set(payload_by_name) != set(subsystem_names):
                raise ValueError(
                    f"worker {worker_id} 第 {iteration} 代数据路由错误："
                    f"期望={sorted(subsystem_names)}, "
                    f"实际={sorted(payload_by_name)}"
                )

            results = {}
            for subsystem_name in subsystem_names:
                payload = payload_by_name[subsystem_name]
                solution = controller._solve_subsystem(
                    subsystem_by_name[subsystem_name],
                    payload["local_snapshot"],
                    payload["consensus_snapshot"],
                    payload["scaled_dual_snapshot"],
                    problem_caches[subsystem_name],
                    float(payload["rho_value"]),
                    float(payload["state_weight_value"]),
                )
                # 仅传基础对象，避免 Windows spawn 下的数据类模块名差异。
                results[subsystem_name] = (
                    solution.values,
                    solution.objective,
                    solution.status,
                    solution.solver,
                    solution.elapsed_seconds,
                    solution.parameter_seconds,
                    solution.solve_seconds,
                    solution.solver_reported_seconds,
                )
            output_queue.put(("result", iteration, worker_id, results))
        except BaseException:
            output_queue.put(
                ("error", iteration, worker_id, traceback.format_exc())
            )
            return


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="配置驱动的任意子系统 D-ADMM 调度计算"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"JSON 配置文件，默认：{DEFAULT_CONFIG_PATH}",
    )
    return parser.parse_args()


if __name__ == "__main__":
    freeze_support()
    arguments = parse_arguments()
    FlexibleDADMMController(arguments.config).run()
