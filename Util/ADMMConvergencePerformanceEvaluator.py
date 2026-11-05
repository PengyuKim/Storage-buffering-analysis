"""Compare ADMM convergence speed from two MPC result workbooks.

Only the convergence-speed indicators confirmed for this experiment are
calculated. ``MPC滚动耗时`` supplies the final iteration of every MPC window;
``ADMM迭代结果`` supplies the full residual trajectory of the first window.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import openpyxl


# ========================== 可调整参数 ==========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULT_DIR = PROJECT_ROOT / "data" / "ADMMresultanalysisi"
OUTPUT_DIRECTORY = PROJECT_ROOT / "data" / "ADMMresultanalysisi"

# 两个方案的标签和文件路径可分别修改；改善百分比表示第一个方案
# 相对第二个方案的改善，因此第二个方案作为基准。
COMPARISON_CASES: list[tuple[str, Path]] = [
    ("方案-ADMM改进版", DEFAULT_RESULT_DIR / "结果分析-测试工况3.xlsx"),
    ("方案-分布式控制2子系统", DEFAULT_RESULT_DIR / "结果分析-测试工况3对照.xlsx"),
]

MPC_TIMING_SHEET = "MPC滚动耗时"
FIRST_WINDOW_ITERATION_SHEET = "ADMM迭代结果"

SUMMARY_OUTPUT_NAME = "ADMM收敛速度指标汇总.csv"
COMPARISON_OUTPUT_NAME = "ADMM收敛速度指标对比.csv"
COMPARISON_RELATIVE_TOLERANCE = 1.0e-9
MAX_COPY_DEVIATION_TOLERANCE = 1.0e-6


@dataclass(frozen=True)
class WindowRecord:
    cycle: int
    final_iteration: int


@dataclass(frozen=True)
class IterationRecord:
    iteration: int
    primal: float
    dual: float
    eps_primal: float
    eps_dual: float
    max_disagreement: float


@dataclass(frozen=True)
class MetricDefinition:
    key: str
    label: str
    unit: str
    source: str


# 总体窗口与第一个典型窗口分开评价，不进行跨层次等权计分。
METRICS: tuple[MetricDefinition, ...] = (
    MetricDefinition(
        "mean_convergence_iterations", "平均收敛迭代次数", "代", "全部MPC窗口"
    ),
    MetricDefinition(
        "p95_convergence_iterations", "95%分位收敛代数", "代", "全部MPC窗口"
    ),
    MetricDefinition(
        "primal_stable_hit_iteration",
        "原始残差稳定达标代数Kr",
        "代",
        "第一个MPC窗口",
    ),
    MetricDefinition(
        "dual_stable_hit_iteration",
        "对偶残差稳定达标代数Ks",
        "代",
        "第一个MPC窗口",
    ),
    MetricDefinition(
        "copy_stable_hit_iteration",
        "最大副本偏差稳定达标代数Kd",
        "代",
        "第一个MPC窗口",
    ),
    MetricDefinition(
        "primal_contraction_factor",
        "原始残差经验收缩因子qr",
        "-",
        "第一个MPC窗口1至Kr代",
    ),
    MetricDefinition(
        "dual_contraction_factor",
        "对偶残差经验收缩因子qs",
        "-",
        "第一个MPC窗口1至Ks代",
    ),
    MetricDefinition(
        "copy_contraction_factor",
        "最大副本偏差经验收缩因子qd",
        "-",
        "第一个MPC窗口1至Kd代",
    ),
)


def normalize_text(value: object) -> str:
    return "" if value is None else str(value).strip()


def split_source_row(values: Iterable[object]) -> list[str]:
    cells = [normalize_text(value) for value in values]
    populated = [value for value in cells if value]
    if len(populated) == 1 and "|" in populated[0]:
        return [part.strip() for part in populated[0].split("|")]
    return cells


def open_sheet(path: Path, sheet_name: str):
    if not path.exists():
        raise FileNotFoundError(f"结果文件不存在: {path}")
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if sheet_name not in workbook.sheetnames:
        existing = workbook.sheetnames
        workbook.close()
        raise ValueError(
            f"{path.name} 不包含工作表 {sheet_name!r}；现有工作表={existing}"
        )
    return workbook, workbook[sheet_name]


def read_window_records(path: Path) -> list[WindowRecord]:
    workbook, sheet = open_sheet(path, MPC_TIMING_SHEET)
    records: list[WindowRecord] = []
    try:
        for row_number, values in enumerate(sheet.iter_rows(values_only=True), start=1):
            parts = split_source_row(values)
            if len(parts) < 4:
                continue
            try:
                cycle = int(parts[0])
                final_iteration = int(parts[3])
            except (TypeError, ValueError):
                continue
            if cycle < 1 or final_iteration < 1:
                raise ValueError(
                    f"{path.name}/{MPC_TIMING_SHEET} 第{row_number}行"
                    "的窗口编号和最终代数必须为正数。"
                )
            records.append(WindowRecord(cycle, final_iteration))
    finally:
        workbook.close()

    if not records:
        raise ValueError(
            f"{path.name}/{MPC_TIMING_SHEET} 中没有可解析的MPC窗口记录。"
        )
    cycles = [record.cycle for record in records]
    if len(cycles) != len(set(cycles)):
        raise ValueError(f"{path.name}/{MPC_TIMING_SHEET} 中存在重复窗口编号。")
    return records


def read_iteration_records(path: Path) -> list[IterationRecord]:
    workbook, sheet = open_sheet(path, FIRST_WINDOW_ITERATION_SHEET)
    records: list[IterationRecord] = []
    try:
        for row_number, values in enumerate(sheet.iter_rows(values_only=True), start=1):
            parts = split_source_row(values)
            if len(parts) < 6:
                continue
            try:
                iteration = int(parts[0])
                numeric = [float(parts[index]) for index in range(1, 6)]
            except (TypeError, ValueError):
                continue
            if iteration < 1 or not all(math.isfinite(value) for value in numeric):
                raise ValueError(
                    f"{path.name}/{FIRST_WINDOW_ITERATION_SHEET} "
                    f"第{row_number}行存在无效数值。"
                )
            if numeric[2] <= 0 or numeric[3] <= 0:
                raise ValueError(
                    f"{path.name}/{FIRST_WINDOW_ITERATION_SHEET} "
                    f"第{row_number}行的残差阈值必须大于0。"
                )
            records.append(IterationRecord(iteration, *numeric))
    finally:
        workbook.close()

    if not records:
        raise ValueError(
            f"{path.name}/{FIRST_WINDOW_ITERATION_SHEET} 中没有可解析的迭代记录。"
        )
    iterations = [record.iteration for record in records]
    if iterations != list(range(1, len(records) + 1)):
        raise ValueError(
            f"{path.name}/{FIRST_WINDOW_ITERATION_SHEET} 的迭代编号必须从1连续递增。"
        )
    return records


def percentile(values: Iterable[float], probability: float) -> float:
    data = sorted(float(value) for value in values)
    if not data:
        raise ValueError("不能对空数据计算分位数。")
    position = (len(data) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return data[lower]
    weight = position - lower
    return data[lower] * (1.0 - weight) + data[upper] * weight


def stable_hit_iteration(values: list[float], thresholds: list[float], name: str) -> int:
    """First iteration after the final threshold violation."""
    violations = [
        index
        for index, (value, threshold) in enumerate(
            zip(values, thresholds), start=1
        )
        if value > threshold
    ]
    if not violations:
        return 1
    hit_iteration = violations[-1] + 1
    if hit_iteration > len(values):
        raise ValueError(f"第一个MPC窗口结束时{name}仍未满足停止阈值。")
    return hit_iteration


def empirical_contraction_factor(values: list[float], end_iteration: int) -> float:
    """Fit log(residual_k) through its stable hit and return exp(slope)."""
    fitted_values = values[:end_iteration]
    count = len(fitted_values)
    if count < 2:
        raise ValueError("至少需要两代残差才能计算经验收缩因子。")
    x_mean = (count + 1.0) / 2.0
    y_values = [math.log(max(value, 1.0e-300)) for value in fitted_values]
    y_mean = math.fsum(y_values) / count
    numerator = math.fsum(
        (index - x_mean) * (value - y_mean)
        for index, value in enumerate(y_values, start=1)
    )
    denominator = math.fsum(
        (index - x_mean) ** 2 for index in range(1, count + 1)
    )
    return math.exp(numerator / denominator)


def calculate_metrics(
    window_records: list[WindowRecord],
    iteration_records: list[IterationRecord],
    max_copy_deviation_tolerance: float,
) -> dict[str, float]:
    final_iterations = [float(record.final_iteration) for record in window_records]
    primal_values = [record.primal for record in iteration_records]
    dual_values = [record.dual for record in iteration_records]
    copy_values = [record.max_disagreement for record in iteration_records]
    primal_thresholds = [record.eps_primal for record in iteration_records]
    dual_thresholds = [record.eps_dual for record in iteration_records]
    primal_hit = stable_hit_iteration(
        primal_values, primal_thresholds, "原始残差"
    )
    dual_hit = stable_hit_iteration(dual_values, dual_thresholds, "对偶残差")
    copy_hit = stable_hit_iteration(
        copy_values,
        [max_copy_deviation_tolerance] * len(copy_values),
        "最大副本偏差",
    )
    return {
        "window_count": float(len(window_records)),
        "first_window_iteration_count": float(len(iteration_records)),
        "max_copy_deviation_tolerance": max_copy_deviation_tolerance,
        "mean_convergence_iterations": (
            math.fsum(final_iterations) / len(final_iterations)
        ),
        "p95_convergence_iterations": percentile(final_iterations, 0.95),
        "primal_stable_hit_iteration": float(primal_hit),
        "dual_stable_hit_iteration": float(dual_hit),
        "copy_stable_hit_iteration": float(copy_hit),
        "primal_contraction_factor": empirical_contraction_factor(
            primal_values, primal_hit
        ),
        "dual_contraction_factor": empirical_contraction_factor(
            dual_values, dual_hit
        ),
        "copy_contraction_factor": empirical_contraction_factor(
            copy_values, copy_hit
        ),
    }


def compare_lower_is_better(first: float, second: float) -> int:
    if math.isclose(
        first,
        second,
        rel_tol=COMPARISON_RELATIVE_TOLERANCE,
        abs_tol=1.0e-15,
    ):
        return 0
    return 1 if first < second else 2


def improvement_of_first(first: float, second: float) -> float:
    """Return first scheme's lower-is-better improvement over second."""
    if math.isclose(second, 0.0, rel_tol=0.0, abs_tol=1.0e-15):
        return 0.0 if math.isclose(first, 0.0, abs_tol=1.0e-15) else math.nan
    return (second - first) / abs(second) * 100.0


def safe_label(label: str) -> str:
    cleaned = label.strip()
    if not cleaned:
        raise ValueError("方案标签不能为空。")
    return cleaned


def resolve_cases(args: argparse.Namespace) -> list[tuple[str, Path]]:
    if args.case:
        cases: list[tuple[str, Path]] = []
        for specification in args.case:
            if "=" not in specification:
                raise ValueError(f"--case格式应为 标签=Excel路径: {specification!r}")
            label, path_text = specification.split("=", 1)
            cases.append((safe_label(label), Path(path_text.strip()).resolve()))
    else:
        cases = [(safe_label(label), path.resolve()) for label, path in COMPARISON_CASES]
    if len(cases) != 2:
        raise ValueError("必须配置且只能配置两个对照方案。")
    if cases[0][0] == cases[1][0]:
        raise ValueError("两个方案的标签不能相同。")
    return cases


def write_csv(path: Path, rows: Iterable[Iterable[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows(rows)


def display_label(metric: MetricDefinition) -> str:
    return metric.label


def build_summary_rows(
    cases: list[tuple[str, Path]],
    results: list[dict[str, float]],
) -> list[list[object]]:
    header: list[object] = [
        "方案",
        "源文件",
        "MPC窗口数",
        "第一个窗口完整迭代代数",
        "最大副本偏差达标阈值",
    ]
    header.extend(display_label(metric) for metric in METRICS)
    rows = [header]
    for (label, path), result in zip(cases, results):
        row: list[object] = [
            label,
            str(path),
            int(result["window_count"]),
            int(result["first_window_iteration_count"]),
            result["max_copy_deviation_tolerance"],
        ]
        row.extend(result[metric.key] for metric in METRICS)
        rows.append(row)
    return rows


def build_comparison_rows(
    cases: list[tuple[str, Path]],
    results: list[dict[str, float]],
) -> list[list[object]]:
    first_label, second_label = cases[0][0], cases[1][0]
    rows: list[list[object]] = [[
        "数据来源",
        "评价指标",
        "单位",
        first_label,
        second_label,
        f"{first_label}相对{second_label}改善百分比",
        "更优方案",
    ]]
    for metric in METRICS:
        first = results[0][metric.key]
        second = results[1][metric.key]
        comparison = compare_lower_is_better(first, second)
        winner = "平局" if comparison == 0 else (
            first_label if comparison == 1 else second_label
        )
        rows.append([
            metric.source,
            display_label(metric),
            metric.unit,
            first,
            second,
            improvement_of_first(first, second),
            winner,
        ])
    rows.extend(build_conclusion_rows(cases, results))
    return rows


def conclusion_for_keys(
    keys: tuple[str, ...],
    cases: list[tuple[str, Path]],
    results: list[dict[str, float]],
) -> str:
    winners = {
        compare_lower_is_better(results[0][key], results[1][key])
        for key in keys
    }
    winners.discard(0)
    if not winners:
        return "平局"
    if len(winners) > 1:
        return "两个方案各有优势"
    winner = winners.pop()
    return cases[0][0] if winner == 1 else cases[1][0]


def build_conclusion_rows(
    cases: list[tuple[str, Path]],
    results: list[dict[str, float]],
) -> list[list[object]]:
    groups = (
        (
            "总体MPC窗口收敛更优方案",
            ("mean_convergence_iterations", "p95_convergence_iterations"),
        ),
        (
            "第一个窗口原始残差收敛更优方案",
            ("primal_stable_hit_iteration", "primal_contraction_factor"),
        ),
        (
            "第一个窗口对偶残差收敛更优方案",
            ("dual_stable_hit_iteration", "dual_contraction_factor"),
        ),
        (
            "第一个窗口最大副本偏差收敛更优方案",
            ("copy_stable_hit_iteration", "copy_contraction_factor"),
        ),
    )
    rows: list[list[object]] = [[]]
    for label, keys in groups:
        rows.append([
            "分层结论",
            label,
            "",
            "",
            "",
            "",
            conclusion_for_keys(keys, cases, results),
        ])
    return rows


def format_value(value: float) -> str:
    if not math.isfinite(value):
        return "无法计算"
    if value == 0.0:
        return "0"
    if abs(value) < 1.0e-3 or abs(value) >= 1.0e4:
        return f"{value:.6e}"
    return f"{value:.6f}"


def print_report(
    cases: list[tuple[str, Path]],
    results: list[dict[str, float]],
) -> None:
    first_label, second_label = cases[0][0], cases[1][0]
    print("=" * 96)
    print("ADMM收敛速度对比（不评价计算耗时和最终残差大小）")
    print("=" * 96)
    for (label, path), result in zip(cases, results):
        print(f"\n{label}\n  输入: {path}")
        print(
            f"  MPC窗口数: {int(result['window_count'])}; "
            f"第一个窗口完整迭代代数: "
            f"{int(result['first_window_iteration_count'])}"
        )
        print(
            "  最大副本偏差达标阈值: "
            f"{result['max_copy_deviation_tolerance']:.6e}"
        )
        for metric in METRICS:
            print(f"  {display_label(metric)}: {format_value(result[metric.key])} {metric.unit}")

    print("\n逐项对比（全部指标均为越小越好）")
    for metric in METRICS:
        first = results[0][metric.key]
        second = results[1][metric.key]
        comparison = compare_lower_is_better(first, second)
        winner = "平局" if comparison == 0 else (
            first_label if comparison == 1 else second_label
        )
        print(f"  {display_label(metric)}: {winner}")

    print("\n分层结论")
    conclusion_groups = (
        (
            "总体MPC窗口收敛更优方案",
            ("mean_convergence_iterations", "p95_convergence_iterations"),
        ),
        (
            "第一个窗口原始残差收敛更优方案",
            ("primal_stable_hit_iteration", "primal_contraction_factor"),
        ),
        (
            "第一个窗口对偶残差收敛更优方案",
            ("dual_stable_hit_iteration", "dual_contraction_factor"),
        ),
        (
            "第一个窗口最大副本偏差收敛更优方案",
            ("copy_stable_hit_iteration", "copy_contraction_factor"),
        ),
    )
    for label, keys in conclusion_groups:
        print(f"  {label}: {conclusion_for_keys(keys, cases, results)}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对比两个MPC结果的ADMM收敛速度")
    parser.add_argument(
        "--case",
        action="append",
        help="覆盖脚本顶部配置，格式：方案标签=Excel路径；必须提供两次",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIRECTORY,
        help="CSV输出目录；默认data/ADMMresultanalysisi",
    )
    parser.add_argument(
        "--max-copy-deviation-tolerance",
        type=float,
        default=MAX_COPY_DEVIATION_TOLERANCE,
        help="最大副本偏差稳定达标阈值；默认1e-6",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if args.max_copy_deviation_tolerance <= 0:
        raise ValueError("最大副本偏差稳定达标阈值必须大于0。")
    cases = resolve_cases(args)
    all_windows = [read_window_records(path) for _label, path in cases]
    all_iterations = [read_iteration_records(path) for _label, path in cases]
    if [record.cycle for record in all_windows[0]] != [
        record.cycle for record in all_windows[1]
    ]:
        raise ValueError("两个方案的MPC窗口编号或窗口数量不一致，不能直接比较。")

    results = [
        calculate_metrics(
            windows,
            iterations,
            args.max_copy_deviation_tolerance,
        )
        for windows, iterations in zip(all_windows, all_iterations)
    ]
    summary_rows = build_summary_rows(cases, results)
    comparison_rows = build_comparison_rows(cases, results)
    output_dir = args.output_dir.resolve()
    summary_path = output_dir / SUMMARY_OUTPUT_NAME
    comparison_path = output_dir / COMPARISON_OUTPUT_NAME
    write_csv(summary_path, summary_rows)
    write_csv(comparison_path, comparison_rows)

    print_report(cases, results)
    print(f"\n指标汇总: {summary_path}")
    print(f"指标对比: {comparison_path}")


if __name__ == "__main__":
    main()
