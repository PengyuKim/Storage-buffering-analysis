INPUT_FILE = r"D:\python\pyworkspace\ZhongxianProject_Storage\data\MPC_Timing_Analysis\结果分析-测试工况3.xlsx"
SHEET_NAME = "MPC滚动耗时"
TIME_COLUMN_NAME = "ADMM纯迭代耗时/s"

import math
import statistics
from pathlib import Path
from typing import List

from openpyxl import load_workbook


def percentile_inc(values: List[float], percentile: float) -> float:
    """按 Excel PERCENTILE.INC 的线性插值规则计算分位数。"""
    if not values:
        raise ValueError("没有可用于计算分位数的数据。")
    if not 0.0 <= percentile <= 1.0:
        raise ValueError("percentile 必须位于 [0, 1]。")

    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered[lower_index]

    weight = position - lower_index
    return (
        ordered[lower_index] * (1.0 - weight)
        + ordered[upper_index] * weight
    )


def read_window_solve_times(input_file: Path) -> List[float]:
    if not input_file.is_file():
        raise FileNotFoundError(f"找不到输入文件：{input_file}")

    workbook = load_workbook(input_file, read_only=True, data_only=True)
    try:
        if SHEET_NAME not in workbook.sheetnames:
            raise KeyError(
                f"找不到工作表“{SHEET_NAME}”，现有工作表：{workbook.sheetnames}"
            )
        worksheet = workbook[SHEET_NAME]

        time_column_index = None
        solve_times: List[float] = []
        for row in worksheet.iter_rows(values_only=True):
            if not row or row[0] is None:
                continue
            line = str(row[0]).strip()
            if not line:
                continue

            fields = [field.strip() for field in line.split("|")]
            if time_column_index is None:
                if TIME_COLUMN_NAME in fields:
                    time_column_index = fields.index(TIME_COLUMN_NAME)
                continue

            if line.startswith("合计:"):
                break
            if len(fields) <= time_column_index:
                continue

            # 数据行第一列应为MPC窗口序号，用它排除标题或说明文字。
            try:
                int(fields[0])
                solve_time = float(fields[time_column_index])
            except ValueError:
                continue
            if math.isfinite(solve_time):
                solve_times.append(solve_time)

        if time_column_index is None:
            raise ValueError(
                f"工作表“{SHEET_NAME}”中找不到字段“{TIME_COLUMN_NAME}”。"
            )
        if not solve_times:
            raise ValueError(
                f"字段“{TIME_COLUMN_NAME}”下没有有效的窗口求解时间。"
            )
        return solve_times
    finally:
        workbook.close()


def main() -> None:
    input_file = Path(INPUT_FILE)
    solve_times = read_window_solve_times(input_file)
    average_seconds = statistics.fmean(solve_times)
    percentile_95_seconds = percentile_inc(solve_times, 0.95)

    print(f"输入文件：{input_file}")
    print(f"有效MPC窗口数：{len(solve_times)}")
    print()
    print("| 平均单窗口求解时间/s | 95%分位求解时间/s |")
    print("| --------------------: | -----------------: |")
    print(f"| {average_seconds:.6f} | {percentile_95_seconds:.6f} |")


if __name__ == "__main__":
    main()
