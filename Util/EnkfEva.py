"""
集合卡尔曼滤波效果评价
"""

import pandas as pd
import numpy as np


def calculate_filter_metrics(obs_data, est_data):
    """
    计算滤波效果评价指标（仅用观测和估计水位，无真值版）
    :param obs_data: 原始观测水位数组
    :param est_data: 滤波估计水位数组
    :return: 各指标计算结果（字典）
    """
    # 计算均值差：估计均值 - 观测均值（越接近0越好）
    mean_obs = np.mean(obs_data)
    mean_est = np.mean(est_data)
    mean_diff = mean_est - mean_obs

    # 计算方差比：估计方差 / 观测方差（0.5~0.9为合理去噪）
    var_obs = np.var(obs_data)
    var_est = np.var(est_data)
    var_ratio = var_est / var_obs

    # 计算相关系数R（越接近1越好）
    r = np.corrcoef(obs_data, est_data)[0, 1]

    # 计算RMSE：观测与估计的均方根误差（越小越好，接近观测噪声水平）
    rmse = np.sqrt(np.mean((obs_data - est_data) ** 2))

    # 整理结果
    metrics = {
        "观测水位均值": mean_obs,
        "滤波估计均值": mean_est,
        "均值差(估计-观测)": mean_diff,
        "观测水位方差": var_obs,
        "滤波估计方差": var_est,
        "方差比(估计/观测)": var_ratio,
        "相关系数R": r,
        "RMSE(观测-估计)": rmse
    }
    return metrics


def main():
    # -------------------------- 请在这里修改你的Excel路径和列名 --------------------------
    excel_path = "../dataofplot/Enkfeva.xlsx"  # 替换为你的Excel文件绝对/相对路径
    obs_col = "观测水位"  # 替换为你Excel中「观测水位」的列名
    est_col = "滤波水位"  # 替换为你Excel中「滤波估计水位」的列名
    # -----------------------------------------------------------------------------------

    try:
        # 读取Excel数据（默认读第一个sheet，如需指定sheet加参数：sheet_name="sheet1"）
        df = pd.read_excel(excel_path)
        print("✅ Excel数据读取成功！")
        print(f"📊 数据总行数：{len(df)} 行")
        print("-" * 60)

        # 提取两列数据并去除空值（避免计算报错）
        obs_data = df[obs_col].dropna().values
        est_data = df[est_col].dropna().values

        # 检查两列数据长度是否一致
        if len(obs_data) != len(est_data):
            print("❌ 错误：观测水位和滤波水位的有效数据行数不一致！")
            return

        # 计算指标
        metrics = calculate_filter_metrics(obs_data, est_data)
        print("📈 滤波效果评价指标计算结果：")
        print("-" * 60)
        # 格式化打印指标（保留4位小数，更整洁）
        for key, value in metrics.items():
            print(f"{key:<15} : {value:.4f}")
        print("-" * 60)

        # 简单的指标合理性提示
        print("💡 指标合理性参考：")
        print(f"  均值差：当前{metrics['均值差(估计-观测)']:.4f}，越接近0越好")
        print(f"  方差比：当前{metrics['方差比(估计/观测)']:.4f}，0.5~0.9为合理去噪")
        print(f"  相关系数R：当前{metrics['相关系数R']:.4f}，越接近1越好")
        print(f"  RMSE：当前{metrics['RMSE(观测-估计)']:.4f}，越小且接近观测噪声水平越好")

    except FileNotFoundError:
        print(f"❌ 错误：未找到Excel文件，请检查路径「{excel_path}」是否正确！")
    except KeyError as e:
        print(f"❌ 错误：Excel中未找到列名「{e}」，请检查列名是否正确！")
    except Exception as e:
        print(f"❌ 程序运行出错：{str(e)}")


if __name__ == "__main__":
    main()