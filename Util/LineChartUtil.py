import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from matplotlib import gridspec
from matplotlib.patches import Patch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures
from matplotlib.lines import Line2D

# 修改颜色映射和数据点、拟合线的颜色
# 三维图颜色设置
THREE_D_DATA_COLOR = 'dodgerblue'
THREE_D_SURFACE_CMAP = 'plasma'
# 折线图颜色设置
LINE_PLOT_DATA_COLOR = 'mediumseagreen'
LINE_PLOT_LINE_COLOR = 'tomato'

# 设置全局字体和字号
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 16


def plot_polynomials(data_list, data_list2D, target_y, name, number):
    # 绘制前五个子图
    fig1 = plt.figure(figsize=(16, 10))
    # 减小子图之间的水平和垂直间距
    gs1 = gridspec.GridSpec(2, 3, figure=fig1, hspace=0.15, wspace=0.1)
    positions1 = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]

    for i, pos in enumerate(positions1):
        if i < len(data_list):
            # 获取当前组数据
            data = data_list[i]

            # 数据初始化
            X = data[:, :2]
            y = data[:, 2]

            # 生成多项式特征
            poly = PolynomialFeatures(degree=3, include_bias=False)
            X_poly = poly.fit_transform(X)

            # 拟合多项式回归模型
            model = LinearRegression()
            model.fit(X_poly, y)

            # 预测值
            y_pred = model.predict(X_poly)

            # 计算R²和MSE
            r2 = r2_score(y, y_pred)
            mse = mean_squared_error(y, y_pred)

            print(f"R²: {r2}")
            print(f"MSE: {mse}")

            # 使用statsmodels进行显著性检验
            X_poly_with_const = sm.add_constant(X_poly)  # 添加常数项（截距）
            model_sm = sm.OLS(y, X_poly_with_const).fit()

            # 输出模型摘要，包括显著性检验结果
            print(model_sm.summary())

            # 输出函数形式
            feature_names = poly.get_feature_names_out(input_features=['x', 'y'])
            coefficients = model.coef_
            intercept = model.intercept_

            equation = f"z = {intercept:.4f}"
            for j, (coef, feature) in enumerate(zip(coefficients, feature_names)):
                equation += f" + {coef:.4f}*{feature}"

            print(f"函数形式: {equation}")
            print("\n")

            # 固定 y 值，构建关于 x 的一元三次函数的系数
            fixed_y = target_y[i]
            cubic_coeffs = [0] * 4  # 初始化一元三次多项式的系数，[常数项, x, x^2, x^3]

            for j, feature in enumerate(feature_names):
                if 'y' in feature:
                    feature = feature.replace('y', str(fixed_y))
                # 手动计算系数
                x_power = 0
                coef_value = coefficients[j]
                if 'x' in feature:
                    parts = feature.split()
                    for part in parts:
                        if 'x' in part:
                            if '^' in part:
                                x_power = int(part.split('^')[1])
                            else:
                                x_power = 1
                        if 'y' in part:
                            if '^' in part:
                                y_power = int(part.split('^')[1])
                                coef_value *= (fixed_y ** y_power)
                            else:
                                coef_value *= fixed_y
                else:
                    feature = feature.replace('^', '**')
                    coef_value *= float(eval(feature))

                cubic_coeffs[x_power] += coef_value

            cubic_coeffs[0] += intercept  # 加上截距

            print(f"构建的一元三次函数系数: {cubic_coeffs}")

            # 对一元三次函数求导，得到一元二次函数
            quadratic_coeffs = np.polyder(cubic_coeffs)

            print(f"求导后得到的一元二次函数系数: {quadratic_coeffs}")

            # 确保二次函数系数为 3 个
            if len(quadratic_coeffs) != 3:
                print(
                    f"警告：求导后得到的系数数量不是 3 个，实际数量为 {len(quadratic_coeffs)}。")
                print(f"特征名称: {feature_names}")
                print(f"系数: {coefficients}")
                print(f"固定的 y 值: {fixed_y}")
                continue

            # 计算一元二次函数的判别式（Δ）
            a, b, c = quadratic_coeffs
            delta = b ** 2 - 4 * a * c

            print(f"判别式 Δ: {delta}")

            # 根据判别式的值，确定单调区间
            if delta < 0:
                if a > 0:
                    print("函数在 (-∞, +∞) 上单调递增")
                else:
                    print("函数在 (-∞, +∞) 上单调递减")
            elif delta == 0:
                critical_point = -b / (2 * a)
                if a > 0:
                    print(
                        f"函数在 (-∞, {critical_point}) 上单调递减，在 ({critical_point}, +∞) 上单调递增")
                else:
                    print(
                        f"函数在 (-∞, {critical_point}) 上单调递增，在 ({critical_point}, +∞) 上单调递减")
            else:
                root1 = (-b + np.sqrt(delta)) / (2 * a)
                root2 = (-b - np.sqrt(delta)) / (2 * a)
                roots = sorted([root1, root2])
                if a > 0:
                    print(
                        f"函数在 (-∞, {roots[0]}) 上单调递增，在 ({roots[0]}, {roots[1]}) 上单调递减，在 ({roots[1]}, +∞) 上单调递增")
                else:
                    print(
                        f"函数在 (-∞, {roots[0]}) 上单调递减，在 ({roots[0]}, {roots[1]}) 上单调递增，在 ({roots[1]}, +∞) 上单调递减")

            print("\n")

            # 绘制三维图
            ax = fig1.add_subplot(gs1[pos[0], pos[1]], projection='3d')

            # 设置 x、y、z 轴刻度线朝内
            ax.tick_params(axis='x', direction='in', pad=-5)
            ax.tick_params(axis='y', direction='in', pad=-5)
            ax.tick_params(axis='z', direction='in', pad=4)
            ax.set_box_aspect([1, 1, 0.8])  # 调整三维图的长宽高比例，可按需调整

            # 绘制原始数据点
            ax.scatter(X[:, 0], X[:, 1], y, c=THREE_D_DATA_COLOR,
                       marker='o', label='Original Data')

            # 生成网格点
            x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
            y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
            xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                                 np.linspace(y_min, y_max, 100))
            grid_points = np.c_[xx.ravel(), yy.ravel()]
            grid_poly = poly.transform(grid_points)
            zz = model.predict(grid_poly).reshape(xx.shape)

            # 绘制拟合曲面
            surf = ax.plot_surface(xx, yy, zz, alpha=0.5, cmap=THREE_D_SURFACE_CMAP)

            # 手动创建图例
            # 获取曲面图上某一点的颜色
            color = surf.get_facecolor()[0]
            legend_elements = [Line2D([0], [0], marker='o', color='w', label='Original Data',
                                      markerfacecolor=THREE_D_DATA_COLOR, markersize=10),
                               Patch(facecolor=color, alpha=0.5, label='Fitted Surface')]
            ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.1, 1))

            ax.set_xlabel('Flow (m³/s)', fontweight='bold',labelpad=10)
            ax.set_ylabel('WaterLevel (m)', fontweight='bold',labelpad=10)
            ax.set_zlabel('Ad (m²)', fontweight='bold',labelpad=8)
            ax.set_title(f'({number[i]}) {name[i]}', fontweight='bold', loc = 'left')

    # 进一步调整子图边距，使子图更紧凑
    plt.subplots_adjust(left=0.03, right=0.97, bottom=0.05, top=0.95, wspace=0.05, hspace=0.1)

    # 保存第一个图
    plt.savefig('../plot/linemap_1.png', dpi=300)

    # 绘制后五个子图
    fig2 = plt.figure(figsize=(15, 10))
    gs2 = gridspec.GridSpec(2, 3, figure=fig2, hspace=0.3, wspace=0.2)
    positions2 = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]

    for i, pos in enumerate(positions2):
        if i < len(data_list2D):
            # 获取当前组数据
            data = data_list2D[i]
            x = data[:, 0]  # 第一列数据
            y = data[:, 1]  # 第二列数据

            # 添加常数项
            X = sm.add_constant(x)

            # 拟合线性回归模型
            model = sm.OLS(y, X).fit()

            # 输出回归结果摘要，包括显著性分析
            print(model.summary())

            # 输出拟合的函数形式
            intercept = model.params[0]
            slope = model.params[1]
            print(f"\n拟合的线性回归函数形式为：y = {intercept:.4f} + {slope:.4f} * x")

            # 预测值
            y_pred = model.predict(X)

            # 计算R²和MSE
            r2 = r2_score(y, y_pred)
            mse = mean_squared_error(y, y_pred)

            print(f"R² for line plot {i + 1}: {r2}")
            print(f"MSE for line plot {i + 1}: {mse}")

            # 绘制折线图
            ax = fig2.add_subplot(gs2[pos[0], pos[1]])
            ax.tick_params(axis='both', direction='in')  # 设置刻度线朝内
            # 调整二维图的边距，使其和三维图高度更接近
            ax.margins(y=0.1)
            ax.scatter(x, y, c=LINE_PLOT_DATA_COLOR, marker='o', label='Original Data')
            ax.plot(x, y_pred, c=LINE_PLOT_LINE_COLOR, label='Fitted Line')

            # 手动创建图例
            legend_elements = [
                Line2D([0], [0], marker='o', color='w', label='Original Data',
                       markerfacecolor=LINE_PLOT_DATA_COLOR, markersize=10),
                Line2D([0], [0], color=LINE_PLOT_LINE_COLOR, label='Fitted Line')
            ]
            ax.legend(handles=legend_elements)

            ax.set_xlabel('WaterLevel (m)', fontweight='bold',labelpad=5)
            ax.set_ylabel('Ad (m²)', fontweight='bold',labelpad=2)
            ax.set_title(f'({number[i+5]}) {name[i + 5]}', fontweight='bold', loc='left')

    # 调整子图间距
    plt.subplots_adjust(left=0.05, right=0.97, bottom=0.1, top=0.95, wspace=0.2, hspace=0.3)

    # 保存第二个图
    plt.savefig('../plot/linemap_2.png', dpi=300, bbox_inches='tight')

    # 显示图形
    plt.show()
