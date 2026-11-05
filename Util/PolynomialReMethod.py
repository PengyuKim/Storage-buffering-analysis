"""
多项式回归分析方法
"""
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D



def polynomial_RegressionAnalysis(data, degree):
    """
    多项式回归分析方法scikit-learn
    :param data: 数据样本
    :param degree: 阶数
    """
    # 数据初始化
    X = data[:,:2]
    y = data[:,2]


    # 生成多项式特征
    poly = PolynomialFeatures(degree=degree, include_bias=False)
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
    for i, (coef, feature) in enumerate(zip(coefficients, feature_names)):
        equation += f" + {coef:.4f}*{feature}"

    print(f"函数形式: {equation}")
    print("\n")

    # 绘制三维图
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # 绘制原始数据点
    ax.scatter(X[:, 0], X[:, 1], y, c='b', marker='o', label='Original Data')

    # 生成网格点
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                         np.linspace(y_min, y_max, 100))
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    grid_poly = poly.transform(grid_points)
    zz = model.predict(grid_poly).reshape(xx.shape)

    # 绘制拟合曲面
    ax.plot_surface(xx, yy, zz, alpha=0.5, cmap='viridis')

    # 手动创建图例
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], marker='o', color='w', label='Original Data',
                              markerfacecolor='b', markersize=10)]
    ax.legend(handles=legend_elements)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Polynomial Regression: Original Data and Fitted Surface')
    plt.show()




def linearRegressionAnalysis(data):
    """
    线性回归分析方法
    :param data: 数据
    """
    x = data[:,0] # 第一列数据
    y = data[:,1] # 第二列数据

    # 添加常数项
    X = sm.add_constant(x)

    # 拟合线性回归模型
    model = sm.OLS(y , X).fit()

    # 输出回归结果摘要，包括显著性分析
    print(model.summary())

    # 输出拟合的函数形式
    intercept = model.params[0]
    slope = model.params[1]
    print(f"\n拟合的线性回归函数形式为：y = {intercept:.4f} + {slope:.4f} * x")



