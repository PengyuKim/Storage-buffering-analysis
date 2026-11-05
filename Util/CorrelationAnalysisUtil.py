'''
相关性分析方法
'''
import matplotlib.pyplot as plt
import numpy as np
import numpy.random as rng
import pandas as pd
from copulae.stats import multivariate_normal as mvn, norm
from copulae import StudentCopula, GumbelCopula, ClaytonCopula, FrankCopula, GaussianCopula
from copulae.special.special_func import log1mexp
from copulae.special.trig import cospi2
from copulae.stats import multivariate_t as mvt, t
from copulae.stats.log import random_log_series_ln1p
from copulae.stats.stable.stable import skew_stable
from copulae.stats.uniform import random_uniform
from copulas.multivariate import GaussianMultivariate
from sklearn.preprocessing import StandardScaler
from scipy.stats import kendalltau


def copulaFunctionFittingBypy(data):
    '''
    copula函数拟合方法
    :param data: 双变量数据样本
    '''
    # 标准化数据（归一化数据）
    # scaled_data = data
    scaled_data = np.zeros_like(data)
    num_columns = data.shape[1]
    for col in range(num_columns):
        column_data = data[:, col]
        min_val = np.min(column_data)
        max_val = np.max(column_data)
        scaled_data[:, col] = (column_data - min_val) / (max_val - min_val)
    # 拟合copula模型生成样本
    # Gumbel copula
    gumbelCopula = GumbelCopula()
    gumbelCopula.fit(scaled_data)
    gumbelSim =  random_gumbel(gumbelCopula,10000)
    gumbel_pdf = gumbelCopula.pdf(gumbelSim)

    # Clayton copula
    claytonCopula = ClaytonCopula()
    claytonCopula.fit(scaled_data)
    claytonSim = random_clayton(claytonCopula,10000)
    clayton_pdf = claytonCopula.pdf(claytonSim)

    # Frank copula
    frankCopula = FrankCopula()
    frankCopula.fit(scaled_data)
    frankSim = random_frank(frankCopula,10000)
    frank_pdf = frankCopula.pdf(frankSim)

    # Gaussian Copula
    gaussianCopula = GaussianCopula(dim=2)
    gaussianCopula.fit(scaled_data)
    gaussianSim = random_Gaussian(gaussianCopula,10000)
    gaussian_pdf = gaussianCopula.pdf(gaussianSim)

    # Student Copula
    degrees_of_freedom = 5.5  # some random number, unnecessary to specify df but done for demonstration purposes
    t_cop = StudentCopula(dim=2, df=degrees_of_freedom)
    t_cop.fit(scaled_data)
    # 获取样本
    r = mvt.rvs(cov=t_cop.sigma, df=degrees_of_freedom, size=10000)
    rv = t.cdf(r, degrees_of_freedom)
    # 获取样本函数值
    student_pdf = t_cop.pdf(rv)

    # 评估拟合精度（AIC）
    # student copula
    lg_LikeHood_T = t_cop.log_lik(scaled_data)
    params_T = t_cop.params.rho
    AIC_t = -2*lg_LikeHood_T+2*len(params_T)

    # gumbel copula
    lg_LikeHood_G = gumbelCopula.log_lik(scaled_data)
    params_G = gumbelCopula.params
    len_G = None
    if isinstance(params_G,float):
        len_G = 1
    else:
        len_G = len(params_G)
    AIC_G = -2*lg_LikeHood_G+2*len_G

    # frank copula
    lg_LikeHood_F = frankCopula.log_lik(scaled_data)
    params_F = frankCopula.params
    len_F = None
    if isinstance(params_F,float):
        len_F = 1
    else:
        len_F = len(params_F)
    AIC_F = -2*lg_LikeHood_F+2*len_F

    # clayton copula
    lg_LikeHood_C = claytonCopula.log_lik(scaled_data)
    params_C = claytonCopula.params
    len_C = None
    if isinstance(params_C, float):
        len_C = 1
    else:
        len_C = len(params_C)
    AIC_C = -2*lg_LikeHood_C+2*len_C

    # Gaussian copula
    lg_LikeHood_Ga = gaussianCopula.log_lik(scaled_data)
    params_Ga = gaussianCopula.params
    len_Ga = None
    if isinstance(params_Ga, float):
        len_Ga = 1
    else:
        len_Ga = len(params_Ga)
    AIC_Ga = -2*lg_LikeHood_Ga+2*len_Ga

    # 计算copula熵
    gumbel_entropy = np.mean(np.log(gumbel_pdf))
    clayton_entropy = np.mean(np.log(clayton_pdf))
    frank_entropy = np.mean(np.log(frank_pdf))
    gaussian_entropy = np.mean(np.log(gaussian_pdf))
    student_entropy = np.mean(np.log(student_pdf))

    #计算原数据的Pearson相关系数、kendall秩相关系数
    df = pd.DataFrame(scaled_data)
    pearson_corr = df.iloc[:,0].corr(df.iloc[:,1])
    kendall_corr = kendalltau(df.iloc[:,0],df.iloc[:,1])

    # 打印结果
    print('输出相关系数计算结果：')
    print(f"Pearson Correlation: {pearson_corr}")
    print(f"Kendall's Tau: {kendall_corr}")

    print('输出copula AIC计算结果:')
    print(f"Gumbel AIC: {AIC_G}")
    print(f"Clayton AIC: {AIC_C}")
    print(f"Frank AIC: {AIC_F}")
    print(f"Gaussian AIC: {AIC_Ga}")
    print(f"Student AIC: {AIC_t}")

    print('输出copula熵计算结果:')
    print(f"Gumbel Entropy: {gumbel_entropy}")
    print(f"Clayton Entropy: {clayton_entropy}")
    print(f"Frank Entropy: {frank_entropy}")
    print(f"Gaussian Entropy: {gaussian_entropy}")
    print(f"Student Entropy: {student_entropy}")





def random_Gaussian(self, n: int, seed: int = None):
    r = mvn.rvs(cov=self.sigma, size=n, random_state=seed)
    return norm.cdf(r)



def random_frank(self, n: int, seed: int = None):
    u = random_uniform(n, self.dim, seed)
    if abs(self.params) < 1e-7:
        return u

    if self.dim == 2:
        v = u[:, 1]
        a = -abs(self.params)
        v = -1 / a * np.log1p(-v * np.expm1(-a) / (np.exp(-a * u[:, 0]) * (v - 1) - v))
        u[:, 1] = 1 - v if self.params > 0 else v
        return u

    # alpha too large
    if log1mexp(self.params) == 0:
        return np.ones((n, self.dim))

    fr = random_log_series_ln1p(-self.params, n)[:, None]
    return self.psi(-np.log(u) / fr)




def random_clayton(self, n: int, seed: int = None) -> np.ndarray:
    theta = self._theta
    if np.isnan(theta):
        raise RuntimeError('Clayton copula parameter cannot be nan')

    if abs(theta) < 1e-7:
        return random_uniform(n, self.dim, seed)

    r = random_uniform(n, self.dim, seed)
    if self.dim == 2:
        r[:, 1] = (r[:, 0] ** (-theta) * (r[:, 1] ** (-theta / (theta + 1)) - 1) + 1) ** (-1 / theta)
        return r
    else:
        gam = rng.standard_gamma(1 / theta, n)[:, None]
        r = -np.log(r) / gam
        return self.psi(r)


def random_gumbel(self, n: int, seed: int = None):
    '''
    gumbel random generate samples
    '''
    if np.isnan(self.params):
        raise RuntimeError('Clayton copula parameter cannot be nan')

    u = random_uniform(n, self.dim, seed)
    if self.params - 1 < 1e-7:
        return random_uniform(n, self.dim, seed)

    if np.isclose(self.params, 1):
        return u

    alpha = 1 / self.params
    fr = skew_stable.rvs(alpha, beta=1, gamma=cospi2(alpha) ** self.params, pm=1, size=n)

    return self.psi(-np.log(u) / fr[:, None])


def PdfHandle(data, copula):
    '''
    计算样本集合中每个样本的概率密度，并返回列表
    :param data:生成的样本集合
    :param copula: 对应的copula函数
    '''
    data_re = []
    for x in data:
        pdf = copula.pdf(x)
        data_re.append(pdf)
    return data_re





def copulaFunctionFitting(data):
    '''
    copula函数拟合方法
    :param data: 双变量数据样本
    '''
    # 将数据转换成DataFrame
    df = pd.DataFrame(data)
    # 标准化数据
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df)

    # 拟合copula模型
    copula = GaussianMultivariate()
    copula.fit(scaled_data)

    # 生成新样本
    samples = copula.sample(10000)

    # 将样本转换为概率密度估计（使用直方图）
    hist_2d, xedges, yedges = np.histogram2d(samples[:, 0], samples[:, 1], bins=50, density=True)

    # 将2D直方图转换为一维数组，用于计算熵
    hist_2d_flat = hist_2d.flatten()
    hist_2d_flat = hist_2d_flat[hist_2d_flat > 0]  # 去除零值以避免log(0)

    # 计算熵（基于离散概率分布）
    ent = -np.sum(hist_2d_flat * np.log(hist_2d_flat))

    print(f"Estimated Copula Entropy: {ent}")

    # 可视化2D直方图
    plt.imshow(hist_2d.T, extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], aspect='auto')
    plt.colorbar(label='Density')
    plt.xlabel('Variable 1')
    plt.ylabel('Variable 2')
    plt.title('2D Histogram of Copula Samples')
    plt.show()











