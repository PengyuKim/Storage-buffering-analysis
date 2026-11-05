'''
Cluster Analysis Method
written by Jin Peng yu
'''
import numpy as np
import matplotlib.pyplot as plt
from pyexpat import features
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.decomposition import PCA


def PCA_HCA(data, features):
    '''
    HCA聚类分析法
    PCA主成分分析法
    :param data 输入数据data为nparray
    :param features 输入标签为nparray
    '''
    # 添加特征名称(这块最好自己编译好)
    features_name = features

    # 数据标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data)

    # 整体数据的PCA分析
    # 执行PCA
    pca = PCA(n_components=2)
    pca.fit(X_scaled)
    # 计算荷载矩阵（特征向量*sqrt（特征值））
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    # 获取样本点在前两个主成分上的投影
    pca_scores = pca.transform(X_scaled)

    # 绘制整体数据的PCA载荷图
    plt.figure(figsize=(8, 8))
    ax0 = plt.gca()

    # 绘制样本点
    ax0.scatter(pca_scores[:, 0], pca_scores[:, 1], alpha=0.5, label='Samples')

    # 绘制载荷向量（前两个主成分）
    loading_threshold = 0.05
    for i in range(data.shape[1]):
        if abs(loadings[i, 0]) > loading_threshold or abs(loadings[i, 1]) > loading_threshold:
            ax0.arrow(0, 0, loadings[i, 0], loadings[i, 1],
                     head_width=0.05, head_length=0.05, fc='k', ec='k')
            # 动态调整标签位置
            offset = 0.1  # 标签与箭头的偏移量
            if loadings[i, 0] >= 0:  # 箭头向右
                ha = 'left'
                x_offset = offset
            else:  # 箭头向左
                ha = 'right'
                x_offset = -offset

            if loadings[i, 1] >= 0:  # 箭头向上
                va = 'bottom'
                y_offset = offset
            else:  # 箭头向下
                va = 'top'
                y_offset = -offset

            ax0.text(loadings[i, 0] * 1.15 + x_offset, loadings[i, 1] * 1.15 + y_offset,
                    features_name[i],
                    color='darkred', ha=ha, va=va, fontsize=10)

    # 设置图形属性
    ax0.set_xlim(-1.2, 1.2)
    ax0.set_ylim(-1.2, 1.2)
    ax0.axhline(0, color='grey', linestyle='--')
    ax0.axvline(0, color='grey', linestyle='--')
    ax0.set_title('Overall PCA Loadings Plot (PC1 vs PC2)')
    ax0.set_xlabel('Principal Component 1')
    ax0.set_ylabel('Principal Component 2')
    ax0.grid(True)
    ax0.legend()

    plt.tight_layout()
    plt.savefig('../temp/image_Overall_PCA.png')
    plt.show()

    # 层次聚类（HCA）
    # 计算距离矩阵和链接矩阵
    Z = linkage(X_scaled, method='ward', metric='euclidean')

    # 可视化树状图
    plt.figure(figsize=(12, 5))
    dendrogram(Z, truncate_mode='lastp', p=12)
    plt.title('Hierarchical Clustering Dendrogram')
    plt.xlabel('Sample Index')
    plt.ylabel('Distance')
    plt.savefig('../temp/image_HieClu.png')
    plt.show()

    # 根据树状图选择切割高度（这里预设分为3类）
    n_clusters = 4
    clusters = fcluster(Z, t=n_clusters, criterion='maxclust')

    # 输出聚类结果
    cluster_results = {}  # 用于存储每个聚类的样本
    for cluster_num in range(1, n_clusters + 1):
        cluster_indices = np.where(clusters == cluster_num)[0]  # 获取当前聚类的样本索引
        cluster_results[cluster_num] = cluster_indices  # 存储样本索引
        print(f"Cluster {cluster_num} contains {len(cluster_indices)} samples:")
        print(cluster_indices)  # 打印样本索引
        print("-" * 50)

    # 4. 对每个聚类子集进行PCA并绘制载荷图
    plt.figure(figsize=(15, 4 * n_clusters))


    for cluster_num in range(1, n_clusters+1):
        # 提取当前聚类的数据
        cluster_data = X_scaled[clusters == cluster_num]

        # 执行PCA
        pca = PCA(n_components=2)
        pca.fit(cluster_data)
        # 计算荷载矩阵（特征向量*sqrt（特征值））
        loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
        # 创建子图
        ax = plt.subplot(n_clusters, 1, cluster_num)

        # 设置缩放比例
        # 绘制载荷向量（前两个主成分）
        # loading_threshold = 0.05
        for i in range(data.shape[1]):
            # if abs(loadings[i, 0]) > loading_threshold or abs(loadings[i, 1]) > loading_threshold:
            ax.arrow(0, 0, loadings[i, 0], loadings[i, 1],
                     head_width=0.05, head_length=0.05, fc='k', ec='k')
            # ax.text(loadings[i, 0] * 1.15, loadings[i, 1] * 1.15,
            #         features_name[i],
            #         color='darkred', ha='center', va='center')
            # 动态调整标签位置
            offset = 0.1  # 标签与箭头的偏移量
            if loadings[i, 0] >= 0:  # 箭头向右
                ha = 'left'
                x_offset = offset
            else:  # 箭头向左
                ha = 'right'
                x_offset = -offset

            if loadings[i, 1] >= 0:  # 箭头向上
                va = 'bottom'
                y_offset = offset
            else:  # 箭头向下
                va = 'top'
                y_offset = -offset

            ax.text(loadings[i, 0] * 1.15 + x_offset, loadings[i, 1] * 1.15 + y_offset,
                    features_name[i],
                    color='darkred', ha=ha, va=va, fontsize=10)

        # 设置图形属性
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.axhline(0, color='grey', linestyle='--')
        ax.axvline(0, color='grey', linestyle='--')
        ax.set_title(f'Cluster {cluster_num} PCA Loadings Plot (PC1 vs PC2)')
        ax.set_xlabel('Principal Component 1')
        ax.set_ylabel('Principal Component 2')
        ax.grid(True)

    plt.tight_layout(pad = 3.0)
    plt.savefig('../temp/image_Load.png')
    plt.show()



