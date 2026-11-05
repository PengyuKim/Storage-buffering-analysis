'''
前馈神经网络训练及计算
'''
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras.optimizers import Adam
from keras.regularizers import l2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout
import joblib
from tensorflow.python.ops.losses.losses_impl import mean_squared_error


# 自定义 R² 指标，反标准化后计算
class CustomR2(tf.keras.metrics.Metric):
    def __init__(self, scaler_y=None, name='custom_r2', **kwargs):
        super(CustomR2, self).__init__(name=name, **kwargs)
        self.scaler_y = scaler_y
        self.total_sum_squares = self.add_weight(name='tss', initializer='zeros')
        self.residual_sum_squares = self.add_weight(name='rss', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        # 获取反标准化所需的均值和标准差
        mean_y = tf.constant(self.scaler_y.mean_, dtype=tf.float32)
        std_y = tf.constant(self.scaler_y.scale_, dtype=tf.float32)

        # 反标准化
        y_true_original = y_true * std_y + mean_y
        y_pred_original = y_pred * std_y + mean_y

        # 计算总平方和和残差平方和
        SS_total = tf.reduce_sum(tf.square(y_true_original - tf.reduce_mean(y_true_original)))
        SS_res = tf.reduce_sum(tf.square(y_true_original - y_pred_original))

        self.total_sum_squares.assign_add(SS_total)
        self.residual_sum_squares.assign_add(SS_res)

    def result(self):
        return 1 - self.residual_sum_squares / (self.total_sum_squares + tf.keras.backend.epsilon())

    def reset_states(self):
        self.total_sum_squares.assign(0.)
        self.residual_sum_squares.assign(0.)


def conFFNNs(X, Y, savepath: str):
    '''
    前馈神经网络构建及训练
    :Param X 训练数据特征
    :Param Y 训练数据标签
    :param savepath: 模型保存路径
    :return: 神经网络
    '''
    # # 处理异常值（仅对 Y 使用 Z-score 方法）
    # z_scores_X = np.abs((X - np.mean(X, axis=0)) / np.std(X, axis=0))
    # z_scores_Y = np.abs((Y - np.mean(Y)) / np.std(Y))
    # threshold = 3
    # valid_indices_X = np.all(z_scores_X <= threshold, axis=1)
    # valid_indices_Y = z_scores_Y <= threshold
    # valid_indices = valid_indices_X & valid_indices_Y
    # X = X[valid_indices]
    # Y = Y[valid_indices]
    # # 添加这一行代码来输出筛选后的数据样本数量
    # print(f"经过Z-score筛选后，参与模型训练的数据样本数量为: {len(X)}")

    # 构建训练数据集
    x = X
    y = Y

    # 数据预处理（归一化）
    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    x_scaled = scaler_x.fit_transform(x)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1))

    # # 回归问题分层采样处理
    # 回归问题分层采样处理
    num_bins = 10
    while True:
        bins = np.linspace(np.min(y), np.max(y), num_bins + 1)
        y_binned = np.digitize(y, bins)
        unique, counts = np.unique(y_binned, return_counts=True)
        min_count = np.min(counts)
        if min_count >= 2:
            break
        num_bins -= 1
        if num_bins < 2:
            # 手动合并样本数量少的分层
            while True:
                unique, counts = np.unique(y_binned, return_counts=True)
                min_count = np.min(counts)
                if min_count >= 2:
                    break
                min_index = np.argmin(counts)
                min_value = unique[min_index]
                if min_index == 0:
                    y_binned[y_binned == min_value] = unique[min_index + 1]
                else:
                    y_binned[y_binned == min_value] = unique[min_index - 1]
            break

    # 划分训练集和测试集
    x_train,x_test,y_train,y_test = train_test_split(x_scaled, y_scaled, test_size=0.2
                                                     , random_state=42, stratify=y_binned)
    # x_train, x_test, y_train, y_test = train_test_split(x_scaled, y_scaled, test_size=0.2
    #                                                     , random_state=42)

    # 初始化并训练前馈神经网络模型
    model = Sequential()
    model.add(Dense(256, input_shape=(x_train.shape[1],),activation='relu', kernel_regularizer=l2(0.0001)))
    model.add(Dropout(0.3)) # 添加dropout层
    model.add(Dense(128, activation='relu', kernel_regularizer=l2(0.0001)))
    model.add(Dropout(0.5)) # 添加dropout层
    model.add(Dense(64, activation='relu', kernel_regularizer=l2(0.0001)))
    model.add(Dense(1, activation='linear'))
    model.compile(loss='mean_squared_error', optimizer=Adam(learning_rate=0.0008), metrics=[CustomR2(scaler_y)])

    # 设置回调
    early_stopping = EarlyStopping(monitor='val_loss', patience=300, restore_best_weights=True)
    # reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=5, min_lr=1e-7)

    # 训练模型
    history = model.fit(x_train, y_train, batch_size=64, epochs=3000, validation_split=0.2, callbacks=[early_stopping]) # 这里使用20%的训练数据作为验证集


    # 模型评估
    y_pred = model.predict(x_test)
    y_pred_train = model.predict(x_train)  # 新增：对训练集进行预测

    # 计算训练集评估指标
    y_train_flattened = scaler_y.inverse_transform(y_train)
    y_pred_train_flattened = scaler_y.inverse_transform(y_pred_train)
    mse_train = mean_squared_error(y_train_flattened, y_pred_train_flattened)
    rmse_train = np.sqrt(mse_train)
    r2_train = r2_score(y_train_flattened, y_pred_train_flattened)


    # 计算验证集评估指标
    y_test_flattened = scaler_y.inverse_transform(y_test)
    y_pred_flattened = scaler_y.inverse_transform(y_pred)
    # y_test_flattened =  y_test.flatten()
    # y_pred_flattened =  y_pred.flatten()
    mse = mean_squared_error(y_test_flattened,y_pred_flattened)
    rmse = np.sqrt(mse)
    # 计算 R²
    r2 = r2_score(y_test_flattened, y_pred_flattened)

    print(f'Training Mean Squared Error: {mse_train: .4f}')
    print(f'Training Root Mean Squared Error: {rmse_train: .4f}')
    print(f'Training R² (Coefficient of Determination): {r2_train:.4f}')
    print(f'Test Mean Squared Error: {mse: .4f}')
    print(f'Test Root Mean Squared Error: {rmse: .4f}')
    print(f'Test R² (Coefficient of Determination): {r2:.4f}')

    # 可视化训练过程
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Model Loss During Training')
    plt.legend()
    plt.show()

    # 保存模型
    model.save(savepath) # 保存模型
    joblib.dump(scaler_y, savepath.replace('.keras', '_scaler_y.pkl')) #保存scaler_y方便后续使用
    joblib.dump(scaler_x, savepath.replace('.keras', '_scaler_x.pkl')) #保存scaler_x方便后续使用





