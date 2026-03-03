import numpy as np

def relu(x):
    return np.maximum(0,x)

def softmax(x):
    if x.ndim == 2:
        x = x.T  # numpy按列计算更容易
        x = x - np.max(x,axis=0) # 防止exp(x)时溢出, axis=0表示按列
        y = np.exp(x) / np.sum(np.exp(x),axis=0)
        return y.T

def mean_squared_error(y, t):
    return 0.5 * np.sum((y-t)**2)

def cross_entropy_error(y, t):

    # 改为batch版本
    if y.ndim == 1:
        t = t.reshape(1, t.size)
        y = y.reshape(1, y.size)

    # one-hot --> 正确解标签(类别索引)
    if t.size == y.size:
        t = t.argmax(axis=1)

    batch_size = y.shape[0]
    return -np.sum(np.log(y[np.arange(batch_size), t] + 1e-7)) / batch_size