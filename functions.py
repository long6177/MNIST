import numpy as np

def relu(x):
    return np.maximum(0,x)

def softmax(x):
    if x.ndim == 2:
        x = x.T  # numpy按列计算更容易
        x = x - np.max(x,axis=0) # 防止exp(x)时溢出, axis=0表示按列
        y = np.exp(x) / np.sum(np.exp(x),axis=0)
        return y.T

def cross_entropy_error(y, t):
    pass