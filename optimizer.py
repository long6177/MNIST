import numpy as np

class SGD:
    """随机梯度下降法"""
    def __init__(self, lr=0.01):
        self.lr = lr
    
    def update(self, params, grads):
        for key in params.keys():
            params[key] -= self.lr * grads[key]

class Momentum:
    """Momentum SGD"""
    pass

class AdaGrad:
    """AdaGrad"""
    pass

class Adam:
    """Adam"""
    pass