import numpy as np
from functions import *
from util import im2col, col2im

class Relu:
    def __init__(self):
        self.mask = None

    def forward(self, x):

        self.mask = (x <= 0)
        out = x.copy()
        out[self.mask] = 0

        return out

    def backward(self, dout):
        dout[self.mask] = 0
        dx = dout

        return dx
class Sigmoid:
    pass

class Affine:
    def __init__(self, W, b):
        self.W = W
        self.b = b

        # print("Affine层初始化: ","W.shape=",W.shape)
        # print("               ","b.shape=",b.shape)
        self.x = None
        self.original_x_shape = None

        # 权重和偏置参数的导数
        self.dW = None
        self.db = None

    def forward(self, x):

        # 记录原始数据, 用于backward
        self.original_x_shape = x.shape # (N, in_features)

        x = x.reshape(x.shape[0],-1)
        self.x = x

        out = np.dot(self.x, self.W) + self.b

        return out

    def backward(self, dout):
        dx = np.dot(dout, self.W.T)
        self.dW = np.dot(self.x.T, dout)
        self.db = np.sum(dout, axis=0)

        dx = dx.reshape(*self.original_x_shape)
        return dx

class SoftmaxWithLoss:
    """
    softmax层 + loss函数层
    loss函数: cross_entropy_error (分类问题通常用交叉熵)
    """
    def __init__(self):
        self.loss = None
        self.y = None # softmax输出
        self.t = None # 监督数据

    def forward(self, x, t):
        self.y = softmax(x)
        self.t = t
        # 分类问题, 经常使用交叉熵作为损失函数
        self.loss = cross_entropy_error(self.y, self.t)

        return self.loss

    def backward(self, dout=1):
        """
        数学推导推导得 SoftmaxWithLoss的输入值梯度为:
        dx = self.y - self.t
        """
        batch_size = self.t.shape[0]
        if self.t.size == self.y.size:
            # t是one-hot形式
            dx = (self.y - self.t) / batch_size
        else:
            dx = self.y.copy()
            dx[np.arange(batch_size),self.t] -= 1 # 只对对应类别减1
            dx = dx / batch_size
        # 以上的"/batch_size", 本来应该出现在前面各层的反向传播中, 这里提前进行
        
        return dx

class Convolution:
    def __init__(self, W, b, stride=1, pad=0):
        self.W = W
        self.b = b
        self.stride = stride
        self.pad = pad

        # 中间数据(backward时用)
        self.x = None
        self.col = None
        self.col_W = None

        # 权重和偏置参数的梯度
        self.dW = None
        self.db = None

    def forward(self, x):
        FN, C, FH, FW = self.W.shape
        N, C, H, W = x.shape
        out_h = 1 + int((H + 2*self.pad - FH) / self.stride)
        out_w = 1 + int((W + 2*self.pad - FW) / self.stride)

        col = im2col(x, FH, FW, self.stride, self.pad) # 图像的填充在im2col中实现
        # col.shape = (N*OH*OW, C*FH*FW) 每一行都是一个卷积窗口的一维形式
        # 有N*OH*OW行,表示N个样本,每个样本都是OH*OW个输出
        # (C,FH,FW)的一维展开以通道数优先,即首先将第一个通道的(FH,FW)展开成(FH*FW,)

        col_W = self.W.reshape(FN,-1).T
        # col_W.shape = (C*FH*FW,FN) 每一列都是一个滤波器的一维形式

        out = np.dot(col,col_W) + self.b # 这里的矩阵乘的等同于卷积运算
        # col的每行元素和col_W的每列元素都是(C,FH,FW)的相同一维展开,相当于卷积运算
        # out.shape = (N*OH*OW,FN)

        out = out.reshape(N, out_h, out_w, -1).transpose(0, 3, 1, 2)
        # out.shape = (N,FN,OH,OW)

        # 记录输入数据, 用于backward
        self.x = x
        self.col = col
        self.col_W = col_W

        return out

    def backward(self, dout):
        FN, C, FH, FW = self.W.shape
        dout = dout.transpose(0,2,3,1).reshape(-1, FN) # forward里最后一步out.reshape+transpose的逆 
        # dout.shape: (N, FN, OH, OW) --> (N*OH*OW, FN)

        # 前向传播时使用了im2col, 采用矩阵相乘的形式代替卷积运算，类似Affine
        # 因此反向传播的计算公式也类似
        self.db = np.sum(dout, axis=0)
        self.dW = np.dot(self.col.T, dout)
        dcol = np.dot(dout, self.col_W.T)

        self.dW = self.dW.transpose(1,0).reshape(FN, C, FH, FW)
        # dW.shape: (C*FH*FW, FN) --> (FN, C, FH, FW)  # 和滤波器(权重)相同的形状
        dx = col2im(dcol, self.x.shape, FH, FW, self.stride, self.pad)

        return dx


class Pooling:
    def __init__(self, pool_h, pool_w, stride=1, pad=0):
        self.pool_h = pool_h
        self.pool_w = pool_w
        self.stride = stride
        self.pad = pad
        
        self.x = None # 记录输入
        self.arg_max = None

    def forward(self,x):
        N, C, H, W = x.shape

        out_h = int(1+ (H - self.pool_h) / self.stride) # pad=0,不用加,不然起不到缩小运算的目的
        out_w = int(1+ (H - self.pool_w) / self.stride)

        col = im2col(x, self.pool_h, self.pool_w, self.stride, self.pad)
        # col.shape = (N*OH*OW, C*PH*PW)

        # 展开
        col = col.reshape(-1, self.pool_h*self.pool_w)
        # col.shape = (N*OH*OW*C, PH*PW) 每行都是一个池化窗口的一维展开

        # 最大池化
        arg_max = np.argmax(col, axis=1) # 用于backward
        out = np.max(col, axis=1) # 每行的池化窗口选出最大值
        # out.shape = (N*OH*OW*C,)

        # 转换维度
        out = out.reshape(N, out_h, out_w, C).transpose(0, 3, 1, 2)
        # out.shape = (N, C，OH, OW)

        # 记录输入数据,用于backward
        self.x = x
        self.arg_max = arg_max

        return out

    def backward(self, dout):
        dout = dout.transpose(0, 2, 3, 1)
        # dout.shape: (N, C, OH, OW) --> (N, OH, OW, C)

        pool_size = self.pool_h * self.pool_w
        dmax = np.zeros((dout.size, pool_size)) # 类似ReLu层backward
        dmax[np.arange(self.arg_max.size), self.arg_max.flatten()] = dout.flatten()
        dmax = dmax.reshape(dout.shape + (pool_size,))
        # dmax.shape: (N*OH*OW*C, PH*PW) --> (N, OH, OW, C, PH*PW)

        dcol = dmax.reshape(dmax.shape[0] * dmax.shape[1] * dmax.shape[2], -1)
        # dcol.shape: (N*OH*OW, C*PH*PW)
        dx = col2im(dcol, self.x.shape, self.pool_h, self.pool_w, self.stride, self.pad)
        # dx.shape: (N, C, H, W)

        return dx

class Dropout:
    pass

class BatchNormalization:
    pass