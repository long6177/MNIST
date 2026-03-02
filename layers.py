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

    def forward(self, x):

        # 记录原始数据, 用于backward
        self.original_x_shape = x.shape

        x = x.reshape(x.shape[0],-1)
        self.x = x

        out = np.dot(self.x, self.W) + self.b

        return out

class SoftmaxWithLoss:
    def __init__(self):
        self.loss = None
        self.y = None # softmax输出
        self.t = None # 监督数据

    def forward(self, x, t):
        pass

    def backward(self, dout=1):
        pass

class Convolution:
    def __init__(self, W, b, stride=1, pad=0):
        self.W = W
        self.b = b
        self.stride = stride
        self.pad = pad

        # 中间数据(backward时用)
        pass

        # 权重和偏置参数的梯度
        pass

    def forward(self, x):
        FN, C, FH, FW = self.W.shape
        N, C, H, W = x.shape
        out_h = 1 + int((H + 2*self.pad - FH) / self.stride)
        out_w = 1 + int((W + 2*self.pad - FW) / self.stride)

        col = im2col(x, FH, FW, self.stride, self.pad)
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
        pass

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
        pass
