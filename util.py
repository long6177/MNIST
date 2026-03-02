import numpy as np

def im2col(input_data, filter_h, filter_w, stride=1, pad=0):
    """
    将图像数据(多维数组) 转变为2位数组, 便于之后的卷积运算
    (N, C, H, W) ==> (N*OH*OW, C*FH*FW)
    """

    N, C, H, W = input_data.shape
    out_h = (H + 2*pad - filter_h)//stride + 1
    out_w = (W + 2*pad - filter_w)//stride + 1

        # np.pad表示填充,每个维度指定(before,after) 'constant'默认用0填充
    img = np.pad(input_data, [(0,0), (0,0), (pad, pad), (pad, pad)], 'constant')

    col = np.zeros((N, C, filter_h, filter_w, out_h, out_w))

    for y in range(filter_h):
        y_max = y + stride*out_h
        for x in range(filter_w):
            x_max = x + stride*out_w
            col[:,:,y,x,:,:] = img[:,:,y:y_max:stride, x:x_max:stride]

    # (N, C, FH, FW, OH, OW)经transpose维度变换==> (N, OH, OW, C, FH, FW)
    col = col.transpose(0, 4, 5, 1, 2, 3).reshape(N*out_h*out_w,-1)
    return col

def col2im(col, input_shape, filter_h, filter_w, stride=1, pad=0):
    """
    用于backward,...
    """
    pass
