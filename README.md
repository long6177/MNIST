# MINIST手写数字识别的CNN实现

## 一. 仓库说明

### 1. 目录结构
|文件名|说明|
|:----:|----|
|`mnist.py`|加载MNIST数据集|
|`model.py`|定义模型|
|`layers.py`|各个网络层|
|`functions.py`|非线性激活函数|
|`train.py`|训练|
|`gradient.py`|计算梯度|
|`optimizer.py`|优化器|
|`util.py`|工具函数|

### 2. 版本要求
名称: `py310`
版本: `3.10.19`(`3.x.x`版本即可)
需要安装的库: [`environment.yml`](./environment.yml)

---

## 二. 代码说明

### 1. CNN网络结构
![alt text](imgs/note_1.png)

将"Convalution-ReLU-Pooling-Affine-ReLU-Affine-softmax"实现为名为**SimpleConvNet的类**

**SimpleConvNet的类的参数如下**
- input_dim―输入数据的维度：（通道，高，长）
- conv_param―卷积层的超参数（字典）。字典的关键字如下：
    - filter_num―滤波器的数量
    - filter_size―滤波器的大小
    - stride―步幅
    - pad―填充
- hidden_size―隐藏层（全连接）的神经元数量
- output_size―输出层（全连接）的神经元数量
- weitght_int_std―初始化时权重 (滤波器) 的标准差

**shape流动表**
| 层| 操作 | 输出 shape |
| :---: |:--:| ------------------------- |
| Input | 输入 | `(N, C, H, W) = (N, 1, 28, 28)`|
| Conv1 | 卷积<br>(30个5x5卷积核)| `(N, FN, H_conv, W_conv)` |
| Relu1 | 激活 | `(N, FN, H_conv, W_conv)` |
| Pool1 | 池化 | `(N, FN, H_pool, W_pool)` |
| Flatten | 展平 | `(N, FN*H_pool*W_pool)`<br> nidm[1]的值表示神经元数量|
| Affine1 | 全连接 | `(N, hidden_size)` |
| Relu2   | 激活 | `(N, hidden_size)` |
| Affine2 | 输出层 | `(N, output_size) = (N, 10)` |
| Softmax | 分类概率 | `(N, output_size) = (N, 10)` |

### 2. im2col
倘若老老实实地实现卷积运算，要重复好几层的for语句。这样的实现比较麻烦; 而且，NumPy中存在使用for语句后处理变慢的缺点。本代码在实现卷积层时不使用for语句，而是使用[im2col](./util.py)这个便利的函数进行简单的实现。
![alt text](imgs/note_2.png)
$$
image.shape = (N,C,H,W)\\
\ \ \ \ \ \ \ \ \ \ \ \ \ \ ===>\ (N*OH*OW, C*FH*FW)
$$

### 3. SoftmaxWithLoss
神经网络中未被正规化的输出结果（Softmax层前面的Affine层的输出）有时被称为“得分”。也就是说，当神经网络的推理只需要给出一个答案的情况下，因为**此时只对得分最大值感兴趣**，所以不需要Softmax层。

**Softmax只在神经网络学习时用到, 因此可以和Loss函数层组合在一起**

### 4.池化层参数
在网络实现时, 池化层采用的固定的参数, 这样减少的SimpleConvNet的参数数量, **简化**
```python
self.layers['Pool1'] = Pooling(pool_h=2, pool_w=2, stride=2)
pool_output_size = int(filter_num * (conv_output_size/2) * (conv_output_size/2))
# 这里的(conv_ouput_size/2) 是代入固定参数的出的池化层四维输出结果
```

![alt text](imgs/note_3.png)

### 5. 参数保存
采用`pickle`的形式**保存和加载神经网络参数变量**, 例如`params.pkl`
```python
def save_params(self, file_name='params.pkl'):
    pass

def load_params(self, file_name='params.pkl'):
    pass
```

### 与学习有关的技巧使用

### 训练效果(loss和accuracy)

### 可视化