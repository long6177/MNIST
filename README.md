# MINIST手写数字识别的CNN实现
基于《深度学习入门：基于 Python 的理论与实现》第七章的关于MNIST的简单CNN实现源码, 整理出目录结构和适当添加修改部分内容

### 训练效果(loss和accuracy)
尝试用不同的配置(学习率,optimizer, ...)等不同组合的训练效果

#### 第一组
```text
============ Train of MNIST-CNN ===============
optimizer: SGD
batch size: 100
learning rate: 0.01
weight initial std: 0.01
weight decay lambda: 0
optimizer_param:  {'lr': 0.01}
============ Final Test Accuracy ==============
test acc:  0.9679
```
![alt text](./imgs/note_6.png)

#### 第二组
```text
============ Train of MNIST-CNN ===============
optimizer: Adam
batch size: 100
learning rate: 0.001
weight initial std: 0.01
weight decay lambda: 0
optimizer_param:  {'lr': 0.001, 'beta1': 0.9, 'beta2':0.999}
============ Final Test Accuracy ==============
test acc 98.94
```
![alt text](./imgs/note_7.png)

#### 第三组
```text
============ Train of MNIST-CNN ===============
optimizer: Adam
batch size: 100
learning rate: 0.001
weight initial std: 0.01
weight decay lambda: 0.0001
optimizer_param:  {'lr': 0.001, 'beta1': 0.9, 'beta2':0.999}
============ Final Test Accuracy ==============
test acc:  98.89
```
![alt text](./imgs/note_8.png)

#### 第四组

## 一. 仓库说明

### 1. 目录结构
|文件(夹)|说明|
|:----:|----|
|`mnist.py`|加载MNIST数据集|
|`dataset/`|下载好的MNIST数据|
|`model.py`|定义模型`SimpleConvNet`|
|`layers.py`|各个网络层|
|`functions.py`|激活函数, Loss|
|`train.py`|训练|
|`saved_models/`|保存的模型训练参数|
|`optimizer.py`|优化器|
|`util.py`|一些工具函数,e.g.`im2col`|

### 2. 版本要求
版本: `3.10.19`(`3.x.x`版本)
需要安装的库: [`environment.yml`](./environment.yml)  [使用conda管理]

---

## 二. 代码说明

### 1. CNN网络结构
![alt text](imgs/note_1.png)

将"Conv-ReLU-Pool-Affine-ReLU-Affine-softmax"实现为名为**SimpleConvNet的类**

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
| Input | 输入 | `(N, C, H, W)`<br>`(N, 1, 28, 28)`|
| Conv1 | 卷积<br>(30个5x5卷积核)| `(N, FN, H_conv, W_conv)`<br>`(N, 30, 24, 24)` |
| Relu1 | 激活 | `(N, FN, H_conv, W_conv)`<br>`(N, 30, 24, 24)` |
| Pool1 | 池化<br>(2x2池化窗口 stride=2) | `(N, FN, H_pool, W_pool)`<br>`(N, 30, 12, 12)` |
| Flatten | 展平<br>(在Affine里实现) | `(N, FN*H_pool*W_pool)`<br>`(N, 4320)`|
| Affine1 | 全连接 | `(N, hidden_size)`<br>`(N, 100)` |
| Relu2   | 激活 | `(N, hidden_size)`<br>`(N, 100)` |
| Affine2 | 输出层<br>(输出每个类别的得分) | `(N, output_size)`<br>`(N, 10)` |
| Softmax | 分类概率 | `(N, output_size)`<br>`(N, 10)` |

### 2. im2col
倘若老老实实地实现卷积运算，要重复好几层的for语句。这样的实现比较麻烦; 而且，NumPy中存在使用for语句后处理变慢的缺点。本代码在实现卷积层时不使用for语句，而是使用[im2col](./util.py)这个便利的函数进行简单的实现。
![alt text](imgs/note_2.png)
$$
image.shape = (N,C,H,W)\\
\ \ \ \ \ \ \ \ \ \ \ \ \ \ ===>\ (N*OH*OW, C*FH*FW)
$$

**另外**, 基于im2col进行前向传播时:
1. `Convolution`层的反向传播类似于`Affine`层的反向传播
2. `Pooling`层(最大池化)的反向传播类似于`ReLu`层的反向传播

### 3. SoftmaxWithLoss
神经网络中未被正规化的输出结果（Softmax层前面的Affine层的输出）有时被称为“得分”。也就是说，当神经网络的推理只需要给出一个答案的情况下，因为**此时只对得分最大值感兴趣**，所以不需要Softmax层。

**Softmax只在神经网络学习时用到, 因此可以和Loss函数层组合在一起**
![alt text](imgs/note_3.png)

### 4.池化层参数
在网络实现时, 池化层采用的固定的参数, 步幅和窗口大小相同，缩小运算量
```python
self.layers['Pool1'] = Pooling(pool_h=2, pool_w=2, stride=2)
pool_output_size = int(filter_num * \ 
 (conv_output_size/2) * (conv_output_size/2))
#这里的conv_ouput_size/2是代入固定参数的出的池化层四维输出结果
```

![alt text](imgs/note_5.png)

### 5. 参数保存
采用`pickle`的形式**保存和加载神经网络参数变量**, 例如`params.pkl`
```python
def save_params(self, file_name='params.pkl'):
    pass

def load_params(self, file_name='params.pkl'):
    pass
```

### 6. 反向传播
> 采用误差反向传播法, 各层的`backward`都按照数学推导出的公式计算

#### Affine层反向传播
![alt text](imgs/note_4.png)

#### SoftmaxWithLoss层反向传播
![alt text](imgs/note_3.png)

#### Convolution层反向传播
通过`im2col`, 用矩阵乘法等效卷积运算, 因此反向传播类似于Affine层的反向传播
![alt text](imgs/note_2.png)

#### Pooling层反向传播
类似ReLu层的方向传播
![alt text](imgs/note_5.png)


### 7. 网络模型的优化
> **初步构思, 未实现**

#### (1) 权重初始值
> 应对梯度消失和表现力受限

新建`SimpleConvNet.__init_weight()`这一method

#### (2) BatchNormalization
> 强制增大激活值的广度

#### (3) 优化器选择
> 根据不同情况选择最优的optimizer 

`SGD`
`Momentum SGD`
`Adagrad`
`Adam`

#### (4) 权值衰减(正则化)
> 抑制过拟合

修改`SimpleConvNet.loss()`, 增加权重衰减不部分


#### (5) Dropout(正则化)
> 抑制过拟合

需要扩展`SimpleConvNet`网络结构, 增加Dropout层(先在layers.py中撰写)

#### (6) 更深的网络


### 8. 可视化