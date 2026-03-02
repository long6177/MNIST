import numpy as np
from collections import OrderedDict
from layers import *

class SimpleConvNet:
    """简单的ConvNet

    conv - relu - pool - affine - relu - affine - softmax
    
    Parameters
    ----------
    input_size : 输入大小 (MNIST的情况下为1x28x28)
    hidden_size_list : 隐藏层的神经元数量的列表 (例如 [100, 100, 100])
    output_size : 输出大小 (MNIST的情况下为10)
    activation : 'relu' or 'sigmoid'
    weight_init_std : 指定权重的标准差 (例如 0.01)
        指定'relu'或'he'的情况下设定“He的初始值”
        指定'sigmoid'或'xavier'的情况下设定“Xavier的初始值”

    池化层的stride在这里是恒定的, 不提供更改接口
    """

    def __init__(self, input_dim=(1, 28, 28),
                 conv_param={'filter_num':30, 'filter_size':5,'pad':0, 'stride':1},
                 hidden_size=100, output_size=10, weight_init_std=0.01):
        # 超参数
        filter_num = conv_param['filter_num']
        filter_size = conv_param['filter_size']
        filter_pad = conv_param['pad']
        filter_stride = conv_param['stride']
        input_size = input_dim[1]
        conv_output_size = (input_size - filter_size + 2*filter_pad) / filter_stride + 1
        pool_output_size = int(filter_num * (conv_output_size/2) * (conv_output_size/2)) # 相当于展平, 2代表步幅为2

        # 初始化权重,偏置
        self.params = {}
        # 卷积层
        self.params['W1'] = weight_init_std * \
                            np.random.randn(filter_num, input_dim[0], filter_size, filter_size)
        self.params['b1'] = np.zeros(filter_num)
        # Affine1
        self.params['W2'] = weight_init_std * \
                            np.random.randn(pool_output_size, hidden_size)
        self.params['b2'] = np.zeros(hidden_size)
        # Affine2
        self.params['W3'] = weight_init_std * \
                            np.random.randn(hidden_size, output_size)
        self.params['b3'] = np.zeros(output_size)


        # 生成各层
        self.layers = OrderedDict()
        self.layers['Conv1'] = Convolution(self.params['W1'], self.params['b1'],
                                          conv_param['stride'], conv_param['pad'])
        self.layers['Relu1'] = Relu()
        self.layers['Pool1'] = Pooling(pool_h=2, pool_w=2, stride=2) #固定参数
        self.layers['Affine1'] = Affine(self.params['W2'], self.params['b2'])
        self.layers['Relu2'] = Relu()
        self.layers['Affine2'] = Affine(self.params['W3'], self.params['b3'])

        self.last_layer = SoftmaxWithLoss()
        
    def predict(self, x):
        for layer in self.layers.values():
            x = layer.forward(x)
        
        return x

    def loss(self, x, t):

        y = self.predict(x)
        return self.last_layer.forward(y, t)

    def accuracy(self, x, t, batch_size=100):
        if t.ndim != 1 : t = np.argmax(t, axis=1) # one-hot => 索引形式

        acc = 0.0

        for i in range(int(x.shape[0]/batch_size)):
            batch_x = x[i*batch_size:(i+1)*batch_size]
            batch_t = t[i*batch_size:(i+1)*batch_size]
            y = self.predict(batch_x) # Affine输出的'得分'
            y = np.argmax(y, axis=1)
            acc += np.sum(y == batch_t)
        
        return acc / x.shape[0]

    def gradient(self, x, t):
        pass

    def save_params(self, file_name='saved_models/params1.pkl'):
        pass

    def load_params(self, file_name='saved_models/params.pkl'):
        with open(file_name,'rb') as f:
            params = pickle.load(f)
        for key, val in params.items():
            self.params[key] = val

        for i, key in enumerate(['Conv1', 'Affine1', 'Affine2']):
            self.layers[key].W = self.params['W' + str(i+1)]
            self.layers[key].b = self.params['b' + str(i+1)]

if __name__ == "__main__":
    from mnist import *
    train_data, test_data = load_mnist()
    train_imgs, train_labels = train_data
    test_imgs, test_labels = test_data

    model = SimpleConvNet()
    # model.load_params()

    print("========前向传播测试===========")
    output = model.predict(train_imgs[:100])
    print('input.shape = (100, 1, 28, 28)')
    print('output.shape =',output.shape)

    train_acc = model.accuracy(train_imgs[:6000], train_labels[:6000],batch_size=100)
    test_acc = model.accuracy(test_imgs[:1000], test_labels[:1000],batch_size=100)
    print('训练数据集准确率:',train_acc)
    print('测试数据集准确率:',test_acc)