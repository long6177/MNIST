import numpy as np
from optimizer import *

class Trainer:
    def __init__(self, network, x_train, t_train, x_test, t_test,
                 epochs=20, mini_batch_size=100,
                 optimizer='SGD', optimizer_param={'lr':0.01},
                 evaluate_sample_size = None, verbose = False):
        """
        evaluate_sample_size: 测量准确率时, 用来测量的sample的大小
        verbose: 是否详细展示(命令行显示)训练loss变化和acc变化
        """
        self.network = network
        self.x_train = x_train
        self.t_train = t_train
        self.x_test = x_test
        self.t_test = t_test
        self.epochs = epochs
        self.batch_size = mini_batch_size
        self.evaluate_sample_size = evaluate_sample_size
        self.verbose = verbose
        self.lr = optimizer_param['lr']

        # optimizer
        optimizer_class_dict = {'sgd':SGD, 'momentum':Momentum,
                                'adagrad':AdaGrad, 'adam':Adam }
        self.optimizer = optimizer_class_dict[optimizer.lower()](**optimizer_param)
        self.train_size = self.x_train.shape[0]
        self.iter_per_epoch = max(self.train_size / mini_batch_size, 1)
        self.max_iter = int(epochs * self.iter_per_epoch)
        self.current_iter = 0 # 记录当前训练状态
        self.current_epoch = 0

        # 损失函数值 和 准确率
        self.train_loss_list = [] # 每个batch(iter)记录一次
        self.train_acc_list = [] # 每个epoch记录一次
        self.test_acc_list = [] # 每个epoch记录一次


    def train_step(self):
        """
        梯度法更新权重参数
        一次train_step代表进行一次mini_batch大小的学习
        """
        batch_mask = np.random.choice(self.train_size, self.batch_size) # 随机抽取batch
        x_batch = self.x_train[batch_mask]
        t_batch = self.t_train[batch_mask]

        grads = self.network.gradient(x_batch, t_batch)
        self.optimizer.update(self.network.params, grads)

        loss_value = self.network.loss(x_batch, t_batch)
        self.train_loss_list.append(loss_value)
        if self.verbose: print("train loss: " + str(loss_value))

        if self.current_iter % self.iter_per_epoch == 0:
            self.current_epoch += 1 # current_iter完成一个epoch时, 更新epoch

            t = self.x_test.shape[0]
            if self.evaluate_sample_size is not None:
                t = self.evaluate_sample_size
            x_train_sample, t_train_sample = self.x_train[:t], self.t_train[:t]
            x_test_sample, t_test_sample = self.x_test[:t], self.t_test[:t]

            train_acc = self.network.accuracy(x_train_sample, t_train_sample)
            test_acc = self.network.accuracy(x_test_sample,t_test_sample)
            self.train_acc_list.append(train_acc)
            self.test_acc_list.append(test_acc)

            if self.verbose: print("=== epoch:" + str(self.current_epoch) + ", train acc:" + str(train_acc) + ", test acc:" + str(test_acc) + " ===")
        self.current_iter += 1

    def train(self):
        if self.verbose:
            print("================= Train of MNIST-CNN =====================")
            print("optimizer:", self.optimizer)
            print("batch size:", self.batch_size)
            print("learning rate:", self.lr)
            print("weight initial std:", self.network.weight_init_std)

        for i in range(self.max_iter):
            self.train_step()

        test_acc = self.network.accuracy(self.x_test, self.t_test)

        if self.verbose:
            print("================= Final Test Accuracy =====================")
            print("test acc: ", test_acc)


if __name__ == "__main__":
    from mnist import load_mnist
    from model import SimpleConvNet
    import matplotlib.pyplot as plt

    (x_train, t_train), (x_test, t_test) = load_mnist()

    # 减少数据量, 节省时间
    # x_train, t_train = x_train[:6000], t_train[:6000]
    # x_test, t_test = x_test[:1000], t_test[:1000]

    epochs = 20
    lr = 0.01
    batch_size = 100
    optimizer = 'SGD'
    optimizer_param = {'lr':lr}

    model = SimpleConvNet(input_dim=(1,28,28),
                          conv_param={'filter_num':30, 'filter_size':5, 'pad':0, 'stride':1},
                          hidden_size=100, output_size=10, weight_init_std=0.01)
    
    trainer = Trainer(model, x_train, t_train, x_test, t_test,
                      epochs=epochs, mini_batch_size=batch_size,
                      optimizer=optimizer, optimizer_param=optimizer_param,
                      verbose=True)
    
    trainer.train()

    # 保存参数
    save_param_name = './saved_models/simple_params.pkl'
    model.save_params(file_name=save_param_name)
    print("Save Model Parameters Successfully:", save_param_name)

    # 绘制曲线
    # 绘制图形
    markers = {'train': 'o', 'test': 's'}
    x = np.arange(epochs)
    plt.plot(x, trainer.train_acc_list, marker='o', label='train', markevery=1)
    plt.plot(x, trainer.test_acc_list, marker='s', label='test', markevery=1)
    plt.xlabel("epochs")
    plt.ylabel("accuracy")
    plt.ylim(0, 1.0)
    plt.legend(loc='lower right')
    plt.show()