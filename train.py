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
        self.optimizer_param = optimizer_param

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
        # if self.verbose: print("train loss: " + str(loss_value))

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
            print("weight decay lambda:", self.network.weight_decay_lambda)
            print("optimizer_param: ",self.optimizer_param)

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
    lr = 0.001
    batch_size = 100
    optimizer = 'Adam' # 'momentum'
    # optimizer_param = {'lr':lr, 'momentum':0.9}
    optimizer_param = {'lr':lr, 'beta1':0.9}

    model = SimpleConvNet(input_dim=(1,28,28),
                          conv_param={'filter_num':30, 'filter_size':5, 'pad':0, 'stride':1},
                          hidden_size=100, output_size=10, weight_init_std=0.01,
                          weight_decay_lambda=0.0001)
    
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

    # 设置中文字体（可选）
    # plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

    epochs = len(trainer.train_acc_list)
    iters_per_epoch = int(trainer.iter_per_epoch)
    total_iters = len(trainer.train_loss_list)

    # 创建两个子图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))

    # 第一个子图：损失曲线
    ax1.plot(trainer.train_loss_list, label='train loss', color='blue', alpha=0.6)
    # 计算滑动平均（窗口大小为 iters_per_epoch）
    if len(trainer.train_loss_list) > iters_per_epoch:
        smoothed_loss = np.convolve(trainer.train_loss_list, 
                                    np.ones(iters_per_epoch)/iters_per_epoch, 
                                    mode='valid')
        ax1.plot(range(iters_per_epoch-1, total_iters), smoothed_loss, 
                label='average train loss (window={})'.format(iters_per_epoch), 
                color='red', linewidth=2)
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.legend()
    ax1.grid(True)

    # 第二个子图：准确率曲线
    x_epoch = np.arange(1, epochs+1)
    ax2.plot(x_epoch, trainer.train_acc_list, marker='o', label='train acc', markevery=1)
    ax2.plot(x_epoch, trainer.test_acc_list, marker='s', label='test acc', markevery=1)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Train vs Test Accuracy')
    ax2.set_ylim(0, 1.0)
    ax2.legend(loc='lower right')
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("./imgs/result.png")
    plt.show()