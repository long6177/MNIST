# coding: utf-8

try:
    import urllib.request
except ImportError:
    raise ImportError('You should use Python 3.x')
import os.path
import os
import gzip
import numpy as np
import pickle

# 文件目录
url_base = 'https://storage.googleapis.com/cvdf-datasets/mnist/'
key_file = {'train_img':'train-images-idx3-ubyte.gz',
            'train_label':'train-labels-idx1-ubyte.gz',
            'test_img':'t10k-images-idx3-ubyte.gz',
            'test_label':'t10k-labels-idx1-ubyte.gz'}

dataset_dir = './dataset'
save_file = os.path.join(dataset_dir,'mnist.pkl')

img_dim = (1, 28, 28)
img_size = 784

# 下载数据
def _download(file_name):
    file_path = os.path.join(dataset_dir,file_name)

    if os.path.exists(file_path):
        return  # 已下载便直接返回
    
    print("Downloading " + file_name + '...')
    urllib.request.urlretrieve(url_base + file_name, file_path)

def download_mnist():
    for v in key_file.values():
        _download(v)

# 解压数据文件
def _load_label(file_name):
    """解压MNIST标签数据文件, 获得numpy数组"""
    file_path = os.path.join(dataset_dir,file_name)

    print("Converting " + file_name + 'to Numpy Array ...')
    with gzip.open(file_path, 'rb') as f:
        labels = np.frombuffer(f.read(), np.uint8, offset=8)
    print('Done')

    return labels


def _load_img(file_name):
    """解压MNIST图像数据文件, 获得numpy数组"""
    file_path = os.path.join(dataset_dir,file_name)
    
    print("Converting " + file_name + 'to Numpy Array ...')
    with gzip.open(file_path, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    data = data.reshape(-1, *img_dim)
    print('Done')

    return data

def _convert_numpy():
    """构建dataset, 字典型, 每个值都是一个numpy array"""
    dataset = {}
    dataset['train_img'] = _load_img(key_file['train_img'])
    dataset['train_label'] = _load_label(key_file['train_label'])
    dataset['test_img'] = _load_img(key_file['test_img'])
    dataset['test_label'] = _load_label(key_file['test_label'])

    return dataset

# 保存pickle
def init_mnist():
    """以pickle格式保存dataset对象, 便于快速加载数据"""
    download_mnist()
    dataset = _convert_numpy()
    print("Creating pickle file ...")
    with open(save_file,'wb') as f:
        pickle.dump(dataset, f, -1)
    print('Done!')


def _change_one_hot_label(X):
    T = np.zeros((X.size, 10))
    for idx, row in enumerate(T):
        row[X[idx]] = 1
    
    return T

def load_mnist(normalize=True, one_hot_label=False, flatten = False):
    """经pickle读入Mnist数据集

    normalize : 将图像的像素值正规化为0.0~1.0
    one_hot_label : 
        one_hot_label为True的情况下，标签作为one-hot数组返回
        one-hot数组是指[0,0,1,0,0,0,0,0,0,0]这样的数组

    返回: (train_img, train_label), (test_img, test_label)
    """

    if not os.path.exists(save_file):
        init_mnist()
    
    with open(save_file,'rb') as f:
        dataset = pickle.load(f)

    if normalize:
        for key in ('train_img', 'test_img'):
            dataset[key] = dataset[key].astype(np.float32)
            dataset[key] /= 255.0

    if one_hot_label:
        dataset['train_label'] = _change_one_hot_label(dataset['train_label'])
        dataset['test_label'] = _change_one_hot_label(dataset['test_label'])
    
    if flatten:
        for key in ('train_img', 'test_img'):
            dataset[key] = dataset[key].reshape(-1, img_size)


    return (dataset['train_img'], dataset['train_label']), (dataset['test_img'], dataset['test_label'])

if __name__ == '__main__':
    init_mnist()
    train_data, test_data = load_mnist( )# flatten=True)
    train_imgs, train_labels = train_data
    test_imgs, test_labels = test_data