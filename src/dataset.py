from tensorflow import keras
import numpy as np

def get_fashion_mnist_data():
    # import data
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

    # flatten the datasets
    x_train_reshaped = x_train.reshape(x_train.shape[0], x_train.shape[1]**2)
    x_test_reshaped = x_test.reshape(x_test.shape[0], x_test.shape[1]**2)

    # normalize the data. Used axes = None so it computes on the whole flattenned array
    x_train_std = (x_train_reshaped - x_train_reshaped.mean())/x_train_reshaped.std()
    x_test_std = (x_test_reshaped - x_test_reshaped.mean())/x_test_reshaped.std()

    n_features = x_train_reshaped.shape[-1]
    n_classes = len(np.unique(y_train))

    return x_train_std, x_test_std, y_train, y_test, n_features, n_classes