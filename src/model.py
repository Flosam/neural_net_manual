import torch
from .layers import Layer
from .optimizer import GradientDescentOptimizer

class MLP:
    # multilayer perceptron
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x
    
    def backward(self, target):
        for layer in self.layers:
            target = layer.backward(target)

    def fit(self, data_x, data_y, steps, lr, batch_size, verbose=False):
        self.steps = steps
        self.lr = lr
        self.batch_size = batch_size
        optimizer = GradientDescentOptimizer(self, lr)
        losses = []
        labels = 

    def predict(self, data_x):
        return self.forward(data_x)