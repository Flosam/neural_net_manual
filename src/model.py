import torch
from .layers import Layer
from .optimizer import GradientDescentOptimizer
import torch.nn.functional as F
import tqdm
import matplotlib.pyplot as plt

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
        labels =  F.one_hot(data_y, num_classes=torch.max(data_y)+1).float()
        for _ in tqdm(range(steps)):
            indices = torch.randperm(data_x.size(0))[:batch_size]
            batch_x = data_x[indices]
            batch_y = labels[indices]
            output = self.forward(batch_x)
            loss = -(batch_y * torch.log(output + 1e-9)).sum(dim=1).mean()
            losses.append(loss.item())
            self.backward(batch_y)
            optimizer.step()

        if verbose:
            plt.plot(range(steps), losses)
            plt.xlabel('Epochs')
            plt.ylabel('Loss')
            plt.title('Training Loss over Epochs')
            plt.show()

    def predict(self, data_x):
        return self.forward(data_x)
    
    def get_params(self):
        return {'steps': self.steps, 'lr': self.lr, 'batch_size': self.batch_size, 'layers': self.layers}