import torch

class Optimizer:
    def __init__(self, model, lr):
        self.model = model
        self.lr = lr

    def step(self):
        # Perform the parameter update using the gradient and learning rate
        for layer in self.model.layers:
            if layer.parameters is not None:
                self.update(layer.parameters, layer.gradient)

    def update(self, params, gradient):
        raise NotImplementedError
    
    
class GradientDescentOptimizer(Optimizer):
    def __init__(self, model, lr):
        super().__init__(model, lr)
        self.lr = lr

    def update(self, params, gradient):
        for (p,g) in zip(params, gradient):
            p -= self.lr * g.mean(axis=0)

    def zero_grad(self):
        for layer in self.model.layers:
            if layer.gradient is not None:
                for g in layer.gradient:
                    g.zero_()