import torch
import numpy as np

class Layer:
    # Abstract class to ensure all layers follow the same structure
    def _init__(self):
        self.gradient = None
        self.parameters = None

    def forward(self, x):
        raise NotImplementedError
    
    def backward(self, gradient):
        raise NotImplementedError
    

class LinearLayer(Layer):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.ni = input_size
        self.no = output_size
        self.w = torch.randn(output_size, input_size) * 0.1
        self.b = torch.randn(output_size) * 0.1
        self.cur_input = None
        self.parameters = [self.w, self.b]

    def forward(self, x):
        self.cur_input = x
        return (x @ self.w.t()) + self.b
    
    def backward(self, gradient):
        dw = gradient.t() @ self.cur_input
        db = gradient
        self.gradient = [dw, db]
        return gradient @ self.w
    
    
class L2LinearLayer(Layer):
    def __init__(self, input_size, output_size, l2_lambda=0.01):
        super().__init__()
        self.ni = input_size
        self.no = output_size
        self.l2_lambda = l2_lambda
        self.w = torch.randn(output_size, input_size) * 0.1
        self.b = torch.randn(output_size) * 0.1
        self.cur_input = None
        self.parameters = [self.w, self.b]

    def forward(self, x):
        self.cur_input = x
        return (x @ self.w.t()) + self.b
    
    def backward(self, gradient):
        dw = gradient.t() @ self.cur_input + self.l2_lambda * self.w
        db = gradient
        self.gradient = [dw, db]
        return gradient @ self.w
    

class ReLULayer(Layer):
    def __init__(self):
        super.__init__()
        self.gradient = None

    def forward(self, x):
        self.gradient = (x>0).float()
        return x * self.gradient
    
    def backward(self, gradient):
        return gradient * self.gradient
    

class LReLULayer(Layer):
    def __init__(self, alpha=0.01):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        self.gradient = np.where(x>0, 1.0, self.alpha)
        return np.maximum(0,x) + self.alpha*np.minimum(0,x)
    
    def backward(self, gradient):
        return gradient * self.gradient
    

class TahnLayer(Layer):
    def _init__(self):
        super()._init__()
        self.cur_input = None

    def forward(self, x):
        self.cur_input = torch.tanh(x)
        self.gradient = 1 - torch.pow(self.cur_input,2)
        return self.cur_input
    
    def backward(self, gradient):
        return gradient * self.gradient
    

class SigmoidLayer(Layer):
    def __init__(self):
        super().__init__()
        self.cur_input = None

    def forward(self, x):
        self.cur_input = 1/1(torch.exp(-x))
        self.gradient = self.cur_input * (1 - self.cur_input)
        return self.cur_input
    
    def backward(self, gradient):
        return gradient * self.gradient
        
    

class SoftmaxOutputLayer(Layer):
    def __init__(self):
        super().__init__()
        self.probs = None

    def forward(self, x):
        # substract max to prevent numerical explosion with exp
        m = torch.max(x, dim=1, keepdim=True)[0]
        exps = torch.exp(x-m)
        self.probs = exps / torch.sum(exps, dim=1, keepdim=True)
        return self.probs
    
    def backward(self, target):
        return self.probs - target
    
