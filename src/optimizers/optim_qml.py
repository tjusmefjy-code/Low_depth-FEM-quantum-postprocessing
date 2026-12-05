from time import time
import pennylane as qml
import pennylane.numpy as np
from abc import ABC, abstractmethod


class OptimizerQML(ABC):
    def __init__(self):
        self.name = None

    def optimize(self, func, w, epochs, tol, savefile="opt_Adam", store_interval=100):

        # Get the optimizer from the child class
        opt = self.get_optimizer()
        decay_factor = 1
        # Initialize variables to track minimum cost and corresponding weights
        if epochs < 0:
            raise ValueError("epochs must be non-negative")
        if store_interval is not None and store_interval <= 0:
            raise ValueError("store_interval must be positive or None")

        min_cost = float("inf")
        min_weights = np.array(w, requires_grad=True)
        decrease_count = 0  # 连续下降计数器

        # Optimization loop
        cost_vals = []
        for it in range(epochs):
            ta = time()
            w, cost_val = opt.step_and_cost(func, w)
            print("{:20s}     Step {:3d}    obj = {:9.10f}    time = {:9.7f} sec".format(self.name, it, cost_val,
                                                                                         time() - ta))

            # Update minimum cost and corresponding weights if current cost is smaller
            if cost_val < min_cost:
                min_cost = cost_val
                min_weights = w
            if it > 0:
                if cost_val > cost_vals[-1] * 1.001:
                    decay_factor *= 0.8
                    # opt.reset()
                    opt = self.get_optimizer(decay_factor=max(decay_factor, 1e-7))
                    decrease_count = 0  # 出现上升则重置计数器
                elif cost_val < cost_vals[-1]:  # cost 下降
                    decrease_count += 1
                    if decrease_count >= 100:
                        decay_factor *= 1.0
                        opt = self.get_optimizer(decay_factor=decay_factor)
                        decrease_count = 0  # 重置计数器

            if store_interval is not None and it % store_interval == 0 and it != 0:
                np.save(savefile + ".npy", np.asarray(min_weights))

            cost_vals.append(cost_val)
            if np.abs(cost_val) < tol:
                return min_weights, cost_vals, it + 1

        return min_weights, cost_vals, epochs

    @abstractmethod
    def get_optimizer(self, decay_factor=1):
        pass


class GradientDescentQML(OptimizerQML):
    def __init__(self, eta=0.1):
        super().__init__()
        self.eta = eta
        self.name = "GD"

    def get_optimizer(self, decay_factor=1):
        return qml.GradientDescentOptimizer(self.eta * decay_factor)


class AdamQML(OptimizerQML):
    def __init__(self, eta=0.1, beta1=0.9, beta2=0.99, eps=1e-10):
        super().__init__()
        self.eta = eta
        self.name = "Adam"
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

    def get_optimizer(self, decay_factor=1):
        return qml.AdamOptimizer(stepsize=self.eta * decay_factor, beta1=self.beta1, beta2=self.beta2, eps=self.eps)


class AdagradQML(OptimizerQML):
    def __init__(self, eta=0.1, eps=1e-8):
        super().__init__()
        self.eta = eta
        self.name = "Adagrad"
        self.eps = eps

    def get_optimizer(self, decay_factor=1):
        return qml.AdagradOptimizer(stepsize=self.eta * decay_factor, eps=self.eps)


class MomentumQML(OptimizerQML):
    def __init__(self, eta=0.1, beta=0.9):
        super().__init__()
        self.eta = eta
        self.name = "Momentum"
        self.beta = beta

    def get_optimizer(self, decay_factor=1):
        return qml.MomentumOptimizer(stepsize=self.eta * decay_factor, momentum=self.beta)


class NesterovMomentumQML(OptimizerQML):
    def __init__(self, eta=0.1, beta=0.9):
        super().__init__()
        self.eta = eta
        self.name = "Nesterov"
        self.beta = beta

    def get_optimizer(self, decay_factor=1):
        return qml.NesterovMomentumOptimizer(stepsize=self.eta * decay_factor, momentum=self.beta)


class RMSPropQML(OptimizerQML):
    def __init__(self, eta=0.1, decay=0.95, eps=1e-8):
        super().__init__()
        self.eta = eta
        self.name = "RMSProp"
        self.decay = decay
        self.eps = eps

    def get_optimizer(self, decay_factor=1):
        return qml.RMSPropOptimizer(stepsize=self.eta * decay_factor, decay=self.decay, eps=self.eps)
