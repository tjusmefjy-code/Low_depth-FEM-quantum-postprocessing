import pennylane as qml
import pennylane.numpy as np
from abc import ABC, abstractmethod
import torch

class Ansatz(ABC):
    def __init__(self, nqubits, nlayers):
        self.nqubits = nqubits
        self.nlayers = nlayers
        self.nweights = None

    @abstractmethod
    def vqc(self, weights):
        pass

    @abstractmethod
    def init_weights(self):
        pass

    @abstractmethod
    def prep_weights(self, w):
        pass


class HardwareEfficient(Ansatz):
    """
    Hardware-Efficient Ansatz (HEA)

    每层结构：
      1. 单比特旋转层：对每个 qubit 依次施加 Rz(w0) - Ry(w1) - Rz(w2)
      2. 纠缠层：线性 CNOT 链  q0→q1, q1→q2, ..., q_{n-2}→q_{n-1}

    权重形状：(nlayers, nqubits, 3)，与 StrongEntangling 相同。
    参数数量：nqubits * 3 * nlayers
    """

    def __init__(self, nqubits, nlayers, interface='autograd'):
        super().__init__(nqubits, nlayers)
        self.interface = interface
        self.nweights = nqubits * 3 * nlayers

    def vqc(self, weights, offset=0):
        """
        执行 HEA 电路。

        参数
        ----
        weights : array-like, shape (nlayers, nqubits, 3)
        offset  : int，qubit 编号偏移（用于辅助比特场景）
        """
        w = self.prep_weights(weights)            # → (nlayers, nqubits, 3)
        wires = range(offset, offset + self.nqubits)

        for layer in range(self.nlayers):
            # 单比特旋转层：Rz - Ry - Rz
            for i, q in enumerate(wires):
                qml.RZ(w[layer, i, 0], wires=q)
                qml.RY(w[layer, i, 1], wires=q)
                qml.RZ(w[layer, i, 2], wires=q)

            # 纠缠层：线性 CNOT 链
            for i in range(self.nqubits - 1):
                qml.CNOT(wires=[offset + i, offset + i + 1])

    def init_weights(self, interface=None):
        """
        初始化权重。

        参数
        ----
        interface : str, optional
            'torch'    → torch.Tensor(float64, requires_grad=True)
            'autograd' 或 None → pennylane.numpy array(requires_grad=True)

        返回
        ----
        weights : shape (nlayers, nqubits, 3)
        """
        self.nweights = self.nqubits * 3 * self.nlayers
        target_shape = (self.nlayers, self.nqubits, 3)

        if interface is None:
            interface = self.interface

        if interface == 'torch':
            return torch.normal(
                mean=0.0,
                std=float(np.pi) / 5.0,
                size=target_shape,
                dtype=torch.float64,
                requires_grad=True,
            )
        else:
            w = np.random.random(self.nweights, requires_grad=True)
            return np.reshape(w, target_shape)

    def prep_weights(self, w):
        """将权重 reshape 为 (nlayers, nqubits, 3)，兼容 torch 和 numpy。"""
        target_shape = (self.nlayers, self.nqubits, 3)
        if isinstance(w, torch.Tensor):
            return w.reshape(target_shape)
        else:
            return np.reshape(w, target_shape)


class HardwareEfficient_load(Ansatz):
    """
    从文件加载权重的 HardwareEfficient 变体。

    权重文件应为 .npy 格式，shape 可以是
    (nlayers, nqubits, 3) 或展平的 1D 数组。
    """

    def __init__(self, nqubits, nlayers, weights_name, interface='autograd'):
        super().__init__(nqubits, nlayers)
        self.weights_name = weights_name
        self.interface = interface
        self.nweights = nqubits * 3 * nlayers

    def vqc(self, weights, offset=0):
        """与 HardwareEfficient.vqc 完全相同。"""
        w = self.prep_weights(weights)
        wires = range(offset, offset + self.nqubits)

        for layer in range(self.nlayers):
            for i, q in enumerate(wires):
                qml.RZ(w[layer, i, 0], wires=q)
                qml.RY(w[layer, i, 1], wires=q)
                qml.RZ(w[layer, i, 2], wires=q)

            for i in range(self.nqubits - 1):
                qml.CNOT(wires=[offset + i, offset + i + 1])

    def init_weights(self, interface=None):
        """
        从 weights_name 文件加载权重并转换为指定 interface 的格式。

        返回
        ----
        weights : shape (nlayers, nqubits, 3)
        """
        self.nweights = self.nqubits * 3 * self.nlayers
        target_shape = (self.nlayers, self.nqubits, 3)

        if interface is None:
            interface = self.interface

        w = np.load(self.weights_name)
        w_reshaped = w.reshape(target_shape)

        if interface == 'torch':
            return torch.tensor(w_reshaped, dtype=torch.float64, requires_grad=True)
        else:
            return np.array(w_reshaped, requires_grad=True)

    def prep_weights(self, w):
        """将权重 reshape 为 (nlayers, nqubits, 3)，兼容 torch 和 numpy。"""
        target_shape = (self.nlayers, self.nqubits, 3)
        if isinstance(w, torch.Tensor):
            return w.reshape(target_shape)
        else:
            return np.reshape(w, target_shape)


class StrongEntangling(Ansatz):

    def __init__(self, nqubits, nlayers, interface='autograd'):
        super().__init__(nqubits, nlayers)
        self.interface = interface

    def vqc(self, weights, offset=0):
        qml.StronglyEntanglingLayers(weights, wires=range(offset, offset + self.nqubits))

    def init_weights(self, interface=None):
        """
        初始化权重数组。

        参数
        ----
        interface : str, optional
            'torch' - 返回 torch.Tensor (dtype=float64, requires_grad=True)
            'autograd' 或 None - 返回 pennylane.numpy 数组 (requires_grad=True)
            默认为 self.interface

        返回
        ----
        weights : torch.Tensor 或 np.ndarray
            形状为 (nlayers, nqubits, 3) 的权重数组
        """
        self.nweights = self.nqubits * 3 * self.nlayers
        target_shape = (self.nlayers, self.nqubits, 3)

        if interface is None:
            interface = self.interface

        if interface == 'torch':
            # 直接创建目标形状的张量（叶子张量），避免 reshape 导致非叶子
            return torch.normal(
                mean=0.0,
                std=np.pi / 5.0,
                size=target_shape,
                dtype=torch.float64,
                requires_grad=True
            )
        else:
            # 使用 pennylane.numpy 创建权重（autograd 接口）
            w = np.random.random(self.nweights, requires_grad=True)
            return np.reshape(w, target_shape)

    def prep_weights(self, w):
        """兼容 torch.Tensor 和 numpy 数组的 reshape"""
        target_shape = (self.nlayers, self.nqubits, 3)
        if isinstance(w, torch.Tensor):
            return w.reshape(target_shape)
        else:
            return np.reshape(w, target_shape)

class StrongEntangling_load(Ansatz):

    def __init__(self, nqubits, nlayers, weights_name, interface='autograd'):
        super().__init__(nqubits, nlayers)
        self.weights_name = weights_name
        self.interface = interface

    def vqc(self, weights, offset=0):
        qml.StronglyEntanglingLayers(weights, wires=range(offset, offset + self.nqubits))

    def init_weights(self, interface=None):
        self.nweights = self.nqubits * 3 * self.nlayers
        target_shape = (self.nlayers, self.nqubits, 3)

        if interface is None:
            interface = self.interface

        # 从文件加载 numpy 数组
        w = np.load(self.weights_name)
        w_reshaped = w.reshape(target_shape)
        if interface == 'torch':
            # 直接从已 reshape 的 numpy 数组创建叶子张量
            return torch.tensor(w_reshaped, dtype=torch.float64, requires_grad=True)
        else:
            # 使用 pennylane.numpy
            w_qml = np.array(w_reshaped, requires_grad=True)
            return w_qml

    def prep_weights(self, w):
        """兼容 torch.Tensor 和 numpy 数组的 reshape"""
        target_shape = (self.nlayers, self.nqubits, 3)
        if isinstance(w, torch.Tensor):
            return w.reshape(target_shape)
        else:
            return np.reshape(w, target_shape)

class Variation_block(Ansatz):

    def __init__(self, nqubits, nlayers, interface='autograd'):
        super().__init__(nqubits, nlayers)
        self.interface = interface

    def vqc(self, weights, offset=0):
        init_weights, weights2 = self.prep_weights(weights)
        [qml.RY(init_weights[i], wires=(i + offset)) for i in range(self.nqubits)]

        for j in range(self.nlayers):
            [qml.CZ(wires=[i * 2 + offset, i * 2 + 1 + offset]) for i in range(self.nqubits // 2)]
            [qml.RY(weights2[j][i], wires=(i + offset)) for i in range(self.nqubits)]
            [qml.CZ(wires=[i * 2 + 1 + offset, i * 2 + 2 + offset]) for i in range(self.nqubits // 2 - 1)]
            [qml.RY(weights2[j][self.nqubits + i], wires=(i + 1 + offset)) for i in range(self.nqubits - 2)]

    def init_weights(self, interface=None):
        self.nweights = self.nqubits + self.nlayers * (2 * self.nqubits - 2)

        if interface is None:
            interface = self.interface

        if interface == 'torch':
            # 直接创建 1D 叶子张量（不需要 reshape）
            w = torch.rand(self.nweights, requires_grad=True, dtype=torch.float64)
            return w
        else:
            # 使用 pennylane.numpy 创建权重（autograd 接口）
            w = np.random.random(self.nweights, requires_grad=True)
            return w

    def prep_weights(self, w):
        # 兼容 NumPy 和 Tensor 的切片
        init_weights = w[0:self.nqubits]
        remaining = w[self.nqubits:self.nweights]

        # 兼容 Reshape
        target_shape = (self.nlayers, self.nqubits * 2 - 2)

        # 检查是否为 Tensor，调用不同的 reshape 方法
        if isinstance(w, torch.Tensor):
            weights = w[self.nqubits:self.nweights].reshape(target_shape)
        else:
            # Fallback for numpy or qml.numpy
            weights = np.reshape(remaining, target_shape)

        return init_weights, weights


class Variation_qml(Ansatz):

    def __init__(self, nqubits, nlayers, interface='autograd'):
        super().__init__(nqubits, nlayers)
        self.interface = interface

    def vqc(self, weights, offset=0):
        init_weights, weights2 = self.prep_weights(weights)
        qml.templates.SimplifiedTwoDesign(
            initial_layer_weights=init_weights,
            weights=weights2,
            wires=range(offset, self.nqubits + offset),
        )

    def init_weights(self, interface=None):
        self.nweights = self.nqubits + self.nlayers * (2 * self.nqubits - 2)

        if interface is None:
            interface = self.interface

        if interface == 'torch':
            # 直接创建 1D 叶子张量（不需要 reshape）
            w = torch.rand(self.nweights, requires_grad=True, dtype=torch.float64)
            return w
        else:
            # 使用 pennylane.numpy 创建权重（autograd 接口）
            w = np.random.random(self.nweights, requires_grad=True)
            return w

    def prep_weights(self, w):
        shapes = qml.SimplifiedTwoDesign.shape(n_layers=self.nlayers, n_wires=self.nqubits)

        init_weights = w[0:self.nqubits]
        if isinstance(w, torch.Tensor):
            weights = w[self.nqubits:self.nweights].reshape(shapes[1])
        else:
            weights = np.reshape(w[self.nqubits:self.nweights], shapes[1])
        return init_weights, weights

class Variation_qml_load(Ansatz):

    def __init__(self, nqubits, nlayers, weights_name, interface='autograd'):
        super().__init__(nqubits, nlayers)
        self.weights_name = weights_name
        self.interface = interface

    def vqc(self, weights, offset=0):
        init_weights, weights2 = self.prep_weights(weights)
        qml.templates.SimplifiedTwoDesign(
            initial_layer_weights=init_weights,
            weights=weights2,
            wires=range(offset, self.nqubits + offset),
        )

    def init_weights(self, interface=None):
        self.nweights = self.nqubits + self.nlayers * (2 * self.nqubits - 2)

        if interface is None:
            interface = self.interface

        # 从文件加载 numpy 数组
        w = np.load(self.weights_name)
        if interface == 'torch':
            # 直接从 numpy 创建叶子张量（保持 1D，与 Variation_qml 一致）
            w_tensor = torch.tensor(w, dtype=torch.float64, requires_grad=True)
            return w_tensor
        else:
            # 使用 pennylane.numpy
            w_qml = np.array(w, requires_grad=True)
            return w_qml

    def prep_weights(self, w):
        shapes = qml.SimplifiedTwoDesign.shape(n_layers=self.nlayers, n_wires=self.nqubits)

        init_weights = w[0:self.nqubits]
        if isinstance(w, torch.Tensor):
            weights = w[self.nqubits:self.nweights].reshape(shapes[1])
        else:
            weights = np.reshape(w[self.nqubits:self.nweights], shapes[1])
        return init_weights, weights

class BasicEntangling(Ansatz):

    def __init__(self, nqubits, nlayers, interface='autograd'):
        super().__init__(nqubits, nlayers)
        self.interface = interface

    def vqc(self, weights, offset=0):
        qml.BasicEntanglerLayers(weights, wires=range(offset, offset+self.nqubits), rotation=qml.RY)

    def init_weights(self, interface=None):
        self.nweights = self.nqubits * self.nlayers
        target_shape = (self.nlayers, self.nqubits)

        if interface is None:
            interface = self.interface

        if interface == 'torch':
            # 直接创建目标形状的叶子张量
            return torch.rand(target_shape, requires_grad=True, dtype=torch.float64)
        else:
            # 使用 pennylane.numpy 创建权重（autograd 接口）
            w = np.random.random(self.nweights, requires_grad=True)
            return np.reshape(w, target_shape)

    def prep_weights(self, w):
        target_shape = (self.nlayers, self.nqubits)
        if isinstance(w, torch.Tensor):
            return w.reshape(target_shape)
        else:
            return np.reshape(w, target_shape)

class BasicEntangling_load(Ansatz):

    def __init__(self, nqubits, nlayers, weights_name, interface='autograd'):
        super().__init__(nqubits, nlayers)
        self.weights_name = weights_name
        self.interface = interface

    def vqc(self, weights, offset=0):
        qml.BasicEntanglerLayers(weights, wires=range(offset, offset+self.nqubits), rotation=qml.RY)

    def init_weights(self, interface=None):
        self.nweights = self.nqubits * self.nlayers
        target_shape = (self.nlayers, self.nqubits)

        if interface is None:
            interface = self.interface

        # 从文件加载 numpy 数组
        w = np.load(self.weights_name)
        w_reshaped = w.reshape(target_shape)
        if interface == 'torch':
            # 直接从已 reshape 的 numpy 数组创建叶子张量
            return torch.tensor(w_reshaped, dtype=torch.float64, requires_grad=True)
        else:
            # 使用 pennylane.numpy
            w_qml = np.array(w_reshaped, requires_grad=True)
            return w_qml

    def prep_weights(self, w):
        target_shape = (self.nlayers, self.nqubits)
        if isinstance(w, torch.Tensor):
            return w.reshape(target_shape)
        else:
            return np.reshape(w, target_shape)


class RandomLayers(Ansatz):

    def __init__(self, nqubits, nlayers, interface='autograd'):
        super().__init__(nqubits, nlayers)
        self.interface = interface

    def vqc(self, weights,offset=0):
        qml.RandomLayers(weights, wires=range(offset,offset+self.nqubits))

    def init_weights(self, interface=None):
        self.nweights = self.nqubits * self.nlayers
        target_shape_2d = (self.nlayers, self.nqubits)
        if interface is None:
            interface = self.interface

        if interface == 'torch':
            # 直接创建目标形状的叶子张量
            return torch.rand(target_shape_2d, requires_grad=True, dtype=torch.float64)
        else:
            # 使用 pennylane.numpy 创建权重（autograd 接口）
            w = np.random.random((self.nlayers, self.nqubits), requires_grad=True)
            return np.reshape(w, target_shape_2d)

    def prep_weights(self, w):
        target_shape = (self.nlayers, self.nqubits)
        if isinstance(w, torch.Tensor):
            return w.reshape(target_shape)
        else:
            return np.reshape(w, target_shape)


class RotY(Ansatz):

    def __init__(self, nqubits, nlayers, interface='autograd'):
        super().__init__(nqubits, nlayers)
        self.interface = interface

    def vqc(self, weights):

        for i in range(self.nqubits):
            qml.Hadamard(wires=i)

        for i in range(self.nqubits):
            qml.RY(weights[i], wires=i)

    def init_weights(self, interface=None):
        self.nweights = self.nqubits
        target_shape = (self.nqubits, 1)

        if interface is None:
            interface = self.interface

        if interface == 'torch':
            # 直接创建目标形状的叶子张量
            return torch.rand(target_shape, requires_grad=True, dtype=torch.float64)
        else:
            # 使用 pennylane.numpy 创建权重（autograd 接口）
            w = np.random.random(self.nweights, requires_grad=True)
            return np.reshape(w, target_shape)

    def prep_weights(self, w):
        target_shape = (self.nqubits, 1)
        if isinstance(w, torch.Tensor):
            return w.reshape(target_shape)
        else:
            return np.reshape(w, target_shape)


if __name__ == "__main__":
    hea = RotY(nqubits=2, nlayers=2)

    dev = qml.device("default.qubit", wires=2)


    @qml.qnode(dev)
    def qcirc(w):
        hea.vqc(w)
        return qml.state()
    print(qml.draw(qcirc)(np.ones(2)))

    dev = qml.device('default.qubit', wires=5)


    @qml.qnode(dev)
    def circuit(parameters):
        qml.StronglyEntanglingLayers(weights=parameters, wires=range(5))
        return qml.expval(qml.Z(0))


    shape = qml.StronglyEntanglingLayers.shape(n_layers=5, n_wires=5)
    weights = np.random.random(size=shape)
    print(qml.draw(circuit, level="device")(weights))
