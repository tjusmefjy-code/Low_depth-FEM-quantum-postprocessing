"""
   该版本实现了基于BlockEncoding的VQLS,不需要对BlockEncoding进行控制, 并基于一组额外的选择量子比特减少了一层for循环
   该版本只适用于对一个整体的矩阵A进行求解 Ax=b
   Author: Li Xiaolong
   Time: 2024.7.2
"""

import src.utils.utils as utils
from src.utils.ansatz import *
from src.utils.embedding import *
from src.optimizers.optim_qml import *
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pennylane as qml
import scipy
import scipy.io as sio
from scipy.sparse import csc_matrix
import os

def compute_max_norm_with_power(A, n=1):
    """
    计算矩阵 A 的 n 次幂后，计算其 AA† 和 A†A 的最大范数。

    参数:
    A -- 输入矩阵
    n -- 矩阵 A 的幂次

    返回:
    max_norm -- 最大范数
    """
    if n != 1:
        # 计算 A 的 n 次幂
        A_power = np.linalg.matrix_power(A, n)
    else:
        A_power = A

    # 计算 A^n 的共轭转置
    A_dagger = np.conj(A_power.T)

    # 计算 A^n A† 和 A† A^n
    AA_dagger = np.dot(A_power, A_dagger)
    A_dagger_A = np.dot(A_dagger, A_power)

    # 计算它们的谱范数（最大奇异值）
    norm_AA_dagger = np.linalg.norm(AA_dagger, 1)
    norm_A_dagger_A = np.linalg.norm(A_dagger_A, 1)

    # 返回两个范数的最大值
    return max(norm_AA_dagger, norm_A_dagger_A)

class FastSlowVQLS:
    def __init__(self, A, b):

        # linear system
        self.A = A
        self.b = b

        # number of qubits, dimensions of b is doubled w.r.t Ar/Ai
        self.nqubits = int(np.log2(len(b)) + 1)
        self.nqubitshalf = self.nqubits - 1
        self.nancill = int(np.ceil(np.log2(self.nqubitshalf)))

        self.Anorm2 = compute_max_norm_with_power(self.A)
        self.Anorm = 1.0 if self.Anorm2 < 1 else self.Anorm2

        # test the Pauli is corrected
        # AA = utils.construct_matrix(self.c,self.pw)
        # quantum circuit
        self.optimizer = None
        self.stateprep = None
        self.ansatz = None

    def Block_encoding_test(self, mat):
        dev_test = qml.device('lightning.qubit', wires=self.nqubits)

        @qml.qnode(dev_test)
        def example_circuit(mat):
            qml.BlockEncode(mat, wires=range(self.nqubits))
            return qml.state()

        return qml.matrix(example_circuit)(mat)

    def V_test(self, weights):
        dev_test = qml.device('lightning.qubit', wires=self.nqubitshalf)

        @qml.qnode(dev_test)
        def example_circuit(weights):
            self.V(weights)
            return qml.state()

        return example_circuit(weights)

    def b_test(self):
        dev_test = qml.device('lightning.qubit', wires=self.nqubits)

        @qml.qnode(dev_test)
        def example_circuit():
            # AmplitudeEmbedding MottonenStatePrep
            AmplitudeEmbedding(wires=range(1, self.nqubits)).prep(vec=self.b)
            # self.U_b(self.b)
            return qml.state()

        return qml.matrix(example_circuit)()

    def opt(self, optimizer=None, ansatz=None, stateprep=None, epochs=100, tol=1e-4,
            savefile="opt_Adam"):
        """
        Minimize the cost function using a Variational Quantum Circuit.

        :param stateprep: State Preparation of the quantum state |b>
        :param optimizer: Optimizer instance (default: GradientDescentQML). Examples: GradientDescent, Adam.
        :param ansatz: Variational circuit ansatz instance (default: StrongEntangling with 1 layer).
        :param epochs: Max steps for local optimization (default: 100).
        :param tol: Convergence tolerance (default: 1e-4).

        :return: Tuple (w, cost_vals):
                 - w: Optimized weights of the quantum circuit.
                 - cost_vals: List of cost function values during optimization.

        Example:_
        --------
        w, cost_vals = opt(optimizer=AdamOptimizer(), ansatz=HardwareEfficient(), epochs=200, tol=1e-6)
        """

        if optimizer is None:
            self.optimizer = GradientDescentQML()
        else:
            self.optimizer = optimizer

        if ansatz is None:
            self.ansatz = StrongEntangling(nqubits=self.nqubits, nlayers=1)
        else:
            self.ansatz = ansatz

        if stateprep is None:
            self.stateprep = AmplitudeEmbedding(wires=range(self.nqubits))
        else:
            self.stateprep = stateprep

        # initial weights
        w = self.ansatz.init_weights()

        # global optimization

        # local optimization
        w, cost_vals, iters = self.optimizer.optimize(func=self.cost, w=w, epochs=epochs, tol=tol, savefile=savefile)

        return w, cost_vals

    def qlayer(self, l=None, lp=None, j=None, part=None, k=0):
        """
        Construct a quantum node representing a layer of the quantum circuit for estimating the expectation value
        of the ancillary qubit in the Pauli-Z basis.

        Parameters
        ----------
        l : int, optional
            Index of the unitary component A_l in the problem matrix A.
        lp : int, optional
            Index of the unitary component A_lp in the problem matrix A.
        j : int, optional
            Index of the qubit to apply the controlled Z operator. If -1, apply the identity.
        part : {'Re', 'Im'}, optional
            Specifies whether to estimate the real ('Re') or imaginary ('Im') part of the coefficient 'mu'.

        Returns
        -------
        callable
            Quantum circuit representing the layer of the quantum circuit.

        """

        def U_b2(vec):
            """制备状态向量b非零的一半"""
            # AmplitudeEmbedding MottonenStatePrep
            AmplitudeEmbedding(wires=range(1, self.nqubits)).prep(vec=vec)

        def decimal_to_binary_list(number, length):
            # 将整数转换为固定长度的二进制字符串
            binary_str = f'{number:0{length}b}'

            # 将二进制字符串转换为列表，每一位作为一个元素
            binary_list = [int(bit) for bit in binary_str]

            return binary_list

        dev_mu = qml.device("default.qubit", wires=self.nqubits + 1)

        @qml.qnode(dev_mu, interface='autograd')
        def qcircuit_mu(weights):
            """
            local_hadamard_test
            Variational circuit mapping the ground state |0> to the ansatz state |x>.

            Parameters
            ----------
            weights : np.array
                Trainable parameters for the variational circuit.

            Returns
            -------
            float
                Expectation value of ancillary qubit in Pauli-Z basis.
            """

            # First Hadamard gate applied to the ancillary qubit.
            qml.Hadamard(wires=self.nqubits)

            # For estimating the imaginary part of the coefficient "mu", we must add a "-i"
            # phase gate.
            if part == "Im" or part == "im":
                qml.PhaseShift(-np.pi / 2, wires=self.nqubits)

            # Variational circuit generating a guess for the solution vector |x>
            self.V(weights)

            # Controlled application of the unitary component A_l of the problem matrix A.
            # self.CA(idx=l, matrices=self.mats, qubits=self.wires)
            # qml.ctrl(qml.BlockEncode, control=self.nqubits, control_values=(1))(self.A, wires=range(self.nqubits))
            qml.BlockEncode(self.A, wires=range(self.nqubits))

            # Controlled Z operator at position j. If j = -1, apply the identity.
            if j > -1:
                # Adjoint of the unitary U_b associated to the problem vector |b>.
                qml.adjoint(U_b2)(self.b)

                qml.CZ(wires=[self.nqubits, j])
                if k == 1:
                    qml.CZ(wires=[self.nqubits, 0])

                # Unitary U_b associated to the problem vector |b>.
                # U_b2(self.b)
            elif j == -1:
                qml.CZ(wires=[self.nqubits, 0])

            # Controlled application of Adjoint(A_lp).
            # qml.adjoint(self.CA)(idx=lp, matrices=self.mats, qubits=self.wires)
            # 对于Hermitian矩阵，共轭是其本身
            # qml.ctrl(qml.BlockEncode, control=self.nqubits, control_values=(1))(self.Ar.conj().T,
            #                                                                         wires=range(self.nqubits))
            # qml.adjoint(qml.BlockEncode(self.A, wires=range(self.nqubits)))

            # Second Hadamard gate applied to the ancillary qubit.
            qml.Hadamard(wires=self.nqubits)
            # qml.CH(wires=[0,self.nqubits])
            # Expectation value of Z for the ancillary qubit.
            return qml.expval(qml.PauliZ(wires=self.nqubits))

        dev_psi = qml.device("default.qubit", wires=self.nqubits + 1 + self.nancill)

        @qml.qnode(dev_psi, interface='autograd')
        def qcircuit_psi(weights):
            """
            local_hadamard_test
            Variational circuit mapping the ground state |0> to the ansatz state |x>.

            Parameters
            ----------
            weights : np.array
                Trainable parameters for the variational circuit.

            Returns
            -------
            float
                Expectation value of ancillary qubit in Pauli-Z basis.
            """

            total_qubits = self.nqubits + 1 + self.nancill
            # First Hadamard gate applied to the ancillary qubit.
            qml.Hadamard(wires=self.nqubits)

            # For estimating the imaginary part of the coefficient "mu", we must add a "-i"
            # phase gate.
            if part == "Im" or part == "im":
                qml.PhaseShift(-np.pi / 2, wires=self.nqubits)

            # Variational circuit generating a guess for the solution vector |x>
            self.V(weights)

            # Controlled application of the unitary component A_l of the problem matrix A.
            # self.CA(idx=l, matrices=self.mats, qubits=self.wires)
            # qml.ctrl(qml.BlockEncode, control=self.nqubits, control_values=(1))(self.A, wires=range(self.nqubits))
            qml.BlockEncode(self.A, wires=range(self.nqubits))

            # Controlled Z operator at position j. If j = -1, apply the identity.
            if j > -1:
                # Adjoint of the unitary U_b associated to the problem vector |b>.
                qml.adjoint(U_b2)(self.b)

                Zmatrix = np.array([[1.0, 0.0], [0.0, -1.0]])

                [qml.Hadamard(wires=i + 1 + self.nqubits) for i in range(self.nancill)]

                for jl in range(1, self.nqubits):
                    jlb = decimal_to_binary_list(jl, self.nancill)
                    [qml.X(wires=self.nancill - i + self.nqubits) for i, value in enumerate(reversed(jlb)) if
                     value == 0]
                    qml.ControlledQubitUnitary(Zmatrix, wires=[*range(self.nqubits, total_qubits), jl])
                    [qml.X(wires=self.nancill - i + self.nqubits) for i, value in enumerate(reversed(jlb)) if
                     value == 0]

                if k == 1:
                    qml.CZ(wires=[self.nqubits, 0])

                # Unitary U_b associated to the problem vector |b>.
                # U_b2(self.b)
            elif j == -1:
                qml.CZ(wires=[self.nqubits, 0])

            # Controlled application of Adjoint(A_lp).
            # qml.adjoint(self.CA)(idx=lp, matrices=self.mats, qubits=self.wires)
            # qml.adjoint(qml.BlockEncode(self.A, wires=range(self.nqubits)))

            # Second Hadamard gate applied to the ancillary qubit.
            qml.Hadamard(wires=self.nqubits)
            # qml.CH(wires=[0,self.nqubits])
            # Expectation value of Z for the ancillary qubit.
            return qml.expval(qml.PauliZ(wires=self.nqubits))

        if j > -1:
            return qcircuit_psi
        else:
            return qcircuit_mu


    def U_b(self, vec):
        """
        Apply a unitary operation to embed the problem vector |b> into the quantum state.

        This method creates a unitary matrix that rotates the ground state |0> to the problem vector |b>.
        The operation uses amplitude embedding to encode the vector into the quantum state.

        :param vec: A list or array representing the problem vector |b> to be embedded.
                    The length of vec should be 2^n, where n is the number of qubits.

        Example:
        --------
        vec = [0.5, 0.5, 0.5, 0.5]  # Example vector for 2 qubits
        U_b(vec)

        Notes:
        ------
        - This method uses the AmplitudeEmbedding function from the PennyLane library to normalize and embed the vector.
        - Ensure that the length of vec is compatible with the number of qubits (2^n).
        """
        # qml.AmplitudeEmbedding(features=vec, wires=range(self.nqubits), normalize=True)  # O(n^2)

        self.stateprep.prep(vec=vec)

    def V(self, weights):
        """
        Apply a variational circuit to map the ground state |0> to the ansatz state |x>.

        This method uses the provided weights to prepare and apply a variational quantum circuit (VQC),
        transforming the initial ground state |0> into the ansatz state |x>.

        :param weights: A list or array of weights used for the variational circuit.
                        These weights parameterize the quantum gates in the ansatz.

        Example:
        --------
        weights = [0.1, 0.2, 0.3, 0.4]  # Example weights for the variational circuit
        V(weights)

        Notes:
        ------
        - The weights are first prepared and possibly reshaped using the ansatz's prep_weights method.
        - The variational quantum circuit is then applied using the ansatz's vqc method.
        """

        # weights = self.ansatz.prep_weights(weights)

        # apply unitary ansatz
        self.ansatz.vqc(weights=weights, offset=1)

    def cost(self, weights):
        """
        The cost local function.
        Calculate the cost function value for the current set of trainable parameters.

        The cost function measures the proximity between the encoded state A|x> and the target state |b>.
        It tends to zero when A|x> is proportional to |b>.

        :param weights: Trainable parameters for the variational circuit.

        :return: Cost function value (float).

        Example:
        --------
        weights = [0.1, 0.2, 0.3, 0.4]  # Example weights for the variational circuit
        cost_value = cost(weights)

        Notes:
        ------
        - This method calculates the cost function by evaluating the quantum nodes for both the real and imaginary parts.
        - It iterates over the quantum layers and qubits to compute the norm of the encoded state (psi_norm) and the
          expectation value of the problem matrix (mu_sum).
        - The cost function is then calculated as 0.5 - 0.5 * abs(mu_sum) / (nqubits * abs(psi_norm)).
        """
        # Test code:
        # Vt = self.V_test(weights)
        # x = np.zeros(2**self.nqubits)
        # x[0] = 1
        # x2 = Vt@x
        # Ait2 = self.Block_encoding_test(self.Ai)
        # Art2 = self.Block_encoding_test(self.Ar)
        # bt = self.b_test()
        # b2 = bt@x
        mu_sum = 0.0
        psi_norm = 0.0
        # TODO: 因为k=0的时候, psi_real == 1, 是一个固定的值
        psi_real_qnode = self.qlayer(l=0, lp=0, j=-2 + 1, part="Re")
        psi_real = psi_real_qnode(weights)
        # psi_imag_qnode = self.qlayer(l=0, lp=0, j=-2 + 1, part="Im")
        # psi_imag = psi_imag_qnode(weights)  # the sum is zero
        psi_imag = 0.0
        psi_norm += self.Anorm * np.conj(self.Anorm) * (1.0 + psi_real + 1.0j * psi_imag) * 0.5
        for k in range(2):
            mu_real_qnode = self.qlayer(l=0, lp=0, j=1, part="Re", k=k)
            mu_real = mu_real_qnode(weights)
            # mu_imag_qnode = self.qlayer(l=0, lp=0, j=1, part="Im", k=k)
            # mu_imag = mu_imag_qnode(weights)  # the sum is zero
            mu_imag = 0.0
            mu_sum += self.Anorm * np.conj(self.Anorm) * (mu_real + 1.0j * mu_imag) * 0.5 * (2 ** self.nancill)
        # print([mu_sum._value,psi_norm._value])
        # Cost function
        # 若nqubitshalf不为2的nancill次幂，则mu_sum需要额外减去(2**self.nancill-self.nqubitshalf)*psi_norm
        # mu_sum -= (2 ** self.nancill - self.nqubitshalf) * psi_norm
        t = (mu_sum) / ((self.nqubitshalf) * (psi_norm)) - ((2 ** self.nancill - self.nqubitshalf) / self.nqubitshalf)
        try:
            return abs(0.5 - 0.5 * t)
        except TypeError:
            return 0.5 - 0.5 * abs(mu_sum) / (self.nqubitshalf * abs(psi_norm))

    def solve_classic(self):
        return np.linalg.solve(self.A, self.b)

    def solve_quantum(self, weights, nshots=10 ** 7):
        dev_x = qml.device("lightning.qubit", wires=self.nqubitshalf, shots=nshots)

        @qml.qnode(dev_x)
        def prepare_and_sample(weights):
            self.ansatz.vqc(weights=weights, offset=0)
            return qml.sample()

        raw_samples = prepare_and_sample(weights)
        if self.nqubits == 1:
            raw_samples = [[_] for _ in raw_samples]
        samples = []
        for sam in raw_samples:
            samples.append(int("".join(str(bs) for bs in sam), base=2))

        q_probs = np.round(np.bincount(samples, minlength=2 ** self.nqubitshalf) / nshots, 8)
        return np.sqrt(q_probs)

    def show_V(self, weights, ansatz=None):
        dev_x = qml.device("lightning.qubit", wires=self.nqubitshalf)

        @qml.qnode(dev_x)
        def prepare_and_sample(weights):
            if ansatz is not None:
                ansatz.vqc(weights=weights, offset=0)
            else:
                self.ansatz.vqc(weights=weights, offset=0)
            return qml.state()

        return prepare_and_sample(weights)

    def prepare_U_b(self, vec, stateprep=None, nshots=10 ** 7):

        if stateprep is None:
            self.stateprep = AmplitudeEmbedding(wires=range(self.nqubits))
        else:
            self.stateprep = stateprep

        dev_x = qml.device("default.qubit", wires=self.nqubits, shots=nshots)

        @qml.qnode(dev_x)
        def prepare_and_sample(vec):
            self.U_b(vec)
            # qml.adjoint(self.U_b)(vec)
            return qml.sample()

        raw_samples = prepare_and_sample(vec)
        samples = []
        for sam in raw_samples:
            samples.append(int("".join(str(bs) for bs in sam), base=2))

        b_probs = np.round(np.bincount(samples) / nshots, 8)
        print("b: Classical VS Quantum")
        print(np.abs(vec / np.linalg.norm(vec)) ** 2)
        print(b_probs)

    def plot_probs(self, params_opt, nshots=10 ** 7):

        # classical probabilities
        x = self.solve_classic()
        c_probs = np.abs(x / np.linalg.norm(x)) ** 2

        dev_x = qml.device("lightning.qubit", wires=self.nqubitshalf, shots=nshots)

        @qml.qnode(dev_x)
        # @qml.qnode(dev_x, interface="autograd")
        def prepare_and_sample(weights):
            self.ansatz.vqc(weights=weights, offset=0)
            return qml.sample()

        # Adjust the figure size to fit the optimizer names
        fig, axs = plt.subplots(len(params_opt.items()), 2, figsize=(20, 10),
                                constrained_layout=True)

        for i, (label, params) in enumerate(params_opt.items()):

            raw_samples = prepare_and_sample(params)
            if self.nqubits == 1:
                raw_samples = [[_] for _ in raw_samples]
            samples = []
            for sam in raw_samples:
                samples.append(int("".join(str(bs) for bs in sam), base=2))

            # for qubit in range(2 ** nqubits):  # fixes bincount issue
            #     if qubit not in np.unique(samples):
            #         samples.append(qubit)

            q_probs = np.round(np.bincount(samples, minlength=2 ** self.nqubitshalf) / nshots, 8)
            print("{}:".format(label))
            print(q_probs)
            print("Abs Error: {}".format(abs(q_probs - c_probs)))
            print("Rel Error: {}".format(abs(q_probs - c_probs) / c_probs))

            if len(params_opt.items()) > 1:
                axs[i, 0].xaxis.set_major_locator(MaxNLocator(integer=True))
                axs[i, 1].xaxis.set_major_locator(MaxNLocator(integer=True))
                # plot probabilities
                classical_bar = axs[i, 0].bar(np.arange(0, 2 ** self.nqubitshalf), c_probs, color="skyblue")
                quantum_bar = axs[i, 1].bar(np.arange(0, 2 ** self.nqubitshalf), q_probs, color="plum")

                # Add value labels on top of each bar
                for j in range(2 ** self.nqubitshalf):
                    axs[i, 0].annotate(f"{c_probs[j]:.4f}",
                                       (classical_bar[j].get_x() + classical_bar[j].get_width() / 2,
                                        c_probs[j]),
                                       ha='center', va='bottom', fontsize=10)
                    axs[i, 1].annotate(f"{q_probs[j]:.4f}",
                                       (quantum_bar[j].get_x() + quantum_bar[j].get_width() / 2,
                                        q_probs[j]),
                                       ha='center', va='bottom', fontsize=10)

                if i == len(params_opt.items()) - 1:
                    axs[i, 0].set_xlabel("Vector space basis", fontsize=18, fontname='serif')
                    axs[i, 1].set_xlabel("Hilbert space basis", fontsize=18, fontname='serif')

                if i == 0:
                    axs[i, 1].set_title("Quantum probabilities", fontsize=18, fontname='serif')
                    axs[i, 0].set_title("Classical probabilities", fontsize=18, fontname='serif')

                # Add optimizer name next to the right plot
                axs[i, 1].annotate(label, xy=(1.05, 0.5), xycoords='axes fraction', va='center', fontsize=18,
                                   fontname='serif')

                # Remove x axis ticks except for the lowest plot
                if i < len(params_opt.items()) - 1:
                    axs[i, 0].set_xticklabels([])
                    axs[i, 1].set_xticklabels([])
            else:
                axs[0].xaxis.set_major_locator(MaxNLocator(integer=True))
                axs[1].xaxis.set_major_locator(MaxNLocator(integer=True))
                # plot probabilities
                classical_bar = axs[0].bar(np.arange(0, 2 ** self.nqubitshalf), c_probs, color="skyblue")
                quantum_bar = axs[1].bar(np.arange(0, 2 ** self.nqubitshalf), q_probs, color="plum")

                # Add value labels on top of each bar
                for j in range(2 ** self.nqubitshalf):
                    axs[0].annotate(f"{c_probs[j]:.4f}",
                                    (classical_bar[j].get_x() + classical_bar[j].get_width() / 2,
                                     c_probs[j]),
                                    ha='center', va='bottom', fontsize=12)
                    axs[1].annotate(f"{q_probs[j]:.4f}",
                                    (quantum_bar[j].get_x() + quantum_bar[j].get_width() / 2,
                                     q_probs[j]),
                                    ha='center', va='bottom', fontsize=12)

                axs[0].set_xlabel("Vector space basis", fontsize=18, fontname='serif')
                axs[1].set_xlabel("Hilbert space basis", fontsize=18, fontname='serif')
                axs[1].set_title("Quantum probabilities", fontsize=18, fontname='serif')
                axs[0].set_title("Classical probabilities", fontsize=18, fontname='serif')

                # Add optimizer name next to the right plot
                axs[1].annotate(label, xy=(1.05, 0.5), xycoords='axes fraction', va='center', fontsize=18,
                                fontname='serif')

        utils.save_fig("probs3_OneAv6")

    def InnerProduct(self, weights, vec, ansatz=None, nshots=10 ** 7):
        dev_x = qml.device("lightning.qubit", wires=self.nqubitshalf, shots=nshots)
        statepre = AmplitudeEmbedding(wires=range(self.nqubitshalf))

        @qml.qnode(dev_x)
        def prepare_and_sample(weights):
            if ansatz is not None:
                ansatz.vqc(weights=weights, offset=0)
            else:
                self.ansatz.vqc(weights=weights, offset=0)
            qml.adjoint(statepre.prep)(vec)
            return qml.sample()

        raw_samples = prepare_and_sample(weights)
        if self.nqubits == 1:
            raw_samples = [[_] for _ in raw_samples]
        samples = []
        for sam in raw_samples:
            samples.append(int("".join(str(bs) for bs in sam), base=2))

        q_probs = np.round(np.bincount(samples, minlength=2 ** self.nqubitshalf) / nshots, 8)
        return np.sqrt(q_probs[0])

    def InnerProduct_HadamardPart(self, weights, vec, ansatz=None, part=None, nshots=10 ** 7):
        statepre = AmplitudeEmbedding(wires=range(self.nqubitshalf))
        dev_x = qml.device("lightning.qubit", wires=self.nqubitshalf + 1, shots=nshots)

        @qml.qnode(dev_x)
        def prepare_and_sample(weights):
            qml.Hadamard(wires=self.nqubitshalf)
            if part == "Im" or part == "im":
                qml.PhaseShift(-np.pi / 2, wires=self.nqubitshalf)
            if ansatz is not None:
                qml.ctrl(ansatz.vqc, control=self.nqubitshalf, control_values=1)(weights=weights, offset=0)
            else:
                qml.ctrl(self.ansatz.vqc, control=self.nqubitshalf, control_values=1)(weights=weights, offset=0)

            qml.ctrl(qml.adjoint(statepre.prep), control=self.nqubitshalf, control_values=1)(vec)
            qml.Hadamard(wires=self.nqubitshalf)
            return qml.sample(wires=self.nqubitshalf)

        raw_samples = prepare_and_sample(weights)
        # raw_samples = [[_] for _ in raw_samples]
        samples = []
        for sam in raw_samples:
            samples.append(int("".join(str(bs) for bs in sam), base=2))

        q_probs = np.round(np.bincount(samples, minlength=2) / nshots, 8)
        return q_probs[0] - q_probs[1]

    def DistCalc(self, weights, vec, part=None, nshots=10 ** 7):
        """
            computational principle:
            (br+1j*bi)^H * (xr+1j*xi) = br*xr + bi*xi + 1j*(bi*xr - br*xi)
            (xr+1j*xi)^H * (br+1j*bi) = br*xr + bi*xi - 1j*(bi*xr - br*xi)
            (xr+1j*xi)^H * -(br+1j*bi) = -br*xr - bi*xi + 1j*(bi*xr - br*xi)

            let s = b^H * x; then re(s)=br*xr + bi*xi, im(s)=bi*xr - br*xi.
            where:
                2*(br*xr+bi*xi) = (br+1j*bi)^H * (xr+1j*xi) + (xr+1j*xi)^H * (br+1j*bi)
            --> br*xr + bi*xi = [(br+1j*bi); (xr+1j*xi)]^H * [(xr+1j*xi); (br+1j*bi)]/2
                2*(bi*xr-br*xi) = (br+1j*bi)^H * (xr+1j*xi) - (xr+1j*xi)^H * (br+1j*bi)
            --> bi*xr - br*xi = [(br+1j*bi); (xr+1j*xi)]^H * [(xr+1j*xi); -(br+1j*bi)]/2

            let |e> is distance vector, |e> = [1,0,0,0,...]^T.
            Let |R> is result vector, |R> = [r1,r2,r3,...], r1 = re(s) or im(s).
            Let |Q> is select vector, |Q> = [1/sqrt(2),0,0,0....1/sqrt(2),0,0,0...]^T = [|e>, |e>]/sqrt(2)
            Then |1/sqrt(2)-r1/sqrt(2)| = | <Q|[e,R]/sqrt(2)> |.
        """
        nqubits = self.nqubits + 2
        dev_d = qml.device("lightning.qubit", wires=nqubits, shots=nshots)

        vec_d = np.zeros(2 ** nqubits)
        vec_d[0] = 1 / (2 ** 0.5)
        vec_d[2 ** (nqubits - 1)] = 1 / (2 ** 0.5)

        def statepre_V(weights):
            self.ansatz.vqc(weights=weights, offset=2)

        statepre = AmplitudeEmbedding(wires=range(2, self.nqubits + 1))
        statepre_d = AmplitudeEmbedding(wires=range(nqubits))

        def prepare_inner_part(weights, offwire=0):
            ini_wire = offwire

            def vec_adjoint(vec):
                qml.Hadamard(wires=ini_wire)
                qml.PauliX(wires=ini_wire)  # 翻转控制比特
                controlled_b_op = qml.ctrl(statepre.prep, control=ini_wire)
                controlled_b_op(vec)
                qml.PauliX(wires=ini_wire)  # 翻转控制比特
                controlled_V_op = qml.ctrl(statepre_V, control=ini_wire)
                controlled_V_op(weights)

            qml.Hadamard(wires=ini_wire)
            qml.PauliX(wires=ini_wire)  # 翻转控制比特
            controlled_V_op = qml.ctrl(statepre_V, control=ini_wire)
            controlled_V_op(weights)
            qml.PauliX(wires=ini_wire)  # 翻转控制比特
            controlled_b_op = qml.ctrl(statepre.prep, control=ini_wire)
            if part == 'Re' or part == 're':
                controlled_b_op(vec)
            elif part == 'Im' or part == 'im':
                controlled_b_op(-vec)
            qml.adjoint(vec_adjoint)(vec)

        @qml.qnode(dev_d)
        def prepare_distcalc(weights):
            # 准备向量|\varphi>=(|0,a>+|1,b>)/sqrt(2), |b> = [1,0,0,0,...]
            qml.Hadamard(wires=0)
            qml.PauliX(wires=0)  # 翻转控制比特
            controlled_inner = qml.ctrl(prepare_inner_part, control=0)
            controlled_inner(weights, offwire=1)
            qml.PauliX(wires=0)  # 翻转控制比特
            if part == "Im" or part == "im":
                # 如果测量虚部，则|\varphi>=|0,a>-j|1,b>, |b> = [-j,0,0,0,...]
                qml.PhaseShift(np.pi / 2, wires=0)
            qml.adjoint(statepre_d.prep)(vec_d)
            return qml.sample()

        raw_samples = prepare_distcalc(weights)
        if self.nqubits == 1:
            raw_samples = [[_] for _ in raw_samples]
        samples = []
        for sam in raw_samples:
            samples.append(int("".join(str(bs) for bs in sam), base=2))
        q_probs = np.round(np.bincount(samples, minlength=2 ** nqubits) / nshots, 8)

        return np.sqrt(4 * q_probs[0]) - 1

    def DistCalc_state(self, solution, vec, part=None):
        nqubits = self.nqubits + 2
        dev_d = qml.device("lightning.qubit", wires=nqubits)

        vec_d = np.zeros(2 ** nqubits)
        vec_d[0] = 1 / (2 ** 0.5)
        vec_d[2 ** (nqubits - 1)] = 1 / (2 ** 0.5)

        statepre_sol = AmplitudeEmbedding(wires=range(2, self.nqubits + 1))
        statepre = AmplitudeEmbedding(wires=range(2, self.nqubits + 1))
        statepre_d = AmplitudeEmbedding(wires=range(nqubits))

        def prepare_inner_part2(solution, offwire=0):
            ini_wire = offwire

            def vec_adjoint(vec):
                qml.Hadamard(wires=ini_wire)
                qml.PauliX(wires=ini_wire)  # 翻转控制比特
                controlled_b_op = qml.ctrl(statepre.prep, control=ini_wire)
                controlled_b_op(vec)
                qml.PauliX(wires=ini_wire)  # 翻转控制比特
                controlled_V_op = qml.ctrl(statepre_sol.prep, control=ini_wire)
                controlled_V_op(solution)

            qml.Hadamard(wires=ini_wire)
            qml.PauliX(wires=ini_wire)  # 翻转控制比特
            controlled_V_op = qml.ctrl(statepre_sol.prep, control=ini_wire)
            controlled_V_op(solution)
            qml.PauliX(wires=ini_wire)  # 翻转控制比特
            controlled_b_op = qml.ctrl(statepre.prep, control=ini_wire)
            if part == 'Re' or part == 're':
                controlled_b_op(vec)
            elif part == 'Im' or part == 'im':
                controlled_b_op(-vec)
            qml.adjoint(vec_adjoint)(vec)

        @qml.qnode(dev_d)
        def results_show(solution):
            # 准备向量|\varphi>=(|0,a>+|1,b>)/sqrt(2), |b> = [1,0,0,0,...]
            qml.Hadamard(wires=0)
            qml.PauliX(wires=0)  # 翻转控制比特
            controlled_inner = qml.ctrl(prepare_inner_part2, control=0)
            controlled_inner(solution, offwire=1)
            qml.PauliX(wires=0)  # 翻转控制比特
            if part == "Im" or part == "im":
                # 如果测量虚部，则|\varphi>=|0,a>-j|1,b>, |b> = [-j,0,0,0,...]
                qml.PhaseShift(np.pi / 2, wires=0)
            qml.adjoint(statepre_d.prep)(vec_d)
            return qml.state()

        q_prob = results_show(solution)

        dev_d = qml.device("lightning.qubit", wires=nqubits, shots=10 ** 7)

        @qml.qnode(dev_d)
        def results_show2(solution):
            # 准备向量|\varphi>=(|0,a>+|1,b>)/sqrt(2), |b> = [1,0,0,0,...]
            qml.Hadamard(wires=0)
            qml.PauliX(wires=0)  # 翻转控制比特
            controlled_inner = qml.ctrl(prepare_inner_part2, control=0)
            controlled_inner(solution, offwire=1)
            qml.PauliX(wires=0)  # 翻转控制比特
            if part == "Im" or part == "im":
                # 如果测量虚部，则|\varphi>=|0,a>-j|1,b>, |b> = [-j,0,0,0,...]
                qml.PhaseShift(np.pi / 2, wires=0)
            qml.adjoint(statepre_d.prep)(vec_d)
            return qml.sample()

        # 测试代码，试验正确性
        # raw_samples = results_show2(solution)
        # samples = []
        # for sam in raw_samples:
        #     samples.append(int("".join(str(bs) for bs in sam), base=2))
        # q_prob2 = np.round(np.bincount(samples, minlength=2 ** nqubits) / 10**7, 8)

        if part == "Re" or part == "re":
            return (q_prob[0].real - 0.5) * 2
        elif part == "Im" or part == "im":
            return (q_prob[0].imag - 0.5) * 2


if __name__ == "__main__":

    # reproducibility
    # np.random.seed(48)  # 48

    # for i in range(63):
    #     A = scipy.sparse.csc_matrix(sio.mmread(r".\FEM_matrix\A_revalued_512_" + str(i+1) + ".mtx"))
    #     b = scipy.sparse.csc_matrix(sio.mmread(r".\FEM_matrix\b_revalued_512_" + str(i+1) + ".mtx"))
    #
    #     Nqubits = 9
    #     N = 506
    #     A0 = A[506:1012, :506]
    #     Acond = np.linalg.cond(A0 - np.zeros(N))
    #     eigenvalues = scipy.linalg.eigvals(A0 - np.zeros(N))
    #     max_eigenvalue = np.max(np.abs(eigenvalues))
    #     min_eigenvalue = np.min(np.abs(eigenvalues))
    #
    #     lambda_min = min_eigenvalue
    #     lambda_max = max_eigenvalue
    #
    #     lambda_min_vector = (2 / Acond) * np.tile(np.array([1, -1]), int(2 ** (Nqubits - 1) - N / 2))
    #     B = scipy.sparse.diags(lambda_min_vector, 0, format='csc')
    #     O1 = scipy.sparse.coo_matrix((2 ** Nqubits - N, N)).tocsc()  # 与B有相同列数的m行零矩阵
    #     O2 = scipy.sparse.coo_matrix((N, 2 ** Nqubits - N)).tocsc()  # 与A有相同行数的q列零矩阵
    #     # 使用hstack和vstack来创建2x2块矩阵
    #     # # 首先水平拼接A和O2（增加行数）
    #     # row1 = scipy.sparse.hstack((A, O2))
    #     # # 然后垂直拼接O1和B（增加行数）
    #     # row2 = scipy.sparse.hstack((O1, B))
    #     # 最后，水平拼接row1和row2（增加列数）以形成完整的2x2块矩阵
    #     A_her = scipy.sparse.vstack((scipy.sparse.hstack((A0, O2)), scipy.sparse.hstack((O1, B))))
    #     A_her.data = A_her.data.astype(np.complex64)
    #     # 使用scipy.io.mmwrite将稀疏矩阵保存为.mtx文件
    #     filename_A = r".\HHL_matrix\A_revalued_512_" + str(i+1) + ".mtx"
    #     sio.mmwrite(filename_A, A_her)
    #     b_her = b[:512, :]
    #     b_her[506:, 0] = 0
    #     filename_b = r".\HHL_matrix\b_revalued_512_" + str(i+1) + ".mtx"
    #     sio.mmwrite(filename_b, b_her)
    fi_prev = -1
    for fi in [60]:
        A = csc_matrix(sio.mmread(r".\FEM_matrix\A_revalued_512_" + str(fi + 1) + ".mtx"))
        b = csc_matrix(sio.mmread(r".\FEM_matrix\b_revalued_512_" + str(fi + 1) + ".mtx")).toarray().ravel()
        Ar = A.real.toarray()
        Ai = A.imag.toarray()
        b0 = b
        # b0[506:] = 0
        # number of qubits & layers
        nqubits = 10
        nlayers = 86

        maxiter = 1200

        # init
        # ws, vs = np.linalg.eigh(Ar)
        solver = FastSlowVQLS(A=A.toarray(), b=b0)
        # print(solver.solve_classic())
        # Test prepared b
        # solver.prepare_U_b(b3,MottonenStatePrep(wires=range(nqubits)))
        # choose optimizer

        # ansatz_ = StrongEntangling(nqubits=nqubits - 1, nlayers=nlayers)
        if fi_prev == -1:
            optims = [AdamQML(eta=0.0008)]
            ansatz_ = StrongEntangling_load(nqubits=nqubits - 1, nlayers=nlayers,
                                            weights_name=r".\FEM_solution\wopts_Adam_61_Layers86_0.00001478.npy")
        else:
            optims = [AdamQML(eta=0.001)]
            ansatz_ = StrongEntangling_load(nqubits=nqubits - 1, nlayers=nlayers,
                                            weights_name=fr".\FEM_solution\wopts_Adam_{fi_prev + 1}_tmp.npy")

        prep_ = MottonenStatePrep(wires=range(1, nqubits))

        cost_hists = {}

        wopts = {}

        for optim in optims:
            wopt, cost_hist = solver.opt(optimizer=optim,
                                         ansatz=ansatz_,
                                         stateprep=prep_,
                                         epochs=maxiter,
                                         tol=1e-6,
                                         savefile=fr".\FEM_solution\wopts_Adam_{fi+1}_tmp")

            cost_hists[optim.name] = cost_hist

            wopts[optim.name] = wopt
        # save the weight of V
        np.save(fr".\FEM_solution\wopts_Adam_{fi+1}_Layers{nlayers}_{cost_hists[optims[0].name][-1]:.8f}.npy", wopts[optims[0].name].numpy())

        title = "{:s}    qubits = {:d}    layers = {:d}".format(ansatz_.__class__.__name__, nqubits, nlayers)
        utils.plot_costs_name(data=cost_hists, name="FEM_solution" + str(fi + 1), save_png=True, title=title, log=True)

        # solver.plot_probs(wopts)

        fi_prev = fi
