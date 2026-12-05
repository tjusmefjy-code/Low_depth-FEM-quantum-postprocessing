import pennylane as qml
import pennylane.numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import os
from scipy.sparse import find
import scipy.sparse as sp
import networkx as nx
import time


def get_paulis(mat):
    """
      Decompose the input matrix into its Pauli components in O(4^n) time

      Args:
          mat (np.array): Matrix to decompose.

      Returns:
          mats (list): Pauli matrices
          wires(list): wire indices, where the Pauli matrices are applied
          coeffs (list): coefficients corresponding to each Pauli matrix
      """

    # decompose
    pauli_matrix = qml.pauli_decompose(mat, check_hermitian=True, pauli=False)

    # get coefficients and operators
    coeffs = pauli_matrix.coeffs
    ops = pauli_matrix.ops

    # create Pauli word
    pw = qml.pauli.PauliWord({i: pauli for i, pauli in enumerate(ops)})

    # get wires
    qubits = [pw[i].wires for i in range(len(pw))]

    # convert Pauli operator to matrix
    # matrices = [qml.pauli.pauli_word_to_matrix(pw[i]) for i in range(len(pw))]

    return ops, coeffs


def get_paulis_gate(mat):
    """
      Decompose the input matrix into its Pauli components in O(4^n) time

      Args:
          mat (np.array): Matrix to decompose.

      Returns:
          pw (list): Pauli word
          coeffs (list): coefficients corresponding to each Pauli matrix
      """

    # decompose
    pauli_matrix = qml.pauli_decompose(mat, check_hermitian=True, pauli=False)

    # get coefficients and operators
    coeffs = pauli_matrix.coeffs
    ops = pauli_matrix.ops

    # create Pauli word
    pw = qml.pauli.PauliWord({i: pauli for i, pauli in enumerate(ops)})

    # get wires
    # qubits = [pw[i].wires for i in range(len(pw))]
    #
    # # convert Pauli operator to matrix
    # matrices = [qml.pauli.pauli_word_to_matrix(pw[i]) for i in range(len(pw))]

    return pw, coeffs


def get_paulis_sparse(mat):
    """
    Decompose the input sparse matrix into its Pauli components.

    Args:
        mat (scipy.sparse.csr_matrix): Sparse matrix to decompose.

    Returns:
        matrices (list): Pauli matrices
        qubits (list): wire indices, where the Pauli matrices are applied
        coeffs (list): coefficients corresponding to each Pauli matrix
    """
    # Find non-zero elements in the sparse matrix
    row_idx, col_idx, data = find(mat)

    # Create lists to store the Pauli matrices and coefficients
    matrices = []
    qubits = []
    coeffs = []

    # Iterate through non-zero elements
    for r, c, val in zip(row_idx, col_idx, data):
        # Create Pauli matrix from non-zero element
        pauli = qml.utils.expand(qml.utils.pauli_word_to_matrix(qml.Pauli(r, c)), mat.shape[0])

        # Append Pauli matrix and coefficient to lists
        matrices.append(pauli)
        coeffs.append(val)
        # Append qubit index
        qubits.append(r)

    # Return the Pauli matrices, qubits, and coefficients
    return matrices, qubits, coeffs


def construct_matrix(c: list[float], pauli_strings: list[list[str]]) -> np.tensor:
    """
    Construct a matrix given coefficients and Pauli strings.

    Parameters:
    - c (array): Coefficients for each Pauli term.
    - pauli_strings (list): List of tuples representing Pauli strings.

    Returns:
    - np.array: Constructed matrix.
    """

    # Define Pauli matrices
    Id = np.identity(2, dtype='complex128')
    Z = np.array([[1, 0], [0, -1]], dtype='complex128')
    X = np.array([[0, 1], [1, 0]], dtype='complex128')
    Y = np.array([[0, complex(0, -1)], [complex(0, 1), 0]])

    # Construct the matrix using vectorized operations
    matrix = 0
    for id in range(len(pauli_strings)):
        pauli_term = 0
        coeff = c[id]
        for gate_index, Pauligate in enumerate(pauli_strings[id]):
            gate = Pauligate.basis
            if gate_index == 0:
                if gate == None:  # "I"
                    pauli_term = Id
                elif gate == "X":
                    pauli_term = X
                elif gate == "Y":
                    pauli_term = Y
                elif gate == "Z":
                    pauli_term = Z
            else:
                if gate == None:  # "I"
                    pauli_term = np.kron(pauli_term, Id)
                elif gate == "X":
                    pauli_term = np.kron(pauli_term, X)
                elif gate == "Y":
                    pauli_term = np.kron(pauli_term, Y)
                elif gate == "Z":
                    pauli_term = np.kron(pauli_term, Z)
        matrix += coeff * pauli_term

    return matrix


def get_random_ls(nqubits, easy_example=False):
    if easy_example:
        A_ = np.eye(2 ** nqubits)
        A_[0, 0] = 2.0
        b_ = np.ones(2 ** nqubits)
        return A_, b_

    M = np.random.rand(2 ** nqubits, 2 ** nqubits)
    A_ = M @ M.T
    # vector
    b_ = np.random.rand(2 ** nqubits)
    b_ = b_ / np.linalg.norm(b_)

    return A_, b_


def plot_costs(data, save_png=False, title=None, log=False):
    # plot curves
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    for label, cost in data.items():
        ax.plot(cost, linewidth=2.0, label=label)
    if log:  # logarithmic
        ax.set_yscale('log', base=10)
    ax.set_xlabel("Iteration", fontsize=18, labelpad=15, fontname='serif')
    ax.set_ylabel("Cost Function", fontsize=18, labelpad=15, fontname='serif')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(direction="in", labelsize=12, length=10, width=0.8, colors='k')
    ax.spines['top'].set_linewidth(2.0)
    ax.spines['bottom'].set_linewidth(2.0)
    ax.spines['left'].set_linewidth(2.0)
    ax.spines['right'].set_linewidth(2.0)
    ax.legend()
    legend = ax.legend(frameon=True, fontsize=12)
    legend.get_frame().set_edgecolor('black')
    legend.get_frame().set_linewidth(1.2)
    if title is not None:
        ax.set_title(title, fontsize=18, fontname='serif')

    if save_png:
        save_fig("curves")


def plot_costs_name(data, name, save_png=False, title=None, log=False):
    # plot curves
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    for label, cost in data.items():
        ax.plot(cost, linewidth=2.0, label=label)
    if log:  # logarithmic
        ax.set_yscale('log', base=10)
    ax.set_xlabel("Iteration", fontsize=18, labelpad=15, fontname='serif')
    ax.set_ylabel("Cost Function", fontsize=18, labelpad=15, fontname='serif')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.tick_params(direction="in", labelsize=12, length=10, width=0.8, colors='k')
    ax.spines['top'].set_linewidth(2.0)
    ax.spines['bottom'].set_linewidth(2.0)
    ax.spines['left'].set_linewidth(2.0)
    ax.spines['right'].set_linewidth(2.0)
    ax.legend()
    legend = ax.legend(frameon=True, fontsize=12)
    legend.get_frame().set_edgecolor('black')
    legend.get_frame().set_linewidth(1.2)
    if title is not None:
        ax.set_title(title, fontsize=18, fontname='serif')

    if save_png:
        save_fig(name)


def save_fig(name):
    output_dir = '../../output/'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    plt.savefig(os.path.join(output_dir, name + ".png"))


def combine_lists(cost_history):
    # make one single list
    cost_history = [item for sublist in cost_history for item in
                    (sublist if isinstance(sublist, list) else [sublist])]

    return cost_history


def decompose_matrix_via_edge_coloring(A):
    """
    [最终修正版] 针对 FEM 复对称矩阵的分解。

    策略:
    1. 提取矩阵的非零结构（基于模值）。
    2. 对结构进行对称边着色。
    3. 生成复数 1-sparse 矩阵列表。

    注意：这里返回的 M_k 仍然是复对称的，不一定是厄米的。
    厄米化处理将在 perform_double_unitary_splitting 中通过实虚分离完成。
    """
    rows, cols = A.shape
    assert rows == cols, "矩阵必须是方阵"

    # 转换为 CSR 格式方便操作
    A = sp.csr_matrix(A)

    # --- 1. 分离对角线 ---
    diag_data = A.diagonal()
    raw_components = []

    # 只要对角线有非零值，就提取出来
    if np.any(np.abs(diag_data) > 1e-15):
        M_diag = sp.diags(diag_data, 0, shape=(rows, cols), format='coo')
        raw_components.append(M_diag)
        print(f"Step 1: 提取对角线矩阵 (非零元 {M_diag.nnz})")

    # --- 2. 提取上三角结构 ---
    # 我们基于 abs(A) 来构建图，这样能覆盖实部或虚部任意一个非零的情况
    A_upper = sp.triu(A, k=1, format='coo')

    G = nx.Graph()
    threshold = 1e-15

    # 存储复数数值: key=(min, max) -> val
    # 因为 A 是对称的，我们要么存上三角，要么存下三角，恢复时对称赋值
    edge_map = {}

    print("Step 2: 构建连接图 (基于复对称结构)...")
    for r, c, v in zip(A_upper.row, A_upper.col, A_upper.data):
        if abs(v) > threshold:
            G.add_edge(r, c)
            edge_map[(r, c)] = v

    # --- 3. 图着色 ---
    if G.number_of_edges() > 0:
        print(f"Step 3: 执行边着色 (Nodes={G.number_of_nodes()}, Edges={G.number_of_edges()})...")
        try:
            edge_colors = nx.coloring.greedy_edge_coloring(G, strategy='largest_first')
        except AttributeError:
            L = nx.line_graph(G)
            edge_colors = nx.coloring.greedy_color(L, strategy='largest_first')

        num_colors = max(edge_colors.values()) + 1
        print(f"  - 着色完成: 使用了 {num_colors} 种颜色")

        # --- 4. 重组为复对称 1-sparse 矩阵 ---
        comp_data = [{'r': [], 'c': [], 'd': []} for _ in range(num_colors)]

        for (u, v), color in edge_colors.items():
            r, c = (u, v) if u < v else (v, u)
            val = edge_map.get((r, c), 0)

            # 添加上三角 (r, c)
            comp_data[color]['r'].append(r)
            comp_data[color]['c'].append(c)
            comp_data[color]['d'].append(val)

            # 添加下三角 (c, r) -> 值为 val (因为是复对称 Aij = Aji，不是厄米 Aij = conj(Aji))
            comp_data[color]['r'].append(c)
            comp_data[color]['c'].append(r)
            comp_data[color]['d'].append(val)

        for k in range(num_colors):
            d = comp_data[k]
            if d['d']:
                M = sp.coo_matrix((d['d'], (d['r'], d['c'])), shape=(rows, cols))
                raw_components.append(M)

    # --- 5. 初步归一化 ---
    sub_unitary_terms = []
    for M in raw_components:
        if M.nnz > 0:
            max_val = np.max(np.abs(M.data))
        else:
            max_val = 0.0

        if max_val > 0:
            # 提取模值作为系数
            coeff = max_val
            U_norm = M / max_val
            sub_unitary_terms.append((coeff, U_norm))

    print(f"分解中间态: {len(sub_unitary_terms)} 个复对称项 (待实虚分离)")
    return sub_unitary_terms

def perform_double_unitary_splitting(sub_unitary_terms):
    """
    [最终修正版] 双酉分解。
    处理策略: 将复对称矩阵 M 分解为 实部(Re) + i*虚部(Im)。
    这两部分都是 实对称矩阵 (Real Symmetric)，必然是 厄米矩阵 (Hermitian)。
    然后对实部和虚部分别应用 DUS。
    """
    print("Step 4: 执行实虚分离双酉分解 (Complex Symmetric -> Real Symmetric -> Unitary)...")
    unitary_terms = []

    def _split_hermitian_1sparse(M_herm, base_coeff):
        """内部辅助函数: 对厄米(实对称)矩阵进行 DUS"""
        # 1. 再次检查归一化
        if M_herm.nnz > 0:
            max_abs = np.max(np.abs(M_herm.data))
        else:
            return []  # 空矩阵

        M_use = M_herm
        coeff_use = base_coeff

        if max_abs > 1.0 + 1e-14:
            M_use = M_herm / max_abs
            coeff_use = base_coeff * max_abs
        elif max_abs < 1e-15:
            return []

        # 2. 计算 D = sqrt(I - M^2)
        rows, cols = M_use.shape
        diag_val = np.ones(rows, dtype=np.float64)

        M_coo = M_use.tocoo()
        for r, d in zip(M_coo.row, M_coo.data):
            # 对于实对称矩阵，d 是实数，d^2 = |d|^2
            val_sq = d.real ** 2
            if val_sq > 1.0: val_sq = 1.0
            diag_val[r] -= val_sq

        diag_val[diag_val < 0] = 0.0
        D = sp.diags(np.sqrt(diag_val), 0, shape=(rows, cols), format='csr')

        # 3. 构造酉矩阵 U = M + iD
        U1 = M_use.astype(np.complex128) + 1j * D
        U2 = M_use.astype(np.complex128) - 1j * D

        c = coeff_use / 2.0
        return [(c, U1), (c, U2)]

    # --- 主循环 ---
    for i, (coeff, M) in enumerate(sub_unitary_terms):
        # M 是复对称矩阵 (Complex Symmetric)
        # M = M_re + 1j * M_im
        # M_re 和 M_im 都是实对称矩阵 (Real Symmetric)，因此也是厄米的

        # 提取实部
        M_re = M.real
        # 提取虚部
        M_im = M.imag

        # 处理实部
        if M_re.nnz > 0:
            terms_re = _split_hermitian_1sparse(M_re, coeff)
            unitary_terms.extend(terms_re)

        # 处理虚部
        if M_im.nnz > 0:
            # 注意: 原始项是 i * M_im * coeff
            # 所以传入系数是 coeff * 1j
            # 但我们的函数接收 scalar coefficient，我们在外部处理 i
            # 或者更简单: 把 1j 乘在系数里
            terms_im = _split_hermitian_1sparse(M_im, coeff)
            # 给虚部产生的酉矩阵系数乘上 1j
            unitary_terms.extend([(c * 1j, U) for c, U in terms_im])

    print(f"  - 分解完成: 最终生成 {len(unitary_terms)} 个严格酉矩阵")
    return unitary_terms

def verify_lcu_decomposition(A, lcu_terms, check_unitary=False):
    """
    验证 LCU 分解的正确性。
    check_unitary: 是否检查每一项确实是酉矩阵
    """
    print("\n=== 开始验证分解结果 ===")

    # 1. 累加重构
    A_rec = sp.csr_matrix(A.shape, dtype=complex)  # 必须是 complex，因为双酉分解引入了 i

    all_unitary = True

    for i, (coeff, U_k) in enumerate(lcu_terms):
        A_rec += coeff * U_k

        if check_unitary:
            # 抽样检查酉性 U'U = I
            # 考虑到效率，只检查前两项或随机项
            if i < 10:
                I_check = U_k.getH() @ U_k
                err = sp.linalg.norm(I_check - sp.eye(U_k.shape[0]))
                if err > 1e-10:
                    print(f"警告: 第 {i} 项矩阵可能不是酉矩阵 (误差 {err:.2e})")
                    all_unitary = False

    if check_unitary and all_unitary:
        print("✅ 酉性检查通过 (Sampled checks passed).")

    # 2. 计算误差
    diff = A - A_rec
    abs_error = sp.linalg.norm(diff)
    orig_norm = sp.linalg.norm(A)

    rel_error = abs_error / orig_norm if orig_norm > 1e-15 else abs_error

    print(f"原始矩阵范数: {orig_norm:.6e}")
    print(f"重构相对误差: {rel_error:.6e}")

    if rel_error < 1e-13:
        print("✅ 验证成功：分解数值正确。")
        return True
    else:
        print("❌ 验证失败：误差过大。")
        return False

# ------ 调用方式 ------
# AU_t = decompose_matrix_via_edge_coloring(A)
# AU = perform_double_unitary_splitting(AU_t)
# verify_lcu_decomposition(A, AU, check_unitary=True)


# =========================================================
#  Pauli 基分解（VQE 用）
# =========================================================

def pauli_decompose_matrix(M):
    """
    将实对称矩阵分解为 Pauli 基的线性组合。

    利用 qml.pauli_decompose:
        M = Σ_k c_k P_k

    对于实对称矩阵，分解结果中只有 I 和 Z 分量（Y 分量为零）。

    参数
    ----
    M : np.ndarray (N x N) — 实对称矩阵

    返回
    ----
    coeffs : list[float] — Pauli 系数
    ops : list[qml.operation.Operator] — Pauli 算符列表
    hamiltonian : qml.Hamiltonian — 可直接用于 qml.expval 的 Hamiltonian
    """
    pauli_op = qml.pauli_decompose(M, check_hermitian=True, pauli=False)
    coeffs = list(pauli_op.coeffs)
    ops = list(pauli_op.ops)

    hamiltonian = qml.Hamiltonian(coeffs, ops)

    # 过滤零系数项
    nonzero = [(c, op) for c, op in zip(coeffs, ops) if abs(c) > 1e-15]
    if nonzero:
        coeffs_filtered, ops_filtered = zip(*nonzero)
        coeffs_filtered = list(coeffs_filtered)
        ops_filtered = list(ops_filtered)
        hamiltonian = qml.Hamiltonian(coeffs_filtered, ops_filtered)
    else:
        coeffs_filtered = [0.0]
        ops_filtered = [qml.Identity(0)]

    return coeffs_filtered, ops_filtered, hamiltonian


# =========================================================
#  Sigma 基分解（VQE 用）
# =========================================================

# 单 qubit Sigma 基矩阵：
#   σ₊ = |0><1|,  σ₋ = |1><0|
#   P₀ = |0><0|,     P₁ = |1><1|
#
# 直接 Sigma 分解原理（实对称矩阵）：
#   M = Σ_{i,j} M[i,j] |i><j|
#   利用对称性：M = Σ_i M[i,i] |i><i|  +  Σ_{i<j} M[i,j] (|i><j| + |j><i|)
#
#   对角项 |i><i> = P₀/P₁ 的张量积
#   非对角项 |i><j|+|j><i| = 含 σ₊/σ₋ 的 Hermitian 张量积
#
# 与 Pauli 分解的区别：
#   Pauli 基 {I,X,Y,Z}^{⊗n} 会将多个 |i><j| 打包到同一项
#   Sigma 基 |i><j| 直接对应矩阵元素，完美保留稀疏结构

_SIGMA_MATRICES = {
    'P0': np.array([[1, 0], [0, 0]], dtype=np.float64),   # |0><0|
    'P1': np.array([[0, 0], [0, 1]], dtype=np.float64),   # |1><1|
    'Sp': np.array([[0, 1], [0, 0]], dtype=np.float64),   # σ₊ = |0><1|
    'Sm': np.array([[0, 0], [1, 0]], dtype=np.float64),   # σ₋ = |1><0|
}


def _sigma_string_to_matrix(sigma_str, nqubits):
    """
    将 Sigma 字符串转换为完整的矩阵。

    参数
    ----
    sigma_str : str — 形如 "P0-Sm-Sp"
    nqubits : int — 总量子比特数

    返回
    ----
    mat : np.ndarray (2^nqubits × 2^nqubits)
    """
    parts = sigma_str.split('-')
    assert len(parts) == nqubits, \
        f"Sigma 字符串 {sigma_str} 长度 {len(parts)} != nqubits {nqubits}"

    mat = np.array([[1.0]])
    for part in parts:
        mat = np.kron(mat, _SIGMA_MATRICES[part])
    return mat


def _index_to_sigma_string(i, j, nqubits):
    """
    将矩阵索引 (i, j) 转换为 Sigma 字符串。

    对于 qubit k：
      i_k = 0, j_k = 0 → P₀
      i_k = 1, j_k = 1 → P₁
      i_k = 0, j_k = 1 → σ₊ (Sp)
      i_k = 1, j_k = 0 → σ₋ (Sm)
    """
    parts = []
    for q in range(nqubits):
        bi = (i >> (nqubits - 1 - q)) & 1
        bj = (j >> (nqubits - 1 - q)) & 1
        if bi == 0 and bj == 0:
            parts.append('P0')
        elif bi == 1 and bj == 1:
            parts.append('P1')
        elif bi == 0 and bj == 1:
            parts.append('Sp')
        else:  # bi == 1, bj == 0
            parts.append('Sm')
    return '-'.join(parts)


def sigma_decompose_matrix(M, threshold=1e-15, return_matrices=True):
    """
    直接 Sigma 基分解（不经过 Pauli 分解）。

    将实对称矩阵 M 直接分解为 {P₀, P₁, σ₊, σ₋}^{⊗n} 的线性组合。

    原理：
      M = Σ_i M[i,i] |i><i|  +  Σ_{i<j} M[i,j] (|i><j| + |j><i|)

      对角项 |i><i| 是纯 P₀/P₁ 的张量积。
      非对角项 |i><j| + |j><i| 是 Hermitian 的非对角算符（含 σ₊/σ₋）。

    参数
    ----
    M : np.ndarray (N x N) — 实对称矩阵
    threshold : float — 系数阈值
    return_matrices : bool — 是否构造完整矩阵（大矩阵设为 False 节省内存）

    返回
    ----
    sigma_coeffs : list[float]
    sigma_strings : list[str]
    sigma_matrices : list[np.ndarray] 或 None
    n_diag : int — 对角项数
    n_offdiag : int — 非对角项数
    n_total : int — 总项数
    """
    N = M.shape[0]
    nqubits = int(np.ceil(np.log2(max(N, 2))))
    dim = 2 ** nqubits

    # 补零（如果维度不是 2 的幂）
    if N < dim:
        M_work = np.zeros((dim, dim), dtype=np.float64)
        M_work[:N, :N] = M
    else:
        M_work = np.asarray(M, dtype=np.float64)

    coeffs = []
    strings = []
    matrices = [] if return_matrices else None
    n_diag = 0
    n_offdiag = 0

    # 对角项: M[i,i] → |i><i|
    diag_vals = np.diag(M_work)
    diag_mask = np.abs(diag_vals) > threshold
    diag_indices = np.where(diag_mask)[0]

    for i in diag_indices:
        c = float(diag_vals[i])
        s = _index_to_sigma_string(i, i, nqubits)
        coeffs.append(c)
        strings.append(s)
        if return_matrices:
            mat = np.zeros((dim, dim), dtype=np.float64)
            mat[i, i] = 1.0
            matrices.append(mat)
        n_diag += 1

    # 非对角项: M[i,j](|i><j| + |j><i|)
    rows, cols = np.where(np.triu(np.abs(M_work) > threshold, k=1))

    for idx in range(len(rows)):
        i, j = int(rows[idx]), int(cols[idx])
        c = float(M_work[i, j])
        s = _index_to_sigma_string(i, j, nqubits)
        coeffs.append(c)
        strings.append(s)
        if return_matrices:
            mat = np.zeros((dim, dim), dtype=np.float64)
            mat[i, j] = 1.0
            mat[j, i] = 1.0
            matrices.append(mat)
        n_offdiag += 1

    return coeffs, strings, matrices, n_diag, n_offdiag, n_diag + n_offdiag


def verify_sigma_decomposition(M, threshold=1e-15):
    """验证直接 Sigma 分解的正确性（重构矩阵并与原矩阵比较）"""
    coeffs, strings, matrices, n_d, n_o, n_t = \
        sigma_decompose_matrix(M, threshold=threshold, return_matrices=True)

    N = M.shape[0]
    M_recon = np.zeros_like(M)

    for c, mat in zip(coeffs, matrices):
        M_recon += c * mat[:N, :N]

    rel_err = np.linalg.norm(M_recon - M) / (np.linalg.norm(M) + 1e-30)
    print(f"[Sigma 验证] 对角项={n_d}, 非对角项={n_o}, 总项={n_t}, "
          f"重构误差={rel_err:.2e}")
    return rel_err < 1e-10


def compare_decompositions(M, threshold=1e-15):
    """
    比较 Pauli 分解和 Sigma 分解的项数。

    参数
    ----
    M : np.ndarray (N x N) — 实对称矩阵

    返回
    ----
    result : dict — 包含两种分解的统计信息
    """
    N = M.shape[0]

    # Pauli 分解
    pauli_coeffs, _, _ = pauli_decompose_matrix(M)
    n_pauli = len(pauli_coeffs)

    # Sigma 分解
    _, _, _, n_diag, n_offdiag, n_sigma = \
        sigma_decompose_matrix(M, threshold=threshold, return_matrices=False)

    # 矩阵非零元素
    nnz_total = np.count_nonzero(np.abs(M) > threshold)
    nnz_diag = np.count_nonzero(np.abs(np.diag(M)) > threshold)
    nnz_offdiag = nnz_total - nnz_diag

    print(f"\n{'=' * 60}")
    print(f"[分解比较] 矩阵维度: {N} x {N}")
    print(f"  非零元素: 总计={nnz_total}, 对角={nnz_diag}, 非对角={nnz_offdiag}")
    print(f"{'-' * 60}")
    print(f"  Pauli 分解:    {n_pauli:>8d} 项 (I/Z/X/Y 张量积)")
    print(f"  Sigma 分解:    {n_sigma:>8d} 项 (对角={n_diag}, 非对角={n_offdiag})")
    if n_pauli > 0 and n_sigma > 0:
        ratio = n_sigma / n_pauli
        if ratio < 1:
            print(f"  Sigma/Pauli 比: {ratio:.2f}x (Sigma 更少!)")
        else:
            print(f"  Sigma/Pauli 比: {ratio:.2f}x")
    print(f"{'=' * 60}")

    return {
        'matrix_size': N,
        'nnz_total': nnz_total,
        'nnz_diag': nnz_diag,
        'nnz_offdiag': nnz_offdiag,
        'n_pauli': n_pauli,
        'n_sigma': n_sigma,
        'n_sigma_diag': n_diag,
        'n_sigma_offdiag': n_offdiag,
    }


# =========================================================
#  Block-structure-aware decomposition (VQE generalized eigenvalue)
# =========================================================
#
#  背景: FEM 广义本征值问题 A x = λ B x 中，A 与 B 具有共享块结构:
#
#    A = [[Btt,      Btz],          B = [[Btt + Atn/θ², Btz],
#         [Bzt,      Bzz]]               [Bzt,         Bzz]]
#
#  其中 Bzt = Btz^T, θ²_med 为标量, Atn 为修正矩阵。
#
#  核心关系: A = B - Δ,  Δ = [[Atn/θ², 0], [0, 0]]
#
#  三层优化:
#    1. 测量共享:  ⟨A⟩ = ⟨B⟩ - ⟨Δ⟩,  避免分解 A
#    2. Δ 的稀疏性: Δ 只有左上块非零, 项数远小于 A
#    3. P0+P1→I 合并: 对角项中相似系数可合并, 减少测量轮次


def build_delta_matrix(Atn, theta2_med, total_size):
    """
    构造差分矩阵 Δ = B - A = [[Atn/θ², 0], [0, 0]]

    参数
    ----
    Atn : np.ndarray (n_t × n_t) — 修正矩阵
    theta2_med : float — 缩放因子 θ²_med
    total_size : int — 完整矩阵维度 N

    返回
    ----
    Delta : np.ndarray (N × N) — 差分矩阵
    """
    n_t = Atn.shape[0]
    assert n_t <= total_size, f"Atn 维度 {n_t} 超过 total_size {total_size}"
    Delta = np.zeros((total_size, total_size), dtype=np.float64)
    Delta[:n_t, :n_t] = np.array(Atn, dtype=np.float64) / theta2_med
    return Delta


def sigma_merge_diagonal_terms(sigma_coeffs, sigma_strings, nqubits,
                                merge_threshold=0.1, verbose=False):
    """
    Sigma 对角项 P0/P1 合并优化。

    原理: 两个对角项如果在某个 qubit 位置上一个为 P0 另一个为 P1,
    其余位置完全相同, 则可以合并:
      c₁ (..⊗P0⊗..) + c₂ (..⊗P1⊗..)
        = (c₁+c₂)/2 (..⊗I⊗..) + (c₁-c₂)/2 (..⊗Z⊗..)

    当 |c₁ - c₂| / (|c₁| + |c₂|) < merge_threshold 时,
    Z 项系数很小可以丢弃, 2 项变 1 项。

    注意: 合并后项从纯 Sigma 基变为混合基 (含 I, Z), 
    测量方式从计算基投影变为 Z 基测量 (更高效)。

    参数
    ----
    sigma_coeffs : list[float]
    sigma_strings : list[str] — 形如 "P0-Sp-P1"
    nqubits : int
    merge_threshold : float — 相对差异阈值, 越小合并越多但误差越大
    verbose : bool

    返回
    ----
    merged_coeffs : list[float]
    merged_strings : list[str] — "P0-Sp-I", "P0-Sp-Z" 等 (I/Z 替代 P0/P1)
    stats : dict
    """
    # 分离对角项和非对角项 (非对角项不参与合并)
    diag_items = []   # (coeff, string, parts)
    offdiag_items = []  # (coeff, string, parts)

    for c, s in zip(sigma_coeffs, sigma_strings):
        parts = s.split('-')
        is_diag = all(p in ('P0', 'P1') for p in parts)
        if is_diag:
            diag_items.append((c, s, parts))
        else:
            offdiag_items.append((c, s, parts))

    n_diag_orig = len(diag_items)

    # 建立合并图: 找到仅在单个 qubit 位置不同的对角项对
    # key = (qubit_pos, 去掉该位后的 parts tuple)
    merge_groups = {}
    for c, s, parts in diag_items:
        for q in range(nqubits):
            # 去掉第 q 个位置, 用剩余 parts 做 key
            remaining = tuple(parts[:q] + parts[q+1:])
            key = (q, remaining)
            if key not in merge_groups:
                merge_groups[key] = []
            merge_groups[key].append((c, s, parts, q))

    merged_diag = []  # 合并后的对角项
    merged_count = 0
    dropped_z = 0
    processed = set()

    for key, group in merge_groups.items():
        q = key[0]
        remaining_parts = list(key[1])

        # 找 P0 和 P1 配对
        p0_items = [(c, s, parts) for c, s, parts, _ in group if parts[q] == 'P0']
        p1_items = [(c, s, parts) for c, s, parts, _ in group if parts[q] == 'P1']

        for (c1, s1, parts1) in p0_items:
            if s1 in processed:
                continue
            processed.add(s1)

            if p1_items:
                # 找最接近的 P1 配对
                best_j = None
                best_diff = float('inf')
                for j, (c2, s2, parts2) in enumerate(p1_items):
                    if s2 in processed:
                        continue
                    diff = abs(c1 - c2) / (abs(c1) + abs(c2) + 1e-30)
                    if diff < best_diff:
                        best_diff = diff
                        best_j = j

                if best_j is not None and best_diff < merge_threshold:
                    c2, s2, parts2 = p1_items[best_j]
                    processed.add(s2)

                    # 合并: (c1+c2)/2 * I + (c1-c2)/2 * Z
                    c_I = (c1 + c2) / 2.0
                    c_Z = (c1 - c2) / 2.0

                    # I 项
                    new_parts_I = remaining_parts[:q] + ['I'] + remaining_parts[q:]
                    merged_diag.append((c_I, '-'.join(new_parts_I)))

                    # Z 项 (如果系数足够大则保留)
                    if abs(c_Z) > 1e-15 * (abs(c_I) + 1e-30):
                        new_parts_Z = remaining_parts[:q] + ['Z'] + remaining_parts[q:]
                        merged_diag.append((c_Z, '-'.join(new_parts_Z)))
                    else:
                        dropped_z += 1

                    merged_count += 1
                    continue

            # 无法合并, 保留原始 P0/P1
            merged_diag.append((c1, s1))

        # 处理未配对的 P1 项
        for (c2, s2, parts2) in p1_items:
            if s2 in processed:
                continue
            processed.add(s2)
            merged_diag.append((c2, s2))

    # 合并结果: 对角项 (已合并) + 非对角项 (不变)
    all_coeffs = [item[0] for item in merged_diag] + [item[0] for item in offdiag_items]
    all_strings = [item[1] for item in merged_diag] + [item[1] for item in offdiag_items]

    # 过滤零系数
    nonzero = [(c, s) for c, s in zip(all_coeffs, all_strings) if abs(c) > 1e-15]
    if nonzero:
        merged_coeffs, merged_strings = zip(*nonzero)
        merged_coeffs = list(merged_coeffs)
        merged_strings = list(merged_strings)
    else:
        merged_coeffs = []
        merged_strings = []

    stats = {
        'n_diag_orig': n_diag_orig,
        'n_offdiag': len(offdiag_items),
        'n_diag_merged': len(merged_diag),
        'n_pairs_merged': merged_count,
        'n_z_dropped': dropped_z,
        'n_total_orig': n_diag_orig + len(offdiag_items),
        'n_total_merged': len(merged_diag) + len(offdiag_items),
        'reduction_pct': (1.0 - len(merged_diag) / max(n_diag_orig, 1)) * 100,
    }

    if verbose:
        print(f"\n[P0+P1 合并] 对角项: {n_diag_orig} → {len(merged_diag)} "
              f"({stats['reduction_pct']:.1f}% 减少)")
        print(f"  配对合并: {merged_count} 对, Z 项丢弃: {dropped_z}")
        print(f"  总项数: {stats['n_total_orig']} → {stats['n_total_merged']}")

    return merged_coeffs, merged_strings, stats


def shared_block_decompose(A, B, Atn=None, theta2_med=None, n_t=None,
                            method='sigma', threshold=1e-15,
                            merge_threshold=0.1, verbose=True):
    """
    利用 A = B - Δ 块结构进行共享分解。

    当 Atn 和 theta2_med 给定时, 使用共享模式 (A = B - Δ),
    避免单独分解 A。否则退化为分别分解 A 和 B。

    参数
    ----
    A : np.ndarray (N × N) — 实对称矩阵 (或 None, 当提供 Atn 时)
    B : np.ndarray (N × N) — 实对称矩阵
    Atn : np.ndarray (n_t × n_t) or None — 修正矩阵
    theta2_med : float or None — 缩放因子
    n_t : int or None — 左上块行/列数
    method : str — 'sigma' (推荐) 或 'pauli'
    threshold : float — 系数阈值
    merge_threshold : float — P0+P1 合并阈值
    verbose : bool

    返回
    ----
    result : dict — 包含所有分解结果和统计信息
    """
    N = B.shape[0]
    nqubits = int(np.ceil(np.log2(max(N, 2))))
    use_shared = (Atn is not None and theta2_med is not None and n_t is not None)

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"[共享块分解] 矩阵维度: {N}×{N} ({nqubits} qubits)")
        if use_shared:
            print(f"  模式: 共享 (A = B - Δ), n_t={n_t}")
            print(f"  Atn 维度: {Atn.shape}, theta2_med={theta2_med:.6e}")
            nnz_Atn = np.count_nonzero(np.abs(Atn) > threshold)
            print(f"  Atn 非零元素: {nnz_Atn}")
        else:
            print(f"  模式: 独立分解 A 和 B")

    result = {
        'N': N,
        'nqubits': nqubits,
        'method': method,
        'use_shared': use_shared,
    }

    if method == 'sigma':
        return _shared_decompose_sigma(A, B, Atn, theta2_med, n_t,
                                       use_shared, threshold,
                                       merge_threshold, verbose, result)
    elif method == 'pauli':
        return _shared_decompose_pauli(A, B, Atn, theta2_med, n_t,
                                        use_shared, threshold, verbose, result)
    else:
        raise ValueError(f"未知方法: {method}, 可选 'sigma' / 'pauli'")


def _shared_decompose_sigma(A, B, Atn, theta2_med, n_t,
                             use_shared, threshold, merge_threshold,
                             verbose, result):
    """Sigma 基共享分解实现"""

    # ---- 1. 分解 B ----
    if verbose:
        print(f"\n  [1] 分解 B...", end='', flush=True)
    B_coeffs, B_strings, B_matrices, n_dB, n_oB, n_tB = \
        sigma_decompose_matrix(B, threshold=threshold, return_matrices=True)
    if verbose:
        print(f" {n_tB} 项 (对角={n_dB}, 非对角={n_oB})")

    result['B_coeffs'] = B_coeffs
    result['B_strings'] = B_strings
    result['B_matrices'] = B_matrices
    result['n_B'] = n_tB

    if use_shared:
        # ---- 2. 构造并分解 Δ ----
        Delta = build_delta_matrix(Atn, theta2_med, B.shape[0])

        if verbose:
            nnz_D = np.count_nonzero(np.abs(Delta) > threshold)
            print(f"  [2] 分解 Δ (nnz={nnz_D})...", end='', flush=True)
        D_coeffs, D_strings, D_matrices, n_dD, n_oD, n_tD = \
            sigma_decompose_matrix(Delta, threshold=threshold, return_matrices=True)
        if verbose:
            print(f" {n_tD} 项 (对角={n_dD}, 非对角={n_oD})")

        result['Delta'] = Delta
        result['Delta_coeffs'] = D_coeffs
        result['Delta_strings'] = D_strings
        result['Delta_matrices'] = D_matrices
        result['n_Delta'] = n_tD

        # A 的项数 (独立分解, 用于对比)
        if A is not None:
            _, _, _, _, _, n_tA = \
                sigma_decompose_matrix(A, threshold=threshold, return_matrices=False)
            result['n_A_independent'] = n_tA
        else:
            # A = B - Delta, 近似项数
            result['n_A_independent'] = n_tB  # A 和 B 稀疏结构接近

        # ---- 3. P0+P1 合并 (对 Δ 的对角项) ----
        if merge_threshold > 0 and n_dD > 0:
            if verbose:
                print(f"  [3] P0+P1 合并 Δ 对角项 (阈值={merge_threshold})...", end='', flush=True)
            D_merged_coeffs, D_merged_strings, merge_stats = \
                sigma_merge_diagonal_terms(D_coeffs, D_strings, result['nqubits'],
                                           merge_threshold=merge_threshold, verbose=False)
            if verbose:
                print(f" Δ: {n_tD} → {len(D_merged_coeffs)} 项 "
                      f"({merge_stats['reduction_pct']:.1f}% 减少)")

            result['Delta_merged_coeffs'] = D_merged_coeffs
            result['Delta_merged_strings'] = D_merged_strings
            result['Delta_merge_stats'] = merge_stats
            result['n_Delta_merged'] = len(D_merged_coeffs)
        else:
            result['n_Delta_merged'] = n_tD

        # ---- 4. P0+P1 合并 (对 B 的对角项) ----
        if merge_threshold > 0 and n_dB > 0:
            if verbose:
                print(f"  [4] P0+P1 合并 B 对角项...", end='', flush=True)
            B_merged_coeffs, B_merged_strings, merge_stats_B = \
                sigma_merge_diagonal_terms(B_coeffs, B_strings, result['nqubits'],
                                           merge_threshold=merge_threshold, verbose=False)
            if verbose:
                print(f" B: {n_tB} → {len(B_merged_coeffs)} 项 "
                      f"({merge_stats_B['reduction_pct']:.1f}% 减少)")

            result['B_merged_coeffs'] = B_merged_coeffs
            result['B_merged_strings'] = B_merged_strings
            result['B_merge_stats'] = merge_stats_B
            result['n_B_merged'] = len(B_merged_coeffs)
        else:
            result['n_B_merged'] = n_tB

        # ---- 汇总 ----
        n_A_approx = result.get('n_A_independent', n_tB)
        n_before = n_A_approx + n_tB  # 独立分解 A + B
        n_after = n_tB + n_tD  # 共享: B + Δ
        n_after_merge = result['n_B_merged'] + result['n_Delta_merged']  # 加上合并

        result['n_before'] = n_before
        result['n_after'] = n_after
        result['n_after_merge'] = n_after_merge
        result['saving_pct'] = (1.0 - n_after / max(n_before, 1)) * 100
        result['saving_merge_pct'] = (1.0 - n_after_merge / max(n_before, 1)) * 100

        if verbose:
            print(f"\n{'─' * 70}")
            print(f"  [汇总] 测量项数对比:")
            print(f"    独立分解 A+B:  {n_before:>8d} 项")
            print(f"    共享 B+Δ:      {n_after:>8d} 项  (节省 {result['saving_pct']:.1f}%)")
            print(f"    共享+P0P1合并: {n_after_merge:>8d} 项  (节省 {result['saving_merge_pct']:.1f}%)")
            print(f"    其中 Δ:        {n_tD:>8d} 项 → 合并后 {result['n_Delta_merged']} 项")
            print(f"{'=' * 70}")

    else:
        # 独立分解模式
        if A is not None:
            if verbose:
                print(f"  [2] 分解 A...", end='', flush=True)
            A_coeffs, A_strings, A_matrices, n_dA, n_oA, n_tA = \
                sigma_decompose_matrix(A, threshold=threshold, return_matrices=True)
            if verbose:
                print(f" {n_tA} 项 (对角={n_dA}, 非对角={n_oA})")

            result['A_coeffs'] = A_coeffs
            result['A_strings'] = A_strings
            result['A_matrices'] = A_matrices
            result['n_A'] = n_tA

            result['n_before'] = n_tA + n_tB
            result['saving_pct'] = 0.0

    return result


def _shared_decompose_pauli(A, B, Atn, theta2_med, n_t,
                             use_shared, threshold, verbose, result):
    """Pauli 基共享分解实现"""

    # 分解 B
    B_coeffs, B_ops, B_ham = pauli_decompose_matrix(B)
    n_B = len(B_coeffs)
    result['B_pauli_coeffs'] = B_coeffs
    result['B_pauli_ops'] = B_ops
    result['B_hamiltonian'] = B_ham
    result['n_B_pauli'] = n_B

    if use_shared:
        # 分解 Δ
        Delta = build_delta_matrix(Atn, theta2_med, B.shape[0])
        D_coeffs, D_ops, D_ham = pauli_decompose_matrix(Delta)
        n_D = len(D_coeffs)
        result['Delta_pauli_coeffs'] = D_coeffs
        result['Delta_pauli_ops'] = D_ops
        result['Delta_hamiltonian'] = D_ham
        result['n_Delta_pauli'] = n_D

        # A 独立分解 (对比)
        if A is not None:
            A_coeffs, _, _ = pauli_decompose_matrix(A)
            n_A = len(A_coeffs)
            result['n_A_pauli'] = n_A
        else:
            n_A = n_B  # 近似
            result['n_A_pauli'] = n_A

        n_before = n_A + n_B
        n_after = n_B + n_D
        result['n_before'] = n_before
        result['n_after'] = n_after
        result['saving_pct'] = (1.0 - n_after / max(n_before, 1)) * 100

        if verbose:
            print(f"  Pauli 分解: B={n_B}项, Δ={n_D}项")
            print(f"  独立: {n_before}项 → 共享: {n_after}项 (节省 {result['saving_pct']:.1f}%)")
    else:
        if A is not None:
            A_coeffs, A_ops, A_ham = pauli_decompose_matrix(A)
            result['A_pauli_coeffs'] = A_coeffs
            result['A_pauli_ops'] = A_ops
            result['A_hamiltonian'] = A_ham
            result['n_A_pauli'] = len(A_coeffs)
            result['n_before'] = len(A_coeffs) + n_B

    return result


def print_shared_decompose_summary(result):
    """打印共享分解结果摘要"""
    if not result.get('use_shared', False):
        print("[非共享模式] 无测量节省")
        return

    print(f"\n{'━' * 60}")
    print(f"  共享块分解摘要")
    print(f"  矩阵: {result['N']}×{result['N']} ({result['nqubits']} qubits)")
    print(f"  方法: {result['method']}")
    print(f"{'─' * 60}")
    print(f"  B 项数:         {result['n_B']:>8d}")
    print(f"  Δ 项数:         {result['n_Delta']:>8d}")
    if 'n_A_independent' in result:
        print(f"  A (独立分解):   {result['n_A_independent']:>8d}")
    print(f"{'─' * 60}")
    print(f"  独立 A+B:       {result['n_before']:>8d} 项")
    print(f"  共享 B+Δ:       {result['n_after']:>8d} 项  "
          f"(↓{result['saving_pct']:.1f}%)")
    if 'n_after_merge' in result:
        print(f"  共享+P0P1合并:  {result['n_after_merge']:>8d} 项  "
              f"(↓{result['saving_merge_pct']:.1f}%)")
        if 'Delta_merge_stats' in result:
            s = result['Delta_merge_stats']
            print(f"    Δ 合并: {s['n_diag_orig']}→{s['n_diag_merged']} "
                  f"(配对{s['n_pairs_merged']}, 丢弃Z项{s['n_z_dropped']})")
        if 'B_merge_stats' in result:
            s = result['B_merge_stats']
            print(f"    B 合并: {s['n_diag_orig']}→{s['n_diag_merged']} "
                  f"(配对{s['n_pairs_merged']}, 丢弃Z项{s['n_z_dropped']})")
    print(f"{'━' * 60}")
