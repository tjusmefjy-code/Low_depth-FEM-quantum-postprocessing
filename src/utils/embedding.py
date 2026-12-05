import pennylane as qml
import pennylane.numpy as np
import numpy as onp
from abc import ABC, abstractmethod
from dataclasses import dataclass


class StatePrep(ABC):
    def __init__(self, wires):
        self.wires = wires

    @abstractmethod
    def prep(self, vec):
        pass


# Encode a normalized real or complex vector in a quantum state.
class AmplitudeEmbedding(StatePrep):
    def __init__(self, wires):
        super().__init__(wires)

    def prep(self, vec):
        qml.AmplitudeEmbedding(vec, self.wires, normalize=True)


# Exact state preparation through PennyLane's Möttönen implementation.
class MottonenStatePrep(StatePrep):

    def __init__(self, wires):
        super().__init__(wires)

    def prep(self, vec):
        qml.MottonenStatePreparation(vec/np.linalg.norm(vec), self.wires)


@dataclass(frozen=True)
class SparseStatePrepReport:
    """Structural diagnostics for :class:`SparseStatePrep`."""

    original_dimension: int
    support_size: int
    compressed_dimension: int
    active_wires: tuple
    fixed_zero_wires: tuple
    fixed_one_wires: tuple
    affine_offset_wires: tuple
    mapping_cnot_count: int
    discarded_l2_norm: float

    @property
    def active_qubits(self):
        return len(self.active_wires)

    @property
    def compression_ratio(self):
        return self.original_dimension / self.compressed_dimension


@dataclass(frozen=True)
class _SparsePreparationPlan:
    vector: onp.ndarray
    report: SparseStatePrepReport
    mapping_edges: tuple


def _gray_walsh_angles(alpha):
    """Return Gray-ordered Walsh-Hadamard rotation angles.

    This is the classical angle transform for a uniformly controlled rotation
    from Möttönen et al., implemented here without depending on PennyLane's
    private state-preparation helpers.
    """

    transformed = onp.asarray(alpha, dtype=float).copy()
    size = transformed.size
    if size == 0 or size & (size - 1):
        raise ValueError("uniform-rotation angle count must be a power of two")
    step = 1
    while step < size:
        for start in range(0, size, 2 * step):
            left = transformed[start : start + step].copy()
            right = transformed[start + step : start + 2 * step].copy()
            transformed[start : start + step] = left + right
            transformed[start + step : start + 2 * step] = left - right
        step *= 2
    gray_order = onp.asarray([index ^ (index >> 1) for index in range(size)])
    return transformed[gray_order] / size


def _apply_uniform_rotation(gate, alpha, control_wires, target_wire, atol):
    """Queue a Gray-code uniformly controlled RY or RZ rotation."""

    theta = _gray_walsh_angles(alpha)
    if onp.all(onp.abs(theta) <= atol):
        return
    rank = len(control_wires)
    if rank == 0:
        gate(float(theta[0]), wires=target_wire)
        return
    gray = onp.asarray([index ^ (index >> 1) for index in range(2**rank)])
    changed_bits = gray ^ onp.roll(gray, -1)
    control_indices = onp.log2(changed_bits).astype(int)
    for angle, control_index in zip(theta, control_indices):
        if abs(angle) > atol:
            gate(float(angle), wires=target_wire)
        qml.CNOT(wires=[control_wires[int(control_index)], target_wire])


def _magnitude_angles(amplitudes, level):
    block_size = 2**level
    half = block_size // 2
    blocks = onp.asarray(amplitudes).reshape(-1, block_size)
    numerator = onp.sum(onp.abs(blocks[:, half:]) ** 2, axis=1)
    denominator = onp.sum(onp.abs(blocks) ** 2, axis=1)
    ratio = onp.divide(
        numerator,
        denominator,
        out=onp.zeros_like(numerator, dtype=float),
        where=denominator > 0,
    )
    return 2 * onp.arcsin(onp.sqrt(onp.clip(ratio, 0.0, 1.0)))


def _phase_angles(phases, level):
    block_size = 2**level
    half = block_size // 2
    blocks = onp.asarray(phases).reshape(-1, block_size)
    return onp.mean(blocks[:, half:], axis=1) - onp.mean(blocks[:, :half], axis=1)


class SparseStatePrep(StatePrep):
    """Exact low-level amplitude encoding for structured sparse vectors.

    The non-zero indices are detected from each input vector.  Their binary
    labels are reduced over GF(2), allowing supports in a low-dimensional
    affine subspace to be prepared on fewer active qubits even when those
    indices are spread across the original register.  A reversible CNOT/X
    network then maps the compact labels back to the requested basis states.

    The active register is prepared with explicitly generated ``RY``, ``RZ``
    and ``CNOT`` gates.  If the affine rank equals the number of wires, the
    method simply uses the complete register and remains an exact encoder.

    The public construction and call style intentionally matches the existing
    encoders::

        prep = SparseStatePrep(wires=range(1, nqubits))
        prep.prep(vec=b)

    ``vec`` is classical problem data; gradients with respect to its entries
    are not supported.  ``atol`` may remove numerical dust and the discarded
    norm is exposed through :attr:`last_report`.
    """

    def __init__(self, wires, atol=1e-12):
        super().__init__(wires)
        self.wires = tuple(wires)
        if not self.wires:
            raise ValueError("SparseStatePrep requires at least one wire")
        self.atol = float(atol)
        if self.atol < 0:
            raise ValueError("atol must be non-negative")
        self.last_report = None

    @staticmethod
    def _rref_support(support, num_qubits):
        """Return an affine offset and an RREF basis for binary support labels."""

        bit_shifts = onp.arange(num_qubits - 1, -1, -1)
        initial_offset = int(support[0])
        differences = onp.asarray(
            [int(index) ^ initial_offset for index in support], dtype=onp.int64
        )
        matrix = ((differences[:, None] >> bit_shifts) & 1).astype(onp.uint8)

        pivot_columns = []
        pivot_row = 0
        for column in range(num_qubits):
            candidates = onp.flatnonzero(matrix[pivot_row:, column])
            if candidates.size == 0:
                continue
            selected = pivot_row + int(candidates[0])
            matrix[[pivot_row, selected]] = matrix[[selected, pivot_row]]
            for row in range(matrix.shape[0]):
                if row != pivot_row and matrix[row, column]:
                    matrix[row] ^= matrix[pivot_row]
            pivot_columns.append(column)
            pivot_row += 1
            if pivot_row == matrix.shape[0]:
                break

        basis = matrix[:pivot_row]

        # Any representative of the affine coset is valid.  Select the one
        # with the fewest one-bits so the final translation uses fewer X gates.
        offset = initial_offset
        best_weight = offset.bit_count()
        basis_integers = []
        for row in basis:
            basis_index = 0
            for bit in row:
                basis_index = (basis_index << 1) | int(bit)
            basis_integers.append(basis_index)
        span_value = 0
        previous_gray = 0
        for coordinate in range(1, 2 ** len(basis_integers)):
            gray = coordinate ^ (coordinate >> 1)
            changed = gray ^ previous_gray
            basis_position = changed.bit_length() - 1
            span_value ^= basis_integers[basis_position]
            candidate = initial_offset ^ span_value
            candidate_weight = candidate.bit_count()
            if candidate_weight < best_weight:
                offset = candidate
                best_weight = candidate_weight
                if best_weight == 0:
                    break
            previous_gray = gray

        return offset, basis, tuple(pivot_columns)

    def _build_plan(self, vec):
        dimension = 2 ** len(self.wires)
        vector = onp.asarray(qml.math.toarray(vec), dtype=onp.complex128).reshape(-1)
        if vector.size != dimension:
            raise ValueError(
                f"vector has length {vector.size}; expected {dimension} for "
                f"{len(self.wires)} wires"
            )
        if not onp.all(onp.isfinite(vector)):
            raise ValueError("vector contains NaN or infinite amplitudes")
        norm = float(onp.linalg.norm(vector))
        if norm <= onp.finfo(float).eps:
            raise ValueError("cannot prepare a zero-norm vector")
        normalized = vector / norm
        support_mask = onp.abs(normalized) > self.atol
        discarded_norm = float(onp.linalg.norm(normalized[~support_mask]))
        normalized = normalized.copy()
        normalized[~support_mask] = 0.0
        retained_norm = float(onp.linalg.norm(normalized))
        if retained_norm <= onp.finfo(float).eps:
            raise ValueError("atol discarded the entire vector")
        normalized /= retained_norm

        support = onp.flatnonzero(support_mask)
        num_qubits = len(self.wires)
        bit_shifts = onp.arange(num_qubits - 1, -1, -1)
        support_bits = (support[:, None] >> bit_shifts) & 1
        variable = onp.any(support_bits != support_bits[0], axis=0)
        fixed_positions = onp.flatnonzero(~variable)

        offset, basis, active_positions = self._rref_support(support, num_qubits)
        active_positions = onp.asarray(active_positions, dtype=int)
        active_set = set(int(position) for position in active_positions)
        mapping_edges = tuple(
            (self.wires[int(pivot)], self.wires[column])
            for row, pivot in enumerate(active_positions)
            for column in range(num_qubits)
            if column not in active_set and basis[row, column]
        )

        compressed = onp.zeros(2 ** len(active_positions), dtype=onp.complex128)
        for index in support:
            difference = int(index) ^ offset
            active_index = 0
            for position in active_positions:
                active_index = (
                    (active_index << 1)
                    | int((difference >> bit_shifts[position]) & 1)
                )
            compressed[active_index] = normalized[index]

        fixed_values = support_bits[0, fixed_positions]
        active_wires = tuple(self.wires[int(position)] for position in active_positions)
        fixed_zero_wires = tuple(
            self.wires[int(position)]
            for position, value in zip(fixed_positions, fixed_values)
            if value == 0
        )
        fixed_one_wires = tuple(
            self.wires[int(position)]
            for position, value in zip(fixed_positions, fixed_values)
            if value == 1
        )
        affine_offset_wires = tuple(
            self.wires[position]
            for position, shift in enumerate(bit_shifts)
            if (offset >> shift) & 1
        )
        report = SparseStatePrepReport(
            original_dimension=dimension,
            support_size=int(support.size),
            compressed_dimension=int(compressed.size),
            active_wires=active_wires,
            fixed_zero_wires=fixed_zero_wires,
            fixed_one_wires=fixed_one_wires,
            affine_offset_wires=affine_offset_wires,
            mapping_cnot_count=len(mapping_edges),
            discarded_l2_norm=discarded_norm,
        )
        return _SparsePreparationPlan(compressed, report, mapping_edges)

    def analyze(self, vec):
        """Return the detected active/fixed-wire structure without queuing gates."""

        return self._build_plan(vec).report

    def _prepare_active_register(self, vector, wires):
        num_qubits = len(wires)
        if num_qubits == 0:
            phase = float(onp.angle(vector[0]))
            if abs(phase) > self.atol:
                qml.GlobalPhase(-phase, wires=self.wires)
            return

        amplitudes = onp.abs(vector)
        phases = onp.angle(vector)
        reversed_wires = tuple(reversed(wires))
        for level in range(num_qubits, 0, -1):
            alpha_y = _magnitude_angles(amplitudes, level)
            _apply_uniform_rotation(
                qml.RY,
                alpha_y,
                reversed_wires[level:],
                reversed_wires[level - 1],
                self.atol,
            )

        if not onp.allclose(phases, 0.0, atol=self.atol, rtol=0.0):
            for level in range(num_qubits, 0, -1):
                alpha_z = _phase_angles(phases, level)
                _apply_uniform_rotation(
                    qml.RZ,
                    alpha_z,
                    reversed_wires[level:],
                    reversed_wires[level - 1],
                    self.atol,
                )
            global_phase = float(-onp.mean(phases))
            if abs(global_phase) > self.atol:
                qml.GlobalPhase(global_phase, wires=wires)

    def prep(self, vec):
        plan = self._build_plan(vec)
        self.last_report = plan.report
        self._prepare_active_register(plan.vector, plan.report.active_wires)
        for control_wire, target_wire in plan.mapping_edges:
            qml.CNOT(wires=[control_wire, target_wire])
        for wire in plan.report.affine_offset_wires:
            qml.PauliX(wires=wire)


class SparseAmplitudeEmbedding(SparseStatePrep):
    """Descriptive alias with the same ``prep(vec=...)`` compatibility API."""


if __name__ == "__main__":

    nqubits = 2
    qubits = range(2)
    b = np.ones(2**nqubits)
    # emb = AmplitudeEmbedding(wires=qubits)
    emb = MottonenStatePrep(wires=qubits)

    dev = qml.device("default.qubit", wires=nqubits)

    @qml.qnode(dev)
    def qcirc(vec):
        emb.prep(vec)
        return qml.state()

    print(qcirc(b))
