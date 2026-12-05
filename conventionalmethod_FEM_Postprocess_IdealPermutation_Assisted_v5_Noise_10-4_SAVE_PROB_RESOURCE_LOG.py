from __future__ import annotations

import copy
import csv
import math
import time
import os
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml
import scipy.io as sio
from scipy.sparse import csc_matrix


from FEM_Rectangle.vqls_fast_slow_BlockEncode_A512_main import (
    FastSlowVQLS,
    MottonenStatePrep,
    StrongEntangling_load,
)


N_TOTAL_ORIGINAL = 10
N_DATA_QUBITS = N_TOTAL_ORIGINAL - 1
N_LAYERS = 86


FREQUENCY_INDICES = [1]
LEGACY_N_ROWS = 63
LEGACY_N_COLS = 11

FEM_MATRIX_DIR = Path("FEM_matrix_single_frequency_matlab")
FEM_SOLUTION_DIR = Path("FEM_solution_single_frequency_matlab")


OUTPUT_CSV = Path("permutation_assisted_noisy_postprocess_results.csv")

RESOURCE_OUTPUT_CSV = Path("hadamard_test_circuit_resources.csv")
CIRCUIT_RESOURCE_RECORDS: List[Dict[str, Any]] = []


MEASUREMENT_CSV = Path(__file__).resolve().parent / "measurement_probability_results" / "hadamard_10-5_G1_raw_expectations.csv"
MEASUREMENT_RECORDS: List[Dict[str, Any]] = []


LEGACY_OUTPUT_DIR = Path("FEM_permutation_assisted_results")
LEGACY_OUTPUT_PREFIX = "s_ridge_VQA_discrete"


LEGACY_BASELINE_FILE = Path("s_ridge_VQA_discrete.txt")
COPY_CLASSICAL_COLUMNS_FROM_BASELINE = False


MATLAB_COMPAT_FILE = Path("s_factor_ridge_VQA.txt")
MATLAB_EXPORT_NOISE_LABEL = "depolarizing_test_amp_phase_10-5_with_1q"


STATE_PREP_MODE = "preordered"
SPARSE_THRESHOLD = 0.0
AUTO_SPARSE_DENSITY_CUTOFF = 0.20


VALIDATE_COMPILED_CIRCUIT = True
VALIDATION_ATOL = 1.0e-7


REPEATS_PER_NOISE_CASE = 1


OVERLAP_FLOOR = 1.0e-12


ONE_QUBIT_NOISE_RATIO = 0.1


@dataclass(frozen=True)
class NoiseConfig:


    label: str = "ideal"
    p1: float = 0.0
    p2: float = 0.0
    amp_1q: float = 0.0
    phase_1q: float = 0.0
    amp_2q: float = 0.0
    phase_2q: float = 0.0
    readout_bitflip: float = 0.0
    shots: Optional[int] = None
    seed: Optional[int] = 12345
    two_qubit_depolarizing: Literal["correlated", "local"] = "correlated"


    noiseless_gate_names: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        probs = {
            "p1": self.p1,
            "p2": self.p2,
            "amp_1q": self.amp_1q,
            "phase_1q": self.phase_1q,
            "amp_2q": self.amp_2q,
            "phase_2q": self.phase_2q,
            "readout_bitflip": self.readout_bitflip,
        }
        for name, value in probs.items():
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1], got {value}.")
        if self.shots is not None and int(self.shots) <= 0:
            raise ValueError("shots must be None or a positive integer.")
        if self.two_qubit_depolarizing not in {"correlated", "local"}:
            raise ValueError(
                "two_qubit_depolarizing must be 'correlated' or 'local'."
            )

    @property
    def has_channel_noise(self) -> bool:
        return any(
            value > 0.0
            for value in (
                self.p1,
                self.p2,
                self.amp_1q,
                self.phase_1q,
                self.amp_2q,
                self.phase_2q,
                self.readout_bitflip,
            )
        )


NOISE_CASES: List[NoiseConfig] = [


    NoiseConfig(
        label="compaired_10-4_depolarizing_test_amp_phase_with_1q2q",
        p1=0.0,
        p2=0.0,
        amp_1q=ONE_QUBIT_NOISE_RATIO * 1.0e-4,
        phase_1q=ONE_QUBIT_NOISE_RATIO * 1.0e-4,
        amp_2q=1.0e-4,
        phase_2q=1.0e-4,
        readout_bitflip=0.0,
        shots=None,
        seed=2000,
        two_qubit_depolarizing="correlated",
    ),
]


KNOWN_SUPPORTS_FI1 = {
    "A_row": np.array([
        1, 3, 4, 5, 6, 7, 10, 11, 12, 13, 44, 48, 53, 58,
        148, 151, 152, 153, 160, 163, 195, 197, 247, 248, 250,
        251, 349, 353, 370, 373, 396, 398, 406, 407, 408, 409,
        437, 440, 442, 443, 446, 449
    ], dtype=int),
    "port1": np.arange(16, dtype=int),
    "port2": np.array([
        34, 35, 40, 41, 180, 181, 182, 183,
        241, 245, 402, 405, 411, 413, 455, 457
    ], dtype=int),
}


@dataclass(frozen=True)
class CircuitResources:
    n_wires: int
    n_operations: int
    n_zero_qubit_ops: int
    n_one_qubit_gates: int
    n_cnot: int
    depth: int
    gate_counts: Dict[str, int]


@dataclass(frozen=True)
class InnerProductEstimate:
    raw_real: float
    raw_imag: float
    real: float
    imag: float
    magnitude: float
    phase_rad: float
    phase_over_pi: float
    real_std: float
    imag_std: float
    repeats: int
    state_prep_mode: str
    support_size: int
    state_dimension: int
    sparse_truncation_error: float
    prep_synthesis_error: float
    prep_synthesis_phase: float
    ansatz_synthesis_error: float
    ansatz_synthesis_phase: float
    resources_re: CircuitResources
    resources_im: CircuitResources

    @property
    def value(self) -> complex:
        return complex(self.real, self.imag)


def wrap_phase(angle: float) -> float:

    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def normalize_vector(vec: np.ndarray, name: str = "vector") -> np.ndarray:
    arr = np.asarray(vec, dtype=np.complex128).reshape(-1)
    norm = np.linalg.norm(arr)
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"{name} has zero or invalid norm: {norm}.")
    return arr / norm


def ensure_power_of_two_dimension(vec: np.ndarray, n_data_qubits: int) -> None:
    expected = 2**n_data_qubits
    if len(vec) != expected:
        raise ValueError(
            f"State vector length must be 2**{n_data_qubits}={expected}, "
            f"but got {len(vec)}."
        )


def find_best_weight_file(
    folder: Path, fi: int, n_layers: int
) -> Tuple[Path, float]:

    prefix = f"wopts_Adam_{fi}_Layers{n_layers}_"
    candidates: List[Tuple[Path, float]] = []

    if not folder.exists():
        raise FileNotFoundError(f"FEM solution folder does not exist: {folder}")

    for path in folder.iterdir():
        if not path.is_file() or not path.name.startswith(prefix):
            continue
        try:
            value_str = path.stem.split("_")[-1]
            error = float(value_str)
        except ValueError:
            continue
        candidates.append((path, error))

    if not candidates:
        raise FileNotFoundError(
            f"No weight file matching '{prefix}*.npy' was found in {folder}."
        )

    return min(candidates, key=lambda item: item[1])


def select_reference_row(A: np.ndarray, b: np.ndarray) -> Tuple[int, np.ndarray]:

    row_norms = np.linalg.norm(A, axis=1)
    scores = np.full(len(b), -np.inf, dtype=float)
    valid = (row_norms > 0.0) & (np.abs(b) > 0.0)
    scores[valid] = np.abs(b[valid]) / row_norms[valid]
    if not np.any(valid):
        raise ValueError("No row satisfies ||A(k,:)||>0 and |b(k)|>0.")
    return int(np.argmax(scores)), row_norms


def make_noise_grid(
    p1_values: Iterable[float],
    p2_values: Iterable[float],
    *,
    shots: Optional[int] = None,
    seed: int = 12345,
    two_qubit_depolarizing: Literal["correlated", "local"] = "local",
    **fixed_noise: Any,
) -> List[NoiseConfig]:

    cases: List[NoiseConfig] = []
    counter = 0
    for p1 in p1_values:
        for p2 in p2_values:
            cases.append(
                NoiseConfig(
                    label=f"p1_{p1:.3e}_p2_{p2:.3e}",
                    p1=float(p1),
                    p2=float(p2),
                    shots=shots,
                    seed=seed + counter,
                    two_qubit_depolarizing=two_qubit_depolarizing,
                    **fixed_noise,
                )
            )
            counter += 1
    return cases


def capture_quantum_script(qfunc: Any) -> qml.tape.QuantumScript:

    with qml.queuing.AnnotatedQueue() as queue:
        qfunc()
    return qml.tape.QuantumScript.from_queue(queue)


def is_native_single_qubit_operator(op: qml.operation.Operator) -> bool:

    n_wires = len(op.wires)
    if n_wires > 1:
        return False


    non_native_names = {
        "StatePrep",
        "AmplitudeEmbedding",
        "MottonenStatePreparation",
        "BasisState",
        "Superposition",
    }
    if op.name in non_native_names:
        return False

    return bool(getattr(op, "has_matrix", False))


def is_native_one_qubit_or_cnot(
    op: qml.operation.Operator,
) -> bool:

    if op.name == "CNOT":
        return True
    if is_native_single_qubit_operator(op):
        return True
    return False


def recursively_decompose_operator_to_native(
    op: qml.operation.Operator,
    *,
    depth: int = 0,
    max_depth: int = 100,
) -> List[qml.operation.Operator]:


    if is_native_one_qubit_or_cnot(op):
        return [copy.copy(op)]


    if op.name == "GlobalPhase":
        return []

    if depth >= max_depth:
        raise RuntimeError(
            f"Maximum decomposition depth {max_depth} reached while "
            f"decomposing {op.name}{list(op.wires)}."
        )

    if not bool(getattr(op, "has_decomposition", False)):
        raise RuntimeError(
            "Cannot decompose operation to one-qubit gates + CNOT:\n"
            f"    name  = {op.name}\n"
            f"    wires = {list(op.wires)}\n"
            f"    class = {type(op)}\n"
            "This operation does not provide a decomposition."
        )

    try:
        child_ops = op.decomposition()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to decompose {op.name}{list(op.wires)}."
        ) from exc

    if child_ops is None or len(child_ops) == 0:
        raise RuntimeError(
            f"{op.name}{list(op.wires)} reports a decomposition "
            "but returned no operations."
        )


    if len(child_ops) == 1:
        child = child_ops[0]
        same_name = child.name == op.name
        same_wires = list(child.wires) == list(op.wires)
        same_type = type(child) is type(op)

        if same_name and same_wires and same_type:
            raise RuntimeError(
                "Decomposition made no progress for "
                f"{op.name}{list(op.wires)}."
            )

    native_ops: List[qml.operation.Operator] = []

    for child_op in child_ops:
        native_ops.extend(
            recursively_decompose_operator_to_native(
                child_op,
                depth=depth + 1,
                max_depth=max_depth,
            )
        )

    return native_ops


def decompose_to_one_qubit_and_cnot(
    tape: qml.tape.QuantumScript,
    *,
    max_expansion: int = 100,
) -> qml.tape.QuantumScript:


    native_ops: List[qml.operation.Operator] = []

    for op in tape.operations:
        native_ops.extend(
            recursively_decompose_operator_to_native(
                op,
                depth=0,
                max_depth=max_expansion,
            )
        )

    result = qml.tape.QuantumScript(
        native_ops,
        list(tape.measurements),
        shots=tape.shots,
    )

    bad_ops = []

    for op in result.operations:
        if len(op.wires) <= 1:
            continue
        if len(op.wires) == 2 and op.name == "CNOT":
            continue
        bad_ops.append(op)

    if bad_ops:
        preview = ", ".join(
            f"{op.name}{list(op.wires)}"
            for op in bad_ops[:20]
        )

        raise RuntimeError(
            "Recursive decomposition did not reach the requested "
            "native gate set.\n"
            "Allowed gates: arbitrary one-qubit gates + CNOT.\n"
            "Remaining operations:\n"
            + preview
        )

    return result

def queue_operation_copies(operations: Sequence[qml.operation.Operator]) -> None:
    for op in operations:
        qml.apply(copy.copy(op))


def controlled_sequence_script(
    operations: Sequence[qml.operation.Operator],
    *,
    control_wire: int,
    adjoint: bool,
) -> qml.tape.QuantumScript:


    def sequence() -> None:
        queue_operation_copies(operations)

    def controlled_qfunc() -> None:
        if adjoint:
            qml.ctrl(
                qml.adjoint(sequence, lazy=False),
                control=control_wire,
                control_values=1,
            )()
        else:
            qml.ctrl(
                sequence,
                control=control_wire,
                control_values=1,
            )()

    return capture_quantum_script(controlled_qfunc)


def circuit_depth(operations: Sequence[qml.operation.Operator]) -> int:

    wire_depth: Dict[Any, int] = {}
    maximum = 0
    for op in operations:
        wires = list(op.wires)
        if not wires:
            continue
        start = max((wire_depth.get(w, 0) for w in wires), default=0)
        finish = start + 1
        for wire in wires:
            wire_depth[wire] = finish
        maximum = max(maximum, finish)
    return maximum


def summarize_resources(
    operations: Sequence[qml.operation.Operator], total_wires: Sequence[int]
) -> CircuitResources:
    gate_counts = Counter(op.name for op in operations)
    return CircuitResources(
        n_wires=len(total_wires),
        n_operations=len(operations),
        n_zero_qubit_ops=sum(len(op.wires) == 0 for op in operations),
        n_one_qubit_gates=sum(len(op.wires) == 1 for op in operations),
        n_cnot=sum(op.name == "CNOT" for op in operations),
        depth=circuit_depth(operations),
        gate_counts=dict(sorted(gate_counts.items())),
    )


def index_to_basis_bits(index: int, n_qubits: int) -> List[int]:

    return [int(bit) for bit in f"{index:0{n_qubits}b}"]




def compact_vector_from_support(
    vec: np.ndarray,
    support: np.ndarray,
) -> np.ndarray:

    compact = np.asarray(vec, dtype=np.complex128).reshape(-1)[support]
    return normalize_vector(compact, "compact reference vector")


def embed_compact_state(
    compact: np.ndarray,
    n_data_qubits: int,
) -> np.ndarray:

    compact = np.asarray(compact, dtype=np.complex128).reshape(-1)
    dimension = 2 ** int(n_data_qubits)
    if len(compact) > dimension:
        raise ValueError("Compact vector is larger than the full state space.")
    out = np.zeros(dimension, dtype=np.complex128)
    out[: len(compact)] = compact
    return out


def build_compact_stateprep_ops(
    compact: np.ndarray,
    active_wires: Sequence[int],
) -> List[qml.operation.Operator]:

    compact = normalize_vector(compact, "compact state")
    m = len(active_wires)
    if len(compact) != 2**m:
        raise ValueError(
            f"Compact state length must be 2**{m}={2**m}, got {len(compact)}."
        )

    def prep_qfunc() -> None:
        qml.MottonenStatePreparation(compact, wires=list(active_wires))

    tape = capture_quantum_script(prep_qfunc)
    return list(decompose_to_one_qubit_and_cnot(tape).operations)




def truncate_sparse_vector(
    vec: np.ndarray, threshold: float
) -> Tuple[np.ndarray, np.ndarray, float]:

    if threshold < 0.0:
        raise ValueError("SPARSE_THRESHOLD must be nonnegative.")

    original = normalize_vector(vec, "sparse state vector")
    truncated = original.copy()
    truncated[np.abs(truncated) <= threshold] = 0.0
    support = np.flatnonzero(np.abs(truncated) > 0.0)
    if len(support) == 0:
        raise ValueError(
            "All entries were removed by SPARSE_THRESHOLD. Reduce the threshold."
        )
    truncated = normalize_vector(truncated, "truncated sparse state vector")


    overlap = np.vdot(original, truncated)
    phase = np.angle(overlap) if abs(overlap) > 0.0 else 0.0
    truncation_error = float(
        np.linalg.norm(truncated - np.exp(1j * phase) * original)
    )
    return truncated, support, truncation_error


def build_dense_stateprep_ops(
    vec: np.ndarray, data_wires: Sequence[int]
) -> List[qml.operation.Operator]:


    def prep_qfunc() -> None:
        qml.MottonenStatePreparation(vec, wires=data_wires)

    tape = capture_quantum_script(prep_qfunc)
    return list(decompose_to_one_qubit_and_cnot(tape).operations)


def build_sparse_stateprep_ops(
    vec: np.ndarray,
    support: np.ndarray,
    data_wires: Sequence[int],
    work_wire: int,
) -> List[qml.operation.Operator]:

    if not hasattr(qml, "Superposition"):
        raise RuntimeError(
            "This PennyLane version does not provide qml.Superposition. "
            "Use STATE_PREP_MODE='dense' or update PennyLane."
        )

    coeffs = np.asarray(vec[support], dtype=np.complex128)
    coeffs = normalize_vector(coeffs, "sparse coefficients")
    bases = np.asarray(
        [index_to_basis_bits(int(index), len(data_wires)) for index in support],
        dtype=int,
    )

    def prep_qfunc() -> None:
        qml.Superposition(
            coeffs=coeffs,
            bases=bases,
            wires=data_wires,
            work_wire=work_wire,
        )

    tape = capture_quantum_script(prep_qfunc)
    return list(decompose_to_one_qubit_and_cnot(tape).operations)


def make_device(
    name: str,
    wires: Sequence[int],
    shots: Optional[int],
    seed: Optional[int],
) -> Any:
    kwargs: Dict[str, Any] = {"wires": list(wires), "shots": shots}
    if seed is not None:
        kwargs["seed"] = int(seed)
    try:
        return qml.device(name, **kwargs)
    except TypeError:

        kwargs.pop("seed", None)
        if seed is not None:
            np.random.seed(int(seed))
        return qml.device(name, **kwargs)


def execute_statevector(
    operations: Sequence[qml.operation.Operator],
    wire_order: Sequence[int],
) -> np.ndarray:

    try:
        dev = make_device("lightning.qubit", wire_order, shots=None, seed=None)
    except Exception:
        dev = make_device("default.qubit", wire_order, shots=None, seed=None)

    @qml.qnode(dev, interface=None, diff_method=None)
    def circuit() -> Any:
        queue_operation_copies(operations)
        return qml.state()

    return np.asarray(circuit(), dtype=np.complex128)


def synthesis_phase_and_error(
    target_state: np.ndarray,
    synthesized_state: np.ndarray,
) -> Tuple[float, float]:

    target = normalize_vector(target_state, "target state")
    synth = normalize_vector(synthesized_state, "synthesized state")
    overlap = np.vdot(target, synth)
    phase = float(np.angle(overlap)) if abs(overlap) > 0.0 else 0.0
    error = float(np.linalg.norm(synth - np.exp(1j * phase) * target))
    return phase, error


_PAULI_I = np.eye(2, dtype=np.complex128)
_PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def two_qubit_depolarizing_channel(
    probability: float, wires: Sequence[int]
) -> qml.operation.Operator:


    p = float(probability)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"Two-qubit depolarizing probability must be in [0,1], got {p}.")

    paulis = (_PAULI_I, _PAULI_X, _PAULI_Y, _PAULI_Z)
    kraus = [math.sqrt(1.0 - p) * np.eye(4, dtype=np.complex128)]
    scale = math.sqrt(p / 15.0) if p > 0.0 else 0.0
    for i, left in enumerate(paulis):
        for j, right in enumerate(paulis):
            if i == 0 and j == 0:
                continue
            kraus.append(scale * np.kron(left, right))
    return qml.QubitChannel(kraus, wires=list(wires))


def append_single_wire_noise(
    output: List[qml.operation.Operator],
    wire: int,
    *,
    depolarizing: float,
    amplitude: float,
    phase: float,
) -> None:
    if depolarizing > 0.0:
        output.append(qml.DepolarizingChannel(depolarizing, wires=wire))
    if amplitude > 0.0:
        output.append(qml.AmplitudeDamping(amplitude, wires=wire))
    if phase > 0.0:
        output.append(qml.PhaseDamping(phase, wires=wire))


IDEAL_AUXILIARY_OPERATION_NAMES = {
    "ControlledQubitUnitary",
    "ControlledQubitUnitaryOp",
    "QubitUnitary",
    "Controlled(QubitUnitary)",
}


def is_ideal_auxiliary_operation(
    op: qml.operation.Operator,
) -> bool:

    if op.name in IDEAL_AUXILIARY_OPERATION_NAMES:
        return True

    base = getattr(op, "base", None)
    if base is not None and getattr(base, "name", None) == "QubitUnitary":
        return True

    return False

def inject_gate_noise(
    native_operations: Sequence[qml.operation.Operator],
    config: NoiseConfig,
    measured_ancilla: int,
) -> List[qml.operation.Operator]:

    noisy_ops: List[qml.operation.Operator] = []
    noiseless_names = set(config.noiseless_gate_names)

    for op in native_operations:
        noisy_ops.append(copy.copy(op))
        n_wires = len(op.wires)

        if (
            n_wires == 0
            or op.name in noiseless_names
            or is_ideal_auxiliary_operation(op)
        ):
            continue

        if n_wires == 1:
            append_single_wire_noise(
                noisy_ops,
                int(op.wires[0]),
                depolarizing=config.p1,
                amplitude=config.amp_1q,
                phase=config.phase_1q,
            )
            continue

        if n_wires == 2:
            if op.name != "CNOT":
                raise RuntimeError(
                    f"Non-native two-qubit operation remained: {op.name}{list(op.wires)}"
                )
            wires = [int(w) for w in op.wires]
            if config.p2 > 0.0:
                if config.two_qubit_depolarizing == "correlated":
                    noisy_ops.append(two_qubit_depolarizing_channel(config.p2, wires))
                else:

                    noisy_ops.append(qml.DepolarizingChannel(config.p2, wires=wires[0]))
                    noisy_ops.append(qml.DepolarizingChannel(config.p2, wires=wires[1]))

            for wire in wires:
                append_single_wire_noise(
                    noisy_ops,
                    wire,
                    depolarizing=0.0,
                    amplitude=config.amp_2q,
                    phase=config.phase_2q,
                )
            continue

        if is_ideal_auxiliary_operation(op):
            continue

        raise RuntimeError(
            f"Operation {op.name} acts on {n_wires} wires after decomposition."
        )

    if config.readout_bitflip > 0.0:
        noisy_ops.append(
            qml.BitFlip(config.readout_bitflip, wires=measured_ancilla)
        )

    return noisy_ops


def execute_expectation(
    native_operations: Sequence[qml.operation.Operator],
    total_wires: Sequence[int],
    measured_ancilla: int,
    config: NoiseConfig,
    seed: Optional[int],
) -> float:

    operations = inject_gate_noise(native_operations, config, measured_ancilla)

    if config.has_channel_noise:
        dev = make_device(
            "default.mixed", total_wires, shots=config.shots, seed=seed
        )
    else:
        try:
            dev = make_device(
                "lightning.qubit", total_wires, shots=config.shots, seed=seed
            )
        except Exception:
            dev = make_device(
                "default.qubit", total_wires, shots=config.shots, seed=seed
            )

    @qml.qnode(dev, interface=None, diff_method=None)
    def circuit() -> Any:
        queue_operation_copies(operations)
        return qml.expval(qml.PauliZ(wires=measured_ancilla))

    value = float(np.asarray(circuit()))

    return float(np.clip(value, -1.0, 1.0))


class CompiledInnerProductCircuit:


    def __init__(
        self,
        *,
        target_vector: np.ndarray,
        ansatz_state_original: np.ndarray,
        controlled_ansatz_ops: Sequence[qml.operation.Operator],
        ansatz_synthesis_phase: float,
        ansatz_synthesis_error: float,
        data_wires: Sequence[int],
        ancilla_wire: int,
        state_prep_mode: str,
        sparse_threshold: float,
        validate: bool,
        validation_atol: float,
    ) -> None:
        self.data_wires = list(data_wires)
        self.ancilla_wire = int(ancilla_wire)
        self.work_wire = None
        self.state_prep_mode = state_prep_mode

        self.ansatz_state_original = normalize_vector(
            ansatz_state_original, "original ansatz state"
        )
        self.ansatz_synthesis_phase = float(ansatz_synthesis_phase)
        self.ansatz_synthesis_error = float(ansatz_synthesis_error)

        ensure_power_of_two_dimension(target_vector, len(self.data_wires))
        original_target = normalize_vector(target_vector, "reference state")

        support = np.flatnonzero(
            np.abs(original_target) > float(sparse_threshold)
        )
        if len(support) == 0:
            raise ValueError("Reference vector has no nonzero entries.")


        support_size = int(len(support))
        compact_qubits = max(1, int(math.ceil(math.log2(int(support[-1]) + 1))))


        compact_dim = 2**compact_qubits
        compact = original_target[:compact_dim].copy()
        compact = normalize_vector(compact, "compact reference state")

        self.original_target = original_target
        self.support_indices = support
        self.support_size = support_size
        self.state_dimension = len(original_target)
        self.compact_qubits = compact_qubits
        self.compact_dimension = compact_dim
        self.compact_target_vector = compact


        self.active_wires = self.data_wires[-compact_qubits:]




        embedded_compact = embed_compact_state(
            compact,
            len(self.data_wires),
        )
        reconstructed = embedded_compact
        self.compaction_error = float(
            np.linalg.norm(reconstructed - original_target)
        )
        if self.compaction_error > validation_atol:
            raise RuntimeError(
                "Compact/permutation reconstruction failed: "
                f"error={self.compaction_error:.6e}"
            )


        prep_ops = build_compact_stateprep_ops(
            compact,
            self.active_wires,
        )


        prep_wire_order = self.data_wires
        synthesized_prep_state = execute_statevector(
            prep_ops,
            prep_wire_order,
        )
        expected_prep_state = embedded_compact
        self.prep_synthesis_phase, self.prep_synthesis_error = (
            synthesis_phase_and_error(
                expected_prep_state,
                synthesized_prep_state,
            )
        )




        controlled_prep_tape = controlled_sequence_script(
            prep_ops,
            control_wire=self.ancilla_wire,
            adjoint=True,
        )
        controlled_prep_ops = list(
            decompose_to_one_qubit_and_cnot(
                controlled_prep_tape
            ).operations
        )

        common_middle = [
            *[copy.copy(op) for op in controlled_ansatz_ops],
            *[copy.copy(op) for op in controlled_prep_ops],
        ]

        self.operations_re = [
            qml.Hadamard(wires=self.ancilla_wire),
            *common_middle,
            qml.Hadamard(wires=self.ancilla_wire),
        ]
        self.operations_im = [
            qml.Hadamard(wires=self.ancilla_wire),
            qml.PhaseShift(-np.pi / 2.0, wires=self.ancilla_wire),
            *[copy.copy(op) for op in common_middle],
            qml.Hadamard(wires=self.ancilla_wire),
        ]

        self.total_wires = self.data_wires + [self.ancilla_wire]


        self.physical_operations_re = [
            op for op in self.operations_re
            if not is_ideal_auxiliary_operation(op)
        ]
        self.physical_operations_im = [
            op for op in self.operations_im
            if not is_ideal_auxiliary_operation(op)
        ]

        self.resources_re = summarize_resources(
            self.physical_operations_re,
            self.total_wires,
        )
        self.resources_im = summarize_resources(
            self.physical_operations_im,
            self.total_wires,
        )

        self.permutation_operation_name = "none"

        self.synthesis_phase_correction = np.exp(
            1j * (
                self.prep_synthesis_phase
                - self.ansatz_synthesis_phase
            )
        )

        if validate:
            self.validate_against_direct_statevector(validation_atol)

    def direct_overlap(self) -> complex:
        return complex(
            np.vdot(
                self.original_target,
                self.ansatz_state_original,
            )
        )

    def run(
        self,
        noise: NoiseConfig,
        repeats: int = 1,
    ) -> InnerProductEstimate:
        repeats = int(repeats)
        if repeats <= 0:
            raise ValueError("repeats must be a positive integer.")

        if noise.shots is None:
            repeats = 1

        corrected_values = []
        raw_values = []

        base_seed = 0 if noise.seed is None else int(noise.seed)

        for repeat in range(repeats):
            seed_re = (
                None if noise.seed is None
                else base_seed + 2 * repeat
            )
            seed_im = (
                None if noise.seed is None
                else base_seed + 2 * repeat + 1
            )

            real_raw = execute_expectation(
                self.operations_re,
                self.total_wires,
                self.ancilla_wire,
                noise,
                seed_re,
            )
            imag_raw = execute_expectation(
                self.operations_im,
                self.total_wires,
                self.ancilla_wire,
                noise,
                seed_im,
            )

            raw_value = complex(real_raw, imag_raw)
            corrected_value = (
                raw_value * self.synthesis_phase_correction
            )

            raw_values.append(raw_value)
            corrected_values.append(corrected_value)

        raw_mean = complex(
            np.mean(
                np.asarray(
                    raw_values,
                    dtype=np.complex128,
                )
            )
        )
        corrected_array = np.asarray(
            corrected_values,
            dtype=np.complex128,
        )
        corrected_mean = complex(np.mean(corrected_array))

        real_std = (
            float(np.std(corrected_array.real, ddof=1))
            if repeats > 1 else 0.0
        )
        imag_std = (
            float(np.std(corrected_array.imag, ddof=1))
            if repeats > 1 else 0.0
        )

        phase = float(np.angle(corrected_mean))

        return InnerProductEstimate(
            raw_real=float(raw_mean.real),
            raw_imag=float(raw_mean.imag),
            real=float(corrected_mean.real),
            imag=float(corrected_mean.imag),
            magnitude=float(abs(corrected_mean)),
            phase_rad=phase,
            phase_over_pi=float(phase / np.pi),
            real_std=real_std,
            imag_std=imag_std,
            repeats=repeats,
            state_prep_mode=self.state_prep_mode,
            support_size=self.support_size,
            state_dimension=self.state_dimension,
            sparse_truncation_error=0.0,
            prep_synthesis_error=self.prep_synthesis_error,
            prep_synthesis_phase=self.prep_synthesis_phase,
            ansatz_synthesis_error=self.ansatz_synthesis_error,
            ansatz_synthesis_phase=self.ansatz_synthesis_phase,
            resources_re=self.resources_re,
            resources_im=self.resources_im,
        )

    def validate_against_direct_statevector(
        self,
        atol: float,
    ) -> None:
        ideal = NoiseConfig(
            label="validation",
            shots=None,
            seed=99173,
        )
        estimate = self.run(ideal, repeats=1)
        direct = self.direct_overlap()
        error = abs(estimate.value - direct)

        if error > atol:
            raise RuntimeError(
                "Permutation-assisted Hadamard-test validation failed.\n"
                f"  direct overlap  = {direct}\n"
                f"  circuit overlap = {estimate.value}\n"
                f"  absolute error  = {error:.6e}\n"
                f"  compaction error = {self.compaction_error:.6e}\n"
                "Check support ordering, permutation direction, or wire ordering."
            )


class GateLevelNoisyPostprocessor:


    def __init__(
        self,
        *,
        ansatz: Any,
        weights: Any,
        n_data_qubits: int,
        state_prep_mode: str = "preordered",
        sparse_threshold: float = 0.0,
        auto_sparse_density_cutoff: float = 0.20,
        validate: bool = True,
        validation_atol: float = 1.0e-7,
    ) -> None:
        self.ansatz = ansatz
        self.weights = weights
        self.n_data_qubits = int(n_data_qubits)
        self.data_wires = list(range(self.n_data_qubits))
        self.ancilla_wire = self.n_data_qubits
        self.sparse_work_wire = None
        self.state_prep_mode = state_prep_mode
        self.sparse_threshold = float(sparse_threshold)
        self.auto_sparse_density_cutoff = float(auto_sparse_density_cutoff)
        self.validate = bool(validate)
        self.validation_atol = float(validation_atol)

        if state_prep_mode != "preordered":
            raise ValueError("state_prep_mode must be 'preordered'.")


        def original_ansatz_qfunc() -> None:
            self.ansatz.vqc(weights=self.weights, offset=0)

        original_ansatz_tape = capture_quantum_script(original_ansatz_qfunc)
        original_ansatz_ops = list(original_ansatz_tape.operations)
        self.ansatz_state_original = execute_statevector(
            original_ansatz_ops, self.data_wires
        )


        ansatz_inner_tape = decompose_to_one_qubit_and_cnot(original_ansatz_tape)
        self.ansatz_inner_ops = list(ansatz_inner_tape.operations)
        ansatz_state_synthesized = execute_statevector(
            self.ansatz_inner_ops, self.data_wires
        )
        (
            self.ansatz_synthesis_phase,
            self.ansatz_synthesis_error,
        ) = synthesis_phase_and_error(
            self.ansatz_state_original, ansatz_state_synthesized
        )

        if self.ansatz_synthesis_error > self.validation_atol:
            raise RuntimeError(
                "Ansatz decomposition changed the optimized state beyond tolerance.\n"
                f"  synthesis error = {self.ansatz_synthesis_error:.6e}\n"
                f"  tolerance       = {self.validation_atol:.6e}"
            )


        controlled_ansatz_tape = controlled_sequence_script(
            self.ansatz_inner_ops,
            control_wire=self.ancilla_wire,
            adjoint=False,
        )
        self.controlled_ansatz_ops = list(
            decompose_to_one_qubit_and_cnot(controlled_ansatz_tape).operations
        )

    def choose_state_prep_mode(self, vec: np.ndarray) -> str:
        if self.state_prep_mode == "preordered":
            return self.state_prep_mode
        raise ValueError(
            "Only 'preordered' is supported in this version."
        )

    def compile_reference_state(
        self,
        vec: np.ndarray,
        *,
        label: str = "reference",
    ) -> CompiledInnerProductCircuit:
        mode = self.choose_state_prep_mode(vec)

        compiled = CompiledInnerProductCircuit(
            target_vector=np.asarray(vec, dtype=np.complex128),
            ansatz_state_original=self.ansatz_state_original,
            controlled_ansatz_ops=self.controlled_ansatz_ops,
            ansatz_synthesis_phase=self.ansatz_synthesis_phase,
            ansatz_synthesis_error=self.ansatz_synthesis_error,
            data_wires=self.data_wires,
            ancilla_wire=self.ancilla_wire,
            state_prep_mode=mode,
            sparse_threshold=self.sparse_threshold,
            validate=self.validate,
            validation_atol=self.validation_atol,
        )

        print_resource_summary(label, compiled)
        print(
            f"  compact qubits={compiled.compact_qubits}, "
            f"compact dimension={compiled.compact_dimension}, "
            f"active wires={compiled.active_wires}"
        )
        print(
            f"  permutation={compiled.permutation_operation_name}, "
            f"classical basis reordering"
        )
        print(
            f"  compaction error={compiled.compaction_error:.3e}, "
            f"prep error={compiled.prep_synthesis_error:.3e}"
        )
        return compiled


def print_resource_summary(
    label: str, circuit: CompiledInnerProductCircuit
) -> None:

    for component, r in (("Re", circuit.resources_re), ("Im", circuit.resources_im)):
        print(
            f"[{label} / {component}] prep={circuit.state_prep_mode}, "
            f"support={circuit.support_size}/{circuit.state_dimension}, "
            f"compact_qubits={circuit.compact_qubits}, "
            f"wires={r.n_wires}, 1q={r.n_one_qubit_gates}, "
            f"CNOT={r.n_cnot}, depth={r.depth}"
        )


def fem_resource_context(A: np.ndarray, b: np.ndarray, b2: np.ndarray) -> Dict[str, Any]:

    n_rows, n_cols = A.shape
    n_ports = 2
    return {
        "fem_rows": int(n_rows),
        "fem_cols": int(n_cols),
        "fem_nnz": int(np.count_nonzero(A)),
        "fem_density": float(np.count_nonzero(A) / A.size),
        "fem_dimension_qubits_lower_bound": int(math.ceil(math.log2(max(n_rows, n_cols)))),
        "n_observation_ports": n_ports,
        "source_port1_nnz": int(np.count_nonzero(b)),
        "source_port2_nnz": int(np.count_nonzero(b2)),

        "proposed_settings_for_m_ports": "1+3*m",
        "hadamard_settings_for_m_ports": "2*(1+m)",
        "mesh_scaling_status": "single FEM size only; empirical mesh scaling not measured",
    }


def print_fem_resource_context(ctx: Dict[str, Any], method: str) -> None:
    print("\n[FEM system and resource-scaling metadata]")
    print(f"  FEM A: {ctx['fem_rows']} x {ctx['fem_cols']}, "
          f"nonzero entries={ctx['fem_nnz']}, density={ctx['fem_density']:.6f}")
    print(f"  Theoretical minimum data-register qubits: "
          f"ceil(log2(N))={ctx['fem_dimension_qubits_lower_bound']}")
    print(f"  Source-vector nonzeros: Port1={ctx['source_port1_nnz']}, "
          f"Port2={ctx['source_port2_nnz']}")
    print("  Observation ports in this example: 2")
    print("  Circuit settings for m observation ports (one fixed excitation): "
          "Proposed=1+3*m, Hadamard=2*(1+m)")
    print("  At m=2: Proposed=7, Hadamard=6")
    print(f"  Current method: {method}")
    print("  Mesh-size dependence: n_data >= ceil(log2(N)); actual 1q/CNOT/depth "
          "depends on ansatz, sparse supports, state preparation and oracle implementation.")
    print("  Physical mesh cell size / h is not supplied by the FEM matrix; "
          "no experimental scaling exponent can be determined from one N.")
    print("  BASIS REORDERING WAS APPLIED TO THE FEM INPUTS.")

def make_circuit_resource_rows(fi: int, circuit_map: Dict[str, CompiledInnerProductCircuit], fem_context: Dict[str, Any]) -> List[Dict[str, Any]]:


    rows: List[Dict[str, Any]] = []
    for name, circuit in circuit_map.items():
        for component, res in (("re", circuit.resources_re), ("im", circuit.resources_im)):
            rows.append({
                "fi": int(fi),
                **fem_context,
                "reference": name,
                "component": component,
                "n_wires": res.n_wires,
                "n_qubits_in_circuit": res.n_wires,
                "n_data_qubits": N_DATA_QUBITS,
                "n_auxiliary_qubits": res.n_wires - N_DATA_QUBITS,
                "reference_support_size": int(circuit.support_size),
                "reference_compact_qubits": int(circuit.compact_qubits),
                "circuit_role_port_scaling": ("two_shared_reference_settings_for_fixed_excitation" if name == "A_row" else "two_measurements_per_observation_port"),
                "one_qubit_gates": res.n_one_qubit_gates,
                "cnot_gates": res.n_cnot,
                "total_native_gates": res.n_one_qubit_gates + res.n_cnot,
                "circuit_depth": res.depth,
                "gate_counts": ";".join(f"{k}:{v}" for k, v in res.gate_counts.items()),
                "oracle_policy": "ideal controlled permutation excluded from noise and resources",
            })
    return rows


def estimate_to_flat_dict(
    prefix: str, estimate: InnerProductEstimate
) -> Dict[str, Any]:
    return {
        f"{prefix}_raw_real": estimate.raw_real,
        f"{prefix}_raw_imag": estimate.raw_imag,
        f"{prefix}_real": estimate.real,
        f"{prefix}_imag": estimate.imag,
        f"{prefix}_magnitude": estimate.magnitude,
        f"{prefix}_phase_rad": estimate.phase_rad,
        f"{prefix}_phase_over_pi": estimate.phase_over_pi,
        f"{prefix}_real_std": estimate.real_std,
        f"{prefix}_imag_std": estimate.imag_std,
        f"{prefix}_prep_mode": estimate.state_prep_mode,
        f"{prefix}_support_size": estimate.support_size,
        f"{prefix}_state_dimension": estimate.state_dimension,
        f"{prefix}_truncation_error": estimate.sparse_truncation_error,
        f"{prefix}_prep_synthesis_error": estimate.prep_synthesis_error,
        f"{prefix}_prep_synthesis_phase": estimate.prep_synthesis_phase,
        f"{prefix}_ansatz_synthesis_error": estimate.ansatz_synthesis_error,
        f"{prefix}_ansatz_synthesis_phase": estimate.ansatz_synthesis_phase,
        f"{prefix}_re_n1q": estimate.resources_re.n_one_qubit_gates,
        f"{prefix}_re_ncnot": estimate.resources_re.n_cnot,
        f"{prefix}_re_depth": estimate.resources_re.depth,
        f"{prefix}_im_n1q": estimate.resources_im.n_one_qubit_gates,
        f"{prefix}_im_ncnot": estimate.resources_im.n_cnot,
        f"{prefix}_im_depth": estimate.resources_im.depth,
    }


def noise_to_flat_dict(config: NoiseConfig) -> Dict[str, Any]:
    result = asdict(config)
    result["noiseless_gate_names"] = ";".join(config.noiseless_gate_names)
    return {f"noise_{key}": value for key, value in result.items()}


def derive_scale_phase_and_port_projection(
    *,
    z_reference: complex,
    b_k: complex,
    row_norm: float,
    b_norm: float,
    z_port: complex,
    port_norm: float,
) -> Dict[str, Any]:
    overlap_mag = abs(z_reference)
    if overlap_mag <= OVERLAP_FLOOR:
        raise FloatingPointError(
            f"Reference overlap magnitude {overlap_mag:.6e} is below "
            f"OVERLAP_FLOOR={OVERLAP_FLOOR:.6e}; mu is unstable."
        )

    mu = abs(b_k) / (overlap_mag * row_norm * b_norm)
    global_phase = wrap_phase(np.angle(z_reference) - np.angle(b_k))


    port_projection = (
        mu * port_norm * np.exp(-1j * global_phase) * z_port
    )

    return {
        "mu": float(mu),
        "global_phase_rad": float(global_phase),
        "global_phase_over_pi": float(global_phase / np.pi),
        "port_projection_real": float(port_projection.real),
        "port_projection_imag": float(port_projection.imag),
        "port_projection_magnitude": float(abs(port_projection)),
        "port_projection_phase_rad": float(np.angle(port_projection)),
        "port_projection_phase_over_pi": float(np.angle(port_projection) / np.pi),
    }


def safe_relative_error(value: float, reference: float) -> float:
    denominator = max(abs(reference), 1.0e-15)
    return float(abs(value - reference) / denominator)


def write_rows_to_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)


    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_one_frequency(
    fi: int,
    noise_cases: Sequence[NoiseConfig],
) -> List[Dict[str, Any]]:
    print("\n" + "=" * 88)
    print(f"Frequency/file index fi = {fi}")
    print("=" * 88)

    A_path = FEM_MATRIX_DIR / f"A_revalued_512_{fi}.mtx"
    b_path = FEM_MATRIX_DIR / f"b_revalued_512_{fi}.mtx"
    b2_path = FEM_MATRIX_DIR / f"b2_revalued_512_{fi}.mtx"

    A = csc_matrix(sio.mmread(A_path)).toarray().astype(np.complex128)
    b_raw = (
        csc_matrix(sio.mmread(b_path))
        .toarray()
        .ravel()
        .astype(np.complex128)
    )
    b2_raw = (
        csc_matrix(sio.mmread(b2_path))
        .toarray()
        .ravel()
        .astype(np.complex128)
    )

    fem_context = fem_resource_context(A, b_raw, b2_raw)
    print_fem_resource_context(fem_context, "hadamard")

    ensure_power_of_two_dimension(b_raw, N_DATA_QUBITS)
    ensure_power_of_two_dimension(b2_raw, N_DATA_QUBITS)

    weight_path, minimum_training_error = find_best_weight_file(
        FEM_SOLUTION_DIR, fi, N_LAYERS
    )
    print(f"Loaded optimized weights: {weight_path}")
    print(f"Training error encoded in filename: {minimum_training_error:.8e}")

    ansatz = StrongEntangling_load(
        nqubits=N_DATA_QUBITS,
        nlayers=N_LAYERS,
        weights_name=str(weight_path),
    )
    weights = ansatz.init_weights()


    solver = FastSlowVQLS(A=A, b=b_raw.copy())
    solver.ansatz = ansatz
    solver.stateprep = MottonenStatePrep(wires=range(1, N_TOTAL_ORIGINAL))

    x_classic_raw = np.asarray(solver.solve_classic(), dtype=np.complex128)
    x_classic_norm = normalize_vector(x_classic_raw, "classical FEM solution")

    b_norm = float(np.linalg.norm(b_raw))
    b2_norm = float(np.linalg.norm(b2_raw))


    b0_norm = normalize_vector(b_raw, "normalized b")
    b20_norm = normalize_vector(b2_raw, "normalized b2")
    p1_state = b0_norm.conj().copy()
    p2_state = b20_norm.conj().copy()

    row_index, row_norms = select_reference_row(A, b_raw)
    row_raw = A[row_index, :].copy().reshape(-1)
    row_norm = float(row_norms[row_index])
    phi_row_state = normalize_vector(
        row_raw.conj(), "A(k,:)^H reference state"
    )
    b_k = complex(b_raw[row_index])


    Ai_legacy = row_raw.copy() / row_norm
    bi_legacy = complex(b0_norm[row_index])

    classic_Aix_legacy = complex(Ai_legacy.T @ x_classic_norm)
    legacy_classic_mag_scaled = float(
        abs(bi_legacy)
        / (
            max(abs(classic_Aix_legacy), OVERLAP_FLOOR)
            * np.linalg.norm(Ai_legacy)
            * np.linalg.norm(b0_norm)
        )
    )
    legacy_classic_bHx = complex(b0_norm.conj().T @ x_classic_norm)
    legacy_classic_b2Hx = complex(b20_norm.conj().T @ x_classic_norm)

    print(f"Selected reference row k = {row_index}")
    print(f"|b(k)| / ||A(k,:)|| = {abs(b_k) / row_norm:.8e}")

    postprocessor = GateLevelNoisyPostprocessor(
        ansatz=ansatz,
        weights=weights,
        n_data_qubits=N_DATA_QUBITS,
        state_prep_mode=STATE_PREP_MODE,
        sparse_threshold=SPARSE_THRESHOLD,
        auto_sparse_density_cutoff=AUTO_SPARSE_DENSITY_CUTOFF,
        validate=VALIDATE_COMPILED_CIRCUIT,
        validation_atol=VALIDATION_ATOL,
    )

    circuit_row = postprocessor.compile_reference_state(
        phi_row_state, label="A-row reference"
    )
    circuit_port1 = postprocessor.compile_reference_state(
        p1_state, label="port-1 vector"
    )
    circuit_port2 = postprocessor.compile_reference_state(
        p2_state, label="port-2 vector"
    )


    circuit_map = {
        "A_row": circuit_row,
        "Port_1": circuit_port1,
        "Port_2": circuit_port2,
    }
    current_resource_rows = make_circuit_resource_rows(fi, circuit_map, fem_context)
    CIRCUIT_RESOURCE_RECORDS.extend(current_resource_rows)
    print("\n[Hadamard-test native gate resources, oracle excluded]")
    for rr in current_resource_rows:
        print(
            f"  {rr['reference']:8s} {rr['component'].upper():2s}: "
            f"qubits={rr['n_qubits_in_circuit']}, "
            f"FEM={rr['fem_rows']}x{rr['fem_cols']}, "
            f"support={rr['reference_support_size']}, "
            f"1q={rr['one_qubit_gates']}, CNOT={rr['cnot_gates']}, "
            f"depth={rr['circuit_depth']}"
        )


    z_row_ansatz = complex(np.vdot(phi_row_state, postprocessor.ansatz_state_original))
    z_p1_ansatz = complex(np.vdot(p1_state, postprocessor.ansatz_state_original))
    z_p2_ansatz = complex(np.vdot(p2_state, postprocessor.ansatz_state_original))

    z_row_classic = complex(np.vdot(phi_row_state, x_classic_norm))
    z_p1_classic = complex(np.vdot(p1_state, x_classic_norm))
    z_p2_classic = complex(np.vdot(p2_state, x_classic_norm))

    ideal_reference = derive_scale_phase_and_port_projection(
        z_reference=z_row_ansatz,
        b_k=b_k,
        row_norm=row_norm,
        b_norm=b_norm,
        z_port=z_p1_ansatz,
        port_norm=b_norm,
    )
    ideal_port2 = derive_scale_phase_and_port_projection(
        z_reference=z_row_ansatz,
        b_k=b_k,
        row_norm=row_norm,
        b_norm=b_norm,
        z_port=z_p2_ansatz,
        port_norm=b2_norm,
    )

    rows: List[Dict[str, Any]] = []

    for case_index, noise in enumerate(noise_cases):
        print("\n" + "-" * 88)
        print(f"Noise case: {noise.label}")
        print(
            f"p1={noise.p1:.3e}, p2={noise.p2:.3e}, "
            f"amp_1q={noise.amp_1q:.3e}, phase_1q={noise.phase_1q:.3e}, "
            f"amp_2q={noise.amp_2q:.3e}, phase_2q={noise.phase_2q:.3e}, "
            f"readout={noise.readout_bitflip:.3e}, shots={noise.shots}"
        )


        seed_offset = 100000 * fi + 1000 * case_index
        row_noise = replace(
            noise,
            seed=None if noise.seed is None else noise.seed + seed_offset + 0,
        )
        p1_noise = replace(
            noise,
            seed=None if noise.seed is None else noise.seed + seed_offset + 100,
        )
        p2_noise = replace(
            noise,
            seed=None if noise.seed is None else noise.seed + seed_offset + 200,
        )

        est_row = circuit_row.run(row_noise, repeats=REPEATS_PER_NOISE_CASE)
        est_p1 = circuit_port1.run(p1_noise, repeats=REPEATS_PER_NOISE_CASE)
        est_p2 = circuit_port2.run(p2_noise, repeats=REPEATS_PER_NOISE_CASE)

        derived_p1 = derive_scale_phase_and_port_projection(
            z_reference=est_row.value,
            b_k=b_k,
            row_norm=row_norm,
            b_norm=b_norm,
            z_port=est_p1.value,
            port_norm=b_norm,
        )
        derived_p2 = derive_scale_phase_and_port_projection(
            z_reference=est_row.value,
            b_k=b_k,
            row_norm=row_norm,
            b_norm=b_norm,
            z_port=est_p2.value,
            port_norm=b2_norm,
        )


        legacy_x_mag_scaled_noisy = float(
            abs(bi_legacy)
            / (
                max(abs(est_row.value), OVERLAP_FLOOR)
                * np.linalg.norm(Ai_legacy)
                * np.linalg.norm(b0_norm)
            )
        )

        legacy_phase_diff2_noisy = float(
            np.angle(est_row.value) - np.angle(b0_norm[row_index])
        )

        legacy_11 = np.array(
            [
                legacy_classic_mag_scaled,
                legacy_classic_bHx.real,
                legacy_classic_bHx.imag,
                legacy_classic_b2Hx.real,
                legacy_classic_b2Hx.imag,
                legacy_x_mag_scaled_noisy,
                legacy_phase_diff2_noisy,
                est_p1.real,
                est_p1.imag,
                est_p2.real,
                est_p2.imag,
            ],
            dtype=float,
        )

        phase_error = wrap_phase(
            derived_p1["global_phase_rad"]
            - ideal_reference["global_phase_rad"]
        )

        print(
            "<A-row^H|psi>: "
            f"{est_row.real:+.8e} {est_row.imag:+.8e}j, "
            f"|z|={est_row.magnitude:.8e}, "
            f"phase/pi={est_row.phase_over_pi:+.8e}"
        )
        print(
            f"mu={derived_p1['mu']:.8e}, "
            f"global phase/pi={derived_p1['global_phase_over_pi']:+.8e}"
        )
        print(
            "corrected port-1 projection: "
            f"|p1^H x|={derived_p1['port_projection_magnitude']:.8e}, "
            f"phase/pi={derived_p1['port_projection_phase_over_pi']:+.8e}"
        )
        print(
            "corrected port-2 projection: "
            f"|p2^H x|={derived_p2['port_projection_magnitude']:.8e}, "
            f"phase/pi={derived_p2['port_projection_phase_over_pi']:+.8e}"
        )

        row: Dict[str, Any] = {
            "fi": fi,
            "selected_row": row_index,

            **{f"legacy_col{i + 1}": float(legacy_11[i]) for i in range(11)},
            "weight_file": str(weight_path),
            "minimum_training_error": minimum_training_error,
            "b_norm": b_norm,
            "b2_norm": b2_norm,
            "row_norm": row_norm,
            "b_k_real": b_k.real,
            "b_k_imag": b_k.imag,
            "b_k_magnitude": abs(b_k),
            "ansatz_zrow_real": z_row_ansatz.real,
            "ansatz_zrow_imag": z_row_ansatz.imag,
            "ansatz_zp1_real": z_p1_ansatz.real,
            "ansatz_zp1_imag": z_p1_ansatz.imag,
            "ansatz_zp2_real": z_p2_ansatz.real,
            "ansatz_zp2_imag": z_p2_ansatz.imag,
            "classic_zrow_real": z_row_classic.real,
            "classic_zrow_imag": z_row_classic.imag,
            "classic_zp1_real": z_p1_classic.real,
            "classic_zp1_imag": z_p1_classic.imag,
            "classic_zp2_real": z_p2_classic.real,
            "classic_zp2_imag": z_p2_classic.imag,
            **noise_to_flat_dict(noise),
            **estimate_to_flat_dict("row", est_row),
            **estimate_to_flat_dict("port1", est_p1),
            **estimate_to_flat_dict("port2", est_p2),
            "mu": derived_p1["mu"],
            "global_phase_rad": derived_p1["global_phase_rad"],
            "global_phase_over_pi": derived_p1["global_phase_over_pi"],
            "port1_projection_real": derived_p1["port_projection_real"],
            "port1_projection_imag": derived_p1["port_projection_imag"],
            "port1_projection_magnitude": derived_p1[
                "port_projection_magnitude"
            ],
            "port1_projection_phase_rad": derived_p1[
                "port_projection_phase_rad"
            ],
            "port1_projection_phase_over_pi": derived_p1[
                "port_projection_phase_over_pi"
            ],
            "port2_projection_real": derived_p2["port_projection_real"],
            "port2_projection_imag": derived_p2["port_projection_imag"],
            "port2_projection_magnitude": derived_p2[
                "port_projection_magnitude"
            ],
            "port2_projection_phase_rad": derived_p2[
                "port_projection_phase_rad"
            ],
            "port2_projection_phase_over_pi": derived_p2[
                "port_projection_phase_over_pi"
            ],

            "error_zrow_abs_vs_ansatz": abs(est_row.value - z_row_ansatz),
            "error_zp1_abs_vs_ansatz": abs(est_p1.value - z_p1_ansatz),
            "error_zp2_abs_vs_ansatz": abs(est_p2.value - z_p2_ansatz),
            "error_mu_relative_vs_ansatz": safe_relative_error(
                derived_p1["mu"], ideal_reference["mu"]
            ),
            "error_global_phase_rad_vs_ansatz": phase_error,
            "error_global_phase_abs_vs_ansatz": abs(phase_error),
            "error_port1_projection_abs_vs_ansatz": abs(
                complex(
                    derived_p1["port_projection_real"],
                    derived_p1["port_projection_imag"],
                )
                - complex(
                    ideal_reference["port_projection_real"],
                    ideal_reference["port_projection_imag"],
                )
            ),
            "error_port2_projection_abs_vs_ansatz": abs(
                complex(
                    derived_p2["port_projection_real"],
                    derived_p2["port_projection_imag"],
                )
                - complex(
                    ideal_port2["port_projection_real"],
                    ideal_port2["port_projection_imag"],
                )
            ),
        }

        for name, circ in circuit_map.items():
            for component, res in (("re", circ.resources_re), ("im", circ.resources_im)):
                prefix = f"{name}_{component}"
                row[f"{prefix}_n1q"] = res.n_one_qubit_gates
                row[f"{prefix}_ncnot"] = res.n_cnot
                row[f"{prefix}_depth"] = res.depth


        raw_expectations = {
            "A_row_Re": est_row.raw_real,
            "A_row_Im": est_row.raw_imag,
            "Port_1_Re": est_p1.raw_real,
            "Port_1_Im": est_p1.raw_imag,
            "Port_2_Re": est_p2.raw_real,
            "Port_2_Im": est_p2.raw_imag,
        }
        MEASUREMENT_RECORDS.append({
            "fi": fi,
            "selected_row": row_index,
            "noise_label": noise.label,
            "noise_shots": noise.shots,
            "amp_1q": noise.amp_1q, "phase_1q": noise.phase_1q,
            "amp_2q": noise.amp_2q, "phase_2q": noise.phase_2q,
            "p1": noise.p1, "p2": noise.p2,
            **{f"expZ_{key}": val for key, val in raw_expectations.items()},
            **{f"P_plus_{key}": (1.0 + val) / 2.0 for key, val in raw_expectations.items()},
            **{f"P_minus_{key}": (1.0 - val) / 2.0 for key, val in raw_expectations.items()},
            "phase_correction_A_row_real": float(circuit_row.synthesis_phase_correction.real),
            "phase_correction_A_row_imag": float(circuit_row.synthesis_phase_correction.imag),
            "phase_correction_Port_1_real": float(circuit_port1.synthesis_phase_correction.real),
            "phase_correction_Port_1_imag": float(circuit_port1.synthesis_phase_correction.imag),
            "phase_correction_Port_2_real": float(circuit_port2.synthesis_phase_correction.real),
            "phase_correction_Port_2_imag": float(circuit_port2.synthesis_phase_correction.imag),
            "b_k_real": b_k.real, "b_k_imag": b_k.imag,
            "row_norm": row_norm, "b_norm": b_norm, "b2_norm": b2_norm,
        })
        rows.append(row)

    return rows


def _sanitize_label(label: str) -> str:

    keep = []
    for ch in str(label):
        if ch.isalnum() or ch in ("-", "_", "."):
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep)


def initialize_legacy_matrices(
    noise_cases: Sequence[NoiseConfig],
) -> Dict[str, np.ndarray]:


    mats = {
        case.label: np.zeros((LEGACY_N_ROWS, LEGACY_N_COLS), dtype=float)
        for case in noise_cases
    }

    if COPY_CLASSICAL_COLUMNS_FROM_BASELINE and LEGACY_BASELINE_FILE.exists():
        baseline = np.loadtxt(LEGACY_BASELINE_FILE, delimiter=",")
        if baseline.shape != (LEGACY_N_ROWS, LEGACY_N_COLS):
            raise ValueError(
                f"{LEGACY_BASELINE_FILE} must have shape "
                f"({LEGACY_N_ROWS}, {LEGACY_N_COLS}), got {baseline.shape}."
            )
        for mat in mats.values():
            mat[:, 0:5] = baseline[:, 0:5]
        print(
            "Copied legacy classical columns 1--5 verbatim from: "
            f"{LEGACY_BASELINE_FILE.resolve()}"
        )
    else:
        print(
            "Legacy baseline file was not copied; columns 1--5 will be "
            "recomputed at each active frequency with the old formulas."
        )

    return mats


def update_legacy_matrices(
    mats: Dict[str, np.ndarray],
    rows: Sequence[Dict[str, Any]],
) -> None:

    for row in rows:
        label = str(row["noise_label"])
        fi = int(row["fi"])
        if label not in mats:
            raise KeyError(f"Noise label {label!r} was not initialized.")
        if not 1 <= fi <= LEGACY_N_ROWS:
            raise IndexError(f"fi={fi} cannot be stored in {LEGACY_N_ROWS} rows.")
        values = np.array(
            [float(row[f"legacy_col{i}"]) for i in range(1, 12)],
            dtype=float,
        )


        if COPY_CLASSICAL_COLUMNS_FROM_BASELINE and LEGACY_BASELINE_FILE.exists():
            mats[label][fi - 1, 5:11] = values[5:11]
        else:
            mats[label][fi - 1, :] = values


def write_legacy_outputs(
    mats: Dict[str, np.ndarray],
    noise_cases: Sequence[NoiseConfig],
) -> None:


    LEGACY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    case_by_label = {case.label: case for case in noise_cases}
    for label, mat in mats.items():
        case = case_by_label[label]
        suffix = (
            f"{_sanitize_label(label)}"
            f"_p1_{case.p1:.3e}_p2_{case.p2:.3e}"
        )
        path = LEGACY_OUTPUT_DIR / f"{LEGACY_OUTPUT_PREFIX}_{suffix}.txt"
        np.savetxt(path, mat, delimiter=",")
        print(f"Legacy 63x11 output saved: {path.resolve()}")

        if label == MATLAB_EXPORT_NOISE_LABEL:
            np.savetxt(MATLAB_COMPAT_FILE, mat, delimiter=",")
            print(
                "MATLAB-direct input saved: "
                f"{MATLAB_COMPAT_FILE.resolve()}  "
                f"(noise label={label}, p1={case.p1:.3e}, p2={case.p2:.3e})"
            )


def main() -> None:
    print(f"PennyLane version: {qml.__version__}")
    print(f"State preparation mode: {STATE_PREP_MODE}")
    print(f"Sparse threshold: {SPARSE_THRESHOLD:.3e}")
    print(f"1q damping = {ONE_QUBIT_NOISE_RATIO:.2g} x CNOT-wire damping (per channel)")


    noise_cases = NOISE_CASES

    if MATLAB_EXPORT_NOISE_LABEL not in {case.label for case in noise_cases}:
        warnings.warn(
            f"MATLAB_EXPORT_NOISE_LABEL={MATLAB_EXPORT_NOISE_LABEL!r} is not "
            "present in NOISE_CASES, so s_factor_ridge_VQA.txt will not be written."
        )

    legacy_mats = initialize_legacy_matrices(noise_cases)
    all_rows: List[Dict[str, Any]] = []
    for fi in FREQUENCY_INDICES:
        freq_start_time = time.perf_counter()
        frequency_rows = run_one_frequency(int(fi), noise_cases)
        all_rows.extend(frequency_rows)
        update_legacy_matrices(legacy_mats, frequency_rows)


        write_rows_to_csv(OUTPUT_CSV, all_rows)
        write_rows_to_csv(RESOURCE_OUTPUT_CSV, CIRCUIT_RESOURCE_RECORDS)
        write_rows_to_csv(MEASUREMENT_CSV, MEASUREMENT_RECORDS)
        write_legacy_outputs(legacy_mats, noise_cases)
        print(f"Intermediate detailed results saved to: {OUTPUT_CSV.resolve()}")


        freq_elapsed = time.perf_counter() - freq_start_time

        print("\n" + "=" * 88)
        print(
            f"[Runtime] fi={fi} completed in "
            f"{freq_elapsed:.2f} s "
            f"({freq_elapsed / 60.0:.2f} min)"
        )
        print("=" * 88)

    print("\nCompleted all requested frequency and noise cases.")
    print(f"Final detailed CSV: {OUTPUT_CSV.resolve()}")
    print(f"Raw Hadamard expectations CSV: {MEASUREMENT_CSV.resolve()}")
    print(f"Six Re/Im circuit resources per frequency: {RESOURCE_OUTPUT_CSV.resolve()}")
    print(f"Legacy output directory: {LEGACY_OUTPUT_DIR.resolve()}")
    if MATLAB_EXPORT_NOISE_LABEL in legacy_mats:
        print(f"MATLAB can directly load: {MATLAB_COMPAT_FILE.resolve()}")


if __name__ == "__main__":
    main()
