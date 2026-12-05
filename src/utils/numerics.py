"""Numerical validation and normalization shared by the PennyLane solvers."""

from __future__ import annotations

import numpy as np


def is_power_of_two(value: int) -> bool:
    """Return whether *value* is a positive power of two."""

    return value > 0 and value & (value - 1) == 0


def normalize_vector(vector, *, name: str = "vector") -> np.ndarray:
    """Return a complex, unit-norm copy of a one-dimensional vector."""

    result = np.asarray(vector, dtype=np.complex128).reshape(-1)
    norm = np.linalg.norm(result)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError(f"{name} must have a finite, non-zero norm")
    return result / norm


def validate_linear_system(matrix, vector) -> tuple[np.ndarray, np.ndarray]:
    """Validate and copy an ``A x = b`` system used by amplitude encoding."""

    matrix_array = np.asarray(matrix, dtype=np.complex128)
    vector_array = np.asarray(vector, dtype=np.complex128).reshape(-1)
    if matrix_array.ndim != 2 or matrix_array.shape[0] != matrix_array.shape[1]:
        raise ValueError("A must be a square two-dimensional matrix")
    if matrix_array.shape[0] != vector_array.size:
        raise ValueError("A and b have incompatible dimensions")
    if not is_power_of_two(vector_array.size):
        raise ValueError("len(b) must be a power of two for amplitude encoding")
    if not np.all(np.isfinite(matrix_array)) or not np.all(np.isfinite(vector_array)):
        raise ValueError("A and b must contain only finite values")
    return matrix_array.copy(), vector_array.copy()


def compute_max_norm_with_power(matrix, n: int = 1) -> float:
    """Return the larger induced 1-norm of ``A A†`` and ``A† A``.

    This preserves the scaling convention used by the original experiment
    scripts while centralizing its implementation.
    """

    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    matrix_array = np.asarray(matrix, dtype=np.complex128)
    if matrix_array.ndim != 2 or matrix_array.shape[0] != matrix_array.shape[1]:
        raise ValueError("matrix must be square")
    powered = np.linalg.matrix_power(matrix_array, n) if n != 1 else matrix_array
    dagger = powered.conj().T
    return float(max(np.linalg.norm(powered @ dagger, 1), np.linalg.norm(dagger @ powered, 1)))


def pad_matrix_to_power_of_two(matrix) -> tuple[np.ndarray, int, int]:
    """Zero-pad a square matrix and return ``(matrix, n_qubits, old_size)``."""

    matrix_array = np.asarray(matrix)
    if matrix_array.ndim != 2 or matrix_array.shape[0] != matrix_array.shape[1]:
        raise ValueError("matrix must be square")
    old_size = matrix_array.shape[0]
    n_qubits = max(1, int(np.ceil(np.log2(max(old_size, 1)))))
    size = 2**n_qubits
    padded = np.zeros((size, size), dtype=matrix_array.dtype)
    padded[:old_size, :old_size] = matrix_array
    return padded, n_qubits, old_size

