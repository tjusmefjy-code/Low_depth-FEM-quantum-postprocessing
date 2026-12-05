"""Public utility surface for the PennyLane implementation."""

from .devices import get_pennylane_device, get_torch_device
from .embedding import (
    AmplitudeEmbedding,
    MottonenStatePrep,
    SparseAmplitudeEmbedding,
    SparseStatePrep,
    SparseStatePrepReport,
    StatePrep,
)
from .numerics import (
    compute_max_norm_with_power,
    is_power_of_two,
    normalize_vector,
    pad_matrix_to_power_of_two,
    validate_linear_system,
)

__all__ = [
    "AmplitudeEmbedding",
    "MottonenStatePrep",
    "SparseAmplitudeEmbedding",
    "SparseStatePrep",
    "SparseStatePrepReport",
    "StatePrep",
    "compute_max_norm_with_power",
    "get_pennylane_device",
    "get_torch_device",
    "is_power_of_two",
    "normalize_vector",
    "pad_matrix_to_power_of_two",
    "validate_linear_system",
]
