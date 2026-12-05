"""Centralized PennyLane and PyTorch device selection."""

from __future__ import annotations

import pennylane as qml


def get_torch_device(use_gpu: bool = True, *, verbose: bool = False):
    """Return a CUDA device when requested and available, otherwise CPU."""

    import torch

    enabled = bool(use_gpu and torch.cuda.is_available())
    device = torch.device("cuda" if enabled else "cpu")
    if verbose:
        if enabled:
            print(f"[GPU] CUDA available: {torch.cuda.get_device_name(device)}")
        else:
            print("[CPU] CUDA unavailable or disabled")
    return device


def get_pennylane_device(
    nqubits: int,
    *,
    use_gpu: bool = True,
    shots: int | None = None,
    verbose: bool = False,
):
    """Create a PennyLane simulator with a deterministic CPU fallback."""

    if nqubits < 1:
        raise ValueError("nqubits must be positive")

    if use_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                device = qml.device("lightning.gpu", wires=nqubits, shots=shots)
                if verbose:
                    print(f"[GPU] lightning.gpu (wires={nqubits})")
                return device
        except (ImportError, RuntimeError, qml.DeviceError):
            pass

    try:
        device = qml.device("lightning.qubit", wires=nqubits, shots=shots)
        name = "lightning.qubit"
    except (ImportError, RuntimeError, qml.DeviceError):
        device = qml.device("default.qubit", wires=nqubits, shots=shots)
        name = "default.qubit"
    if verbose:
        print(f"[CPU] {name} (wires={nqubits})")
    return device

