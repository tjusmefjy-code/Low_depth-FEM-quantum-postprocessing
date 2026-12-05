import argparse
from pathlib import Path

import numpy as np
import pennylane as qml
from scipy.io import mmread

from FEM_Rectangle.vqls_fast_slow_BlockEncode_A512_main import (
    AdamQML,
    FastSlowVQLS,
    MottonenStatePrep,
    StrongEntangling_load,
)

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=1200)
parser.add_argument("--statevector", action="store_true")
args = parser.parse_args()
if args.epochs < 1:
    parser.error("--epochs must be positive")

root = Path(__file__).resolve().parent
data = root / "FEM_matrix_single_frequency_matlab"
output = root / "FEM_solution_single_frequency_matlab"
output.mkdir(exist_ok=True)

with (data / "A_revalued_512_1.mtx").open("rb") as stream:
    matrix = mmread(stream).toarray()
with (data / "b_revalued_512_1.mtx").open("rb") as stream:
    rhs = mmread(stream).toarray().ravel()

warm_start = min((root / "FEM_solution").glob("wopts_Adam_1_Layers86_*.npy"))
solver = FastSlowVQLS(A=matrix, b=rhs)
ansatz = StrongEntangling_load(nqubits=9, nlayers=86, weights_name=str(warm_start))
optimizer = AdamQML(eta=0.0008)
stateprep = MottonenStatePrep(wires=range(1, 10))
checkpoint = str(output / "wopts_Adam_1_checkpoint")
if args.statevector:
    solver.ansatz = ansatz
    solver.stateprep = stateprep
    from pennylane.devices.qubit import apply_operation

    wires = range(9)
    prep_ops = qml.MottonenStatePreparation(rhs / np.linalg.norm(rhs), wires=wires).decomposition()
    transformed_columns = matrix.T.reshape((512,) + (2,) * 9)
    for operation in reversed(prep_ops):
        transformed_columns = apply_operation(
            qml.adjoint(operation, lazy=False), transformed_columns, is_state_batched=True
        )
    transformed_matrix = transformed_columns.reshape(512, 512).T
    local_penalties = np.array([index.bit_count() / 9 for index in range(512)])
    numerator = transformed_matrix.conj().T @ (local_penalties[:, None] * transformed_matrix)
    denominator = matrix.conj().T @ matrix

    @qml.qnode(qml.device("lightning.qubit", wires=9), interface="autograd", diff_method="adjoint")
    def expectations(weights):
        ansatz.vqc(weights, offset=0)
        return (
            qml.expval(qml.Hermitian(numerator, wires=wires)),
            qml.expval(qml.Hermitian(denominator, wires=wires)),
        )

    def statevector_cost(weights):
        penalty, norm_squared = expectations(weights)
        return penalty / norm_squared

    initial = ansatz.init_weights()
    np.testing.assert_allclose(statevector_cost(initial), solver.cost(initial), atol=1e-9, rtol=0)
    weights, history, _ = optimizer.optimize(
        func=statevector_cost, w=initial, epochs=args.epochs, tol=1e-6, savefile=checkpoint
    )
    cost = float(solver.cost(weights))
    np.testing.assert_allclose(cost, statevector_cost(weights), atol=1e-9, rtol=0)
else:
    weights, history = solver.opt(
        optimizer=optimizer, ansatz=ansatz, stateprep=stateprep,
        epochs=args.epochs, tol=1e-6, savefile=checkpoint,
    )
    cost = float(solver.cost(weights))
if not np.isfinite(cost):
    raise RuntimeError(f"Invalid final VQLS cost {cost}")
destination = output / f"wopts_Adam_1_Layers86_{cost:.8f}.npy"
np.save(destination, np.asarray(weights))
print(f"Saved {destination.name} after {len(history)} optimization steps. Cost = {cost:.10g}")
