# FEM rectangle quantum postprocessing

This package runs the Hadamard-test and fully ancilla-free projection methods at frequency index 1 (22 GHz). MATLAB assembles the 506-DOF straight ridge waveguide on `Rectangle_ridge_size20.msh` and pads the linear system to 512 dimensions. It applies a shared ordering to both dimensions of the matrix and to both port vectors. The 1-based order is recorded in `FEM_matrix_single_frequency_matlab/basis_order_1.csv`. Both Python postprocessors prepare each reference state directly in this basis.

## Run postprocessing

From this folder, using Python 3.12:

```text
python -m pip install -r requirements.txt
python conventionalmethod_FEM_Postprocess_IdealPermutation_Assisted_v5_Noise_10-4_SAVE_PROB_RESOURCE_LOG.py
python proposedmethod_FEM_Postprocess_FullyAncillaFree_AmpPhaseSplit_v14_1qNoise10-4_SAVE_PROB_RESOURCE_LOG_FIXED.py
```

The scripts read the exported matrices and the new 86-layer SEA weights from the single-frequency directories with the `_matlab` suffix. Output CSV schemas, console resource fields, and the legacy 63-by-11 text layout are retained. Only the first frequency row is evaluated. The optional MATLAB compatibility export still requires a matching noise label.

## Regenerate inputs

Run this in MATLAB from the package root:

```matlab
addpath(fullfile(pwd,'matlab'));
Bend_FEM_Conditions_VQA(fullfile(pwd,'matlab'), fullfile(pwd,'FEM_matrix_single_frequency_matlab'));
```

The MATLAB copy uses the straight-waveguide port integrals and dimensions with the selected mesh. The original sources outside this package were preserved. Train with `python train_single_frequency.py`. The trainer uses the existing FastSlowVQLS solver, SEA ansatz, Adam optimizer and a historical weight file as initialization. The optional `--statevector` route evaluates the same local cost by contracting the statevector and checks agreement with the original solver cost.

## Simulation and comparison

Default noisy postprocessing uses PennyLane's exact mixed-state simulator with `shots=None`. Ideal overlap tests use statevector simulation. A shared basis reordering preserves the classical solution and corresponding ideal overlaps when the solution and references transform together. Retraining the variational state and changing the reference preparation circuits change the conditions for comparing noisy results. The existing CSVs in `reference_results/` describe earlier configurations. They contain numerical and circuit-resource data, and the original paired timings are needed to verify the reported 66? speedup.

## Single-frequency verification

The included weight file was generated using `python train_single_frequency.py --statevector --epochs 600`. The original VQLS circuit reevaluated the final local cost as 0.003696045226. Training stopped at the 600-step budget. The target cost of 1e-6 was not reached.
