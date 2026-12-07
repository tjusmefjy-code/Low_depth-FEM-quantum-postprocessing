# FEM rectangle quantum postprocessing

This package runs the Hadamard-test and fully ancilla-free projection methods. MATLAB assembles the 506-DOF straight ridge waveguide on `Rectangle_ridge_size20.msh` and pads the linear system to 512 dimensions. It applies a shared ordering to both dimensions of the matrix and to both port vectors. Both Python postprocessors prepare each reference state directly in this basis.

## Run postprocessing

From this folder, using Python 3.12:

```text
python -m pip install -r requirements.txt
python conventionalmethod_FEM_Postprocess_IdealPermutation_Assisted_v5_Noise_10-4_SAVE_PROB_RESOURCE_LOG.py
python proposedmethod_FEM_Postprocess_FullyAncillaFree_AmpPhaseSplit_v14_1qNoise10-4_SAVE_PROB_RESOURCE_LOG_FIXED.py
```

The scripts read the exported matrices and the new 86-layer SEA weights from the single-frequency directories with the `_matlab` suffix. Output CSV schemas, console resource fields, and the legacy 63-by-11 text layout are retained. The optional MATLAB compatibility export still requires a matching noise label.

## Regenerate inputs

Run this in MATLAB from the package root:

```matlab
addpath(fullfile(pwd,'matlab'));
Bend_FEM_Conditions_VQA(fullfile(pwd,'matlab'), fullfile(pwd,'FEM_matrix_single_frequency_matlab'));
```

The MATLAB copy uses the straight-waveguide port integrals and dimensions with the selected mesh. The original sources outside this package were preserved. Train with `python train_single_frequency.py`. The trainer uses the existing FastSlowVQLS solver, SEA ansatz, Adam optimizer and a historical weight file as initialization. The optional `--statevector` route evaluates the same local cost by contracting the statevector and checks agreement with the original solver cost.

## Simulation and comparison

Default noisy postprocessing uses PennyLane's exact mixed-state simulator with `shots=None`. Ideal overlap tests use statevector simulation. A shared basis reordering preserves the classical solution and corresponding ideal overlaps when the solution and references transform together. 

## Single-frequency verification

The demo runs a comparative experiment at a single frequency point. It reports the runtime, projection circuit configurations, gate counts, and circuit depths for that frequency point. These results verify the comparative performance of the proposed method.
