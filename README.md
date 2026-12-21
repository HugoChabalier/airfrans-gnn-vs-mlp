# Predicting airfoil drag: field-predicting GNN vs. direct MLP

[![tests](https://github.com/HugoChabalier/airfrans-gnn-vs-mlp/actions/workflows/tests.yml/badge.svg)](https://github.com/HugoChabalier/airfrans-gnn-vs-mlp/actions/workflows/tests.yml)

A neural network can replace a CFD run in two ways: predict the whole flow field and integrate the
forces from it, or predict the forces directly. This project compares both on
[AirfRANS](https://arxiv.org/abs/2212.07564) (NeurIPS 2022 Datasets & Benchmarks), a set of 1000
RANS simulations of 2D airfoils with about 180k mesh nodes each.

**Main result: a flow field that looks right can still give useless drag.** The GNN predicts velocity
to about 6-12 % and ranks airfoils by lift almost perfectly, but its drag is worse than always
answering with the average drag. A small MLP that predicts the coefficients directly is within 1.1 %.

![CFD, GNN prediction and error for one test airfoil](results/gnn_full_fields.png)

## Results

Test-set drag, by task. rho is the Spearman rank correlation (1 = perfect ranking of designs).

| Task | What it tests | MLP Cd error | GNN Cd error | MLP rho | GNN rho | GNN lift rho |
|---|---|---|---|---|---|---|
| `full` | 800 training simulations | **1.1 %** | 67.5 % | 0.997 | 0.287 | 0.993 |
| `scarce` | 200 training simulations | **2.3 %** | 129 % | 0.996 | -0.017 | 0.987 |
| `reynolds` | Reynolds numbers outside the training range | **11.8 %** | 86.7 % | 0.869 | -0.078 | 0.985 |
| `aoa` | angles of attack outside the training range | **3.2 %** | 89.1 % | 0.949 | -0.072 | 0.963 |

![Predicted against true drag for both models on the four tasks](results/report/fig_parity.png)

### Why the GNN fails on drag

* **Pressure is the main cause.** On `full`, the mean error is 9.3e-3 on the pressure part of Cd and
  1.0e-3 on the viscous part, for a mean Cd of 1.3e-2. The pressure part dominates on every task;
  `scarce` is the only one where the viscous part is also large (8.9e-3 against 1.27e-2).
* **Drag is a small difference between large forces.** Suction and pressure on the front and rear of
  the airfoil nearly cancel, so small errors in surface pressure become large errors in drag. Lift
  does not have this problem, which is why it is ranked well by the same model.
* **The loss does not target the surface.** It is a plain mean over all nodes, and only the surface
  nodes matter for pressure drag. This is my leading explanation, not something I have tested yet.

The AirfRANS paper reports the same weakness: its four field-predicting baselines have a drag rank
correlation between -0.30 and -0.02. The authors point to wall shear as the main difficulty, whereas
here it is pressure. The numbers are not directly comparable, because the reference coefficients and
training setup differ.

### Limits

* One training seed per model, so there are no error bars yet. `--seed` and `seeds.py` are there to
  add them.
* The MLP only returns two numbers, and only for airfoils described by its 32 shape parameters. The
  GNN gives the full field, which is what an engineer needs to understand *why* a design is good.
* Under Reynolds extrapolation the MLP overpredicts some low-drag cases several times over.

### Next steps

1. Weight the loss towards surface nodes and check whether the pressure drag error falls.
2. Replace local message passing with a transformer-style model (e.g. Transolver), since surface
   pressure depends on the whole flow and not only on nearby nodes.
3. Run several seeds of both.

All tables and figures: [`results/report/results.md`](results/report/results.md).

## Models

* **GNN** (`train_gnn.py`): message passing on k-NN graphs of the CFD mesh. It predicts velocity
  `(u_x, u_y)`, pressure `p/rho` and turbulent viscosity `nut` at every node; drag and lift come from
  integrating the predicted surface pressure and wall shear.
* **MLP** (`train_mlp.py`): `(U_inf, angle of attack, airfoil shape descriptor) -> (Cd, Cl)`.

10 % of each training set is held out for model selection.

## Method notes

* **Reference Cd/Cl.** The PyG release of AirfRANS contains no force coefficients, so they are
  computed from the full-resolution CFD fields: pressure integrated over the airfoil plus wall
  shear `nu * u_t / d` from the first off-wall node (the mesh is wall-resolved, y+ ~ 1).
  Surface points are ordered into a closed loop by splitting upper/lower sides with the sign of
  the surface normal, which is robust for thin, highly cambered airfoils.
* **Graphs.** Each mesh is stored with 32k nodes (all surface nodes and their first off-wall
  neighbours always kept, so forces can be recomputed exactly). During training a random
  16k-node subset is drawn each time and connected as a k-NN graph (k = 12) with scale-free
  edge features (unit direction, log distance).
* **Targets** are non-dimensionalised by the inlet speed (`u/U`, `Cp`, `nut/nu`) and standardised.

## Files

| File | Role |
|---|---|
| `common.py` | paths, force-coefficient integration, geometry descriptor, graph dataset |
| `prepare_data.py` | download AirfRANS (4.5 GB) and convert to compact per-simulation files |
| `train_mlp.py`, `train_gnn.py` | models; test predictions go to `results/` |
| `compare.py` | MLP vs GNN for one task |
| `analyze.py` | GNN drag error split into pressure / viscous parts for one task |
| `report.py` | all tasks: tables + figures in `results/report/` |
| `seeds.py` | mean and standard deviation over training seeds |
| `tests/` | force integration checked against analytical cases, graph construction, model, published tables |
| `hpc/` | PBS job scripts for the Cranfield Crescent2 cluster |

Data location is set by the `AIRFRANS_DATA` environment variable (default `~/data/airfrans`).

## Reproducing

### On a PBS cluster (Crescent2)

```bash
bash hpc/setup_env.sh                      # login node: conda env + data download
qsub hpc/prepare.pbs                       # preprocessing (CPU)
qsub hpc/gpu_check.pbs                     # optional: check the GPU works
for t in full scarce reynolds aoa; do qsub -v TASK=$t hpc/train.pbs; done
python report.py                           # after all jobs have finished

# optional: more seeds, then mean and standard deviation
for s in 1 2; do qsub -v TASK=full,SEED=$s hpc/train.pbs; done
python seeds.py
```

PyTorch is pinned to 2.5.1 + CUDA 12.1 because the GPU nodes run NVIDIA driver 530.

### Locally (CPU)

With Python 3.11:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python prepare_data.py --delete-raw   # ~13 GB disk at peak, ~1.5 GB after
python train_mlp.py --task full
python train_gnn.py --task full --epochs 40
python report.py
```

### Tests

No dataset or GPU needed:

```bash
pip install pytest
python -m pytest
```

## Data and citation

The AirfRANS dataset is released under the [ODbL v1.0](https://opendatacommons.org/licenses/odbl/1-0/)
license and is **not** included in this repository. If you use it, cite:

> F. Bonnet, J. A. Mazari, P. Cinnella, P. Gallinari. *AirfRANS: High Fidelity Computational Fluid
> Dynamics Dataset for Approximating Reynolds-Averaged Navier-Stokes Solutions.* NeurIPS 2022
> Datasets and Benchmarks Track.
