# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## What this project is

`graph_diffusion` implements **denoising diffusion probabilistic models (DDPM, Ho et al. 2020) on graph node features** using PyTorch and PyTorch Geometric. The primary deliverable is a radial shape generator — diffusing the radius field `r(θ)` of Fourier-perturbed unit circles — with the long-term goal of applying the same pipeline to aerodynamic mesh data (CFD).

---

## Commands

```bash
# Install (use uv)
uv pip install -e ".[dev]"

# Run all tests with coverage
pytest tests/ --cov=graph_diffusion --cov-report=term-missing

# Run a single test file
pytest tests/test_mlp.py -v

# Run a single test by name
pytest tests/test_graph_diffusion_model.py::test_compute_loss -v

# Lint
ruff check src/ tests/

# Format
black src/ tests/ && ruff check --fix src/ tests/

# Type check (strict)
mypy src/graph_diffusion

# Train aerodynamic shape generation
python train.py --config configs/EXP-010_ellipse_data_pipeline.yaml --epochs 200 --device cuda --output outputs/EXP-010/generated_shapes.png

# Post-process / evaluate a checkpoint
python scripts/postprocess_ellipse.py --checkpoint outputs/<run>/checkpoint.pt --config configs/EXP-010_ellipse_data_pipeline.yaml

# Multi-GPU training
torchrun --standalone --nproc_per_node=4 train_ddp.py --config configs/default.yaml --epochs 100 --amp

# Remote single-GPU queue on labcomp (GTX 1060 6 GB, sm_61 Pascal, Tailscale task-spooler)
~/Projects-Local/backup/labjob.sh status
~/Projects-Local/backup/labjob.sh submit -L <label> "<cmd>"
~/Projects-Local/backup/labjob.sh logs [id]
~/Projects-Local/backup/labjob.sh history
~/Projects-Local/backup/labjob.sh pull-outputs [-n]
# NOTE: labcomp uses torch 2.8.0+cu126 (sm_61 support) with UV_NO_SYNC=1 in Work/dgn_env.sh.
# NEVER run `uv sync` on labcomp (uv.lock pins cu128, which lacks Pascal kernels).
```

Pre-commit quality gate (all must pass before committing):
```bash
uv run pytest tests/ -q && uv run ruff check src/ tests/ && uv run black --check src/ tests/ && uv run mypy src/
```

---

## Architecture

Three sub-packages with a **strict one-way dependency DAG**:

```
data/          ← no imports from model/ or building_blocks/
building_blocks/ ← no imports from model/ or data/
model/         ← imports from building_blocks/ ONLY, never from data/
```

### `building_blocks/`
- **`MLP`** — fully-connected MLP with optional LayerNorm, residual connection (active only when `in_dim == out_dim`), and configurable activation (`silu` | `relu` | `gelu`).
- **`SinusoidalTimeEmbedding`** — maps timestep `t` to sinusoidal features then projects via MLP; used to inject temporal conditioning into the global attribute `u`.
- **`NoiseSchedule`** — pre-computes all DDPM schedule buffers (`betas`, `alphas_cumprod`, etc.) registered via `nn.Module.register_buffer` so they move with `.to(device)` and are saved in checkpoints. Supports `"linear"` and `"cosine"` schedules.
- **`GraphNetworkBlock`** — full Battaglia et al. (2018) GN block: `EdgeModel (φ^e) → NodeModel (φ^v) → GlobalModel (φ^u)`. Each sub-model is optional. Uses `torch_scatter.scatter` directly for aggregations.

### `model/`
- **`ScoreNetwork`** — takes a noisy graph `(G_t, t)` and predicts the noise `ε`. Time embedding is injected into the global attribute `u` (not concatenated to every node), which then propagates through the `GlobalModel → NodeModel` pathway. Stacks `n_layers` of `GraphNetworkBlock`.
- **`GraphDiffusionModel`** — top-level DDPM: owns `forward_diffusion()` (samples `x_t`), `compute_loss()` (MSE on noise prediction), and `sample()` (reverse diffusion from `x_T ~ N(0,I)`). The `sampler` argument is the extension point for DDIM/SDE.

### `data/`
- **`BaseGraphDataset`** (`InMemoryDataset`, `base_dataset.py`) — abstract base; subclasses implement `_build_graphs() -> list[Data]`.
- **`pOnEllipseDataset`** (`pOnEllipse.py`) — the canonical aerodynamic dataset: loads the pOnEllipse HDF5 (HuggingFace `mariolinov/Ellipse`), builds surface boundary node graphs with bidirectional ring edges, and supports four coordinate representations via `feature_mode` (`"radial"` | `"radial_norm"` | `"cartesian"` | `"normalised"`). Node feature `x` is the quantity the diffusion model denoises; `pos` drives the edge-feature transforms.
- **`DatasetDownloader`** — streams HuggingFace files with a progress bar, caches locally.
- **`GraphDataLoader`** — wraps PyG `DataLoader`; provides `train_loader()` / `val_loader()` with reproducible `random_split`.
- **Transforms** — `ComputeAngularEdgeFeatures`, `ComputeArcLengthEdgeFeatures`, `NormalizeNodeFeatures`, `AddSelfLoops`, `KNNGraph`, `Compose`. Applied as `pre_transform` in dataset construction.

### Data flow (aerodynamic experiment)
```
pOnEllipseDataset → ComputeAngularEdgeFeatures | ComputeArcLengthEdgeFeatures (pre_transform)
  → GraphDataLoader (batched PyG Data with batch vector)
  → GraphDiffusionModel.compute_loss(batch)
      ├─ sample t ~ Uniform(1…T) per graph
      ├─ forward_diffusion → x_t, ε
      ├─ ScoreNetwork(noisy_data, t) → ε_pred
      └─ MSE(ε_pred, ε)
  → GraphDiffusionModel.sample(template, clamp_range=(0.5, 1.5))
      └─ x_T ~ N(0,I) → reverse DDPM steps → x_0
```

---

## Key conventions

**Import style** — always fully-qualified; no `from module import *`.

**OOP rules** — `nn.ModuleList` for variable-length module collections; `register_buffer` for non-learned tensors; `abc.ABC` + `@abc.abstractmethod` (never `raise NotImplementedError`); no business logic in `__init__`, only attribute/sub-module assignment.

**Types** — strict mypy; `torch.Tensor` (not bare `Tensor`); `list[int]` / `dict[str, Any]` (Python ≥ 3.9 lowercase generics); validate constructor args at `__init__` time with `ValueError`.

**Config contract** — no hardcoded hyperparameters inside class bodies; all come from `__init__` args sourced from YAML. Config keys must not be renamed.

**Tests** — `torch.manual_seed(0)` at the top of every test with random tensors; shape assertions after every `forward()` call; test each class in isolation before integration tests.

**Docstrings** — Google style on all public methods; module-level docstring in every `.py` file.

---

## Git workflow

Branches: `branch/<scope>` (e.g. `branch/circle-experiment`). Merge to `main` via `--no-ff`.

Conventional Commits format — every commit:
```
<type>(<scope>): <short summary>
```

Types: `feat` | `test` | `fix` | `refactor` | `docs` | `chore`  
Scopes: `data` | `building-blocks` | `model` | `config` | `train` | `integration` | `docs`

Atomic commits — one logical change per commit (one class, its tests in a separate commit, config in its own commit).

Merge commits: `merge: <description> into main`

---

## Experiments & outputs

Experiments are tracked in `docs/experiments/` (Obsidian vault). Each experiment has:
- A YAML config in `configs/EXP-NNN_*.yaml`
- Outputs in `outputs/<experiment-name>/` (checkpoint.pt, loss_log.json, evaluation_report.json, plots)
- A log in `docs/experiments/EXP-NNN_*.md` (copy `docs/experiments/_template.md`)

Current roadmap: EXP-01x aerodynamic shape generation series active. EXP-00x circle ablation series complete and archived under `archive/circle/`.

SLURM job script: `scripts/run_experiment.slurm`. Submit via:
```bash
sbatch --job-name=EXP-NNN --export=CONFIG=configs/...,EPOCHS=100,DEVICE=cuda scripts/run_experiment.slurm
```

---

## Paper 1 — pre-registered suite & Dec 2026 Supervisory Revamp

All Paper 1 pOnEllipse diagnostics are governed by **`DGN_Docs/paper1/`** — 29 experiments
named `P1-<GROUP><NN>_<slug>`, each pre-registered with a hypothesis, a falsifier, and a
pass/fail decision rule fixed *before* running. The exploratory `EXP-0xx` series is the
pilot phase and is cited, not extended.

### Dec 2026 Supervisory Revamp (active status)

- **pOnEllipse diagnostic record (immutable):** **12/29** experiments have reported results
  files (`F01–F07`, `B01`, `B03`, `D01`, `D02`, `G01`; note `F07` is marked `partial` with the
  factor-of-2 sourced and a `9.35% ± 0.91 pp` residual, and `B01`'s `status: partial` header
  predates its resolution in `G01 §3`). All remaining pOnEllipse-only ablations are **frozen /
  superseded** because `P1-B03` proved a single PCA mode lies inside the solver noise floor
  (`max |ΔCd| = 1.26σ_Cd`, 99.60% variance) and `P1-B01`/`P1-G01` showed lookup saturation
  (retrieval beats the model paired at `−4.28σ_ρ` on 18/20 targets).
- **Active revamp tracks** (roadmap: `DGN_Docs/revamp_2027/REVAMP_ROADMAP_2027.md`):
  - **Phase 0 (21–31 Dec 2026):**
    - **MP-1** (`feature_mode="radial_arc"`): eliminates `P1-D02` template-spacing leakage via
      intrinsic normalised arc-length `pos = p_cond = [cos(2π s/L), sin(2π s/L)]` and exact
      closed-loop polar integration (`DGN_Docs/revamp_2027/WALL_NORMAL_AND_ARCLENGTH_SPEC.md`).
      Viability gate: aspect-ratio regression slope `0.62 → ≥ 0.90`.
    - **MP-2** (`AirfoilNormalOffsetDataset`): 1-DOF Fourier-regularised wall-normal offset
      `δn(s)` on UIUC cambered airfoils with `fourier_dual` quadrature-weighted DCT
      conditioning (`cond_dim = 2K = 16`, `norm="forward"`), labelled initially with
      NeuralFoil (`Re = 10^5, α = 2°`) for fast December viability.
    - **ERCOFTAC ML4Fluids 2027** 1-page A4 abstract (`DGN_Docs/conferences/ml4fluids2027/`,
      due **31 Dec 2026**, Florence talk **7–9 Apr 2027**).
  - **Phase 1A (Jan – 20 Feb 2027):** 2D OpenLB laminar airfoil grading (`cfd/airfoil2d/`,
    `Re ∈ [1000, 2000]`) + **3 matched baselines** (`k-NN`, `1D-CNN`, `PCA-DDPM`) × 3 seeds
    for *MLST* / *SMO* Paper 1 (freeze **20 Feb**, submit **15 Apr 2027**).
  - **Phase 2B–3 (Mar – May 2027):** 2-DOF local Frenet tangent-normal `(δt, δn)` graph
    movement + **Spike A** differentiable coarse JAX-LBM (`XLB`) soft-Bouzidi adjoint
    guidance (31 May 2027 Flagship Gate vs Spike B in-solver CUDA BFM-LBM).

**Before touching any Paper 1 experiment, read in this order:**
1. `DGN_Docs/paper1/specs/P1-<ID>_*.md` — the pre-registration for that experiment
2. `DGN_Docs/paper1/PROTOCOL.md` — splits, seeds, metrics, grading, significance
3. `DGN_Docs/paper1/EXPERIMENT_REGISTER.md` — dependencies and current status

### Hard rules

- **Never retrofit.** If a result falls outside its pre-registered decision rule,
  report that plainly and follow the spec's stated consequence. Do not reinterpret
  the hypothesis to fit the outcome, and do not re-run the suite at a new optimum
  discovered from test numbers — that contaminates every downstream experiment.
- **Never edit a spec after its first run.** Deviations go in the results file
  under "Protocol deviations", dated.
- **The test split is not a development set.** Looking at a test number and then
  changing a hyperparameter invalidates that experiment.
- **A difference below 2σ of the F04 noise floor is "no detectable difference"** —
  applied symmetrically, including to results that favour the method.
- **Baselines must match parameters (±5%) and state what could not be matched.**
- **Scope is closed.** Anything on the "deliberately not here" list in
  `EXPERIMENT_REGISTER.md §5` belongs to Paper 2 or 3. If asked for it, say so
  first, then proceed if confirmed.
- **One experiment at a time.** Its results file is written before the next starts.

### Claim discipline

Paper 1 earns the word **"discretisation-native"** and nothing more. Not "direct
node movement" (nodes move radially, 1 DOF, on a fixed ring — Paper 2), not
"mesh-native" (a 96-node boundary ring, no interior nodes — Paper 3). The permitted
and forbidden wording is tabulated in `DGN_Docs/paper1/REPORT_OUTLINE.md`.

### Report writing

The user writes all paper prose by hand — **do not draft report text.** Assist with
structure, figures, analysis, tables, and critique of their draft.
