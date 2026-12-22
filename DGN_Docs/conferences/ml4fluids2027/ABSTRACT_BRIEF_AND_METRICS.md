# ERCOFTAC ML4Fluids 2027 — Abstract Brief & Verified Metrics

> **Purpose:** Single source of truth for every claim and number permitted in `dobson_archie_main.tex` and `fig1_ml4fluids_overview.pdf`.  
> **Refocus (2026-12-21):** This abstract is **results-first and aerofoil-centred**. The boundary treatment (`radial_arc` + regularised wall-normal `δn(s)`) and the UIUC aerofoil results carry the story. The `pOnEllipse` audit is condensed to a **1-sentence necessity control** and the OpenLB LBM grader to a **1-clause side note** (full ellipse diagnostics are reserved for the journal paper).  
> **Rule:** Never cite a number in the abstract unless it is verified here. Never draft finished prose here.

---

## 1. Abstract Narrative Spine — 3 Core Result Pillars

1. **Harmony of established ideas, not isolated novelty:** Frame the method cleanly as the combination of four known ingredients — graph DDPM, Battaglia-style message passing, intrinsic local wall-normal boundary frames, and quadrature-weighted spectral surface conditioning — operating directly on variable-resolution surface boundary graphs.
2. **Model necessity on small vs multi-mode cases:**
   - *Small/simple control (1 sentence):* On a 1-PCA-mode ellipse family (`99.60%` variance), nearest-neighbour lookup and 1-mode bases saturate solver precision — showing honestly that graph diffusion is **not** necessary on 1-DOF curves.
   - *Multi-mode aerofoil target (core focus):* Across **1,481 cleaned UIUC cambered aerofoils** (`9` PCA modes for `99.9%` variance; `19` for `99.99%`), expressive per-node boundary generation becomes meaningful — tested initially here and benchmarked in full against matched `k-NN`, `1D-CNN`, and `PCA-DDPM` baselines for Florence.
3. **Why the added complexity pays off (3D scaling & richer aerodynamic context):**
   - *Scaling to 3D & complex meshes:* Intrinsic arc-length + local wall-normal frame + quadrature conditioning enable **zero-shot node-count transfer (`N = 64 → 256`)** and non-uniform LE/TE clustering without re-fitting a basis — extending cleanly to unstructured 3D wing/body surface graphs and 2-DOF/3D local tangent-normal movement `(δt, δn)`.
   - *Incorporating aerodynamic context & heterogeneous data:* Because conditioning acts via continuous quadrature descriptors on the boundary graph, operating conditions (`Re, α`), multi-field surface data (`Cp, Cf`, curvature/roughness), variable-count experimental pressure taps, and coarse PDE/adjoint guidance plug in without changing the geometry parameterisation.

### Supporting Safeguards (Keep Brief — Side Note Only!)
- **1-sentence ellipse control:** `pOnEllipse` lies on a 1-PCA-mode manifold (`99.60%` variance; `1.26σ_Cd` inside solver noise) where lookup wins (`−4.28σ_ρ` paired); deep ellipse diagnostics stay in the journal paper.
- **1-clause LBM grader side note:** Generated shapes are checked by an independent OpenLB lattice-Boltzmann solver rather than a self-trained surrogate (flagging NeuralFoil as Phase 0 viability labels only).

---

## 2. Verified & Initial Aerofoil Results (Abstract Core)

### 2.1 UIUC Wall-Normal Aerofoil Corpus (`MP-2` — Verified 2026-12-21)
Source: `outputs/revamp/MP2_airfoil_normal/dataset_audit.json`, `data/splits/mp2_airfoil_partition.json`.

| Metric | `pOnEllipse` Control (1-line ref.) | **UIUC Wall-Normal Aerofoils (`MP-2`)** |
|---|--:|--:|
| Corpus size (`train / val / test`) | `5,701` (`5,131 / 570`) | **`1,481`** (`1,181 / 150 / 150`, from `1,679` `.dat`) |
| Template representation | `r(θ)` (star-convex) | **`x(s) = x_0(s) + δn(s) n_reg(s)`** (NACA-0012, `sm=8`) |
| Non-self-intersecting (`is_simple`) | 100% | **`1,481 / 1,481 (100.0%)`** *(strict spacing: `86.4%`)* |
| Symmetric round-trip RMS (`N = 128`) | — | median **`7.60 × 10⁻⁴`** (p95 `1.09 × 10⁻³`, max `1.65 × 10⁻³`) |
| Offset range (`δn`) | — | **`[-0.137, +0.147]`** (scale `0.05`, `clamp: [-3, 3]`) |
| PCA modes (`99%` / **`99.9%`** / `99.99%`) | `1` / `2` / — | **`5` / `9` / `19`** |
| Multi-resolution training grid | `52–96` nodes | **`{64, 80, 96, 128, 160, 192}`** nodes |

### 2.2 Initial Trained `MP-2` Inverse-Design & Zero-Shot Transfer (`seed0`, Local RTX PRO 1000, HEAD `5bb8d24`)
Sources: `outputs/revamp/MP2_airfoil_normal/seed0/checkpoint_eval.json` (20 test targets) and `airfoil_inverse_eval.json` (30 camber-stratified held-out test targets, 30/30 evaluated in NeuralFoil, best epoch 340/400, `train_loss=0.0162`, `val_loss=0.0133`, `git_dirty: false`).

| Metric | Value | Note / Role |
|---|--:|---|
| Zero-shot `is_simple` (20 test targets: `64 / 128 / 192 / 256`) | **`100.0% / 95.0% / 95.0% / 95.0%`** | All rungs `> 90%` (`all_above_90pct = True`) |
| Zero-shot `is_simple` (30 stratified: `64 / 128 / 192 / 256`) | **`96.7% / 96.7% / 86.7% / 86.7%`** | Strict spacing: `96.7% / 93.3% / 86.7% / 86.7%` |
| Cross-`N` consistency median RMS (`64 vs 128` / `192 vs 128` / `256 vs 128`) | **`2.56e-3c / 1.90e-3c / 2.08e-3c`** | Same shape across 4× node count |
| Held-out dual-surface `Cp` RMSE / Pearson `ρ` (`N = 128`) | median **`0.0551`** (mean `0.0699`) / **`0.9872`** | Phase 0 NeuralFoil (`Re=1e5, α=2°`) |
| Held-out lift error `|ΔCL|` (median / mean) | **`0.0515`** / **`0.0793`** | Cambered aerodynamic accuracy |
| Conditioning steering `corr(‖Δcond‖, ‖Δδn_gen‖)` | **`+0.738`** | Confirms target `Cp` steers shape |
| Geometric sym. RMS vs baselines (`N = 128`, median) | model **`3.78e-3c`** vs PCA-2 `4.41e-3c` vs 1-NN `4.61e-3c` | **−14.5%** vs PCA-2, **−18.0%** vs 1-NN |
| `Cp` RMSE / `|ΔCL|` vs 1-NN lookup (`N = 128`, median) | `0.0551` vs `0.0458` / `0.0515` vs `0.0284` | Honest baseline parity gap → motivates Phase 1A |
| Showcase test aerofoils (panel b) | **`goe395`** (`C_L: 0.861→0.933`, `RMSE=0.0450`) · **`e169`** (`C_L: 0.198→0.244`, `RMSE=0.0505`) | Strongly cambered + symmetric |

### 2.3 Expected Full Workshop Findings (Florence, 7–9 Apr 2027)
- Matched-parameter (`±5%`) comparisons on **2D OpenLB laminar aerofoils** (`Re ∈ [1000, 2000]`, `cfd/airfoil2d/`) against **`k-NN` retrieval**, **`1D-CNN`**, and **`PCA-DDPM`** across sparse multi-mode cambered families.
- Quantitative boundary-spacing ablation (`MP-1` `radial_arc`, **PASSED overnight on `labcomp` job 5**: thin-template `b/a` slope `0.620 → 0.979`, `R² = 0.996`, `100%` valid; uniform-`96` slope `0.993`).
- Initial extension to **2-DOF local Frenet tangent-normal `(δt, δn)`** boundary movement and multi-condition `(Re, α)` / surface-data conditioning.

### Positioning Note: `FuncGenFoil` & `NeuralFoil`
- **`FuncGenFoil` (Zhang et al., 2025, `arXiv:2502.10712`):** Flow-matching **1D Fourier Neural Operator (FNO)** generating continuous 2D aerofoil functions at arbitrary resolution on `AF-200K`. *Key contrast:* FNO relies on structured periodic 1D/Cartesian spectral grids (no trivial extension to locally refined unstructured 3D `.stl` surface meshes); message-passing boundary graphs generalise natively to arbitrary unstructured 3D surface topology and local refinement.
- **`NeuralFoil` (Sharpe & Hansman, 2025, `arXiv:2503.16323`):** Fast **forward** physics-informed surrogate predicting `CL, CD, u_e/V_∞` from geometry — **complementary**, not competing (used here for fast Phase 0 inverse-design labels; Phase 1A grades independently in OpenLB).

---

## 3. Claim Discipline & OpenReview Checklist

- **Permitted wording:** *"boundary-discretisation-native"*, *"local regularised wall-normal displacements"*, *"variable-resolution boundary graph"*, *"harmony of established components"*, *"checked with an independent OpenLB solver"*.
- **Forbidden wording:** *"mesh-native"* (no volume mesh), *"direct unconstrained node movement"* (1-DOF normal-offset in Phase 0–1A), *"novel diffusion architecture"*, *"beats CFD/retrieval"* (until Phase 1A matched baselines run).
- **NeuralFoil transparency:** Explicitly state NeuralFoil (`Re = 10^5, α = 2°`) provides **Phase 0 initial viability labels**, distinct from Phase 1A OpenLB laminar grading (`Re ∈ [1000, 2000]`).
- **OpenReview submission:**
  - Venue: `https://openreview.net/group?id=ERCOFTAC/2027/Workshop` · Guidelines: `https://ml4fluids.ercoftac.org/ml4fluids/abstract-submission/`
  - Deadline: **31 December 2026** · Strict **1-page A4 PDF** (oral-only, Florence **7–9 April 2027**)
  - Filename: **`dobson_archie_main.tex`** · Figure: **`fig1_ml4fluids_overview.pdf`** (or standalone `fig1a_boundary_representation.pdf` + `fig1b_airfoil_inverse_design.pdf`)
  - [ ] Confirm department name & email · [ ] Hand-write 4 `[AUTHOR PROSE]` blocks & caption · [ ] Remove `\nocite{*}` · [ ] Verify exactly 1 A4 page

---

## Appendix — Background `pOnEllipse` Audit Numbers (Journal Paper Reference)

*Kept here purely for traceability and Paper 1 journal drafting — do **not** crowd the 1-page ERCOFTAC abstract with these tables.*

| Experiment | Headline Verified Metric | Source |
|---|---|---|
| `P1-F04` | `σ_ρ=0.00108`, `σ_a=0.03521`, `σ_Cd=0.04742`; random-pair chance `ρ=0.9954`, corpus-mean `0.9969` | [P1-F04](../../paper1/results/P1-F04_noise-floor.md) |
| `P1-D01` | Legacy `ortho` drift `41.17%` (`N=192`) → forward + chordwise abscissae **`0.49%`** max (`N=48–192`) | [P1-D01](../../paper1/results/P1-D01_conditioning-invariance.md) |
| `P1-D02` | `100%` valid `N=24–384` (`b/a` within `1.9%`); template spacing leakage (`G01` slope **`0.620`**, `corr=+0.933`) | [P1-D02](../../paper1/results/P1-D02_node-count-transfer.md) |
| `P1-B03` | `pOnEllipse` PCA `M=1`: **`99.60%`**, `M=2`: **`99.998%`**; `pca01` worst `max |ΔCd|=0.05965` (`1.26σ`) | [P1-B03](../../paper1/results/P1-B03_basis-reachability.md) |
| `P1-G01` / `B01` | Model `ρ=0.99418±0.00156`, `Cd` err `−5.12%±1.08 pp`; loses paired to retrieval (`−4.28σ_ρ`, `18/20`; `Cd t=+4.74`); steering `corr=+0.9665`; `a` creep gone (`0.972`) | [P1-G01](../../paper1/results/P1-G01_holdout-inverse-design.md) |
| `MP-1` | **`radial_arc` PASS (`labcomp` job 5, `git_dirty: false`)**: thin-template `b/a` slope **`0.620 → 0.979`** (`R²=0.996`, `r=0.998`, `MAE=0.0059`, `100%` valid); uniform-`96` slope **`0.993`**; `N=24/48/96/192/384` slopes `1.292/1.128/1.019/0.906/0.935` (`100%` valid) | `outputs/labcomp/revamp/MP1_arclength_ellipse/seed0/mp1_spacing_report.json` |
