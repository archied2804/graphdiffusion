# Airfoil Dataset Audit (Dec 2026 Supervisory Revamp)

> **Purpose:** Select the Phase 0 (MP-2) fast-viability dataset and the Phase 1A (Paper 1) physically consistent OpenLB benchmark, while documenting rejected/secondary alternatives.  
> **Status:** Active · Updated after `mp2_pca_and_validity_audit.py` runs.

---

## 1. Comparative Evaluation Matrix

| Dataset / Source | Size & Shape Diversity | Flow Physics & Label Source | Consistency with OpenLB Grader | Role / Decision |
|---|---|---|---|---|
| **UIUC Selig + NeuralFoil**<br>(`coord_seligFmt.zip`, [UIUC ADS](https://m-selig.ae.illinois.edu/ads/coord_database.html)) | ~1,670 real-world low-Re, general-aviation, wind-turbine, laminar & cambered airfoils | `Re = 10^5`, `α = 2°` via **NeuralFoil** (`Cp = 1 - (u_e / V_∞)^2`, Sharpe & Hansman 2025) | **Approximate / mismatched Re** (fast integral boundary-layer surrogate vs 2D laminar LBM) — **valid for geometry, conditioning & viability proof only** | **SELECTED (Phase 0 MP-2)** — fast December viability proof & ERCOFTAC preliminary results |
| **Custom 2D OpenLB Laminar Airfoil Corpus**<br>(`cfd/airfoil2d/` via CSF3) | Cleaned UIUC / NACA cambered shapes (same geometric family as MP-2) | **2D OpenLB laminar LBM**, `Re ∈ [1000, 2000]`, exact surface `Cp`, `Cd`, `Cl` | **100% consistent** — training `Cp` and grader `Cp` come from identical equations, boundary conditions, and solver | **SELECTED (Phase 1A Paper 1)** — authoritative *MLST* / *SMO* benchmark with 3 matched baselines (`k-NN`, `1D-CNN`, `PCA-DDPM`) |
| **`AirfRANS`**<br>(`OneScience-Group/airfrans`, Bonnet et al. NeurIPS 2022) | 1,000 NACA 4-/5-digit cases | High-Re incompressible turbulent RANS (**Spalart–Allmaras**, `Re = 2×10^6 – 6×10^6`) | **Incompatible with laminar OpenLB** — cannot grade turbulent `SA` `Cp` inside a `Re = 1000` 2D laminar solver (transition/separation/suction peaks fundamentally differ) | **SECONDARY (optional high-Re benchmark)** — useful only if Paper 2/3 adds turbulent/RANS grading or pure surrogate cross-checks |
| **`PINNeAPPle-Labs/lpm-airfoil`**<br>(Joukowski conformal family) | Analytic conformal-mapped airfoils | Low-DOF potential/laminar mapping | Clean analytically, **fails benchmark purpose** | **REJECTED** — 2–3 DOF manifold recreates the exact `P1-B03` 1-PCA-mode trap found on `pOnEllipse` |

---

## 2. Physics Rationale for Each Decision

### 2.1 Why UIUC Selig + NeuralFoil for Phase 0 (MP-2)
- **True geometric complexity:** Unlike synthetic ellipses (`M_99.9% = 2`) or Joukowski maps (2–3 parameters), UIUC airfoils span reflexed flying-wing sections, flat-bottom trainers, thick wind-turbine roots, laminar-flow glider sections, and supercritical profiles — exercising genuine multi-mode geometry representation.
- **Zero CFD bottleneck before 31 Dec:** NeuralFoil evaluates surface inviscid/boundary-layer edge velocity $u_e / V_\infty$ across ~1,670 airfoils in seconds on CPU (`Cp = 1 - (u_e/V_\infty)^2` at `Re = 10^5, α = 2°`), enabling a complete MP-2 pipeline audit, training run, and zero-shot `N`-transfer check prior to the ERCOFTAC deadline.
- **Honesty boundary:** In the ERCOFTAC abstract and Paper 1, NeuralFoil labels are **explicitly flagged as Phase 0 viability labels**, never conflated with independent first-principles OpenLB grading.

### 2.2 Why Custom 2D OpenLB (`Re ∈ [1000, 2000]`) for Phase 1A (Paper 1)
- **Eliminates solver-to-solver mismatch:** In `P1-F07`, comparing OpenLB against the `pOnEllipse` dataset's external solver left an unfitted **`9.35% ± 0.91 pp`** residual that required explicit target-geometry re-simulation in `P1-G01`. Generating the Paper 1 airfoil corpus directly in `cfd/airfoil2d/` ensures training labels and physical grades share identical solver physics, numerical schemes, and surface-probe conventions.
- **Tractable on CSF3:** Laminar 2D airfoils at `Re ∈ [1000, 2000]` avoid turbulent wall-modelling uncertainty while exhibiting rich asymmetric cambered lift, separation bubbles, and shedding sensitivity that separate generative diffusion from 1-DOF lookup tables.

### 2.3 Why `AirfRANS` Cannot Be Graded by Laminar OpenLB
`AirfRANS` (Bonnet et al., NeurIPS 2022, DOI `10.52202/068431-1705`) solves **Spalart–Allmaras RANS** at `Re = 2×10^6 – 6×10^6` across NACA 4-/5-digit shapes:
- At `Re ~ 10^6`, boundary layers are thin and turbulent, delaying trailing-edge separation and sustaining sharp leading-edge suction peaks.
- At `Re ~ 10^3` in 2D laminar OpenLB, thick laminar boundary layers separate early, producing broad flat suction plateaus, lower lift slope, and markedly higher pressure drag.
- Grading a model conditioned on `Re = 4×10^6` RANS `Cp` inside a `Re = 10^3` laminar OpenLB solver would measure Reynolds/turbulence mismatch, not inverse-design accuracy. `AirfRANS` is therefore retained strictly as a **secondary high-Re reference** (e.g. if an external RANS grader or RANS-only baseline comparison is added in a later paper).

### 2.4 Why `lpm-airfoil` (Joukowski) Is Rejected
Conformal Joukowski airfoils are controlled by 2–3 analytic circle-offset parameters (thickness, camber, trailing-edge cusp). Adopting them would repeat the central lesson of `P1-B03` and `P1-B01`: when a corpus lies on a 1–3 dimensional smooth manifold, PCA and `k-NN` retrieval saturate the grading noise floor and cannot test whether a graph diffusion model scales to realistic aerodynamic shape spaces.

---

## 3. UIUC Corpus Cleaning & Measured Audit Metrics

Measured on 2026-12-21 (`data/airfoil/raw/uiuc_neuralfoil_re1e5_aoa2.npz`, `data/splits/mp2_airfoil_partition.json`, `outputs/revamp/MP2_airfoil_normal/dataset_audit.json`).

| Metric | Value | Gate / Target | Status |
|---|---|---|---|
| Raw UIUC Selig archive files (`coord_seligFmt.zip`) | **1,679** (1,679 parsed) | — | Done |
| Valid cleaned geometries (simple polygon, `0.03 ≤ t/c ≤ 0.28`, `camber ≤ 0.12`) | **1,574** | `≥ 1,000` | Pass |
| NeuralFoil confident labels (`Re = 10^5, α = 2°, conf ≥ 0.80`) | **1,484** (94.3% of valid) | `≥ 90%` of cleaned | Pass |
| Final saved corpus (`is_simple` & `|δn| ≤ 0.15` & sym. RMS `< 5e-3`) | **1,481** (`train=1,181 / val=150 / test=150`) | `≥ 1,000` | Pass |
| `δn(s)` symmetric point-to-segment round-trip RMS (`N = 128, smooth_modes = 8`) | median **`7.60 × 10⁻⁴`** (mean `7.71 × 10⁻⁴`, p95 `1.09 × 10⁻³`, max `1.65 × 10⁻³`) | Small vs `t/c` | Pass |
| Normal-offset range (`δn`) | **`[-0.137, +0.147]`** (fits `clamp_range: [-3, 3]` at scale `0.05`) | `|δn| ≤ 0.15` | Pass |
| Non-self-intersecting simple polygons (`is_simple`) | **1,481 / 1,481 (100.0%)** | `> 90%` | Pass |
| Strict spacing validity (`min_spacing_frac = 0.1`, sharp TE edges) | **1,279 / 1,481 (86.4%)** | Logged alongside `is_simple` | Logged |
| PCA modes for `99%` / `99.9%` / `99.99%` shape variance | **`5` / `9` / `19`** (ref: `pOnEllipse` = `1` / `2`) | **`M_99.9% ≥ 8`** | **Pass** |
| Conditioning invariance (`fourier_dual`, `N = 64–192` vs `96`) | Queued on `labcomp` (`mp2-airfoil-s0`) | `< 1%` rel. L2 dev. | Queued |

### Audit Reproduction Command
```bash
uv run python scripts/revamp/mp2_pca_and_validity_audit.py
```

---

## 4. Source Links & References

- UIUC Airfoil Data Site (Selig coordinate database): `https://m-selig.ae.illinois.edu/ads/coord_database.html` (`coord_seligFmt.zip`)
- NeuralFoil: Sharpe & Hansman (2025), arXiv:2503.16323
- XFOIL (underlying physics reference): Drela (1989), *Lecture Notes in Engineering* Vol. 54, pp. 1–12, DOI `10.1007/978-3-642-84010-4_1`
- AirfRANS: Bonnet, Mazari, Cinnella & Gallinari (2022), *NeurIPS* 35, pp. 23463–23478, DOI `10.52202/068431-1705`
