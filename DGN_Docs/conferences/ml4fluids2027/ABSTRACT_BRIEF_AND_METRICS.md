# ERCOFTAC ML4Fluids 2027 — Abstract Brief & Verified Metrics

> **Purpose:** Single source of truth for every number permitted inside `dobson_archie_main.tex` and `fig1_ml4fluids_overview.pdf`.  
> **Rule:** Never cite a number in the abstract unless it is verified in this file against its source results markdown. Never draft finished prose here.

---

## 1. Verified pOnEllipse Diagnostic Numbers (Immutable Record)

### 1.1 `P1-F04` — OpenLB Noise Floor, Dead Probes & Chance Levels
Source: [P1-F04_noise-floor.md](../../paper1/results/P1-F04_noise-floor.md) (27 solver runs: 3 shapes × 9 nuisance levels; dead-probe fix verified on `mid_phase0` to `|Δρ| = 0.00002`, `|Δa| = 0.0005`, `|ΔCd| = 0.0007`).

| Metric | Mean | σ | CV | 2σ | 3σ | Dominant factor |
|---|--:|--:|--:|--:|--:|---|
| **`ρ`** | 0.9985 | **0.00108** | 0.11% | **0.00215** | 0.00323 | `MAX_PHYS_T` (0.00182; node phase **0.00002**) |
| **`a`** | 0.8707 | **0.03521** | 4.04% | **0.07042** | 0.10563 | `MAX_PHYS_T` (0.05017) |
| **`Cd`** | 0.9542 | **0.04742** | 4.97% | **0.09483** | 0.14225 | `MAX_PHYS_T` (0.07218) |
| **`Cl`** | −0.0011 | **0.01542** | — | **0.03084** | 0.04625 | `AVG_WINDOW` (0.01592) |

- Dead-probe incidence caught before fix: **23/27** F04 runs (**71/1,800 = 3.9%** points); **62/82** F03 runs (**250/8,052 = 3.1%** points).
- Chance levels (300 training curves, 4,000 random pairs):
  - Random pair of dataset shapes: median **`ρ = 0.9954`** (p5 = 0.9805, p95 = 0.9995, min = 0.9684)
  - Corpus mean predictor: median **`ρ = 0.9969`** (p5 = 0.9932, p95 = 0.9993, min = 0.9899)
- Cross-grading (15 F03 envelope runs): own median `ρ = 0.99896` vs other `0.99669` (signal **`+0.00226 = 2.1σ`**); top-1 = **33.3%** (chance 6.7%), top-3 = **66.7%** (chance 20%).

---

### 1.2 `P1-D01` — Conditioning Invariance Fix
Source: [P1-D01_conditioning-invariance.md](../../paper1/results/P1-D01_conditioning-invariance.md) (200 training curves, `K = 8`, relative L2 deviation vs `N = 96`).

| N | 48 | 64 | 80 | 128 | 192 | Worst case |
|---|--:|--:|--:|--:|--:|--:|
| Legacy (`ortho`, `√(2/N)`) | 29.08% | 18.20% | 8.64% | 15.37% | **41.17%** | **41.17%** |
| Normalisation fixed (`1/N`, no pos) | 2.25% | 1.19% | 0.46% | 0.59% | 1.14% | 2.25% |
| **Fixed (`1/N` + chordwise abscissae)** | **0.49%** | **0.23%** | **0.14%** | **0.12%** | **0.14%** | **0.49%** |

- `|√(N/96) − 1|` explains legacy deviation to within **0.25 percentage points** at every `N`.
- Training confound across 5,701 samples (`52–96` nodes): `corr(‖cond‖, √N) =` **0.708** (CV `16.4%` → `12.1%` after dividing by `√N`).
- Ignoring node positions on a clustered grid costs **36%**.
- OOD ladder dynamic range (`p1_b01_retrieval_index.py`, 2026-08-06): legacy `0.93× → 17.04×` (~18×) vs corrected `0.85×` (indist), `2.01×` (highre), `2.94×` (lowre), `12.10×` (thin), `12.34×` (aoa10), `37.13×` (thick) (~44× dynamic range).

---

### 1.3 `P1-D02` — Node-Count Transfer vs Template-Spacing Leakage
Source: [P1-D02_node-count-transfer.md](../../paper1/results/P1-D02_node-count-transfer.md) (12 rungs `N ∈ [24, 384]`, 3 seeds, 4 targets = 144 runs).

- **Positive (node count):** **100% valid geometry** (144/144) across **`N = 24–384`** (16× range, 0.46×–4.0× trained range). Aspect ratio `b/a` within **1.9%** of in-range mean across 24–384 (~1% at most rungs, worst at `N = 24`).
- Target-centred in-range (`52–96`) spans: `ρ` span = `0.01293 = 11.97σ_ρ` (typical SEM `5.91σ`, `span/(2·SEM) = 1.01`); **`Cd` span = `0.51σ`** (typical SEM `0.46σ`, `span/(2·SEM) = 0.56`) → no detectable node-count effect on drag.
- Roughness (node-to-node radial jitter) flat across `N = 96, 128, 192, 256, 384`: **`0.00991, 0.00916, 0.00952, 0.00919, 0.00973`** (~1% of radius fixed in node index; `N = 192` is `0.92×` in-range; `N = 24` is `0.0213`).
- **Negative (template spacing):**

| Target | True `b/a` | G01 (`dataset[0]`, `0.511`) | Err | D02 (uniform `θ`, `1.0`) | Err |
|---|--:|--:|--:|--:|--:|
| `t008` | 0.7700 | 0.6667 | **−0.103** | 0.8065 | +0.037 |
| `t020` | 0.5120 | 0.5114 | −0.001 | 0.6783 | **+0.166** |
| `t039` | 0.7840 | 0.6858 | **−0.098** | 0.8284 | +0.044 |
| `t046` | 0.5510 | 0.5157 | −0.035 | 0.6804 | +0.129 |

- Across all 20 G01 targets: true `b/a` `0.503–0.784`, generated `0.511–0.686`, regression slope **`0.620`**, correlation **`+0.933`**.

---

### 1.4 `P1-B03` — Basis Reachability (1-D Manifold Trap)
Source: [P1-B03_basis-reachability.md](../../paper1/results/P1-B03_basis-reachability.md).

- PCA explained variance: **`M = 1`: 99.60%**, **`M = 2`: 99.998%**.
- Held-out (570 val shapes) median RMS error in `r/mean(r)`: `M = 1: 3.1e-3`, `M = 2: 2.2e-4`, `M = 3: 1.9e-4`, `M = 10: 7.0e-5` (DCT at `M = 3`: `1.5e-1`, ~700× worse).
- `thick` extrapolation (`0.850–0.923` vs train `0.587–0.846`): PCA `M = 3: 2.9e-4`, `M = 10: 1.4e-4`.
- `aoa10` rotation control (`170° ≡ −10°`): RMS at `M = 10` drops from `5.3e-2` (**759×** held-out) to **`8.7e-5` (1× held-out)** when de-rotated by 10°.
- Solver half (24 runs, worst of 4 shapes): `roundtrip` `max |ΔCd| = 0.01017` (`0.21σ`), **`pca01` `max |ΔCd| = 0.05965` (`1.26σ`)** / `max |Δρ| = 0.00118` (`1.10σ`), `pca10` `0.04046` (`0.85σ`). All `< 2σ`.

---

### 1.5 `P1-G01` & `P1-B01` — Held-Out Inverse Design & Retrieval Saturation
Sources: [P1-G01_holdout-inverse-design.md](../../paper1/results/P1-G01_holdout-inverse-design.md) · [P1-B01_retrieval-baseline.md](../../paper1/results/P1-B01_retrieval-baseline.md).

- 20 held-out targets × 5 `P1-REF` seeds = 100 samples (132 solver runs total), **zero invalid geometry**, zero dead probes.
- Model: mean `ρ =` **`0.99418 ± 0.00156`** (median `0.99717`; `−0.00122 = −1.1σ` vs random-pair chance `0.9954`), `a = 0.8810 ± 0.0087` (median `0.8865`), `ε_affine = 0.0394 ± 0.0057` (median `0.0282`), `Cd` rel err **`−5.12% ± 1.08 pp`** (median `−5.43%`, RMS `7.10%`, `1.08σ_Cd` mean / `1.50σ_Cd` RMS).
- Paired comparison vs retrieval (`B01`: median `ρ = 0.99905`, `Cd` mean `+0.14%`, RMS `1.87%`, within-train NN `0.001262` vs held-out `0.001514` = `1.20×`):
  - `ρ`: paired diff **`−0.00462 (−4.28σ_ρ)`**, `t = −3.05` (19 dof), model wins **2/20**.
  - `Cd`: absolute error **`+4.6 pp` larger**, `t = +4.74` (19 dof), retrieval wins **15/20**.
- Conditioning steering (§4a): within-target spread `0.10825`, between-target `0.30736` (ratio **`2.84×`**), **`corr(target-Cp dist, generated-shape dist) = +0.9665`** across 190 pairs.
- Drag by thickness (§4d): thin (`b/a < 0.65`) **12/12** inside `±2σ_Cd` (mean `ΔCd = −0.027`); thick (`b/a ≥ 0.65`) **2/8** (mean `ΔCd = −0.097`); `corr(target b/a, drag error) = −0.83`. Median mean `|ΔCp| = 0.052` vs dataset(`×2`)−target `0.075` (lower on 15/20 targets; peak error at `x/c = 0.37`, median `ΔCp = +0.082`).
- No memorisation: Year-1 training samples (#4849, #4066) `ρ = 0.98402` vs held-out `0.99418` (gap `−0.01016`).
- Magnitude creep eliminated (post-chord=1.0 fix): generated `a = 0.8810` vs F03 dataset `0.9065` (ratio **`0.972`**, **`−0.73σ_a`**).

---

### 1.6 `EXP-041` — Pilot Exploratory Run (Cite with Protocol §2.1b Caveat!)
Source: [EXP-041_openlb_generated_inverse_design.md](../../experiments/EXP-041_openlb_generated_inverse_design.md).

> **Caveat:** Pilot ran *before* the `PROTOCOL §2.1b` chord=1.0 export fix (bodies entered channel oversized 2.1–2.8×, inflating `a` to 2.2–3.6). Only quote the monotonic OOD degradation trend and note that `P1-G01` superseded the magnitude creep!

| Target | OOD dist | `ρ` | `a` (pilot scale) | `Cd` (pilot) |
|---|--:|--:|--:|--:|
| `#4849` (in-dist, train, Re=960) | — | 0.964 (sm 0.952) | — | ≈1.45 |
| `#4066` (in-dist, train, Re=884) | — | 0.966 (sm 0.963) | — | ≈1.9 |
| `tilt_p4` | 0.92 | 0.869 | 2.88 | 1.29 |
| `sin_m3` | 1.69 | 0.932 | 2.30 | 1.54 |
| `sin_p3` | 1.75 | 0.857 (sm 0.876) | 3.44 | 1.59 |
| `sin2_p3` | 2.07 | 0.827 | 2.62 | 2.03 |
| `sin_p5` | 3.25 | **0.698** | 3.19 | 1.69 |

---

## 2. Live Placeholder Tables (Populate After Phase 0 Runs)

### 2.1 MP-1 — Intrinsic Arc-Length Fix (`feature_mode="radial_arc"`)

*Post-training evaluation queued on `labcomp` (`mp1-arclength-s0`, 1,000 epochs, seed 0).*

| Metric | `P1-D02` / `P1-G01` (Extrinsic `θ`) | **MP-1 (`radial_arc`)** | Pass Gate |
|---|--:|--:|--:|
| Pre-training round-trip max `xy` err (`idx=2`) | — | `~1.7 × 10⁻⁵` (verified) | `< 10⁻⁴` |
| G01 20-target `b/a` regression slope (thin template `0.511`) | **0.620** | `[Queued: mp1-arclength-s0]` | **`≥ 0.90`** |
| G01 20-target `b/a` correlation | +0.933 | `[Queued: mp1-arclength-s0]` | `≥ 0.93` |
| Generated aspect range (`true: 0.503–0.784`) | 0.511–0.686 | `[Queued: mp1-arclength-s0]` | Full span |
| Geometry validity % (`N = 24–384` ladder) | 100% | `[Queued: mp1-arclength-s0]` | `≥ 95%` |
| Aspect drift across `N = 24–384` | ≤ 1.9% | `[Queued: mp1-arclength-s0]` | `≤ 2%` |
| Optional 20 OpenLB `Cd` rel err / `t` vs retrieval | −5.12% / +4.74 | `[TBD if run]` | — |

### 2.2 MP-2 — 1-DOF Normal-Offset UIUC Cambered Airfoils (`NeuralFoil`, `Re = 10^5, α = 2°`)

*Dataset audit verified 2026-12-21; post-training generation check queued on `labcomp` (`mp2-airfoil-s0`, 400 epochs, seed 0).*

| Metric | `pOnEllipse` Reference | **MP-2 (UIUC + NeuralFoil)** | Pass Gate |
|---|--:|--:|--:|
| Valid cleaned airfoils (`train=1,181 / val=150 / test=150`) | 5,701 | **1,481** (from 1,679 `.dat`) | `≥ 1,000` |
| `δn(s)` symmetric round-trip RMS (`smooth_modes = 8`, `N = 128`) | — | median **`7.60 × 10⁻⁴`** (p95 `1.09 × 10⁻³`) | Small vs `t/c` |
| Normal-offset range (`δn`) | — | **`[-0.137, +0.147]`** | `|δn| ≤ 0.15` |
| Round-trip non-self-intersecting (`is_simple`) | 100% | **100.0% (1,481 / 1,481)** *(strict spacing: 86.4%)* | `> 90%` |
| PCA modes for `99%` / `99.9%` / `99.99%` variance | `1` / `2` / — | **`5` / `9` / `19`** | **`M_99.9% ≥ 8`** |
| Generated airfoil validity % (`is_simple`) | 100% | `[Queued: mp2-airfoil-s0]` | **`> 90%`** |
| Zero-shot `N = 64 → 256` transfer validity % (`is_simple`) | 100% | `[Queued: mp2-airfoil-s0]` | `> 90%` |

---

## 3. Claim Discipline Checklist (Before Submission)

- Permitted wording: **"(boundary-)discretisation-native"**, **"per-node geometric displacement"**, **"variable-resolution boundary graph"**, **"independent first-principles OpenLB grading"**.
- Forbidden wording: *"mesh-native"* (no volume mesh), *"direct unconstrained node movement"* (1-DOF radial or 1-DOF normal-offset in Phase 0–1A), *"beats CFD / beats retrieval"* (unless Phase 1A airfoil results earn it).
- Flag **NeuralFoil** explicitly as **Phase 0 viability labels** (`Re = 10^5, α = 2°`), distinct from Phase 1A OpenLB laminar grading (`Re ∈ [1000, 2000]`).

---

## 4. OpenReview Submission Checklist — ERCOFTAC ML4Fluids 2027

- **Workshop page:** `https://ml4fluids.ercoftac.org/ml4fluids/abstract-submission/`
- **OpenReview venue:** `https://openreview.net/group?id=ERCOFTAC/2027/Workshop`
- **Deadline:** **31 December 2026**
- **Format:** **Strict 1-page A4 PDF** *including* title, authors/affiliations, body text, figure, caption, and references
- **Presentation format:** Oral-only (Florence, **7–9 April 2027**)
- **LaTeX filename convention:** **`dobson_archie_main.tex`** (`lastname_firstname_main.tex`)
- **Pre-submit checks:**
  - [ ] Confirm department name & email in `dobson_archie_main.tex`
  - [ ] Replace all 4 `[AUTHOR PROSE: ...]` blocks and `[AUTHOR CAPTION: ...]` with hand-written prose
  - [ ] Replace `[TBD]` metrics with verified MP-1 / MP-2 run outputs
  - [ ] Remove `\nocite{*}` and use inline `\citet{}` / `\citep{}` commands matching `references.bib`
  - [ ] Place final `fig1_ml4fluids_overview.pdf` in `DGN_Docs/conferences/ml4fluids2027/`
  - [ ] Compile cleanly on Overleaf / local `pdflatex` + `bibtex`, confirm **exactly 1 page**, A4 size (`210 × 297 mm`), zero warnings/clipping
  - [ ] Verify OpenReview account/profile & upload PDF before **31 Dec 2026**
