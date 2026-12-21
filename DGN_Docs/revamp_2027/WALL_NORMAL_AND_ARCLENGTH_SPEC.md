# Mathematical Specification: MP-1 (`radial_arc`) & MP-2 (`AirfoilNormalOffsetDataset`)

> **Status:** Active specification · Dec 2026 Supervisory Revamp  
> **Scope:** Exact geometric parameterisations, conditioning encodings, quadrature/regularisation parameters, and numerical sanity checks for Phase 0 (`MP-1`, `MP-2`) and upgrade path to Phase 2B (`2-DOF Frenet`).

---

## 1. MP-1: Intrinsic Arc-Length Representation (`feature_mode="radial_arc"`)

### 1.1 Root Cause of `P1-D02` Spacing Leakage

Inspection of raw `pOnEllipse` HDF5 boundary arrays shows two properties:

1. **Unsorted Gmsh vertex ordering:** Raw vertices are **not** monotonically ordered around the contour and must be sorted counter-clockwise (CCW) by polar angle $\theta = \operatorname{atan2}(y, x)$ starting from $\theta = 0$ before computing differences or building ring edges.
2. **Shape-dependent angular spacing:** Physical **arc-length spacing** along the boundary is nearly uniform (`CV(Δs) ≤ 0.0011`), whereas **polar-angle spacing** encodes the ellipse aspect ratio directly:
   - Thin ellipse (`b/a = 0.511`, `dataset[0]`): `CV(Δθ) = 0.277`
   - Thick ellipse (`b/a = 0.797`): `CV(Δθ) = 0.082`

Because the legacy modes fed extrinsic `pos = p_cond = [cos θ_i, sin θ_i]` from the template into the Graph Network, the score network inferred target aspect ratio from template node clustering (`P1-D02`: aspect shift up to `0.166`, `G01` regression slope compressed to `0.620`).

### 1.2 Intrinsic Graph Representation

For a closed star-convex contour sorted CCW from $\theta = 0$ with $N$ vertices $\mathbf{p}_0, \dots, \mathbf{p}_{N-1}$:

1. **Cumulative arc-length fraction:**
   $$s_0 = 0, \qquad \Delta s_i = \|\mathbf{p}_{(i+1)\bmod N} - \mathbf{p}_i\|_2, \qquad L = \sum_{i=0}^{N-1} \Delta s_i, \qquad \tilde{s}_i = \frac{s_i}{L} \in [0, 1).$$
   (For uniform sampling templates, $\tilde{s}_i = i / N$, which carries **zero** shape information.)
2. **Intrinsic positional encoding & edge geometry:**
   $$\text{pos}_i = \mathbf{p}_{\text{cond}, i} = \begin{bmatrix} \cos(2\pi \tilde{s}_i) \\ \sin(2\pi \tilde{s}_i) \end{bmatrix} \in S^1.$$
   Because `pos` and `p_cond` lie uniformly on the unit circle regardless of aspect ratio, switching between a thin (`b/a = 0.511`) and circular (`b/a = 1.0`) template produces indistinguishable positional inputs.
3. **Node feature (`x`, diffused quantity):**
   Per-node normalised radius (or radial profile scaled to training corpus conventions):
   $$r_i = \|\mathbf{p}_i\|_2, \qquad \bar{r} = \frac{1}{N}\sum_{i=0}^{N-1} r_i, \qquad x_i = \frac{r_i}{\bar{r}}$$
   (or physical $r_i$ when combined with fixed chord normalisation; see dataset implementation config). Crucially, metric scale factor $\alpha = L / \bar{r}$ (or arc-length step $\Delta s_i = \alpha \Delta \tilde{s}_i$) must be recovered consistently during Cartesian reconstruction without reading $\theta_i$ from the template.

### 1.3 Exact Closed-Loop Polar Integration (Coastline-Regularised)

Given predicted radii $r_i$ and uniform fractional arc-length increments $\Delta \tilde{s}_i$ on a closed star-convex loop, Cartesian reconstruction requires finding the unknown polar angle increments $\Delta \theta_i > 0$ satisfying:

$$\Delta s_i^2 = (\alpha \, \Delta \tilde{s}_i)^2 \approx \Delta r_i^2 + r_{\text{mid}, i}^2 \, \Delta \theta_i^2, \qquad r_{\text{mid}, i} = \frac{r_i + r_{(i+1)\bmod N}}{2}.$$

**Coastline-inflation hazard at high $N$:** Under per-node diffusion jitter ($\sim 1\%$ of radius, fixed in node index per `P1-D02 §5`), raw finite differences $\Delta r_i = r_{(i+1)\bmod N} - r_i$ do not shrink as $1/N$, artificially inflating $\sum |\Delta r_i|$ and distorting $\alpha$ when transferring to $N = 192\text{–}384$.

**Fourier-regularised metric Jacobian:**
1. Low-pass filter $r(\tilde{s})$ keeping the lowest **`k_jac = 6`** Fourier modes to obtain $r_{\text{sm}, i}$ and smooth radial increments $\Delta r_{\text{sm}, i} = r_{\text{sm}, (i+1)\bmod N} - r_{\text{sm}, i}$ solely for computing the arc-length metric (retaining the raw $r_i$ as the radial coordinate unless explicitly post-smoothed).
2. Define the exact closed-loop winding constraint for the global perimeter scale $\alpha > \alpha_{\min} = \max_i \frac{|\Delta r_{\text{sm}, i}|}{\Delta \tilde{s}_i}$:
   $$F(\alpha) = \sum_{i=0}^{N-1} \frac{\sqrt{(\alpha \, \Delta \tilde{s}_i)^2 - \Delta r_{\text{sm}, i}^2}}{r_{\text{mid}, i}} - 2\pi = 0.$$
   Notice $F(\alpha)$ is strictly monotonically increasing for $\alpha > \alpha_{\min}$, guaranteeing a unique root.
3. Solve $F(\alpha^*) = 0$ to machine tolerance via **`scipy.optimize.brentq`**.
4. Recover cumulative angles:
   $$\Delta \theta_i = \frac{\sqrt{(\alpha^* \, \Delta \tilde{s}_i)^2 - \Delta r_{\text{sm}, i}^2}}{r_{\text{mid}, i}}, \qquad \theta_i = \sum_{j=0}^{i-1} \Delta \theta_j,$$
   and reconstruct the closed contour $(x_i, y_i) = (r_i \cos\theta_i, r_i \sin\theta_i)$ (then rescale chord to $c = 1.0$ per `PROTOCOL §2.1b` before CFD export).

### 1.4 Verified Numerical Sanity Check (Pre-Training)

| Test Case | Configuration | Verified Result |
|---|---|---|
| Clean round-trip (`pOnEllipse idx=2`) | No noise, `k_jac=6`, `brentq` | Max Cartesian error **`~1.7 × 10⁻⁵`** |
| Noisy multi-resolution robustness | 1% additive per-node radial noise, `N = 24 .. 384` | Aspect ratio `b/a` recovered accurately across the full `N = 24–384` ladder without coastline inflation |

### 1.5 MP-1 Viability Gate

Train 1 seed on `pOnEllipse` (`~85 min` on `labcomp` GTX 1060). Sample `G01`'s 20 held-out targets on `dataset[0]`'s thin template (`b/a = 0.511`).
- **Pass criterion:** Regression slope of generated `b/a` on true `b/a` improves from **`0.620`** (`P1-D02`) to **`≥ 0.90`**.

---

## 2. MP-2: 1-DOF Regularised Wall-Normal Offset (`AirfoilNormalOffsetDataset`)

### 2.1 Why Naive Analytic NACA-0012 Normals Fail

Parameterising an arbitrary cambered/thin/thick airfoil as a wall-normal offset from a symmetric NACA-0012 reference curve $\mathbf{x}_0(s)$,
$$\mathbf{x}(s) = \mathbf{x}_0(s) + \delta n(s) \, \hat{\mathbf{n}}_0(s),$$
fails in two distinct geometric ways if naive analytic normals $\hat{\mathbf{n}}_0(s)$ are used:

1. **Leading-edge evolute / swallowtail self-intersection:** For NACA-0012, the leading-edge radius of curvature is
   $$r_{\text{LE}} = 1.1019 \, t^2 c = 1.1019 \times (0.12)^2 c \approx \mathbf{0.01587\,c}.$$
   Along the analytic normal, any inward offset $\delta n < -r_{\text{LE}} = -0.01587\,c$ crosses the centre of curvature (the evolute), forming a self-intersecting swallowtail loop. Cambered or sharper-LE airfoils routinely require offsets beyond $-0.016\,c$ near the nose relative to NACA-0012.
2. **Sharp trailing-edge wedge discontinuity at $(1, 0)$:** At a sharp or finite-angle trailing edge (TE), the upper and lower analytic normals jump discontinuously in direction, leaving an unaddressed wedge gap or crossed ray fan near $x/c = 1$.

### 2.2 Regularised Normal-Offset Construction

1. **Canonical contour ordering & normalisation:** Normalise every airfoil to unit chord $c = 1.0$, translate LE to $(0, 0)$ and TE to $(1, 0)$ (de-rotated if needed), and trace **CCW**: **TE upper → LE → TE lower**.
2. **Uniform midpoint arc-length stations:** For resolution $N$, place stations at cell midpoints (avoiding placing a vertex exactly on the sharp TE cusp):
   $$\tilde{s}_i = \frac{i + 0.5}{N}, \qquad i = 0, \dots, N-1,$$
   giving reference template points $\mathbf{x}_0(\tilde{s}_i)$ on the closed NACA-0012 contour.
3. **Fourier-regularised tangent & outward unit normal (`smooth_modes = 8`):**
   Compute the closed-loop Fourier representation of $\mathbf{x}_0(\tilde{s})$ truncated to **`smooth_modes = 8`** harmonics to obtain a smooth tangent $\mathbf{t}_{\text{reg}}(\tilde{s}_i) = \frac{d\mathbf{x}_{0,\text{sm}}}{d\tilde{s}}(\tilde{s}_i)$ and outward unit normal (for CCW traversal):
   $$\hat{\mathbf{n}}_{\text{reg}}(\tilde{s}_i) = \frac{(t_{\text{reg}, y}, \, -t_{\text{reg}, x})}{\|\mathbf{t}_{\text{reg}}(\tilde{s}_i)\|_2}.$$
   For CCW traversal (tangent $(+1, 0)$ along the lower surface yields outward normal $(0, -1)$; tangent $(-1, 0)$ along the upper surface yields $(0, +1)$), rounding the LE and TE curvature via `smooth_modes = 8` eliminates both the swallowtail cusp at $-0.01587\,c$ and the TE normal jump, producing a smooth, non-crossing ray field spanning the airfoil family.
4. **Ray–polygon intersection encoding:** For each corpus airfoil polygon $\mathcal{P}$, cast the bidirectional line $\ell_i(\delta n) = \mathbf{x}_0(\tilde{s}_i) + \delta n \, \hat{\mathbf{n}}_{\text{reg}}(\tilde{s}_i)$ and solve for the signed wall-normal offset $\delta n_i \in \mathbb{R}$ intersecting $\mathcal{P}$ (selecting the physically matched surface intersection minimizing $|\delta n_i|$ with consistent branch/surface side check).
5. **Diffused node feature scaling:** Normalise by a fixed corpus scale factor so `x` is $\mathcal{O}(1)$ across the airfoil dataset without per-shape leakage:
   $$x_i = \frac{\delta n_i}{0.05}.$$
   (Exact scale factor `0.05` corresponds to 5% chord; verify corpus min/max clipping and round-trip RMS in `mp2_pca_and_validity_audit.py`.)
6. **Decoding (Cartesian reconstruction):**
   $$\delta n_i = 0.05 \, x_i, \qquad \mathbf{x}_i = \mathbf{x}_0(\tilde{s}_i) + \delta n_i \, \hat{\mathbf{n}}_{\text{reg}}(\tilde{s}_i).$$
   Check closed-loop validity: zero non-adjacent segment self-intersections, positive enclosed signed area, and smooth LE/TE closure.
7. **Intrinsic positional encoding:** Identical to MP-1 — `pos_i = p_cond_i = [cos(2π s̃_i), sin(2π s̃_i)]` (zero template-spacing leakage).

### 2.3 Dual-Surface Quadrature-Weighted DCT Conditioning (`fourier_dual`)

Unlike symmetric zero-lift ellipses, cambered airfoils produce distinct upper (suction) and lower (pressure) $C_p(x/c)$ curves. Extending the `P1-D01` fix (`norm="forward"` + chordwise quadrature abscissae):

- Compute the continuous cosine projection independently on the **upper** surface $(x_u/c, C_{p,u})$ and **lower** surface $(x_l/c, C_{p,l})$ using true chordwise abscissae and forward `1/N` normalisation (`K = 8` modes per surface).
- Concatenate both descriptors into a single resolution-invariant conditioning vector:
  $$\mathbf{c} = \begin{bmatrix} \mathrm{DCT}_{\text{quad, fwd}}^{(K)}(C_{p,u};\, x_u/c) \\ \mathrm{DCT}_{\text{quad, fwd}}^{(K)}(C_{p,l};\, x_l/c) \end{bmatrix} \in \mathbb{R}^{2K}, \qquad \texttt{cond\_dim} = 2K = 16.$$
- **Invariance check:** Re-evaluating $\mathbf{c}$ at arbitrary node counts must preserve `< 1%` relative L2 deviation against the reference resolution (matching `P1-D01 §6.1`'s `0.12–0.49%` result).

### 2.4 Multi-Resolution Training Ladder

Train with variable graph sizes sampled across:
$$\texttt{node\_counts} = [64, 80, 96, 128, 160, 192]$$
to support zero-shot evaluation both inside the range and extrapolating beyond it (e.g. `N = 48` and `N = 256` / `384`).

### 2.5 MP-2 Viability Gates (Phase 0)

1. **Multi-mode complexity:** Airfoil dataset requires **`M_99.9% ≥ 8`** PCA modes (contrasting with `pOnEllipse`'s `M_99.9% = 2`, `M_99% = 1`).
2. **Geometric validity:** **`> 90%`** of generated normal-offset airfoils are valid (simple closed polygon, positive area, zero self-intersections).
3. **Zero-shot node-count transfer:** Model generates valid, consistent airfoils across **`N = 64 → 256`** without retraining.

---

## 3. Clean Upgrade Path to Phase 2B: 2-DOF Local Frenet Frame `(δt, δn)`

`AirfoilNormalOffsetDataset` is intentionally a stepping stone (1 DOF per node, `x_i ∈ ℝ`) to unblock Paper 1 and ERCOFTAC ML4Fluids 2027 on a multi-mode benchmark. In Phase 2B (Paper 2 / Spike A), the same intrinsic arc-length graph, dual-surface quadrature conditioning, and regularised template frame generalise directly to **2-DOF local Frenet tangent-normal displacements**:

$$\mathbf{x}_i = \mathbf{x}_0(\tilde{s}_i) + \delta t_i \, \hat{\mathbf{t}}_{\text{reg}}(\tilde{s}_i) + \delta n_i \, \hat{\mathbf{n}}_{\text{reg}}(\tilde{s}_i), \qquad x_i = \begin{bmatrix} \delta t_i / \sigma_t \\ \delta n_i / \sigma_n \end{bmatrix} \in \mathbb{R}^2.$$

Key advantages carried forward unchanged:
- **Zero template-spacing leakage:** `pos = p_cond = [cos(2π s̃_i), sin(2π s̃_i)]` remains purely intrinsic.
- **Unrestricted reach:** Adding $\delta t_i$ relaxes the fixed-ray constraint, allowing sharp leading-edge radius variations, trailing-edge boat-tailing, variable chord/camber migration, and eventually multi-element or non-star-convex boundaries.
- **Differentiability for Spike A:** $\mathbf{x}_i(\delta t_i, \delta n_i)$ is linear and trivially differentiable (`jax.vjp`), feeding straight into differentiable soft-Bouzidi link-fraction weights $q(\mathbf{x})$ in coarse JAX-LBM (`XLB`).
