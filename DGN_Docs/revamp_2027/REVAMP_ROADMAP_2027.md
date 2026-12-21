# DGN_Sup 2027 Revamp Roadmap

> **Master Plan:** [phd_master_plan_2027.md](file:///home/m22729ad/.gemini/antigravity/brain/0aa3cadf-78eb-4983-b0a8-52430ec8c2b1/phd_master_plan_2027.md)  
> **Scope:** Pillar 1 (`DGN_Sup`) execution calendar, Phase 0–3 gates, hard stop-rules, and 3-tier compute routing following the December 2026 Supervisory Revamp.  
> **Status:** Active · Created 21 Dec 2026.

---

## 1. Strategic Pivot Summary (Why pOnEllipse Stops at 12/29)

The completed pOnEllipse diagnostic record (**12/29** reported files in `DGN_Docs/paper1/results/`: `F01–F07`, `B01`, `B03`, `D01`, `D02`, `G01`; preserved immutable) established three decisive facts:

1. **One-dimensional manifold saturation (`P1-B03`, `P1-B01`, `P1-G01`):** A single PCA mode captures **99.60%** of shape variance and sits inside the OpenLB noise floor (`max |ΔCd| = 1.26σ_Cd`). Consequently, nearest-neighbour lookup beats generation paired on **18/20** held-out targets (`−4.28σ_ρ`, `t = −3.05`; `Cd` `t = +4.74`). Remaining pOnEllipse-only ablations (`A01–A04`, `B02`, `B04`, `C01–C04`, `D03`, `G02–G04`, `S01–S03`) are **frozen / superseded**.
2. **Instrument qualification & metric discipline (`P1-F04`, `P1-F07`):** Dead surface probes were caught and eliminated; `ρ` has a random-pair chance floor of **0.9954** (`σ_ρ = 0.00108`), demoting `ρ` behind `Cd` (`σ_Cd = 0.04742`) and ranking metrics. Export-scale correction (chord = 1.0) eliminated the Year-1 magnitude creep (`a` ratio `0.972`, `−0.73σ_a`).
3. **Discretisation invariance split (`P1-D01`, `P1-D02`):** Conditioning invariance was fixed (`41.17% → 0.49%` worst-case deviation via forward `1/N` normalisation + chordwise quadrature abscissae), and zero-shot node-count transfer succeeded across `N = 24–384` (100% valid, `b/a` within 1.9%). However, **template-spacing leakage** through extrinsic `p_cond = [cos θ, sin θ]` compressed the `G01` aspect-ratio slope to **0.620** (shift up to **0.166** between thin `0.511` and uniform `1.0` templates).

Therefore, `DGN_Sup` pivots to:
- **MP-1:** Fixing `P1-D02` spacing leakage in `pOnEllipse` via `feature_mode="radial_arc"`.
- **MP-2:** Moving to a genuinely multi-mode cambered airfoil corpus (UIUC Selig, ~1,670 airfoils) via 1-DOF regularised wall-normal offset `δn(s)`.
- **Phase 1A:** Re-grading airfoils with consistent **2D OpenLB laminar flow** (`Re ∈ [1000, 2000]`, `cfd/airfoil2d/`) plus three matched baselines (`k-NN`, `1D-CNN`, `PCA-DDPM`).
- **Phase 2B–3:** Upgrading to 2-DOF local Frenet tangent-normal `(δt, δn)` graph diffusion and testing Spike A (differentiable coarse JAX-LBM soft-Bouzidi adjoint guidance).

---

## 2. Phase 0 Day-by-Day Sprint Calendar (21–31 Dec 2026)

| Date | Primary Deliverable | Target Machine | Gate / Exit Check |
|---|---|---|---|
| **Mon 21 Dec** | Revamp docs & LaTeX skeleton (Track A); `radial_arc` + `AirfoilNormalOffsetDataset` design & unit tests | Local | Docs committed/verified; specs frozen in `revamp_2027/` |
| **Tue 22 Dec** | Complete MP-1 (`feature_mode="radial_arc"`) code + unit tests; launch MP-1 1-seed training (`~85 min`) | Local (dev/test) → `labcomp` (train) | `pytest`/`ruff`/`black`/`mypy` pass; MP-1 job queued |
| **Wed 23 Dec** | Download & clean UIUC Selig (`coord_seligFmt.zip`), label with NeuralFoil (`Re=1e5, α=2°`); run `mp2_pca_and_validity_audit.py` | Local | Measure valid count, round-trip RMS, `M_99%`, `M_99.9%`; update `AIRFOIL_DATASET_AUDIT.md` |
| **Thu 24 Dec** | Evaluate MP-1 checkpoint on `G01`'s 20 targets using `dataset[0]` thin template (`b/a = 0.511`); optional 20 OpenLB checks | Local (sample + OpenLB) | **MP-1 Gate:** aspect-ratio slope `≥ 0.90` (up from `0.620`) |
| **Fri 25 Dec** | Rest / Christmas break (optional unattended `labcomp` MP-2 training run if data ready) | `labcomp` (unattended) | — |
| **Sat 26 Dec** | Verify MP-2 training convergence; evaluate validity %, zero-shot `N = 64 → 256` transfer, and conditioning response | Local / `labcomp` | **MP-2 Gate:** `M_99.9% ≥ 8`, validity `> 90%`, node-count transfer holds |
| **Sun 27 Dec** | Generate `fig1_ml4fluids_overview.pdf` (4 panels: (a)–(d)) from verified CSV/JSON outputs; populate `ABSTRACT_BRIEF_AND_METRICS.md` | Local | Figure legible at A4 1-page scale (`0.98\textwidth`) |
| **Mon 28 Dec** | User drafts abstract prose inside `dobson_archie_main.tex` `[AUTHOR PROSE: ...]` blocks; compile on Overleaf/local `pdflatex` | Local / Overleaf | Strict **1-page A4** including figure & references |
| **Tue 29 Dec** | Proofread abstract numbers against `ABSTRACT_BRIEF_AND_METRICS.md`; internal supervisor review if available | Local | Zero unverified numbers; zero forbidden claim wording |
| **Wed 30 Dec** | Final PDF inspection (fonts embedded, `lastname_firstname_main.tex` naming, bibliography links, author/OpenReview profile) | Local / OpenReview | Clean compile, zero LaTeX warnings/overfull hboxes |
| **Thu 31 Dec** | **Submit ERCOFTAC ML4Fluids 2027 abstract to OpenReview** | OpenReview | **HARD STOP:** Submitted by 31 Dec regardless; no OpenLB airfoil work in Dec |

---

## 3. Jan–Sep 2027 Phased Gates & Hard Stop-Rules

| Phase | Window | Deliverable / Scope | Hard Stop-Rule / Supervisor Gate |
|---|---|---|---|
| **Phase 0** | 21–31 Dec 2026 | MP-1 (`radial_arc`), MP-2 (UIUC + NeuralFoil 1-DOF `δn(s)`), ERCOFTAC ML4Fluids abstract | **31 Dec:** Abstract submitted. No OpenLB airfoil rabbit holes in December. |
| **Phase 1A** | Jan – 20 Feb 2027 | 2D OpenLB laminar airfoil case (`cfd/airfoil2d/`, `Re ∈ [1000, 2000]`) + consistent training/grading `Cp`; 3 parameter-matched (±5%) baselines (`k-NN`, `1D-CNN`, `PCA-DDPM`) × 3 seeds | **20 Feb Freeze Gate:** Lock Paper 1 results table for ERCOFTAC slides & journal draft. Freeze 1-DOF code. |
| **Phase 1B** *(parallel pillar)* | Jan 2027 | `LBMWallSetup` 6-page Internal Technical Note ($Re=100$ sensitivity, blockage, OpenFOAM cross-check, tip-error localisation) | **31 Jan Gate:** Zero new $Re=100$ or Taira flat-plate runs until supervisors review the written note. |
| **Phase 2A** *(parallel pillar)* | Feb – Mar 2027 | Controlled 2D OpenLB Bouzidi vs bounce-back sweep ($Re \in \{100, 1000\}$; sine, ridge, Gaussian roughness); **DSFD 2027** abstract | **Mar Gate:** Pre-register and cap matrix at `≤ 36` CSF3 runs; submit DSFD 2027 abstract. |
| **Phase 2B** | Mar – Apr 2027 | Finalise Paper 1 (*MLST* / *SMO*) + arXiv; deliver **ERCOFTAC ML4Fluids talk (7–9 Apr, Florence)**; prototype 2-DOF local Frenet `(δt, δn)` graph diffusion | **15 Apr Gate:** Paper 1 submitted to *MLST* (and arXiv). |
| **Phase 3 (Dual Spike)** | Apr – May 2027 | **Spike A (3.5 wks):** 2D low-$Re$ differentiable JAX-LBM (`XLB`) soft-Bouzidi adjoint guiding 2-DOF DGN reverse sampling.<br>**Spike B (3.5 wks):** Phase B turbulent channel ($Re_\tau = 180/395$) in OpenLB-cuda + fused C++/CUDA 3-layer BFM-MLP inner-loop timing & a-posteriori test. | **31 May Flagship Gate:** Present quantitative Spike A vs Spike B scorecards to supervisors. Pick **ONE** primary Year-3 flagship integration. |
| **Phase 4** | Jun – Sep 2027 | Present **DSFD 2027** (Jun/Jul); submit Paper 2 (LBM Complex-Wall Near-Wall Error & Topography Fidelity → *PoF* / *Comput. Fluids*); launch chosen Paper 3 flagship; pass Year-2 Progression Review | **Sep 2027 Gate:** 2 journal papers submitted, 2 international conferences presented, Year-3 flagship active. |

---

## 4. Three-Tier Compute Routing Matrix

| Tier | Hardware & Environment | Primary Workload | Constraints & Access Rules |
|---|---|---|---|
| **Tier 1: Local Laptop** | RTX PRO 1000 Blackwell (**8 GB** VRAM), `uv`, `torch 2.8.0+cu128`, OpenLB (`1.9-0`, `-cuda`, `-double`, `CUDA_ARCH=120`) | Code dev, unit tests, `ruff`/`black`/`mypy`, UIUC download & NeuralFoil labelling, PCA audits, quick sampling, OpenLB smoke runs, figure generation | Keep interactive GPU responsive; offload multi-hour training runs to `labcomp` or CSF3 |
| **Tier 2: `labcomp` (Remote Single-GPU)** | Headless Ubuntu 24.04, **GTX 1060 6 GB (`sm_61` Pascal)**, driver 580; `/mnt/ssd` (356 GB compute clone), `/mnt/data` (1.8 TB backup mirror) | Unattended 147k-param single-seed `DGN_Sup` training (MP-1 ~85 min, MP-2 ~2–3 h, overnight ablations) | SSH via Tailscale `ssh labcomp` (`100.112.42.45`; LAN fallback `ssh labcomp-lan`). Queue via `~/Projects-Local/backup/labjob.sh` (1 FIFO `task-spooler` slot). **CRITICAL:** uses `torch 2.8.0+cu126` + `UV_NO_SYNC=1`; **never run `uv sync` on `labcomp`**. |
| **Tier 3: CSF3 (Manchester HPC)** | SLURM GPU/CPU cluster (H200/A100/V100 queues), OpenLB float tree (`~/h200-scratch/Software/olb-release`) | Multi-seed training sweeps (Paper 1: 4 models × 3 seeds), 2D OpenLB laminar airfoil dataset generation & grading batches (`cfd/airfoil2d/`), Phase 2A topography sweeps | Requires VPN (`gp-on` / `gp-off` invoking `hipreport.sh`). Use `DGN_Sup/scripts/*.slurm`; cap matrices before submitting. |

### `labjob.sh` Quick Reference
```bash
~/Projects-Local/backup/labjob.sh status
~/Projects-Local/backup/labjob.sh submit -L mp1-radial-arc "python train.py --config configs/revamp/MP1_radial_arc.yaml --device cuda"
~/Projects-Local/backup/labjob.sh logs [job_id]
~/Projects-Local/backup/labjob.sh history
~/Projects-Local/backup/labjob.sh pull-outputs [-n]   # dry-run with -n
```

### Claude CLI & Subagent Offloading
- **Antigravity parallel subagents:** Split independent tracks with disjoint strict file ownership (e.g. Track A docs/LaTeX vs Track B code/tests vs Track C data/audits).
- **Repo-scoped Claude CLI (`/home/m22729ad/.local/bin/claude`):** Use repo agents in `DGN_Sup/.claude/agents/` for scoped Python refactors/tests and global OpenLB specialists (`~/.claude/agents/openlb-*`) for `cfd/airfoil2d/` C++ case development and Bouzidi verification.
- **Zero-AI protection:** Keep Mon–Fri 09:00–10:30 strictly offline (pen, paper, Krüger et al., Chung et al. 2023, Ataei & Salehipour 2024) as specified in the master plan §5.

---

## 5. Related Documents

- [WALL_NORMAL_AND_ARCLENGTH_SPEC.md](WALL_NORMAL_AND_ARCLENGTH_SPEC.md) — Exact MP-1 and MP-2 mathematical specifications
- [AIRFOIL_DATASET_AUDIT.md](AIRFOIL_DATASET_AUDIT.md) — Dataset selection (UIUC + NeuralFoil vs OpenLB vs AirfRANS vs Joukowski)
- [../conferences/ml4fluids2027/ABSTRACT_BRIEF_AND_METRICS.md](../conferences/ml4fluids2027/ABSTRACT_BRIEF_AND_METRICS.md) — Verified numbers & OpenReview checklist
- [../paper1/EXPERIMENT_REGISTER.md](../paper1/EXPERIMENT_REGISTER.md) — Immutable pOnEllipse register (12/29 reported)
