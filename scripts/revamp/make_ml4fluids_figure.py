"""Generate the 1-page 4-panel overview figure for ERCOFTAC ML4Fluids 2027.

All data are loaded directly from committed/recorded experiment outputs and
the MP-2 airfoil dataset audit — no hardcoded mock arrays.

Panels:
    (a) Quadrature-invariant spectral conditioning (P1-D01).
    (b) Template-spacing leakage vs node-count transfer (P1-D02 & P1-G01).
    (c) First-principles OpenLB drag grading & thin-template bias (P1-F04/G01).
    (d) Design-space dimensionality: pOnEllipse vs UIUC wall-normal airfoils
        (P1-B03 & MP-2), with NACA-0012 regularised-normal inset.

Outputs:
    DGN_Docs/conferences/ml4fluids2027/fig1_ml4fluids_overview.pdf
    DGN_Docs/conferences/ml4fluids2027/fig1_ml4fluids_overview.png
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from graph_diffusion.data.airfoil_normal import (  # noqa: E402
    naca0012_template,
    project_airfoil_to_normal_offset,
    reconstruct_airfoil_from_normal_offset,
)

_OUT_DIR = _ROOT / "DGN_Docs" / "conferences" / "ml4fluids2027"
_D01_JSON = (
    _ROOT / "outputs" / "paper1" / "P1-D01_conditioning-invariance" / "invariance.json"
)
_D02_DIR = _ROOT / "cfd" / "ellipse2d" / "shapes" / "d02_nodes"
_G01_DIR = _ROOT / "cfd" / "ellipse2d" / "shapes" / "g01_holdout"
_G01_TRUTH_DIR = _ROOT / "cfd" / "ellipse2d" / "shapes" / "g01_truth"
_G01_JSON = (
    _ROOT / "outputs" / "paper1" / "P1-G01_holdout-inverse-design" / "grading.json"
)
_B03_JSON = (
    _ROOT / "outputs" / "paper1" / "P1-B03_basis-reachability" / "reachability.json"
)
_MP2_AUDIT_JSON = (
    _ROOT / "outputs" / "revamp" / "MP2_airfoil_normal" / "dataset_audit.json"
)
_MP2_NPZ = _ROOT / "data" / "airfoil" / "raw" / "uiuc_neuralfoil_re1e5_aoa2.npz"


def _read_dat(path: Path) -> np.ndarray:
    pts = [
        tuple(float(v) for v in ln.split())
        for ln in path.read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    return np.asarray(pts, dtype=np.float64)


def _aspect_ratio(xy: np.ndarray) -> float:
    xc = xy[:, 0] - xy[:, 0].mean()
    yc = xy[:, 1] - xy[:, 1].mean()
    return float((yc.max() - yc.min()) / max(xc.max() - xc.min(), 1e-12))


def _load_aspect_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (g01_true_ba, g01_gen_ba, d02_true_ba, d02_gen_ba)."""
    truth_ba: dict[str, float] = {}
    for row in csv.DictReader((_G01_TRUTH_DIR / "manifest.csv").open()):
        xy = _read_dat(_G01_TRUTH_DIR / f"{row['tag']}.dat")
        truth_ba[row["label"]] = _aspect_ratio(xy)

    g01_groups: dict[str, list[float]] = {}
    for row in csv.DictReader((_G01_DIR / "manifest.csv").open()):
        if int(row["is_training_sample"]):
            continue
        xy = _read_dat(_G01_DIR / f"{row['tag']}.dat")
        g01_groups.setdefault(row["label"], []).append(_aspect_ratio(xy))

    g01_true = np.array([truth_ba[k] for k in sorted(g01_groups)])
    g01_gen = np.array([float(np.mean(g01_groups[k])) for k in sorted(g01_groups)])

    d02_groups: dict[str, list[float]] = {}
    for row in csv.DictReader((_D02_DIR / "manifest.csv").open()):
        if int(row["n_nodes"]) != 96:
            continue
        xy = _read_dat(_D02_DIR / f"{row['tag']}.dat")
        d02_groups.setdefault(row["label"], []).append(_aspect_ratio(xy))

    d02_true = np.array(
        [
            truth_ba[f"holdout_{k}"]
            for k in sorted(d02_groups)
            if f"holdout_{k}" in truth_ba
        ]
    )
    d02_gen = np.array(
        [
            float(np.mean(d02_groups[k]))
            for k in sorted(d02_groups)
            if f"holdout_{k}" in truth_ba
        ]
    )
    return g01_true, g01_gen, d02_true, d02_gen


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.0,
            "axes.titlesize": 8.6,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
        }
    )

    c_blue = "#1f5aa6"
    c_red = "#c0392b"
    c_teal = "#0d7c66"
    c_amber = "#d48806"
    c_gray = "#5c6770"

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.05))
    plt.subplots_adjust(wspace=0.31, left=0.048, right=0.985, top=0.84, bottom=0.19)

    # ── Panel (a): P1-D01 quadrature-invariant conditioning ──────────────
    ax = axes[0]
    d01 = json.loads(_D01_JSON.read_text())
    n_vals = np.array(d01["n_ladder"], dtype=float)
    ortho = np.array(
        [
            d01["scaling_diagnosis"][str(int(n))]["measured_rel_l2"] * 100.0
            for n in n_vals
        ]
    )
    sqrt_law = np.array(
        [
            d01["scaling_diagnosis"][str(int(n))]["sqrt_law_prediction"] * 100.0
            for n in n_vals
        ]
    )
    fwd_u = np.array(
        [
            d01["fix_verification"]["forward_uniform"][str(int(n))] * 100.0
            for n in n_vals
        ]
    )
    fwd_p = np.array(
        [
            d01["fix_verification"]["forward_positions"][str(int(n))] * 100.0
            for n in n_vals
        ]
    )

    ax.plot(
        n_vals, ortho, "o-", color=c_red, ms=3.8, lw=1.3, label="Ortho DCT (legacy)"
    )
    ax.plot(
        n_vals,
        sqrt_law,
        ":",
        color=c_gray,
        lw=1.0,
        label=r"$|\sqrt{N/96}-1|$",
    )
    ax.plot(n_vals, fwd_u, "s--", color=c_amber, ms=3.4, lw=1.1, label="1/N (uniform)")
    ax.plot(
        n_vals,
        fwd_p,
        "^-",
        color=c_teal,
        ms=3.8,
        lw=1.3,
        label="1/N + positions",
    )
    ax.annotate(
        "41.2%",
        xy=(192, ortho[-1]),
        xytext=(146, 39.5),
        fontsize=6.4,
        color=c_red,
        arrowprops={"arrowstyle": "-", "color": c_red, "lw": 0.6},
    )
    ax.annotate(
        "0.49%",
        xy=(48, fwd_p[0]),
        xytext=(60, 4.8),
        fontsize=6.4,
        color=c_teal,
        arrowprops={"arrowstyle": "-", "color": c_teal, "lw": 0.6},
    )
    ax.set_xlabel("Node count $N$ (ref. $N=96$)")
    ax.set_ylabel("Median rel. $L^2$ drift (%)")
    ax.set_title("(a) Spectral conditioning (D01)", fontweight="bold", pad=7)
    ax.set_xticks([48, 64, 96, 128, 192])
    ax.set_ylim(-1.8, 46.5)
    ax.grid(alpha=0.22, lw=0.5)
    ax.legend(loc="upper left", frameon=False, handlelength=1.6)

    # ── Panel (b): P1-D02 / P1-G01 template spacing leakage ──────────────
    ax = axes[1]
    g01_true, g01_gen, d02_true, d02_gen = _load_aspect_data()
    lims = [0.47, 0.87]
    ax.plot(lims, lims, "--", color=c_gray, lw=0.9, label="Ideal (slope = 1)")
    ax.scatter(
        g01_true,
        g01_gen,
        s=22,
        color=c_blue,
        alpha=0.88,
        zorder=3,
        label="G01 thin template (0.51)",
    )
    slope, intercept = np.polyfit(g01_true, g01_gen, 1)
    xs = np.array([g01_true.min(), g01_true.max()])
    ax.plot(xs, slope * xs + intercept, "-", color=c_blue, lw=1.2)
    ax.scatter(
        d02_true,
        d02_gen,
        s=26,
        marker="D",
        color=c_red,
        alpha=0.92,
        zorder=4,
        label="D02 circle template (1.0)",
    )
    ax.text(
        0.50,
        0.805,
        f"G01 slope = {slope:.2f}\n100% valid (N=24–384)",
        fontsize=6.4,
        color=c_blue,
        va="top",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#d0d7de", "lw": 0.5},
    )
    ax.set_xlabel("Target aspect ratio $b/a$")
    ax.set_ylabel("Generated aspect ratio $b/a$")
    ax.set_title("(b) Template spacing leakage (D02)", fontweight="bold", pad=7)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.grid(alpha=0.22, lw=0.5)
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.90,
        edgecolor="none",
        markerscale=0.9,
    )

    # ── Panel (c): P1-G01 OpenLB drag error vs b/a & ±2σ_Cd floor ────────
    ax = axes[2]
    g01 = json.loads(_G01_JSON.read_text())
    sigma_cd = float(g01["sigma"]["Cd"])
    truth_map = {
        row["label"]: _aspect_ratio(_read_dat(_G01_TRUTH_DIR / f"{row['tag']}.dat"))
        for row in csv.DictReader((_G01_TRUTH_DIR / "manifest.csv").open())
    }
    dcd_by_label: dict[str, list[float]] = {}
    for run in g01["runs"]:
        if not run.get("completed") or int(run.get("is_training_sample", 0)):
            continue
        if "Cd" in run and "Cd_target" in run and np.isfinite(run["Cd_target"]):
            dcd_by_label.setdefault(run["label"], []).append(
                float(run["Cd"]) - float(run["Cd_target"])
            )
    ba_pts, dcd_pts = [], []
    for label in sorted(dcd_by_label):
        if label in truth_map:
            ba_pts.append(truth_map[label])
            dcd_pts.append(float(np.mean(dcd_by_label[label])))
    ba_arr = np.asarray(ba_pts)
    cd_arr = np.asarray(dcd_pts)
    r_val = float(np.corrcoef(ba_arr, cd_arr)[0, 1])

    ax.axhspan(
        -2.0 * sigma_cd,
        2.0 * sigma_cd,
        color="#d5f0ea",
        alpha=0.75,
        zorder=0,
        label=rf"$\pm 2\sigma_{{C_d}}$ ({2*sigma_cd:.3f})",
    )
    ax.axhline(0.0, color=c_gray, lw=0.7, ls="--")
    thin_mask = ba_arr < 0.65
    ax.scatter(
        ba_arr[thin_mask],
        cd_arr[thin_mask],
        s=24,
        color=c_teal,
        zorder=3,
        label=f"Thin ({int((np.abs(cd_arr[thin_mask]) <= 2*sigma_cd).sum())}/{int(thin_mask.sum())} in band)",
    )
    ax.scatter(
        ba_arr[~thin_mask],
        cd_arr[~thin_mask],
        s=24,
        marker="s",
        color=c_red,
        zorder=3,
        label=f"Thick ({int((np.abs(cd_arr[~thin_mask]) <= 2*sigma_cd).sum())}/{int((~thin_mask).sum())} in band)",
    )
    ax.text(
        0.505,
        -0.140,
        f"$r = {r_val:.2f}$ · $\\rho_{{\\mathrm{{chance}}}} = 0.9954$",
        fontsize=6.3,
        color="#222",
    )
    ax.set_xlabel("Target aspect ratio $b/a$")
    ax.set_ylabel(r"OpenLB $\Delta C_d = C_d - C_{d,\mathrm{target}}$")
    ax.set_title("(c) First-principles grading (G01)", fontweight="bold", pad=7)
    ax.set_xlim(0.48, 0.81)
    ax.set_ylim(-0.155, 0.120)
    ax.grid(alpha=0.22, lw=0.5)
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.90,
        edgecolor="none",
        fontsize=6.1,
    )

    # ── Panel (d): PCA residual variance (pOnEllipse vs UIUC airfoils) ───
    ax = axes[3]
    b03 = json.loads(_B03_JSON.read_text())
    ell_evr = np.asarray(b03["explained_variance_ratio"], dtype=float)
    ell_res = np.maximum(1.0 - np.cumsum(ell_evr), 1e-7) * 100.0
    m_ell = np.arange(1, len(ell_res) + 1)

    audit = json.loads(_MP2_AUDIT_JSON.read_text())
    af_cum = np.asarray(audit["cum_evr_first_30"], dtype=float)
    af_res = np.maximum(1.0 - af_cum, 1e-7) * 100.0
    m_af = np.arange(1, len(af_res) + 1)
    m999_af = int(audit["pca_modes_999"])
    n_af = int(audit["n_total"])

    ax.semilogy(
        m_ell[:20],
        ell_res[:20],
        "o-",
        color=c_gray,
        ms=3.2,
        lw=1.2,
        label="pOnEllipse (2 modes)",
    )
    ax.semilogy(
        m_af[:20],
        af_res[:20],
        "s-",
        color=c_teal,
        ms=3.2,
        lw=1.35,
        label=f"UIUC airfoils (n={n_af}, {m999_af} modes)",
    )
    ax.axhline(0.1, color=c_red, ls="--", lw=0.8, alpha=0.85)
    ax.text(
        19.6,
        0.132,
        "0.1% (99.9% var.)",
        fontsize=5.8,
        color=c_red,
        ha="right",
        bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.85},
    )
    ax.set_xlabel("PCA modes $M$")
    ax.set_ylabel("Residual variance (%)")
    ax.set_title("(d) Wall-normal airfoil manifold (MP-2)", fontweight="bold", pad=7)
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(1e-4, 70.0)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.grid(alpha=0.22, lw=0.5, which="major")
    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#e5e7eb",
        fontsize=6.0,
    )

    # Compact inset: NACA-0012 template + regularised normal rays + cambered UIUC airfoil
    if _MP2_NPZ.exists():
        ins = ax.inset_axes([0.44, 0.45, 0.54, 0.46])
        npz = np.load(_MP2_NPZ, allow_pickle=True)
        coords_arr = npz["coords"]
        cambers = np.asarray(npz["camber"], dtype=float)
        # Pick a representative visibly cambered airfoil (near 85th percentile |camber|)
        pick = int(np.argsort(np.abs(cambers))[int(0.85 * len(cambers))])
        xy_t = np.asarray(coords_arr[pick], dtype=np.float64)
        x_0, n_reg, _ = naca0012_template(128, smooth_modes=8)
        dn = project_airfoil_to_normal_offset(xy_t, x_0, n_reg)
        xy_r = reconstruct_airfoil_from_normal_offset(dn, x_0, n_reg)
        x0c = np.vstack([x_0, x_0[:1]])
        xrc = np.vstack([xy_r, xy_r[:1]])
        ins.plot(x0c[:, 0], x0c[:, 1], "--", color=c_gray, lw=0.7)
        ins.plot(xrc[:, 0], xrc[:, 1], "-", color=c_teal, lw=1.0)
        for idx in range(0, 128, 8):
            p0 = x_0[idx]
            p1 = x_0[idx] + dn[idx] * n_reg[idx]
            ins.plot([p0[0], p1[0]], [p0[1], p1[1]], color=c_amber, lw=0.55)
        ins.set_xlim(-0.04, 1.04)
        ins.set_ylim(-0.14, 0.22)
        ins.set_aspect("equal")
        ins.set_xticks([])
        ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.45)
            sp.set_color("#b0b8c0")
        ins.set_title(
            r"$\mathbf{x}_0 + \delta n\,\hat{\mathbf{n}}_{\mathrm{reg}}$",
            fontsize=6.0,
            pad=2,
        )

    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = _OUT_DIR / "fig1_ml4fluids_overview.pdf"
    png_path = _OUT_DIR / "fig1_ml4fluids_overview.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    print(f"Saved {pdf_path.relative_to(_ROOT)} and {png_path.relative_to(_ROOT)}")


if __name__ == "__main__":
    main()
