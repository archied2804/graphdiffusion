"""Generate the clean, 2-panel aerofoil-focused figure for ERCOFTAC ML4Fluids 2027.

All curves and metrics come directly from real MP-2 dataset audit and trained
checkpoint evaluation outputs (``airfoil_inverse_eval.json`` + ``dataset_audit.json``).

Panels:
    (a) Local wall-normal boundary graph & zero-shot resolution transfer
        (NACA-0012 template + regularised normal rays -> held-out cambered
        UIUC target + zero-shot generated contours at N=64 and N=256).
    (b) Held-out aerofoil inverse design (target vs achieved dual-surface
        Cp(x/c), inverted aerodynamic axis, for two unseen UIUC test aerofoils
        with contour-overlay inset).

Outputs:
    DGN_Docs/conferences/ml4fluids2027/fig1_ml4fluids_overview.pdf
    DGN_Docs/conferences/ml4fluids2027/fig1_ml4fluids_overview.png
    DGN_Docs/conferences/ml4fluids2027/fig1a_boundary_representation.pdf
    DGN_Docs/conferences/ml4fluids2027/fig1b_airfoil_inverse_design.pdf
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from graph_diffusion.data.airfoil_normal import (  # noqa: E402
    naca0012_template,
    project_airfoil_to_normal_offset,
)

_OUT_DIR = _ROOT / "DGN_Docs" / "conferences" / "ml4fluids2027"
_AUDIT_JSON = _ROOT / "outputs" / "revamp" / "MP2_airfoil_normal" / "dataset_audit.json"
_EVAL_JSON = (
    _ROOT
    / "outputs"
    / "revamp"
    / "MP2_airfoil_normal"
    / "seed0"
    / "airfoil_inverse_eval.json"
)


def _close(xy: np.ndarray) -> np.ndarray:
    return np.vstack([xy, xy[0:1]])


def _plot_panel_a(
    ax: plt.Axes,
    showcase: dict[str, Any],
    audit: dict[str, Any],
    eval_data: dict[str, Any],
) -> None:
    c_blue = "#1f5aa6"
    c_teal = "#0d7c66"
    c_amber = "#d48806"
    c_gray = "#6c757d"

    x_0, n_reg, _ = naca0012_template(128, smooth_modes=8)
    xy_t = np.asarray(showcase["xy_target"], dtype=np.float64)
    xy_64 = np.asarray(showcase["xy_gen_64"], dtype=np.float64)
    xy_256 = np.asarray(showcase["xy_gen_256"], dtype=np.float64)
    dn = project_airfoil_to_normal_offset(xy_t, x_0, n_reg)

    x0_c = _close(x_0)
    xt_c = _close(xy_t)
    x256_c = _close(xy_256)

    ax.plot(
        x0_c[:, 0], x0_c[:, 1], "--", color=c_gray, lw=1.0, label="Template (NACA-0012)"
    )
    # Cleanly strided outward normal displacement rays.
    for idx in range(0, 128, 8):
        p0 = x_0[idx]
        p1 = x_0[idx] + dn[idx] * n_reg[idx]
        ax.plot(
            [p0[0], p1[0]], [p0[1], p1[1]], color=c_amber, lw=0.95, alpha=0.88, zorder=2
        )
    ax.plot(
        [],
        [],
        color=c_amber,
        lw=1.1,
        label=r"Normal offset $\delta n\,\hat{\mathbf{n}}_{\mathrm{reg}}$",
    )

    ax.plot(
        xt_c[:, 0],
        xt_c[:, 1],
        "-",
        color="#222222",
        lw=1.15,
        alpha=0.85,
        zorder=3,
        label=f"Held-out target ({showcase['name']})",
    )
    ax.plot(
        x256_c[:, 0],
        x256_c[:, 1],
        "-",
        color=c_blue,
        lw=1.65,
        zorder=4,
        label="Generated ($N=256$, zero-shot)",
    )
    ax.scatter(
        xy_64[::2, 0],
        xy_64[::2, 1],
        s=15,
        facecolors="none",
        edgecolors=c_teal,
        linewidths=0.85,
        zorder=5,
        label="Generated ($N=64$, zero-shot)",
    )

    n_af = int(audit["n_total"])
    m999 = int(audit["pca_modes_999"])
    v64 = float(eval_data["validity_by_node_count"]["64"]["simple_fraction"]) * 100.0
    v256 = float(eval_data["validity_by_node_count"]["256"]["simple_fraction"]) * 100.0
    rms_cross = float(eval_data["cross_resolution_sym_rms"]["256_vs_128_median"])
    ax.text(
        0.02,
        -0.175,
        (
            f"{n_af:,} UIUC aerofoils · {m999} PCA modes (99.9% var. vs 2 ellipse)\n"
            f"Zero-shot valid: {v64:.0f}% ($N=64$), {v256:.0f}% ($N=256$) · "
            f"cross-$N$ RMS {rms_cross:.1e}$c$"
        ),
        fontsize=6.9,
        color="#1f2933",
        va="bottom",
        ha="left",
        bbox={
            "boxstyle": "round,pad=0.32",
            "fc": "#f8fafc",
            "ec": "#cbd5e1",
            "lw": 0.65,
        },
    )

    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.20, 0.25)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Chord coordinate $x/c$")
    ax.set_ylabel("Normal coordinate $y/c$")
    ax.set_title(
        "(a) Wall-normal boundary graph & zero-shot $N$-transfer",
        fontweight="bold",
        pad=8,
    )
    ax.grid(alpha=0.20, lw=0.5)
    ax.legend(
        loc="upper right",
        ncol=2,
        fontsize=6.4,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#e2e8f0",
        columnspacing=0.9,
        handlelength=1.6,
    )


def _plot_panel_b(
    ax: plt.Axes,
    showcases: list[dict[str, Any]],
    eval_data: dict[str, Any],
) -> None:
    bl_x = np.asarray(eval_data["bl_x"], dtype=np.float64)
    palette = ["#1f5aa6", "#0d7c66"]

    for i_sc, sc in enumerate(showcases):
        col = palette[i_sc % len(palette)]
        cp_ut = np.asarray(sc["cp_upper_target"], dtype=np.float64)
        cp_lt = np.asarray(sc["cp_lower_target"], dtype=np.float64)
        cp_ug = np.asarray(sc["cp_upper_gen"], dtype=np.float64)
        cp_lg = np.asarray(sc["cp_lower_gen"], dtype=np.float64)
        tag = f"{sc['name']} ($C_L={sc['cl_target']:.2f}\\to{sc['cl_gen']:.2f}$)"

        ax.plot(bl_x, cp_ut, "--", color=col, lw=1.15, alpha=0.82)
        ax.plot(bl_x, cp_lt, "--", color=col, lw=1.15, alpha=0.82)
        ax.plot(bl_x, cp_ug, "-", color=col, lw=1.65, label=tag)
        ax.plot(bl_x, cp_lg, "-", color=col, lw=1.65)

    # Style key entries for solid vs dashed.
    ax.plot([], [], "-", color="#333333", lw=1.4, label="Generated ($N=128$)")
    ax.plot([], [], "--", color="#333333", lw=1.1, label="Held-out target")

    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Chord coordinate $x/c$")
    ax.set_ylabel(r"Surface pressure coefficient $C_p$")
    ax.set_title(
        r"(b) Held-out inverse design (target vs. achieved $C_p$)",
        fontweight="bold",
        pad=8,
    )
    ax.set_ylim(0.76, -1.06)
    ax.grid(alpha=0.20, lw=0.5)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.015),
        fontsize=6.1,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#cbd5e1",
        handlelength=1.6,
        labelspacing=0.28,
    )

    # Compact inset in the open mid-right interior between upper & lower Cp branches.
    ins = ax.inset_axes([0.50, 0.37, 0.45, 0.24])
    for i_sc, sc in enumerate(showcases):
        col = palette[i_sc % len(palette)]
        xt = _close(np.asarray(sc["xy_target"], dtype=np.float64))
        xg = _close(np.asarray(sc["xy_gen_128"], dtype=np.float64))
        ins.plot(xt[:, 0], xt[:, 1], "--", color=col, lw=0.85, alpha=0.8)
        ins.plot(xg[:, 0], xg[:, 1], "-", color=col, lw=1.15)
    ins.set_xlim(-0.04, 1.04)
    ins.set_ylim(-0.09, 0.14)
    ins.set_aspect("equal", adjustable="box")
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_linewidth(0.55)
        sp.set_color("#94a3b8")
    ins.patch.set_facecolor("white")
    ins.patch.set_alpha(0.95)
    ins.set_title(
        "Contour overlay (solid = gen, dash = target)",
        fontsize=5.6,
        pad=2.0,
        bbox={"fc": "white", "ec": "none", "pad": 0.4, "alpha": 0.9},
    )

    m = eval_data["model_metrics_n128"]
    ax.text(
        0.02,
        0.03,
        (
            f"Med. $C_p$ RMSE = {m['cp_rmse_median']:.3f} "
            f"($\\rho = {m['cp_rho_median']:.3f}$) · "
            f"$|\\Delta C_L|$ = {m['dcl_abs_median']:.2f}\n"
            f"Steering $r = {eval_data['steering_corr_cond_vs_shape']:.2f}$ "
            f"(NeuralFoil, Re$=10^5$, $\\alpha=2^\\circ$)"
        ),
        transform=ax.transAxes,
        fontsize=6.2,
        color="#1f2933",
        va="bottom",
        ha="left",
        bbox={
            "boxstyle": "round,pad=0.28",
            "fc": "#f8fafc",
            "ec": "#cbd5e1",
            "lw": 0.6,
        },
    )


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.4,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
        }
    )

    audit = json.loads(_AUDIT_JSON.read_text())
    eval_data = json.loads(_EVAL_JSON.read_text())
    showcases = eval_data["showcase_targets"]
    if not showcases:
        raise RuntimeError("No showcase targets found in airfoil_inverse_eval.json")

    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Combined 1x2 figure for the 1-page abstract.
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.25))
    plt.subplots_adjust(wspace=0.22, left=0.068, right=0.985, top=0.87, bottom=0.17)
    _plot_panel_a(axes[0], showcases[0], audit, eval_data)
    _plot_panel_b(axes[1], showcases, eval_data)
    fig.savefig(_OUT_DIR / "fig1_ml4fluids_overview.pdf", dpi=300)
    fig.savefig(_OUT_DIR / "fig1_ml4fluids_overview.png", dpi=240)
    plt.close(fig)

    # Standalone panel (a).
    fig_a, ax_a = plt.subplots(1, 1, figsize=(5.35, 3.25))
    plt.subplots_adjust(left=0.13, right=0.98, top=0.87, bottom=0.17)
    _plot_panel_a(ax_a, showcases[0], audit, eval_data)
    fig_a.savefig(_OUT_DIR / "fig1a_boundary_representation.pdf", dpi=300)
    plt.close(fig_a)

    # Standalone panel (b).
    fig_b, ax_b = plt.subplots(1, 1, figsize=(5.35, 3.25))
    plt.subplots_adjust(left=0.13, right=0.98, top=0.87, bottom=0.17)
    _plot_panel_b(ax_b, showcases, eval_data)
    fig_b.savefig(_OUT_DIR / "fig1b_airfoil_inverse_design.pdf", dpi=300)
    plt.close(fig_b)

    print(
        "Saved fig1_ml4fluids_overview.{pdf,png}, "
        "fig1a_boundary_representation.pdf, fig1b_airfoil_inverse_design.pdf"
    )


if __name__ == "__main__":
    main()
