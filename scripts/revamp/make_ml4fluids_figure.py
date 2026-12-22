"""Generate two standalone, title-free aerofoil figures for ERCOFTAC ML4Fluids 2027.

Detailed metadata (dataset counts, UIUC names, exact metrics, operating
conditions) intentionally live in the LaTeX caption, keeping the panels
readable at a glance. Both standalone figures share identical figsize,
subplots_adjust margins, and axes box rectangles, and omit panel titles so
titles can be typeset directly in LaTeX.

Outputs:
    DGN_Docs/conferences/ml4fluids2027/fig1a_boundary_representation.png
    DGN_Docs/conferences/ml4fluids2027/fig1a_boundary_representation.pdf
    DGN_Docs/conferences/ml4fluids2027/fig1b_airfoil_inverse_design.png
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
_EVAL_JSON = (
    _ROOT
    / "outputs"
    / "revamp"
    / "MP2_airfoil_normal"
    / "seed0"
    / "airfoil_inverse_eval.json"
)


_FIGSIZE = (5.4, 2.95)
_SUBPLOT_MARGINS = {"left": 0.14, "right": 0.97, "top": 0.96, "bottom": 0.18}
_AXES_W_IN = _FIGSIZE[0] * (_SUBPLOT_MARGINS["right"] - _SUBPLOT_MARGINS["left"])
_AXES_H_IN = _FIGSIZE[1] * (_SUBPLOT_MARGINS["top"] - _SUBPLOT_MARGINS["bottom"])
_AXES_ASPECT = _AXES_H_IN / _AXES_W_IN


def _close(xy: np.ndarray) -> np.ndarray:
    return np.vstack([xy, xy[0:1]])


def _plot_panel_a(
    ax: plt.Axes,
    showcase: dict[str, Any],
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
        x0_c[:, 0], x0_c[:, 1], "--", color=c_gray, lw=1.0, label="Reference template"
    )
    for idx in range(0, 128, 8):
        p0 = x_0[idx]
        p1 = x_0[idx] + dn[idx] * n_reg[idx]
        ax.plot(
            [p0[0], p1[0]], [p0[1], p1[1]], color=c_amber, lw=1.0, alpha=0.88, zorder=2
        )
    ax.plot([], [], color=c_amber, lw=1.15, label="Wall-normal offset")

    ax.plot(
        xt_c[:, 0],
        xt_c[:, 1],
        "-",
        color="#222222",
        lw=1.15,
        alpha=0.85,
        zorder=3,
        label="Target aerofoil",
    )
    ax.plot(
        x256_c[:, 0],
        x256_c[:, 1],
        "-",
        color=c_blue,
        lw=1.65,
        zorder=4,
        label="Generated ($N=256$)",
    )
    ax.scatter(
        xy_64[::2, 0],
        xy_64[::2, 1],
        s=16,
        facecolors="none",
        edgecolors=c_teal,
        linewidths=0.9,
        zorder=5,
        label="Generated ($N=64$)",
    )

    x_min, x_max = -0.04, 1.04
    y_span = (x_max - x_min) * _AXES_ASPECT
    y_center = 0.05
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_center - 0.5 * y_span, y_center + 0.5 * y_span)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$x/c$")
    ax.set_ylabel("$y/c$")
    ax.grid(alpha=0.20, lw=0.5)
    ax.legend(
        loc="upper right",
        ncol=2,
        fontsize=6.8,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#e2e8f0",
        columnspacing=1.0,
        handlelength=1.6,
    )


def _plot_panel_b(
    ax: plt.Axes,
    showcases: list[dict[str, Any]],
    eval_data: dict[str, Any],
) -> None:
    bl_x = np.asarray(eval_data["bl_x"], dtype=np.float64)
    palette = ["#1f5aa6", "#0d7c66"]
    labels = ["Cambered aerofoil", "Symmetric aerofoil"]

    for i_sc, sc in enumerate(showcases):
        col = palette[i_sc % len(palette)]
        cp_ut = np.asarray(sc["cp_upper_target"], dtype=np.float64)
        cp_lt = np.asarray(sc["cp_lower_target"], dtype=np.float64)
        cp_ug = np.asarray(sc["cp_upper_gen"], dtype=np.float64)
        cp_lg = np.asarray(sc["cp_lower_gen"], dtype=np.float64)

        ax.plot(bl_x, cp_ut, "--", color=col, lw=1.15, alpha=0.82)
        ax.plot(bl_x, cp_lt, "--", color=col, lw=1.15, alpha=0.82)
        ax.plot(bl_x, cp_ug, "-", color=col, lw=1.65, label=labels[i_sc])
        ax.plot(bl_x, cp_lg, "-", color=col, lw=1.65)

    ax.plot([], [], "-", color="#333333", lw=1.4, label="Generated")
    ax.plot([], [], "--", color="#333333", lw=1.1, label="Target")

    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.98, -1.04)
    ax.set_xlabel("$x/c$")
    ax.set_ylabel("$C_p$")
    ax.grid(alpha=0.20, lw=0.5)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.02),
        fontsize=6.8,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#cbd5e1",
        handlelength=1.6,
        labelspacing=0.3,
    )

    # Minimal contour-overlay inset placed cleanly below the pressure-side curves.
    ins = ax.inset_axes([0.11, 0.022, 0.44, 0.175])
    for i_sc, sc in enumerate(showcases):
        col = palette[i_sc % len(palette)]
        xt = _close(np.asarray(sc["xy_target"], dtype=np.float64))
        xg = _close(np.asarray(sc["xy_gen_128"], dtype=np.float64))
        ins.plot(xt[:, 0], xt[:, 1], "--", color=col, lw=0.85, alpha=0.8)
        ins.plot(xg[:, 0], xg[:, 1], "-", color=col, lw=1.15)
    ins.set_xlim(-0.04, 1.04)
    ins.set_ylim(-0.085, 0.135)
    ins.set_aspect("equal", adjustable="box")
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.55)
        sp.set_color("#94a3b8")
    ins.patch.set_facecolor("white")
    ins.patch.set_alpha(0.95)
    ins.set_title(
        "Aerofoil contours",
        fontsize=6.1,
        pad=2.2,
    )


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.6,
            "axes.titlesize": 9.4,
            "axes.labelsize": 8.6,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
        }
    )

    eval_data = json.loads(_EVAL_JSON.read_text())
    showcases = eval_data["showcase_targets"]
    if not showcases:
        raise RuntimeError("No showcase targets found in airfoil_inverse_eval.json")

    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig_a, ax_a = plt.subplots(1, 1, figsize=_FIGSIZE)
    fig_a.subplots_adjust(**_SUBPLOT_MARGINS)
    _plot_panel_a(ax_a, showcases[0])
    fig_a.canvas.draw()
    pos_a = ax_a.get_position().bounds
    fig_a.savefig(_OUT_DIR / "fig1a_boundary_representation.pdf", dpi=300)
    fig_a.savefig(_OUT_DIR / "fig1a_boundary_representation.png", dpi=300)
    plt.close(fig_a)

    fig_b, ax_b = plt.subplots(1, 1, figsize=_FIGSIZE)
    fig_b.subplots_adjust(**_SUBPLOT_MARGINS)
    _plot_panel_b(ax_b, showcases, eval_data)
    fig_b.canvas.draw()
    pos_b = ax_b.get_position().bounds
    fig_b.savefig(_OUT_DIR / "fig1b_airfoil_inverse_design.pdf", dpi=300)
    fig_b.savefig(_OUT_DIR / "fig1b_airfoil_inverse_design.png", dpi=300)
    plt.close(fig_b)

    if not np.allclose(pos_a, pos_b, atol=1e-6):
        raise RuntimeError(f"Axes box mismatch: fig1a={pos_a}, fig1b={pos_b}")

    print(
        "Saved fig1a_boundary_representation.{png,pdf} and "
        "fig1b_airfoil_inverse_design.{png,pdf} "
        f"(figsize={_FIGSIZE}, axes_box={tuple(round(v, 4) for v in pos_a)}, "
        f"axes_in=({_AXES_W_IN:.3f}, {_AXES_H_IN:.3f}))"
    )


if __name__ == "__main__":
    main()
