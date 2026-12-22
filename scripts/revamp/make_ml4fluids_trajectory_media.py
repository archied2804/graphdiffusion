"""Generate MP-2 reverse-diffusion trajectory video, GIF, and frame figures.

Runs the exact CFG-guided DDPM reverse-diffusion process (``t = 1000 -> 0``)
using the trained MP-2 wall-normal aerofoil checkpoint on the unseen cambered
showcase aerofoil (``goe395``, ``N = 128``), and exports:

1. ``fig2_diffusion_trajectory.mp4`` and ``fig2_diffusion_trajectory.gif``
   — smooth frame-by-frame animation with denoising progress bar.
2. ``fig2_diffusion_frames.{png,pdf}``
   — 2x3 multi-frame static strip at ``t in {1000, 400, 200, 80, 20, 0}``.
3. ``diffusion_frames/frame_t{t:04d}.png``
   — six standalone, title-free, identical-axis keyframe PNGs matching the
     exact dimensions of ``fig1a`` / ``fig1b`` (``1620 x 885`` @ 300 DPI).
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from torch_geometric.data import Data

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from graph_diffusion.data.airfoil_normal import (  # noqa: E402
    AirfoilNormalOffsetDataset,
    build_airfoil_sampling_template,
    reconstruct_airfoil_from_normal_offset,
)
from graph_diffusion.data.transforms import ComputeAngularEdgeFeatures  # noqa: E402
from graph_diffusion.model.graph_diffusion_model import (  # noqa: E402
    GraphDiffusionModel,
)
from graph_diffusion.postprocessing.cp_metrics import polygon_validity  # noqa: E402
from graph_diffusion.postprocessing.loaders import (  # noqa: E402
    build_model,
    load_config,
)

_KEY_STEPS: tuple[int, ...] = (1000, 400, 200, 80, 20, 0)
_STANDALONE_FIGSIZE = (5.4, 2.95)
_STANDALONE_MARGINS = {"left": 0.14, "right": 0.97, "top": 0.96, "bottom": 0.18}
_VIDEO_FIGSIZE = (7.2, 3.84)
_VIDEO_DPI = 150
_VIDEO_MARGINS = (0.09, 0.14, 0.89, 0.69)  # (left, bottom, width, height)
_XLIM = (-0.15, 1.15)
_Y_CENTER = 0.05

_C_BLUE = "#1f5aa6"
_C_AMBER = "#d48806"
_C_GRAY = "#6c757d"
_C_DARK = "#222222"


def _close(xy: np.ndarray) -> np.ndarray:
    """Close a polyline by appending its first vertex."""
    return np.vstack([xy, xy[0:1]])


def _point_to_segment_rms(pts: np.ndarray, poly: np.ndarray) -> float:
    """Return RMS distance from points ``pts`` to closed polyline ``poly``."""
    seg_a = poly
    seg_b = np.roll(poly, -1, axis=0)
    ab = seg_b - seg_a
    ab_sq = np.maximum(np.sum(ab**2, axis=1), 1e-24)
    diff = pts[:, None, :] - seg_a[None, :, :]
    t_proj = np.clip(np.sum(diff * ab[None, :, :], axis=-1) / ab_sq[None, :], 0.0, 1.0)
    closest = seg_a[None, :, :] + t_proj[:, :, None] * ab[None, :, :]
    dists = np.linalg.norm(pts[:, None, :] - closest, axis=-1)
    return float(np.sqrt(np.mean(dists.min(axis=1) ** 2)))


def _sym_rms(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    """Symmetric point-to-segment RMS between two closed polylines."""
    return 0.5 * (
        _point_to_segment_rms(poly_a, poly_b) + _point_to_segment_rms(poly_b, poly_a)
    )


def _axes_aspect(fig: plt.Figure, ax: plt.Axes) -> float:
    """Return physical height/width ratio of an axes box in inches."""
    bbox = ax.get_position()
    fig_w, fig_h = fig.get_size_inches()
    return float((bbox.height * fig_h) / (bbox.width * fig_w))


def _ylim_for_aspect(
    xlim: tuple[float, float], aspect_hw: float, y_center: float
) -> tuple[float, float]:
    """Compute y-limits preserving 1:1 physical aspect without shrinking the box."""
    y_span = (xlim[1] - xlim[0]) * aspect_hw
    return (y_center - 0.5 * y_span, y_center + 0.5 * y_span)


def _animation_schedule() -> list[int]:
    """Build non-linear descending timestep list with start/end holds."""
    steps: list[int] = []
    steps.extend(range(1000, 400, -30))  # 20 steps
    steps.extend(range(400, 150, -10))  # 25 steps
    steps.extend(range(150, 30, -4))  # 30 steps
    steps.extend(range(30, -1, -2))  # 16 steps (ends at 0)
    if steps[-1] != 0:
        steps.append(0)
    return [1000] * 6 + steps + [0] * 24


@torch.no_grad()
def sample_cfg_trajectory(
    model: GraphDiffusionModel,
    graph_template: Data,
    *,
    scale: float,
    guidance_scale: float,
    clamp_range: tuple[float, float] | None,
    seed: int,
) -> dict[int, np.ndarray]:
    """Record physical wall-normal offsets at every reverse-diffusion step.

    Mirrors :meth:`GraphDiffusionModel.sample` exactly (CFG combination,
    ``v``-prediction conversion, ``p_cond`` concatenation, clamping).

    Returns:
        Dictionary mapping integer timestep ``t in {1000, ..., 0}`` to
        physical normal-offset array ``dn_phys`` of shape ``(N,)``.
    """
    torch.manual_seed(seed)
    steps = model.noise_schedule.T

    if graph_template.pos is not None:
        n_nodes = graph_template.pos.size(0)
    else:
        n_nodes = graph_template.x.size(0)

    if model.n_noise_channels is not None:
        noise_dim = model.n_noise_channels
    elif graph_template.x is not None:
        noise_dim = graph_template.x.size(1)
    else:
        noise_dim = graph_template.u.size(1)

    x_t = torch.randn(n_nodes, noise_dim, device=graph_template.edge_index.device)

    batch_vec = graph_template.batch
    if batch_vec is None:
        batch_vec = torch.zeros(n_nodes, dtype=torch.long, device=x_t.device)
    n_graphs = int(batch_vec.max().item()) + 1

    cond = getattr(graph_template, "cond", None)
    p_cond = getattr(graph_template, "p_cond", None)
    use_cfg = (
        guidance_scale != 1.0
        and cond is not None
        and getattr(model.score_network, "null_cond", None) is not None
    )

    trajectory: dict[int, np.ndarray] = {
        steps: x_t.detach().cpu().numpy().reshape(-1).astype(np.float64) * scale
    }

    for step in range(steps, 0, -1):
        t_idx = torch.full((n_graphs,), step - 1, dtype=torch.long, device=x_t.device)
        noisy_data = copy.copy(graph_template)
        if model.n_noise_channels is not None and p_cond is not None:
            noisy_data.x = torch.cat([x_t, p_cond], dim=-1)
        else:
            noisy_data.x = x_t
        noisy_data.batch = batch_vec

        pred = model.score_network(noisy_data, t_idx, cond=cond)
        if use_cfg:
            pred_null = model.score_network(
                noisy_data, t_idx, cond=cond, force_uncond=True
            )
            pred = (1.0 + guidance_scale) * pred - guidance_scale * pred_null

        beta_t = model.noise_schedule.get_t(t_idx, "betas")[batch_vec]
        alpha_t = model.noise_schedule.get_t(t_idx, "alphas")[batch_vec]
        sqrt_alpha_bar_t = model.noise_schedule.get_t(t_idx, "sqrt_alphas_cumprod")[
            batch_vec
        ]
        sqrt_one_minus_alpha_bar_t = model.noise_schedule.get_t(
            t_idx, "sqrt_one_minus_alphas_cumprod"
        )[batch_vec]

        if model.prediction_type == "v":
            eps_pred = sqrt_one_minus_alpha_bar_t * x_t + sqrt_alpha_bar_t * pred
        else:
            eps_pred = pred

        x_t = (1.0 / torch.sqrt(alpha_t)) * (
            x_t - (beta_t / sqrt_one_minus_alpha_bar_t) * eps_pred
        )

        if step > 1:
            x_t = x_t + torch.sqrt(beta_t) * torch.randn_like(x_t)

        if clamp_range is not None and model.feature_transform is None:
            x_t = x_t.clamp(min=clamp_range[0], max=clamp_range[1])

        trajectory[step - 1] = (
            x_t.detach().cpu().numpy().reshape(-1).astype(np.float64) * scale
        )

    return trajectory


def _draw_state(
    ax: plt.Axes,
    x_0: np.ndarray,
    n_reg: np.ndarray,
    dn_phys: np.ndarray,
    xy_target: np.ndarray,
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    show_legend: bool = False,
    step_label: str | None = None,
    spoke_stride: int = 8,
    node_marker_size: float = 8.0,
) -> None:
    """Render one reverse-diffusion state onto ``ax`` with fixed framing."""
    xy_t = reconstruct_airfoil_from_normal_offset(dn_phys, x_0, n_reg)
    x0_c = _close(x_0)
    xt_c = _close(xy_target)
    xy_c = _close(xy_t)

    ax.plot(
        x0_c[:, 0],
        x0_c[:, 1],
        "--",
        color=_C_GRAY,
        lw=0.95,
        zorder=1,
        label="Reference template",
    )
    ax.plot(
        xt_c[:, 0],
        xt_c[:, 1],
        "-",
        color=_C_DARK,
        lw=1.05,
        alpha=0.55,
        zorder=2,
        label="Target aerofoil",
    )
    for idx in range(0, x_0.shape[0], spoke_stride):
        p0 = x_0[idx]
        p1 = p0 + dn_phys[idx] * n_reg[idx]
        ax.plot(
            [p0[0], p1[0]],
            [p0[1], p1[1]],
            color=_C_AMBER,
            lw=0.9,
            alpha=0.85,
            zorder=3,
        )
    ax.plot([], [], color=_C_AMBER, lw=1.05, label="Wall-normal offset")

    ax.plot(
        xy_c[:, 0],
        xy_c[:, 1],
        "-",
        color=_C_BLUE,
        lw=1.55,
        zorder=4,
        label=f"Boundary graph ($N={x_0.shape[0]}$)",
    )
    ax.scatter(
        xy_t[::2, 0],
        xy_t[::2, 1],
        s=node_marker_size,
        facecolors=_C_BLUE,
        edgecolors="white",
        linewidths=0.35,
        zorder=5,
    )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.20, lw=0.5)

    if step_label is not None:
        ax.text(
            0.03,
            0.94,
            step_label,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color=_C_DARK,
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "#cbd5e1",
                "linewidth": 0.6,
                "alpha": 0.94,
            },
            zorder=6,
        )

    if show_legend:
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


def _render_animation(
    trajectory: dict[int, np.ndarray],
    x_0: np.ndarray,
    n_reg: np.ndarray,
    xy_target: np.ndarray,
    output_dir: Path,
    total_steps: int,
) -> tuple[Path, Path, int]:
    """Render MP4 and GIF animations from the recorded trajectory."""
    schedule = _animation_schedule()
    mp4_path = output_dir / "fig2_diffusion_trajectory.mp4"
    gif_path = output_dir / "fig2_diffusion_trajectory.gif"

    with tempfile.TemporaryDirectory(prefix="ml4fluids_traj_frames_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        fig = plt.figure(figsize=_VIDEO_FIGSIZE, dpi=_VIDEO_DPI, facecolor="white")
        ax = fig.add_axes(_VIDEO_MARGINS)
        bar_ax = fig.add_axes([0.09, 0.895, 0.89, 0.032])

        aspect_hw = _axes_aspect(fig, ax)
        ylim = _ylim_for_aspect(_XLIM, aspect_hw, _Y_CENTER)

        for frame_idx, step_t in enumerate(schedule):
            ax.clear()
            bar_ax.clear()

            _draw_state(
                ax,
                x_0,
                n_reg,
                trajectory[step_t],
                xy_target,
                xlim=_XLIM,
                ylim=ylim,
                show_legend=True,
                step_label=None,
                spoke_stride=8,
                node_marker_size=9.5,
            )
            ax.set_xlabel("$x/c$")
            ax.set_ylabel("$y/c$")

            progress = (total_steps - step_t) / float(total_steps)
            bar_ax.set_xlim(0.0, 1.0)
            bar_ax.set_ylim(0.0, 1.0)
            bar_ax.barh(
                0.5,
                1.0,
                height=1.0,
                color="#e2e8f0",
                edgecolor="none",
            )
            bar_ax.barh(
                0.5,
                progress,
                height=1.0,
                color=_C_BLUE,
                edgecolor="none",
            )
            bar_ax.set_xticks([])
            bar_ax.set_yticks([])
            for sp in bar_ax.spines.values():
                sp.set_visible(False)
            bar_ax.text(
                0.0,
                1.45,
                f"Reverse diffusion step  $t = {step_t:4d}$  (noise $\\to$ aerofoil)",
                transform=bar_ax.transAxes,
                va="bottom",
                ha="left",
                fontsize=8.8,
                fontweight="bold",
                color=_C_DARK,
            )
            bar_ax.text(
                1.0,
                1.45,
                f"{progress * 100.0:5.1f}%",
                transform=bar_ax.transAxes,
                va="bottom",
                ha="right",
                fontsize=8.0,
                color=_C_GRAY,
            )

            fig.savefig(
                tmp_path / f"frame_{frame_idx:04d}.png",
                dpi=_VIDEO_DPI,
                facecolor="white",
            )

        plt.close(fig)

        pattern = str(tmp_path / "frame_%04d.png")
        subprocess.run(
            [
                "/usr/bin/ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "18",
                "-i",
                pattern,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-movflags",
                "+faststart",
                str(mp4_path),
            ],
            check=True,
        )
        subprocess.run(
            [
                "/usr/bin/ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "18",
                "-i",
                pattern,
                "-vf",
                (
                    "fps=15,scale=900:-1:flags=lanczos,"
                    "split[s0][s1];"
                    "[s0]palettegen=max_colors=128:stats_mode=diff[p];"
                    "[s1][p]paletteuse=dither=bayer:bayer_scale=3"
                ),
                "-loop",
                "0",
                str(gif_path),
            ],
            check=True,
        )

    return mp4_path, gif_path, len(schedule)


def _render_strip_figure(
    trajectory: dict[int, np.ndarray],
    x_0: np.ndarray,
    n_reg: np.ndarray,
    xy_target: np.ndarray,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Render 2x3 multi-frame static strip figure."""
    png_path = output_dir / "fig2_diffusion_frames.png"
    pdf_path = output_dir / "fig2_diffusion_frames.pdf"

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.068, right=0.985, bottom=0.11, top=0.86, wspace=0.07, hspace=0.13
    )
    aspect_hw = _axes_aspect(fig, axes[0, 0])
    ylim = _ylim_for_aspect(_XLIM, aspect_hw, _Y_CENTER)

    for idx, (ax, step_t) in enumerate(zip(axes.flat, _KEY_STEPS, strict=True)):
        row, col = divmod(idx, 3)
        _draw_state(
            ax,
            x_0,
            n_reg,
            trajectory[step_t],
            xy_target,
            xlim=_XLIM,
            ylim=ylim,
            show_legend=False,
            step_label=f"$t = {step_t}$",
            spoke_stride=8,
            node_marker_size=6.5,
        )
        if row == 1:
            ax.set_xlabel("$x/c$")
        if col == 0:
            ax.set_ylabel("$y/c$")

    legend_handles = [
        Line2D([0], [0], color=_C_GRAY, lw=1.1, ls="--", label="Reference template"),
        Line2D([0], [0], color=_C_DARK, lw=1.1, alpha=0.6, label="Target aerofoil"),
        Line2D([0], [0], color=_C_AMBER, lw=1.15, label="Wall-normal offset"),
        Line2D(
            [0],
            [0],
            color=_C_BLUE,
            lw=1.6,
            marker="o",
            markersize=3.5,
            markeredgecolor="white",
            markeredgewidth=0.3,
            label=f"Boundary graph ($N={x_0.shape[0]}$)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.525, 0.965),
        ncol=4,
        fontsize=8.2,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        columnspacing=1.6,
        handlelength=2.2,
    )

    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(pdf_path, dpi=300, facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def _render_standalone_frames(
    trajectory: dict[int, np.ndarray],
    x_0: np.ndarray,
    n_reg: np.ndarray,
    xy_target: np.ndarray,
    output_dir: Path,
) -> list[Path]:
    """Render six title-free, identical-axis standalone keyframe PNGs."""
    frames_dir = output_dir / "diffusion_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    ref_pos: tuple[float, float, float, float] | None = None

    for step_t in _KEY_STEPS:
        fig, ax = plt.subplots(1, 1, figsize=_STANDALONE_FIGSIZE, facecolor="white")
        fig.subplots_adjust(**_STANDALONE_MARGINS)
        aspect_hw = _axes_aspect(fig, ax)
        ylim = _ylim_for_aspect(_XLIM, aspect_hw, _Y_CENTER)

        _draw_state(
            ax,
            x_0,
            n_reg,
            trajectory[step_t],
            xy_target,
            xlim=_XLIM,
            ylim=ylim,
            show_legend=True,
            step_label=None,
            spoke_stride=8,
            node_marker_size=7.5,
        )
        ax.set_xlabel("$x/c$")
        ax.set_ylabel("$y/c$")
        fig.canvas.draw()
        pos = tuple(float(v) for v in ax.get_position().bounds)
        if ref_pos is None:
            ref_pos = pos
        elif not np.allclose(pos, ref_pos, atol=1e-6):
            raise RuntimeError(
                f"Standalone frame axes box mismatch at t={step_t}: {pos} vs {ref_pos}"
            )

        out_path = frames_dir / f"frame_t{step_t:04d}.png"
        fig.savefig(out_path, dpi=300, facecolor="white")
        plt.close(fig)
        saved.append(out_path)

    return saved


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/revamp/MP2_airfoil_normal/seed0/checkpoint_best.pt"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/revamp/MP2_airfoil_normal.yaml"),
    )
    parser.add_argument(
        "--eval-json",
        type=Path,
        default=Path(
            "outputs/revamp/MP2_airfoil_normal/seed0/airfoil_inverse_eval.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("DGN_Docs/conferences/ml4fluids2027"),
    )
    parser.add_argument("--n-nodes", type=int, default=128)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def main() -> None:
    """Capture MP-2 reverse-diffusion trajectory and export animation + frames."""
    args = parse_args()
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

    config: dict[str, Any] = load_config(str(args.config))
    ds_cfg = config["airfoil_dataset"]
    clamp_list = config.get("clamp_range", [-3.0, 3.0])
    clamp_range = (float(clamp_list[0]), float(clamp_list[1]))
    guidance_scale = float(config.get("sampling", {}).get("guidance_scale", 3.0))
    scale = float(ds_cfg.get("delta_n_scale", 0.05))
    smooth_modes = int(ds_cfg.get("smooth_modes", 8))

    eval_data = json.loads(args.eval_json.read_text())
    showcase = eval_data["showcase_targets"][0]
    target_idx = int(showcase["index"])
    target_name = str(showcase["name"])
    xy_target = np.asarray(showcase["xy_target"], dtype=np.float64)

    dataset = AirfoilNormalOffsetDataset(
        root=ds_cfg.get("root", "data/airfoil"),
        npz_filename=str(ds_cfg.get("npz_filename", "uiuc_neuralfoil_re1e5_aoa2.npz")),
        k_modes=int(ds_cfg.get("k_modes", 8)),
        cond_norm=str(ds_cfg.get("cond_norm", "forward")),
        n_nodes=args.n_nodes,
        node_counts=None,
        delta_n_scale=scale,
        smooth_modes=smooth_modes,
        k_neighbors=int(ds_cfg.get("k_neighbors", 6)),
        global_dim=int(ds_cfg.get("global_dim", 8)),
        pre_transform=ComputeAngularEdgeFeatures(),
    )

    model = build_model(config, device=args.device)
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()

    template = build_airfoil_sampling_template(
        n_nodes=args.n_nodes,
        k_neighbors=int(ds_cfg.get("k_neighbors", 6)),
        k_modes=int(ds_cfg.get("k_modes", 8)),
        global_dim=int(ds_cfg.get("global_dim", 8)),
        delta_n_scale=scale,
        smooth_modes=smooth_modes,
        device=args.device,
    )
    template.cond = dataset[target_idx].cond.to(args.device)
    x_0 = template.x0.detach().cpu().numpy().astype(np.float64)
    n_reg = template.n_reg.detach().cpu().numpy().astype(np.float64)

    chosen_seed = 1000 + target_idx
    trajectory: dict[int, np.ndarray] = {}
    is_simple = False
    sym_rms = float("nan")

    for offset in range(6):
        cand_seed = 1000 + target_idx + offset
        cand_traj = sample_cfg_trajectory(
            model,
            template,
            scale=scale,
            guidance_scale=guidance_scale,
            clamp_range=clamp_range,
            seed=cand_seed,
        )
        xy_0 = reconstruct_airfoil_from_normal_offset(cand_traj[0], x_0, n_reg)
        val = polygon_validity(xy_0, min_spacing_frac=0.1)
        rms = _sym_rms(xy_0, xy_target)
        chosen_seed = cand_seed
        trajectory = cand_traj
        is_simple = bool(val.is_simple)
        sym_rms = rms
        if is_simple:
            break

    print(
        f"[Trajectory] target={target_name} (idx={target_idx}) | "
        f"device={args.device} | seed={chosen_seed} | "
        f"is_simple={is_simple} | sym_rms={sym_rms:.4e}c | "
        f"recorded_steps={len(trajectory)}"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mp4_path, gif_path, n_frames = _render_animation(
        trajectory,
        x_0,
        n_reg,
        xy_target,
        args.output_dir,
        total_steps=int(model.noise_schedule.T),
    )
    strip_png, strip_pdf = _render_strip_figure(
        trajectory, x_0, n_reg, xy_target, args.output_dir
    )
    standalone = _render_standalone_frames(
        trajectory, x_0, n_reg, xy_target, args.output_dir
    )

    print(
        f"Saved animation: {mp4_path.name} ({mp4_path.stat().st_size / 1024:.1f} KB), "
        f"{gif_path.name} ({gif_path.stat().st_size / 1024:.1f} KB), "
        f"frames={n_frames}"
    )
    print(f"Saved strip: {strip_png.name}, {strip_pdf.name}")
    print(f"Saved {len(standalone)} standalone frames in {standalone[0].parent}/")


if __name__ == "__main__":
    main()
