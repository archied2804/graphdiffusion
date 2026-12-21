"""Audit MP-2 airfoil normal-offset dataset, PCA dimensionality, and checkpoints.

Mode 1 (always runs):
    Computes round-trip projection validity and RMS on all airfoils at
    ``n_nodes``, fits SVD/PCA on ``train_indices`` normal-offset profiles
    ``delta_n``, evaluates held-out reconstruction RMS on ``val_indices`` and
    ``test_indices`` for ``M = 1..30`` modes, checks Gate 1
    (``pca_modes_999 >= 8`` vs ``pOnEllipse``'s 2 modes), and writes
    ``dataset_audit.json`` plus ``mp2_pca_and_templates.png``.

Mode 2 (when ``--checkpoint`` is supplied):
    Loads the trained ``GraphDiffusionModel`` via
    ``graph_diffusion.postprocessing.loaders.build_model``, samples 20 held-out
    ``test_indices`` across ``N in (64, 128, 192, 256)`` using
    ``build_airfoil_sampling_template``, checks validity (target ``> 90%``),
    and writes ``checkpoint_eval.json`` plus ``mp2_generated_airfoils.png``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from graph_diffusion.data.airfoil_normal import (  # noqa: E402
    AirfoilNormalOffsetDataset,
    build_airfoil_sampling_template,
    naca0012_template,
    project_airfoil_to_normal_offset,
    reconstruct_airfoil_from_normal_offset,
)
from graph_diffusion.data.transforms import ComputeAngularEdgeFeatures  # noqa: E402
from graph_diffusion.postprocessing.cp_metrics import polygon_validity  # noqa: E402
from graph_diffusion.postprocessing.loaders import (  # noqa: E402
    build_model,
    load_config,
)

# Historical pOnEllipse PCA reference values cited for Gate 1 comparison.
_ELLIPSE_EVR_1 = 0.9960
_ELLIPSE_EVR_2 = 0.99998
_GATE1_MIN_MODES_999 = 8
_EVAL_NODE_COUNTS = (64, 128, 192, 256)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="PCA, round-trip validity, and checkpoint audit for MP-2."
    )
    parser.add_argument(
        "--npz",
        type=Path,
        default=Path("data/airfoil/raw/uiuc_neuralfoil_re1e5_aoa2.npz"),
        help="Path to prepared airfoil NPZ archive.",
    )
    parser.add_argument(
        "--partition",
        type=Path,
        default=Path("data/splits/mp2_airfoil_partition.json"),
        help="Path to stratified train/val/test JSON split.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/revamp/MP2_airfoil_normal"),
        help="Directory for JSON reports and diagnostic plots.",
    )
    parser.add_argument("--n-nodes", type=int, default=128, help="Audit node count.")
    parser.add_argument(
        "--smooth-modes",
        type=int,
        default=8,
        help="Fourier smoothing harmonics for NACA-0012 template normals.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional trained checkpoint (.pt) for Mode 2 generation audit.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/revamp/MP2_airfoil_normal.yaml"),
        help="Config YAML path (used in Mode 2).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device for Mode 2 sampling.",
    )
    return parser.parse_args()


def _load_coords(archive: np.lib.npyio.NpzFile) -> list[np.ndarray]:
    """Extract a list of ``(m_i, 2)`` float64 coordinate arrays from an NPZ."""
    coords_raw = archive["coords"]
    n_pts_arr = archive["n_pts"] if "n_pts" in archive.files else None
    out: list[np.ndarray] = []
    for i in range(len(coords_raw)):
        if coords_raw.ndim == 3:
            n_pts_i = (
                int(n_pts_arr[i]) if n_pts_arr is not None else coords_raw.shape[1]
            )
            out.append(np.asarray(coords_raw[i, :n_pts_i], dtype=np.float64))
        else:
            out.append(np.asarray(coords_raw[i], dtype=np.float64))
    return out


def _pca_modes_for_threshold(cum_evr: np.ndarray, threshold: float) -> int:
    """Return smallest 1-indexed mode count reaching ``threshold`` cumulative EVR."""
    hits = np.where(cum_evr >= threshold)[0]
    if hits.size == 0:
        return int(cum_evr.size)
    return int(hits[0]) + 1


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


def _run_dataset_audit(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Execute Mode 1: round-trip validity, PCA, and diagnostic plotting."""
    with np.load(args.npz, allow_pickle=True) as archive:
        coords_list = _load_coords(archive)
        names = [str(n) for n in archive["names"]]
        camber = (
            np.asarray(archive["camber"], dtype=np.float64)
            if "camber" in archive.files
            else np.zeros(len(coords_list), dtype=np.float64)
        )

    partition = json.loads(args.partition.read_text())
    train_idx = np.asarray(partition["train_indices"], dtype=np.int64)
    val_idx = np.asarray(partition["val_indices"], dtype=np.int64)
    test_idx = np.asarray(partition["test_indices"], dtype=np.int64)

    x_0, n_reg, _ = naca0012_template(args.n_nodes, smooth_modes=args.smooth_modes)
    n_total = len(coords_list)

    delta_all = np.empty((n_total, args.n_nodes), dtype=np.float64)
    rms_all = np.empty(n_total, dtype=np.float64)
    simple_flags = np.empty(n_total, dtype=bool)
    strict_flags = np.empty(n_total, dtype=bool)
    reconstructed_all: list[np.ndarray] = []

    for i, xy_i in enumerate(coords_list):
        dn_i = project_airfoil_to_normal_offset(xy_i, x_0, n_reg)
        xy_rec = reconstruct_airfoil_from_normal_offset(dn_i, x_0, n_reg)
        rms_fwd = _point_to_segment_rms(xy_rec, xy_i)
        rms_rev = _point_to_segment_rms(xy_i, xy_rec)
        rms_all[i] = 0.5 * (rms_fwd + rms_rev)
        val_rec = polygon_validity(xy_rec, min_spacing_frac=0.1)
        simple_flags[i] = bool(val_rec.is_simple)
        strict_flags[i] = bool(val_rec.is_valid)
        delta_all[i] = dn_i
        reconstructed_all.append(xy_rec)

    # Fit PCA via SVD on centred train delta_n profiles.
    dn_train = delta_all[train_idx]
    mean_dn = dn_train.mean(axis=0)
    centered_train = dn_train - mean_dn[None, :]
    _, singular_vals, vt = np.linalg.svd(centered_train, full_matrices=False)
    denom = max(dn_train.shape[0] - 1, 1)
    eigvals = (singular_vals**2) / float(denom)
    total_var = float(np.sum(eigvals))
    evr = eigvals / max(total_var, 1e-18)
    cum_evr = np.cumsum(evr)

    max_m = min(30, vt.shape[0])
    mode_counts = list(range(1, max_m + 1))

    def _split_recon_rms(indices: np.ndarray) -> dict[str, float]:
        if indices.size == 0:
            return {}
        centered = delta_all[indices] - mean_dn[None, :]
        out: dict[str, float] = {}
        for m in mode_counts:
            basis = vt[:m]
            approx = (centered @ basis.T) @ basis
            err = centered - approx
            out[str(m)] = float(np.sqrt(np.mean(err**2)))
        return out

    val_recon_rms = _split_recon_rms(val_idx)
    test_recon_rms = _split_recon_rms(test_idx)

    pca_99 = _pca_modes_for_threshold(cum_evr, 0.99)
    pca_999 = _pca_modes_for_threshold(cum_evr, 0.999)
    pca_9999 = _pca_modes_for_threshold(cum_evr, 0.9999)
    gate1_pass = bool(pca_999 >= _GATE1_MIN_MODES_999)

    report: dict[str, Any] = {
        "npz": str(args.npz),
        "partition": str(args.partition),
        "n_total": n_total,
        "n_train": int(train_idx.size),
        "n_val": int(val_idx.size),
        "n_test": int(test_idx.size),
        "n_nodes": int(args.n_nodes),
        "smooth_modes": int(args.smooth_modes),
        "roundtrip_simple_count": int(simple_flags.sum()),
        "roundtrip_simple_fraction": float(simple_flags.mean()),
        "roundtrip_strict_spacing_count": int(strict_flags.sum()),
        "roundtrip_strict_spacing_fraction": float(strict_flags.mean()),
        "roundtrip_valid_count": int(simple_flags.sum()),
        "roundtrip_valid_fraction": float(simple_flags.mean()),
        "roundtrip_rms_mean": float(rms_all.mean()),
        "roundtrip_rms_median": float(np.median(rms_all)),
        "roundtrip_rms_p95": float(np.percentile(rms_all, 95)),
        "roundtrip_rms_max": float(rms_all.max()),
        "delta_n_min": float(delta_all.min()),
        "delta_n_max": float(delta_all.max()),
        "pca_modes_99": pca_99,
        "pca_modes_999": pca_999,
        "pca_modes_9999": pca_9999,
        "evr_first_30": [float(v) for v in evr[:max_m]],
        "cum_evr_first_30": [float(v) for v in cum_evr[:max_m]],
        "val_recon_rms_by_mode": val_recon_rms,
        "test_recon_rms_by_mode": test_recon_rms,
        "reference_ellipse": {
            "cum_evr_1_mode": _ELLIPSE_EVR_1,
            "cum_evr_2_modes": _ELLIPSE_EVR_2,
        },
        "gate1_min_modes_999": _GATE1_MIN_MODES_999,
        "gate1_pass": gate1_pass,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / "dataset_audit.json"
    audit_path.write_text(json.dumps(report, indent=2) + "\n")

    # Build diagnostic plot.
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    # Panel 1: NACA-0012 template and regularised outward normals.
    ax0 = axes[0]
    closed_x0 = np.vstack([x_0, x_0[0:1]])
    ax0.plot(closed_x0[:, 0], closed_x0[:, 1], color="black", lw=1.6, label="NACA-0012")
    stride = max(args.n_nodes // 32, 1)
    ax0.quiver(
        x_0[::stride, 0],
        x_0[::stride, 1],
        n_reg[::stride, 0],
        n_reg[::stride, 1],
        angles="xy",
        scale_units="xy",
        scale=20.0,
        color="tab:blue",
        width=0.004,
        label=f"n_reg (sm={args.smooth_modes})",
    )
    ax0.set_title("Template & Regularised Normals")
    ax0.set_xlabel("x/c")
    ax0.set_ylabel("y/c")
    ax0.set_aspect("equal", adjustable="box")
    ax0.legend(loc="upper right", fontsize=8)
    ax0.grid(True, alpha=0.3)

    # Panel 2: Sample cambered UIUC airfoils reconstructed from delta_n.
    ax1 = axes[1]
    order_camber = np.argsort(camber)[::-1]
    pick = order_camber[: min(3, n_total)]
    colors = ["tab:orange", "tab:green", "tab:red"]
    for idx_pos, sample_idx in enumerate(pick):
        xy_orig = coords_list[int(sample_idx)]
        xy_rec = reconstructed_all[int(sample_idx)]
        c_val = colors[idx_pos % len(colors)]
        closed_orig = np.vstack([xy_orig, xy_orig[0:1]])
        closed_rec = np.vstack([xy_rec, xy_rec[0:1]])
        ax1.plot(
            closed_orig[:, 0],
            closed_orig[:, 1],
            color=c_val,
            lw=1.2,
            alpha=0.5,
            linestyle="--",
        )
        ax1.plot(
            closed_rec[:, 0],
            closed_rec[:, 1],
            color=c_val,
            lw=1.4,
            label=f"{names[int(sample_idx)]} (RMS={rms_all[int(sample_idx)]:.2e})",
        )
    ax1.set_title("Cambered UIUC Reconstructions (solid=rec, dash=orig)")
    ax1.set_xlabel("x/c")
    ax1.set_ylabel("y/c")
    ax1.set_aspect("equal", adjustable="box")
    ax1.legend(loc="upper right", fontsize=7)
    ax1.grid(True, alpha=0.3)

    # Panel 3: Cumulative EVR vs pOnEllipse reference.
    ax2 = axes[2]
    x_modes = np.arange(1, max_m + 1)
    ax2.plot(x_modes, cum_evr[:max_m], marker="o", ms=3.5, label="UIUC delta_n PCA")
    ax2.scatter(
        [1, 2],
        [_ELLIPSE_EVR_1, _ELLIPSE_EVR_2],
        color="tab:red",
        zorder=5,
        label="pOnEllipse (1: 99.60%, 2: 99.998%)",
    )
    ax2.axhline(0.999, color="gray", linestyle=":", lw=1.0, label="99.9% threshold")
    ax2.axvline(pca_999, color="tab:blue", linestyle="--", lw=1.0, alpha=0.7)
    ax2.set_title(f"Cumulative EVR (99.9% at {pca_999} modes; Gate1={gate1_pass})")
    ax2.set_xlabel("Number of PCA modes")
    ax2.set_ylabel("Cumulative explained variance ratio")
    ax2.set_ylim(0.5, 1.005)
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig_path = args.output_dir / "mp2_pca_and_templates.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(
        f"[Mode 1] simple={simple_flags.mean() * 100:.2f}%, "
        f"strict_spacing={strict_flags.mean() * 100:.2f}%, "
        f"median_rms={np.median(rms_all):.3e}, "
        f"pca_modes_999={pca_999}, gate1_pass={gate1_pass}"
    )
    print(f"Wrote {audit_path} and {fig_path}")
    return report


def _run_checkpoint_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Mode 2: sample held-out test airfoils across node counts."""
    config = load_config(str(args.config))
    ds_cfg = config["airfoil_dataset"]
    clamp_list = config.get("clamp_range", [-3.0, 3.0])
    clamp_range = (float(clamp_list[0]), float(clamp_list[1]))
    guidance_scale = float(config.get("sampling", {}).get("guidance_scale", 3.0))
    dps_weight = float(config.get("sampling", {}).get("dps_guidance_weight", 0.0))

    model = build_model(config, device=args.device)
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval()

    dataset = AirfoilNormalOffsetDataset(
        root=ds_cfg.get("root", str(args.npz.parent.parent)),
        npz_filename=args.npz.name,
        k_modes=int(ds_cfg.get("k_modes", 8)),
        cond_norm=str(ds_cfg.get("cond_norm", "forward")),
        n_nodes=int(args.n_nodes),
        node_counts=None,
        delta_n_scale=float(ds_cfg.get("delta_n_scale", 0.05)),
        smooth_modes=int(ds_cfg.get("smooth_modes", 8)),
        k_neighbors=int(ds_cfg.get("k_neighbors", 6)),
        global_dim=int(ds_cfg.get("global_dim", 8)),
        pre_transform=ComputeAngularEdgeFeatures(),
    )

    partition = json.loads(args.partition.read_text())
    test_indices = [int(i) for i in partition["test_indices"]][:20]
    if not test_indices:
        raise ValueError("test_indices in partition file is empty")

    results_by_n: dict[str, Any] = {}
    sample_plots: dict[int, list[np.ndarray]] = {}

    torch.manual_seed(0)
    with torch.no_grad():
        for n_eval in _EVAL_NODE_COUNTS:
            template = build_airfoil_sampling_template(
                n_nodes=n_eval,
                k_neighbors=int(ds_cfg.get("k_neighbors", 6)),
                k_modes=int(ds_cfg.get("k_modes", 8)),
                global_dim=int(ds_cfg.get("global_dim", 8)),
                delta_n_scale=float(ds_cfg.get("delta_n_scale", 0.05)),
                smooth_modes=int(ds_cfg.get("smooth_modes", 8)),
                device=args.device,
            )
            x_0 = template.x0.detach().cpu().numpy().astype(np.float64)
            n_reg = template.n_reg.detach().cpu().numpy().astype(np.float64)
            scale = float(template.delta_n_scale.item())

            simple_count = 0
            strict_count = 0
            intersections: list[int] = []
            saved_shapes: list[np.ndarray] = []

            for idx in test_indices:
                tmpl = template.clone()
                tmpl.cond = dataset[idx].cond.to(args.device)
                gen = model.sample(
                    tmpl,
                    clamp_range=clamp_range,
                    guidance_scale=guidance_scale,
                    dps_guidance_weight=dps_weight,
                )
                delta_n = gen.x.detach().cpu().numpy().reshape(-1) * scale
                xy_gen = reconstruct_airfoil_from_normal_offset(delta_n, x_0, n_reg)
                val = polygon_validity(xy_gen, min_spacing_frac=0.1)
                if val.is_simple:
                    simple_count += 1
                if val.is_valid:
                    strict_count += 1
                intersections.append(int(val.n_self_intersections))
                if len(saved_shapes) < 4:
                    saved_shapes.append(xy_gen)

            simple_frac = simple_count / float(len(test_indices))
            strict_frac = strict_count / float(len(test_indices))
            results_by_n[str(n_eval)] = {
                "n_samples": len(test_indices),
                "n_simple": simple_count,
                "simple_fraction": simple_frac,
                "n_strict_spacing_valid": strict_count,
                "strict_spacing_valid_fraction": strict_frac,
                "n_valid": simple_count,
                "valid_fraction": simple_frac,
                "mean_self_intersections": float(np.mean(intersections)),
                "pass_90pct": bool(simple_frac > 0.90),
            }
            sample_plots[n_eval] = saved_shapes

    all_pass = all(entry["pass_90pct"] for entry in results_by_n.values())
    eval_report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "n_test_sampled": len(test_indices),
        "results_by_node_count": results_by_n,
        "all_above_90pct": bool(all_pass),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    eval_path = args.output_dir / "checkpoint_eval.json"
    eval_path.write_text(json.dumps(eval_report, indent=2) + "\n")

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5))
    for ax, n_eval in zip(axes.flat, _EVAL_NODE_COUNTS, strict=True):
        shapes = sample_plots[n_eval]
        for s_idx, xy_gen in enumerate(shapes):
            closed = np.vstack([xy_gen, xy_gen[0:1]])
            ax.plot(closed[:, 0], closed[:, 1], lw=1.3, label=f"test #{s_idx}")
        pct = results_by_n[str(n_eval)]["valid_fraction"] * 100.0
        ax.set_title(f"N={n_eval} ({pct:.1f}% valid)")
        ax.set_xlabel("x/c")
        ax.set_ylabel("y/c")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=7)

    fig.tight_layout()
    fig_path = args.output_dir / "mp2_generated_airfoils.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(
        f"[Mode 2] all_above_90pct={all_pass} "
        + ", ".join(
            f"N={k}:{v['valid_fraction'] * 100:.1f}%" for k, v in results_by_n.items()
        )
    )
    print(f"Wrote {eval_path} and {fig_path}")
    return eval_report


def main() -> None:
    """Run dataset PCA/validity audit and optional checkpoint sampling audit."""
    args = parse_args()
    _run_dataset_audit(args)
    if args.checkpoint is not None:
        _run_checkpoint_eval(args)


if __name__ == "__main__":
    main()
