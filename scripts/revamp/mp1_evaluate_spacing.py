#!/usr/bin/env python3
"""Evaluate MP-1 arc-length parameterisation against the P1-G01 spacing leak.

Loads the frozen 20 in-distribution targets from
``data/splits/paper1_eval_targets.json`` and samples shapes under three
template regimes:

  (a) ``dataset[0]``'s template (fixed thin ellipse, e.g. ``b/a=0.511, N=60``).
  (b) A uniform ``N=96`` arc-length template.
  (c) A node-count ladder ``N in (24, 48, 96, 192, 384)`` on 4 representative
      targets spanning the thickness range.

Reconstructs ``(x, y)`` via :func:`arc_radial_to_xy`, centres and normalises
chord to ``1.0``, checks :func:`polygon_validity`, measures generated vs. true
aspect ratio ``b/a``, computes OLS slope and Pearson ``r``, and compares
against the ``P1-G01`` baseline slope (``0.620``) with gate ``slope >= 0.90``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch_geometric.data import Data

from graph_diffusion.data.pOnEllipse import (
    _H5_COL_X,
    _H5_COL_Y,
    _H5_DATA_KEY,
    _build_ring_edge_index,
)
from graph_diffusion.data.pOnEllipseConditional import pOnEllipseConditionalDataset
from graph_diffusion.data.transforms import ComputeAngularEdgeFeatures
from graph_diffusion.postprocessing.cp_metrics import polygon_validity
from graph_diffusion.postprocessing.inference import (
    arc_radial_to_xy,
    sample_shapes_from_cond,
    template_arclengths,
)
from graph_diffusion.postprocessing.loaders import (
    build_model,
    load_checkpoint,
    load_config,
)

P1_G01_BASELINE_SLOPE = 0.620
GATE_MIN_SLOPE = 0.90
LADDER_NODE_COUNTS = (24, 48, 96, 192, 384)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate MP-1 arc-length model spacing invariance (D02 fix)."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained MP-1 model checkpoint (.pt).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/revamp/MP1_arclength_ellipse.yaml",
        help="Path to MP-1 YAML config.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/revamp/MP1_arclength_ellipse",
        help="Directory to write mp1_spacing_report.json and figures.",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=3,
        help="Number of reverse-diffusion samples per target.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device string.",
    )
    return parser.parse_args()


def arc_ring_template(
    s_frac: np.ndarray,
    ref: Data,
    device: str,
    k_neighbors: int = 6,
) -> Data:
    """Build a ring template graph encoded with arc-length circle coordinates.

    Args:
        s_frac: Fractional perimeter arc-lengths in ``[0, 1)``, shape ``(N,)``.
        ref: Reference graph providing ``u`` width.
        device: Target torch device.
        k_neighbors: Ring neighbours on each side. Defaults to ``6``.

    Returns:
        PyG :class:`Data` object with ``pos = p_cond = [cos(2πs), sin(2πs)]``
        and ``edge_attr = [sin(2πΔs), cos(2πΔs)]``.
    """
    s_arr = np.asarray(s_frac, dtype=np.float32)
    n_nodes = int(s_arr.shape[0])
    phi = 2.0 * np.pi * s_arr
    pos_np = np.stack([np.cos(phi), np.sin(phi)], axis=1).astype(np.float32)
    pos = torch.tensor(pos_np, dtype=torch.float32, device=device)

    k_eff = min(k_neighbors, max(1, (n_nodes - 1) // 2))
    edge_index = _build_ring_edge_index(n_nodes, k_eff).to(device)
    src, dst = edge_index
    s_t = torch.tensor(s_arr, dtype=torch.float32, device=device)
    ds = s_t[dst] - s_t[src]
    two_pi = 2.0 * float(np.pi)
    edge_attr = torch.stack(
        [torch.sin(two_pi * ds), torch.cos(two_pi * ds)],
        dim=-1,
    )

    u = torch.zeros_like(ref.u, device=device)
    x_dummy = torch.zeros((n_nodes, 1), dtype=torch.float32, device=device)
    return Data(
        x=x_dummy,
        edge_index=edge_index,
        edge_attr=edge_attr,
        pos=pos,
        p_cond=pos.clone(),
        u=u,
    )


def ellipse_aspect_ratio(xy: np.ndarray) -> float:
    """Compute rotation-invariant aspect ratio ``b/a`` via centred conic fit.

    Falls back to the bounding-box ratio if the fitted quadratic form is not
    positive definite.

    Args:
        xy: Boundary coordinates of shape ``(N, 2)``.

    Returns:
        Estimated minor-to-major axis ratio ``b/a``.
    """
    xc = xy - xy.mean(axis=0, keepdims=True)
    x_coord = xc[:, 0]
    y_coord = xc[:, 1]
    design = np.stack([x_coord * x_coord, x_coord * y_coord, y_coord * y_coord], axis=1)
    coeffs, *_ = np.linalg.lstsq(design, np.ones_like(x_coord), rcond=None)
    a_coeff, b_coeff, c_coeff = coeffs
    mat = np.array(
        [[a_coeff, 0.5 * b_coeff], [0.5 * b_coeff, c_coeff]], dtype=np.float64
    )
    eigvals = np.linalg.eigvalsh(mat)
    if np.any(eigvals <= 0.0):
        span_x = float(x_coord.max() - x_coord.min())
        span_y = float(y_coord.max() - y_coord.min())
        return span_y / max(span_x, 1e-10)
    return float(np.sqrt(eigvals.min() / eigvals.max()))


def centre_and_normalise_chord(xy: np.ndarray) -> np.ndarray:
    """Centre polygon at its centroid and scale chord length to ``1.0``."""
    centred = xy - xy.mean(axis=0, keepdims=True)
    chord = float(centred[:, 0].max() - centred[:, 0].min())
    return centred / max(chord, 1e-10)


def raw_aspect_ratio(h5_path: Path, index: int) -> tuple[float, int]:
    """Read true bounding-box ``b/a`` and valid node count from raw HDF5."""
    with h5py.File(h5_path, "r") as fh:
        sample = np.array(fh[_H5_DATA_KEY][index], dtype=np.float64)
    valid = np.isfinite(sample[:, _H5_COL_X])
    xc = sample[valid, _H5_COL_X]
    yc = sample[valid, _H5_COL_Y]
    xc = xc - xc.mean()
    yc = yc - yc.mean()
    a_val = 0.5 * float(xc.max() - xc.min())
    b_val = 0.5 * float(yc.max() - yc.min())
    return b_val / max(a_val, 1e-10), int(valid.sum())


def ols_and_pearson(x_true: np.ndarray, y_gen: np.ndarray) -> dict[str, float]:
    """Compute OLS regression slope, intercept, R^2, and Pearson r."""
    design = np.vstack([x_true, np.ones_like(x_true)]).T
    (slope, intercept), *_ = np.linalg.lstsq(design, y_gen, rcond=None)
    y_hat = slope * x_true + intercept
    ss_res = float(np.sum((y_gen - y_hat) ** 2))
    ss_tot = float(np.sum((y_gen - y_gen.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    if x_true.std() > 0.0 and y_gen.std() > 0.0:
        pearson_r = float(np.corrcoef(x_true, y_gen)[0, 1])
    else:
        pearson_r = 0.0
    mae = float(np.mean(np.abs(y_gen - x_true)))
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "pearson_r": pearson_r,
        "mae": mae,
    }


def evaluate_regime(
    model: torch.nn.Module,
    template: Data,
    s_frac: np.ndarray,
    dataset_indist: pOnEllipseConditionalDataset,
    target_indices: list[int],
    true_bas: list[float],
    n_seeds: int,
    guidance_scale: float,
    clamp_range: tuple[float, float],
    device: str,
) -> dict[str, Any]:
    """Sample all targets on a fixed template and summarise metrics."""
    per_target: list[dict[str, Any]] = []
    all_true: list[float] = []
    all_gen: list[float] = []
    target_means: list[float] = []
    valid_count = 0
    total_count = 0

    for idx, true_ba in zip(target_indices, true_bas, strict=True):
        cond_vec = dataset_indist[idx].cond.squeeze(0)
        radii, _ = sample_shapes_from_cond(
            model=model,  # type: ignore[arg-type]
            template=template,
            cond_vec=cond_vec,
            n_samples=n_seeds,
            guidance_scale=guidance_scale,
            device=device,
            clamp_range=clamp_range,
            seed=0,
        )
        gen_bas: list[float] = []
        valid_flags: list[bool] = []
        for s_idx in range(n_seeds):
            xy = arc_radial_to_xy(radii[s_idx], s_frac)
            xy_norm = centre_and_normalise_chord(xy)
            val = polygon_validity(xy_norm)
            ba_hat = ellipse_aspect_ratio(xy_norm)
            gen_bas.append(ba_hat)
            valid_flags.append(val.is_valid)
            all_true.append(true_ba)
            all_gen.append(ba_hat)
            valid_count += int(val.is_valid)
            total_count += 1

        target_means.append(float(np.mean(gen_bas)))
        per_target.append(
            {
                "target_index": int(idx),
                "true_ba": float(true_ba),
                "gen_ba_samples": [float(v) for v in gen_bas],
                "gen_ba_mean": float(np.mean(gen_bas)),
                "gen_ba_std": float(np.std(gen_bas)),
                "valid_flags": valid_flags,
            }
        )

    true_arr = np.asarray(true_bas, dtype=np.float64)
    mean_arr = np.asarray(target_means, dtype=np.float64)
    all_true_arr = np.asarray(all_true, dtype=np.float64)
    all_gen_arr = np.asarray(all_gen, dtype=np.float64)

    stats_mean = ols_and_pearson(true_arr, mean_arr)
    stats_all = ols_and_pearson(all_true_arr, all_gen_arr)
    validity_rate = float(valid_count / max(total_count, 1))

    return {
        "n_targets": len(target_indices),
        "n_seeds": n_seeds,
        "validity_rate": validity_rate,
        "stats_target_mean": stats_mean,
        "stats_all_samples": stats_all,
        "per_target": per_target,
    }


def build_conditional_dataset(
    config: dict[str, Any],
    variant: str,
) -> pOnEllipseConditionalDataset:
    """Construct ``pOnEllipseConditionalDataset`` directly with ``cond_norm``."""
    ds_cfg = config["ellipse_dataset"]
    return pOnEllipseConditionalDataset(
        root=ds_cfg.get("root", "data/ellipse"),
        cond_mode=ds_cfg.get("cond_mode", "fourier"),
        k_modes=int(ds_cfg.get("k_modes", 8)),
        cond_norm=str(ds_cfg.get("cond_norm", "forward")),
        feature_mode=str(ds_cfg.get("feature_mode", "radial_arc")),
        split="train",
        n_samples=ds_cfg.get("n_samples", None),
        k_neighbors=int(ds_cfg.get("k_neighbors", 6)),
        global_dim=int(ds_cfg.get("global_dim", 8)),
        variant=variant,
        pre_transform=ComputeAngularEdgeFeatures(),
    )


def select_ladder_targets(
    target_indices: list[int],
    true_bas: list[float],
    n_pick: int = 4,
) -> tuple[list[int], list[float]]:
    """Pick ``n_pick`` targets evenly spaced across true aspect ratio."""
    order = np.argsort(true_bas)
    pick_pos = (
        np.linspace(0, len(order) - 1, min(n_pick, len(order))).round().astype(int)
    )
    chosen = [int(order[p]) for p in pick_pos]
    return [target_indices[i] for i in chosen], [true_bas[i] for i in chosen]


def make_summary_figure(report: dict[str, Any], output_dir: Path) -> None:
    """Save ``mp1_aspect_slope_fix.{png,pdf}`` comparing templates and ladder."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)

    # Panel A: generated vs true b/a on fixed dataset[0] vs uniform N=96.
    ax = axes[0]
    lims = [0.40, 0.95]
    ax.plot(lims, lims, "k--", lw=1.2, label="Ideal (slope = 1.00)")

    # Reference P1-G01 baseline line centred at mid-range.
    x_line = np.linspace(0.45, 0.90, 50)
    y_g01 = 0.65 + P1_G01_BASELINE_SLOPE * (x_line - 0.65)
    ax.plot(
        x_line,
        y_g01,
        color="#d95f02",
        ls=":",
        lw=1.6,
        label=f"P1-G01 ref (slope = {P1_G01_BASELINE_SLOPE:.3f})",
    )

    styles = [
        ("template_dataset0", "#1b9e77", "o", "dataset[0] template"),
        ("template_uniform96", "#7570b3", "s", "Uniform N=96 template"),
    ]
    for key, colour, marker, label in styles:
        reg = report[key]
        true_vals = np.array([row["true_ba"] for row in reg["per_target"]])
        mean_vals = np.array([row["gen_ba_mean"] for row in reg["per_target"]])
        std_vals = np.array([row["gen_ba_std"] for row in reg["per_target"]])
        slope = reg["stats_target_mean"]["slope"]
        pearson_r = reg["stats_target_mean"]["pearson_r"]
        ax.errorbar(
            true_vals,
            mean_vals,
            yerr=std_vals,
            fmt=marker,
            color=colour,
            ms=5,
            lw=0.8,
            capsize=2,
            label=f"{label} (slope={slope:.3f}, r={pearson_r:.3f})",
        )

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("True aspect ratio $b/a$")
    ax.set_ylabel("Generated aspect ratio $\\hat{b}/a$")
    ax.set_title("MP-1 aspect-ratio recovery (20 frozen G01 targets)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left")

    # Panel B: node-count ladder stability on 4 representative targets.
    ax_b = axes[1]
    ladder = report["node_count_ladder"]
    node_counts = [int(k) for k in ladder]
    n_targets = len(ladder[str(node_counts[0])]["per_target"])
    cmap = plt.get_cmap("viridis")
    for t_pos in range(n_targets):
        colour = cmap(t_pos / max(n_targets - 1, 1))
        first_row = ladder[str(node_counts[0])]["per_target"][t_pos]
        true_ba = first_row["true_ba"]
        means = [
            ladder[str(n)]["per_target"][t_pos]["gen_ba_mean"] for n in node_counts
        ]
        stds = [ladder[str(n)]["per_target"][t_pos]["gen_ba_std"] for n in node_counts]
        ax_b.errorbar(
            node_counts,
            means,
            yerr=stds,
            fmt="-o",
            color=colour,
            ms=5,
            capsize=2,
            label=f"idx={first_row['target_index']} (true={true_ba:.3f})",
        )
        ax_b.axhline(true_ba, color=colour, ls="--", lw=0.8, alpha=0.6)

    ax_b.set_xscale("log", base=2)
    ax_b.set_xticks(node_counts)
    ax_b.set_xticklabels([str(n) for n in node_counts])
    ax_b.set_xlabel("Template node count $N$")
    ax_b.set_ylabel("Generated aspect ratio $\\hat{b}/a$")
    ax_b.set_title("MP-1 node-count ladder (4 representative targets)")
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(fontsize=7.5, loc="best")

    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"mp1_aspect_slope_fix.{ext}", dpi=180)
    plt.close(fig)


def main() -> None:
    """Run the MP-1 spacing-leakage evaluation."""
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    ds_cfg = config["ellipse_dataset"]
    k_neighbors = int(ds_cfg.get("k_neighbors", 6))
    guidance_scale = float(config.get("sampling", {}).get("guidance_scale", 3.0))
    clamp_list = config.get("clamp_range", [0.5, 2.0])
    clamp_range = (float(clamp_list[0]), float(clamp_list[1]))

    model = build_model(config, device=args.device)
    checkpoint = load_checkpoint(args.checkpoint)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()

    ds_train = build_conditional_dataset(config, variant="default")
    ds_indist = build_conditional_dataset(config, variant="indist")

    split_path = Path("data/splits/paper1_eval_targets.json")
    meta = json.loads(split_path.read_text(encoding="utf-8"))
    target_indices: list[int] = [
        int(i) for i in meta["sets"]["indist"]["target_indices"]
    ]
    indist_h5 = Path(ds_cfg.get("root", "data/ellipse")) / "raw" / "pOnEllipseInDist.h5"
    train_h5 = Path(ds_cfg.get("root", "data/ellipse")) / "raw" / "pOnEllipseTrain.h5"

    true_bas = [raw_aspect_ratio(indist_h5, idx)[0] for idx in target_indices]
    tpl0_ba, tpl0_n = raw_aspect_ratio(train_h5, 0)

    # (a) dataset[0]'s template (fixed thin ellipse).
    ref0 = ds_train[0]
    s_tpl0 = template_arclengths(ref0)
    tpl0 = arc_ring_template(s_tpl0, ref0, args.device, k_neighbors=k_neighbors)
    res_tpl0 = evaluate_regime(
        model=model,
        template=tpl0,
        s_frac=s_tpl0,
        dataset_indist=ds_indist,
        target_indices=target_indices,
        true_bas=true_bas,
        n_seeds=args.n_seeds,
        guidance_scale=guidance_scale,
        clamp_range=clamp_range,
        device=args.device,
    )

    # (b) uniform N=96 arc-length template.
    s_u96 = np.linspace(0.0, 1.0, 96, endpoint=False, dtype=np.float32)
    tpl_u96 = arc_ring_template(s_u96, ref0, args.device, k_neighbors=k_neighbors)
    res_u96 = evaluate_regime(
        model=model,
        template=tpl_u96,
        s_frac=s_u96,
        dataset_indist=ds_indist,
        target_indices=target_indices,
        true_bas=true_bas,
        n_seeds=args.n_seeds,
        guidance_scale=guidance_scale,
        clamp_range=clamp_range,
        device=args.device,
    )

    # (c) node-count ladder on 4 representative targets.
    ladder_indices, ladder_bas = select_ladder_targets(
        target_indices, true_bas, n_pick=4
    )
    ladder_results: dict[str, Any] = {}
    for n_nodes in LADDER_NODE_COUNTS:
        s_n = np.linspace(0.0, 1.0, n_nodes, endpoint=False, dtype=np.float32)
        tpl_n = arc_ring_template(s_n, ref0, args.device, k_neighbors=k_neighbors)
        ladder_results[str(n_nodes)] = evaluate_regime(
            model=model,
            template=tpl_n,
            s_frac=s_n,
            dataset_indist=ds_indist,
            target_indices=ladder_indices,
            true_bas=ladder_bas,
            n_seeds=args.n_seeds,
            guidance_scale=guidance_scale,
            clamp_range=clamp_range,
            device=args.device,
        )

    slope_tpl0 = float(res_tpl0["stats_target_mean"]["slope"])
    slope_u96 = float(res_u96["stats_target_mean"]["slope"])
    gate_passed = bool(slope_tpl0 >= GATE_MIN_SLOPE and slope_u96 >= GATE_MIN_SLOPE)

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "n_seeds": int(args.n_seeds),
        "guidance_scale": guidance_scale,
        "clamp_range": list(clamp_range),
        "baseline_p1_g01_slope": P1_G01_BASELINE_SLOPE,
        "gate_min_slope": GATE_MIN_SLOPE,
        "gate_passed": gate_passed,
        "template_dataset0_meta": {"index": 0, "n_nodes": tpl0_n, "true_ba": tpl0_ba},
        "template_dataset0": res_tpl0,
        "template_uniform96": res_u96,
        "node_count_ladder": ladder_results,
    }

    report_path = output_dir / "mp1_spacing_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_summary_figure(report, output_dir)

    print(
        f"[MP-1] dataset[0] slope={slope_tpl0:.3f} "
        f"(valid={res_tpl0['validity_rate']:.2%}) | "
        f"uniform96 slope={slope_u96:.3f} "
        f"(valid={res_u96['validity_rate']:.2%}) | "
        f"P1-G01 baseline={P1_G01_BASELINE_SLOPE:.3f} | "
        f"gate(>={GATE_MIN_SLOPE:.2f})={'PASS' if gate_passed else 'FAIL'}"
    )
    print(f"[MP-1] Wrote {report_path}")


if __name__ == "__main__":
    main()
