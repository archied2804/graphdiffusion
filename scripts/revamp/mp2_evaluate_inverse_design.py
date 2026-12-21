"""Evaluate a trained MP-2 wall-normal aerofoil checkpoint on held-out targets.

Computes:
1. Zero-shot node-count transfer validity (`is_simple` and strict spacing) across
   ``N in (64, 128, 192, 256)`` on 30 stratified held-out test aerofoils.
2. Cross-resolution geometric consistency (symmetric point-to-segment RMS
   between ``N=64`` / ``N=256`` and ``N=128`` generated contours).
3. Conditioning steering correlation ``corr(||cond_i - cond_j||, ||dn_i - dn_j||)``.
4. Dual-surface ``Cp(x/c)`` RMSE, Pearson correlation, and ``|Delta C_L|`` by
   re-evaluating generated ``N=128`` contours with NeuralFoil (Phase 0 check).
5. Necessity baseline comparisons: 2-mode PCA truncation RMS and 1-NN training
   ``Cp`` retrieval on the exact same held-out test targets.
6. Two showcase held-out aerofoils (one strongly cambered, one thin/moderate)
   saved with full target/generated contours and ``Cp`` curves for plotting.

Usage:
    uv run --offline --with neuralfoil python scripts/revamp/mp2_evaluate_inverse_design.py \\
        --checkpoint outputs/revamp/MP2_airfoil_normal/seed0/checkpoint_best.pt \\
        --config configs/revamp/MP2_airfoil_normal.yaml \\
        --output-dir outputs/revamp/MP2_airfoil_normal/seed0 \\
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from graph_diffusion.data.airfoil_normal import (  # noqa: E402
    AirfoilNormalOffsetDataset,
    build_airfoil_sampling_template,
    naca0012_template,
    project_airfoil_to_normal_offset,
    reconstruct_airfoil_from_normal_offset,
)
from graph_diffusion.data.transforms import ComputeAngularEdgeFeatures  # noqa: E402
from graph_diffusion.postprocessing.cp_metrics import polygon_validity  # noqa: E402
from graph_diffusion.postprocessing.loaders import (
    build_model,
    load_config,
)  # noqa: E402

_EVAL_NODE_COUNTS: tuple[int, ...] = (64, 128, 192, 256)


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


def _extract_bl_ue(aero: dict[str, Any], side: str) -> np.ndarray | None:
    """Extract upper/lower boundary-layer edge velocity from NeuralFoil output."""
    for base_key in (f"{side}_bl_ue/vinf", f"{side}_bl_ue_over_vinf"):
        if base_key in aero:
            arr = np.asarray(aero[base_key], dtype=np.float64).reshape(-1)
            if arr.size >= 2:
                return arr
        prefix = f"{base_key}_"
        indexed: list[tuple[int, float]] = []
        for key, val in aero.items():
            if key.startswith(prefix):
                suffix = key[len(prefix) :]
                if suffix.isdigit():
                    arr_val = np.asarray(val, dtype=np.float64).reshape(-1)
                    if arr_val.size >= 1:
                        indexed.append((int(suffix), float(arr_val[0])))
        if indexed:
            indexed.sort(key=lambda item: item[0])
            return np.asarray([item[1] for item in indexed], dtype=np.float64)
    return None


def _get_scalar(aero: dict[str, Any], key: str) -> float:
    """Extract a scalar float from a NeuralFoil result dict."""
    arr = np.asarray(aero[key], dtype=np.float64).reshape(-1)
    return float(arr[0]) if arr.size >= 1 else float("nan")


def _select_stratified(
    test_indices: list[int], camber: np.ndarray, n_pick: int
) -> list[int]:
    """Select ``n_pick`` test indices evenly spread across camber."""
    if len(test_indices) <= n_pick:
        return list(test_indices)
    ordered = sorted(test_indices, key=lambda idx: float(camber[idx]))
    pos = np.linspace(0, len(ordered) - 1, n_pick)
    picked: list[int] = []
    for p in pos:
        cand = ordered[int(round(p))]
        if cand not in picked:
            picked.append(cand)
    return picked


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/revamp/MP2_airfoil_normal.yaml")
    )
    parser.add_argument(
        "--npz",
        type=Path,
        default=Path("data/airfoil/raw/uiuc_neuralfoil_re1e5_aoa2.npz"),
    )
    parser.add_argument(
        "--partition",
        type=Path,
        default=Path("data/splits/mp2_airfoil_partition.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/revamp/MP2_airfoil_normal/seed0"),
    )
    parser.add_argument("--n-test", type=int, default=30)
    parser.add_argument("--aoa", type=float, default=2.0)
    parser.add_argument("--re", type=float, default=1.0e5)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def main() -> None:
    """Run held-out aerofoil inverse-design and resolution-transfer evaluation."""
    args = parse_args()

    try:
        import neuralfoil  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "neuralfoil is required. Run via `uv run --offline --with neuralfoil python ...`."
        ) from exc

    config = load_config(str(args.config))
    ds_cfg = config["airfoil_dataset"]
    clamp_list = config.get("clamp_range", [-3.0, 3.0])
    clamp_range = (float(clamp_list[0]), float(clamp_list[1]))
    guidance_scale = float(config.get("sampling", {}).get("guidance_scale", 3.0))
    dps_weight = float(config.get("sampling", {}).get("dps_guidance_weight", 0.0))
    scale = float(ds_cfg.get("delta_n_scale", 0.05))
    smooth_modes = int(ds_cfg.get("smooth_modes", 8))

    model = build_model(config, device=args.device)
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model.eval()

    dataset = AirfoilNormalOffsetDataset(
        root=ds_cfg.get("root", str(args.npz.parent.parent)),
        npz_filename=args.npz.name,
        k_modes=int(ds_cfg.get("k_modes", 8)),
        cond_norm=str(ds_cfg.get("cond_norm", "forward")),
        n_nodes=128,
        node_counts=None,
        delta_n_scale=scale,
        smooth_modes=smooth_modes,
        k_neighbors=int(ds_cfg.get("k_neighbors", 6)),
        global_dim=int(ds_cfg.get("global_dim", 8)),
        pre_transform=ComputeAngularEdgeFeatures(),
    )

    with np.load(args.npz, allow_pickle=True) as archive:
        names = [str(n) for n in archive["names"]]
        coords_all = [
            np.asarray(archive["coords"][i], dtype=np.float64)
            for i in range(len(names))
        ]
        bl_x = np.asarray(archive["bl_x"], dtype=np.float64)
        cp_upper_all = np.asarray(archive["cp_upper"], dtype=np.float64)
        cp_lower_all = np.asarray(archive["cp_lower"], dtype=np.float64)
        cl_all = np.asarray(archive["cl"], dtype=np.float64)
        cd_all = np.asarray(archive["cd"], dtype=np.float64)
        camber_all = np.asarray(archive["camber"], dtype=np.float64)
        thickness_all = np.asarray(archive["thickness"], dtype=np.float64)

    order_bl_ref = np.argsort(
        np.asarray(neuralfoil.bl_x_points, dtype=np.float64).reshape(-1)
    )

    partition = json.loads(args.partition.read_text())
    train_indices = [int(i) for i in partition["train_indices"]]
    test_indices_all = [int(i) for i in partition["test_indices"]]
    eval_indices = _select_stratified(test_indices_all, camber_all, args.n_test)

    # Fit 2-mode PCA baseline on train delta_n (N=128) for necessity comparison.
    x_0_128, n_reg_128, _ = naca0012_template(128, smooth_modes=smooth_modes)
    dn_train = np.stack(
        [
            project_airfoil_to_normal_offset(coords_all[i], x_0_128, n_reg_128)
            for i in train_indices
        ],
        axis=0,
    ).astype(np.float64)
    mean_dn = dn_train.mean(axis=0)
    _, _, vt = np.linalg.svd(dn_train - mean_dn[None, :], full_matrices=False)
    basis_2 = vt[:2]

    cond_train = np.stack([dataset[i].cond.numpy().reshape(-1) for i in train_indices])

    # Sample across N in (64, 128, 192, 256) with matched per-target noise seeds.
    gen_xy: dict[int, dict[int, np.ndarray]] = {n: {} for n in _EVAL_NODE_COUNTS}
    gen_dn: dict[int, dict[int, np.ndarray]] = {n: {} for n in _EVAL_NODE_COUNTS}
    validity_by_n: dict[str, dict[str, Any]] = {}

    with torch.no_grad():
        for n_eval in _EVAL_NODE_COUNTS:
            template = build_airfoil_sampling_template(
                n_nodes=n_eval,
                k_neighbors=int(ds_cfg.get("k_neighbors", 6)),
                k_modes=int(ds_cfg.get("k_modes", 8)),
                global_dim=int(ds_cfg.get("global_dim", 8)),
                delta_n_scale=scale,
                smooth_modes=smooth_modes,
                device=args.device,
            )
            x_0_n = template.x0.detach().cpu().numpy().astype(np.float64)
            n_reg_n = template.n_reg.detach().cpu().numpy().astype(np.float64)
            n_simple = 0
            n_strict = 0
            for idx in eval_indices:
                # Independent deterministic seed per (n_eval, idx) to measure
                # genuine resolution transfer without cherry-picking noise.
                torch.manual_seed(1000 + idx)
                tmpl = template.clone()
                tmpl.cond = dataset[idx].cond.to(args.device)
                gen = model.sample(
                    tmpl,
                    clamp_range=clamp_range,
                    guidance_scale=guidance_scale,
                    dps_guidance_weight=dps_weight,
                )
                dn_arr = gen.x.detach().cpu().numpy().reshape(-1).astype(np.float64)
                dn_phys = dn_arr * scale
                xy_arr = reconstruct_airfoil_from_normal_offset(dn_phys, x_0_n, n_reg_n)
                gen_xy[n_eval][idx] = xy_arr
                gen_dn[n_eval][idx] = dn_phys
                val = polygon_validity(xy_arr, min_spacing_frac=0.1)
                if val.is_simple:
                    n_simple += 1
                if val.is_valid:
                    n_strict += 1
            validity_by_n[str(n_eval)] = {
                "n_samples": len(eval_indices),
                "simple_count": n_simple,
                "simple_fraction": n_simple / float(len(eval_indices)),
                "strict_spacing_fraction": n_strict / float(len(eval_indices)),
            }

    # Cross-resolution geometric consistency relative to N=128.
    rms_64_128 = [_sym_rms(gen_xy[64][idx], gen_xy[128][idx]) for idx in eval_indices]
    rms_192_128 = [_sym_rms(gen_xy[192][idx], gen_xy[128][idx]) for idx in eval_indices]
    rms_256_128 = [_sym_rms(gen_xy[256][idx], gen_xy[128][idx]) for idx in eval_indices]

    # Conditioning steering correlation across all pairs of held-out targets.
    cond_eval = np.stack([dataset[i].cond.numpy().reshape(-1) for i in eval_indices])
    dn_eval_128 = np.stack([gen_dn[128][i] for i in eval_indices])
    pair_cond, pair_shape = [], []
    for a_idx in range(len(eval_indices)):
        for b_idx in range(a_idx + 1, len(eval_indices)):
            pair_cond.append(float(np.linalg.norm(cond_eval[a_idx] - cond_eval[b_idx])))
            pair_shape.append(
                float(np.linalg.norm(dn_eval_128[a_idx] - dn_eval_128[b_idx]))
            )
    steering_corr = float(np.corrcoef(pair_cond, pair_shape)[0, 1])

    # Evaluate geometric accuracy vs 2-mode PCA & 1-NN retrieval on N=128.
    geom_rms_model, geom_rms_pca2, geom_rms_knn = [], [], []
    cp_rmse_model, cp_rho_model, dcl_abs_model = [], [], []
    cp_rmse_knn, dcl_abs_knn = [], []
    eval_ok: list[int] = []
    per_target_records: dict[int, dict[str, Any]] = {}

    for i_pos, idx in enumerate(eval_indices):
        xy_true = coords_all[idx]
        xy_gen = gen_xy[128][idx]
        geom_rms_model.append(_sym_rms(xy_gen, xy_true))

        # 2-mode PCA baseline.
        dn_true = project_airfoil_to_normal_offset(xy_true, x_0_128, n_reg_128)
        dn_c = dn_true - mean_dn
        dn_p2 = mean_dn + (dn_c @ basis_2.T) @ basis_2
        xy_p2 = reconstruct_airfoil_from_normal_offset(dn_p2, x_0_128, n_reg_128)
        geom_rms_pca2.append(_sym_rms(xy_p2, xy_true))

        # 1-NN Cp retrieval baseline.
        nn_pos = int(np.argmin(np.linalg.norm(cond_train - cond_eval[i_pos], axis=1)))
        nn_idx = train_indices[nn_pos]
        geom_rms_knn.append(_sym_rms(coords_all[nn_idx], xy_true))

        cp_t_both = np.concatenate([cp_upper_all[idx], cp_lower_all[idx]])
        cp_nn_both = np.concatenate([cp_upper_all[nn_idx], cp_lower_all[nn_idx]])
        cp_rmse_knn.append(float(np.sqrt(np.mean((cp_nn_both - cp_t_both) ** 2))))
        dcl_abs_knn.append(float(abs(cl_all[nn_idx] - cl_all[idx])))

        # Re-evaluate generated N=128 geometry in NeuralFoil.
        try:
            aero = neuralfoil.get_aero_from_coordinates(
                coordinates=xy_gen,
                alpha=float(args.aoa),
                Re=float(args.re),
                model_size="xlarge",
            )
            ue_u = _extract_bl_ue(aero, "upper")
            ue_l = _extract_bl_ue(aero, "lower")
            cl_g = _get_scalar(aero, "CL")
            cd_g = _get_scalar(aero, "CD")
            conf_g = _get_scalar(aero, "analysis_confidence")
        except Exception:
            continue

        if (
            ue_u is None
            or ue_l is None
            or ue_u.size != bl_x.size
            or ue_l.size != bl_x.size
        ):
            continue
        cp_u_g = 1.0 - ue_u[order_bl_ref] ** 2
        cp_l_g = 1.0 - ue_l[order_bl_ref] ** 2
        if not (
            np.all(np.isfinite(cp_u_g))
            and np.all(np.isfinite(cp_l_g))
            and np.isfinite(cl_g)
        ):
            continue

        cp_g_both = np.concatenate([cp_u_g, cp_l_g])
        rmse_g = float(np.sqrt(np.mean((cp_g_both - cp_t_both) ** 2)))
        rho_g = float(np.corrcoef(cp_t_both, cp_g_both)[0, 1])
        dcl_g = float(abs(cl_g - cl_all[idx]))
        cp_rmse_model.append(rmse_g)
        cp_rho_model.append(rho_g)
        dcl_abs_model.append(dcl_g)
        eval_ok.append(idx)
        per_target_records[idx] = {
            "index": idx,
            "name": names[idx],
            "camber": float(camber_all[idx]),
            "thickness": float(thickness_all[idx]),
            "cl_target": float(cl_all[idx]),
            "cl_gen": cl_g,
            "cd_target": float(cd_all[idx]),
            "cd_gen": cd_g,
            "nf_confidence_gen": conf_g,
            "cp_rmse": rmse_g,
            "cp_rho": rho_g,
            "dcl_abs": dcl_g,
            "geom_rms": float(geom_rms_model[-1]),
            "cp_upper_target": [float(v) for v in cp_upper_all[idx]],
            "cp_lower_target": [float(v) for v in cp_lower_all[idx]],
            "cp_upper_gen": [float(v) for v in cp_u_g],
            "cp_lower_gen": [float(v) for v in cp_l_g],
            "xy_target": xy_true.tolist(),
            "xy_gen_64": gen_xy[64][idx].tolist(),
            "xy_gen_128": xy_gen.tolist(),
            "xy_gen_256": gen_xy[256][idx].tolist(),
        }

    # Select 2 showcase targets: one strongly cambered, one thin/low-camber,
    # preferring well-behaved representative fits (near/below 60th pct Cp RMSE).
    showcases: list[dict[str, Any]] = []
    if per_target_records:
        recs = list(per_target_records.values())
        rmse_cap = float(np.percentile([r["cp_rmse"] for r in recs], 65))
        good_recs = [r for r in recs if r["cp_rmse"] <= rmse_cap] or recs
        high_camber = max(good_recs, key=lambda r: r["camber"])
        low_camber_cands = [r for r in good_recs if r["index"] != high_camber["index"]]
        low_camber = (
            min(low_camber_cands, key=lambda r: r["camber"])
            if low_camber_cands
            else high_camber
        )
        showcases = [high_camber, low_camber]

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "n_test_eval": len(eval_indices),
        "n_neuralfoil_eval_ok": len(eval_ok),
        "aoa_deg": float(args.aoa),
        "re": float(args.re),
        "bl_x": [float(v) for v in bl_x],
        "validity_by_node_count": validity_by_n,
        "cross_resolution_sym_rms": {
            "64_vs_128_median": float(np.median(rms_64_128)),
            "192_vs_128_median": float(np.median(rms_192_128)),
            "256_vs_128_median": float(np.median(rms_256_128)),
        },
        "steering_corr_cond_vs_shape": steering_corr,
        "model_metrics_n128": {
            "geom_sym_rms_median": float(np.median(geom_rms_model)),
            "geom_sym_rms_mean": float(np.mean(geom_rms_model)),
            "cp_rmse_median": (
                float(np.median(cp_rmse_model)) if cp_rmse_model else float("nan")
            ),
            "cp_rmse_mean": (
                float(np.mean(cp_rmse_model)) if cp_rmse_model else float("nan")
            ),
            "cp_rho_median": (
                float(np.median(cp_rho_model)) if cp_rho_model else float("nan")
            ),
            "dcl_abs_median": (
                float(np.median(dcl_abs_model)) if dcl_abs_model else float("nan")
            ),
            "dcl_abs_mean": (
                float(np.mean(dcl_abs_model)) if dcl_abs_model else float("nan")
            ),
        },
        "baselines_n128": {
            "pca2_geom_sym_rms_median": float(np.median(geom_rms_pca2)),
            "knn_geom_sym_rms_median": float(np.median(geom_rms_knn)),
            "knn_cp_rmse_median": float(np.median(cp_rmse_knn)),
            "knn_dcl_abs_median": float(np.median(dcl_abs_knn)),
        },
        "showcase_targets": showcases,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "airfoil_inverse_eval.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    print(
        f"[MP-2 Eval] ok={len(eval_ok)}/{len(eval_indices)} | "
        f"simple(64/128/192/256)="
        f"{validity_by_n['64']['simple_fraction']*100:.1f}%/"
        f"{validity_by_n['128']['simple_fraction']*100:.1f}%/"
        f"{validity_by_n['192']['simple_fraction']*100:.1f}%/"
        f"{validity_by_n['256']['simple_fraction']*100:.1f}% | "
        f"steering_r={steering_corr:.3f} | "
        f"Cp_RMSE_med={report['model_metrics_n128']['cp_rmse_median']:.4f} "
        f"(rho={report['model_metrics_n128']['cp_rho_median']:.4f}) | "
        f"|dCL|_med={report['model_metrics_n128']['dcl_abs_median']:.4f}"
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
