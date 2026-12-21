"""
graph_diffusion.postprocessing.inference
==========================================

Package-level helpers for running a trained conditional diffusion model
in inference mode. Used by ``scripts/postprocess_exp020.py`` and by the
interactive Cp adjuster notebook.
"""

from __future__ import annotations

import copy

import numpy as np
import scipy.optimize
import torch
from torch_geometric.data import Data

from graph_diffusion.model.graph_diffusion_model import GraphDiffusionModel

__all__ = [
    "sample_shapes_from_cond",
    "radial_to_xy",
    "template_thetas",
    "template_arclengths",
    "arc_radial_to_xy",
]


def sample_shapes_from_cond(
    model: GraphDiffusionModel,
    template: Data,
    cond_vec: torch.Tensor,
    n_samples: int,
    guidance_scale: float,
    device: str,
    clamp_range: tuple[float, float] = (0.5, 2.0),
    seed: int | None = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the reverse diffusion ``n_samples`` times against a cond vector.

    The function batches per-sample seeding so two calls with the same
    ``seed`` produce identical outputs — important for the interactive
    notebook to give reproducible drags.

    Args:
        model: Trained :class:`GraphDiffusionModel` (already on
            ``device``, in ``eval`` mode is assumed but not enforced).
        template: PyG :class:`~torch_geometric.data.Data` object whose
            topology (``pos``, ``edge_index``, ``edge_attr``, ``batch``)
            is reused for every sample. Its ``x`` is ignored.
        cond_vec: Conditioning vector of shape ``(K,)`` (the DCT modes).
        n_samples: Number of independent samples to draw.
        guidance_scale: Classifier-free-guidance scale ``w``. Pass
            ``1.0`` to disable CFG.
        device: Torch device string (e.g. ``"cpu"`` or ``"cuda"``).
        clamp_range: Per-step clamp applied to the radial feature
            during sampling. Defaults to ``(0.5, 2.0)``.
        seed: Base seed. Sample ``i`` uses ``torch.manual_seed(seed + i)``.
            Pass ``None`` to skip seeding entirely.

    Returns:
        Tuple ``(radii, head_pred_modes)`` of NumPy arrays:

        * ``radii`` — shape ``(n_samples, N_nodes)``, the raw radial
          channel of the generated graphs.
        * ``head_pred_modes`` — shape ``(n_samples, K)``, the
          pressure-head DCT-mode prediction for each generated shape.
          Useful for measuring how well a sample matches its target.
    """
    template_with_cond = copy.copy(template)
    template_with_cond.cond = cond_vec.unsqueeze(0).to(device)

    pos = template_with_cond.pos
    n_nodes = pos.shape[0]
    k_modes = int(cond_vec.shape[0])

    radii = np.empty((n_samples, n_nodes), dtype=np.float32)
    head_modes = np.empty((n_samples, k_modes), dtype=np.float32)

    pressure_head = model.pressure_head
    batch_vec = torch.zeros(n_nodes, dtype=torch.long, device=device)

    for i in range(n_samples):
        if seed is not None:
            torch.manual_seed(seed + i)
        out = model.sample(
            template_with_cond,
            clamp_range=clamp_range,
            guidance_scale=guidance_scale,
        )
        radii[i] = out.x[:, 0].detach().cpu().numpy()
        if pressure_head is not None:
            with torch.no_grad():
                pred = pressure_head(out.x, pos, batch_vec)
            head_modes[i] = pred[0].detach().cpu().numpy()
    return radii, head_modes


def radial_to_xy(r: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Convert ``(N,)`` radii and ``(N,)`` thetas to ``(N, 2)`` Cartesian.

    Sorting by theta gives a proper boundary ordering for ``plt.plot``
    to draw a closed curve; the raw dataset order is not chordwise.

    Args:
        r: Radial coordinates, shape ``(N,)``.
        theta: Polar angles in radians, shape ``(N,)``.

    Returns:
        Cartesian coordinates of shape ``(N, 2)``, sorted by ``theta``.
    """
    order = np.argsort(theta)
    r_sorted = r[order]
    theta_sorted = theta[order]
    return np.stack(
        [r_sorted * np.cos(theta_sorted), r_sorted * np.sin(theta_sorted)],
        axis=1,
    )


def template_thetas(template: Data) -> np.ndarray:
    """Recover the ``(N,)`` theta vector from ``template.pos = (cos t, sin t)``.

    Args:
        template: PyG :class:`~torch_geometric.data.Data` object with
            ``pos`` storing per-node ``(cos θ, sin θ)``.

    Returns:
        Per-node theta in radians, shape ``(N,)``.
    """
    pos = template.pos.detach().cpu().numpy()
    theta: np.ndarray = np.arctan2(pos[:, 1], pos[:, 0])
    return theta


def template_arclengths(template: Data) -> np.ndarray:
    """Recover fractional arc-lengths ``s_frac`` in ``[0, 1)`` from ``template.pos``.

    Assumes ``template.pos`` encodes ``(cos(2π s), sin(2π s))`` as produced by
    ``feature_mode="radial_arc"``.

    Args:
        template: PyG :class:`~torch_geometric.data.Data` object with
            ``pos`` storing per-node arc-length circle coordinates.

    Returns:
        Per-node fractional arc-length in ``[0, 1)``, shape ``(N,)``.
    """
    pos = template.pos.detach().cpu().numpy()
    s_frac: np.ndarray = np.mod(np.arctan2(pos[:, 1], pos[:, 0]), 2.0 * np.pi) / (
        2.0 * np.pi
    )
    return s_frac


def arc_radial_to_xy(
    r_norm: np.ndarray,
    s_frac: np.ndarray,
    k_jac: int = 6,
) -> np.ndarray:
    """Reconstruct ``(N, 2)`` Cartesian boundary points from ``(r_norm, s_frac)``.

    Inverts the arc-length parameterisation via the polar arc-length identity
    ``(alpha * ds_frac)^2 = dr^2 + (r * dtheta)^2``, where ``alpha`` is the
    total perimeter in normalised-radius units chosen so that ``sum(dtheta) = 2π``.

    Inputs are smoothed onto the first ``min(k_jac, n_nodes // 2 - 1)`` Fourier
    harmonics by ``sqrt(ds_frac)``-weighted least squares before differentiating
    so radial diffusion noise does not destabilise ``dr / ds_frac``. On uniform
    arc-length grids this coincides identically with ``ds_frac``-weighted
    Fourier quadrature; on non-uniform grids it eliminates quadrature aliasing.

    Args:
        r_norm: Mean-normalised radial coordinates, shape ``(N,)``.
        s_frac: Fractional perimeter arc-lengths in ``[0, 1)``, shape ``(N,)``.
        k_jac: Maximum Fourier harmonic retained when estimating ``r_mid`` and
            ``dr``. Defaults to ``6``.

    Returns:
        Cartesian coordinates of shape ``(N, 2)``, sorted by ``s_frac``.
    """
    s_arr = np.asarray(s_frac, dtype=np.float64)
    order = np.argsort(s_arr)
    s_sorted = s_arr[order]
    r_sorted = np.asarray(r_norm, dtype=np.float64)[order]
    n_nodes = int(r_sorted.shape[0])

    ds_frac = np.mod(np.roll(s_sorted, -1) - s_sorted, 1.0)
    ds_frac = np.where(ds_frac == 0.0, 1.0 / n_nodes, ds_frac)

    k_max = max(0, min(k_jac, n_nodes // 2 - 1))
    if k_max > 0:
        phi = 2.0 * np.pi * s_sorted
        cols: list[np.ndarray] = [np.ones(n_nodes, dtype=np.float64)]
        for k in range(1, k_max + 1):
            cols.append(np.cos(k * phi))
            cols.append(np.sin(k * phi))
        design = np.stack(cols, axis=1)
        weights = np.sqrt(ds_frac)
        coeffs, *_ = np.linalg.lstsq(
            design * weights[:, None], r_sorted * weights, rcond=None
        )
        r_sm = design @ coeffs
    else:
        r_sm = r_sorted.copy()

    r_mid = np.maximum(0.5 * (r_sm + np.roll(r_sm, -1)), 1e-4)
    dr = np.roll(r_sm, -1) - r_sm
    alpha_min = float(np.max(np.abs(dr) / ds_frac)) * 1.0001

    def f_ang(alpha: float) -> float:
        disc = np.maximum((alpha * ds_frac) ** 2 - dr**2, 0.0)
        return float(np.sum(np.sqrt(disc) / r_mid) - 2.0 * np.pi)

    if f_ang(alpha_min) > 0.0:
        inv_r = ds_frac / r_mid
        dth_rec = inv_r * (2.0 * np.pi / float(np.sum(inv_r)))
    else:
        alpha_hi = max(alpha_min * 2.0, 20.0)
        while f_ang(alpha_hi) < 0.0:
            alpha_hi *= 2.0
        alpha_sol = float(scipy.optimize.brentq(f_ang, alpha_min, alpha_hi))
        disc = np.maximum((alpha_sol * ds_frac) ** 2 - dr**2, 0.0)
        dth_rec = np.sqrt(disc) / r_mid

    th_rec = np.concatenate([[0.0], np.cumsum(dth_rec[:-1])])
    xy: np.ndarray = np.stack(
        [r_sorted * np.cos(th_rec), r_sorted * np.sin(th_rec)], axis=1
    )
    return xy
