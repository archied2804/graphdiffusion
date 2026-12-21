"""
Tests for MP-1 arc-length parameterisation (``radial_arc``)
=============================================================

Verifies:
1. Thin vs thick ellipses with uniform arc-length nodes yield identical
   ``pos`` and ``p_cond`` under ``"radial_arc"`` (< 1e-3) whereas
   ``"radial_norm"`` leaks aspect ratio (> 0.15 difference).
2. ``"radial_arc"`` nodes are monotonically ordered CCW in polar angle so
   ring edges connect true spatial neighbours, and ``cond_mode="nodal"``
   aligns ``cp_nodal`` with ``node_perm``.
3. :func:`arc_radial_to_xy` recovers aspect ratios across
   ``b/a in (0.511, 0.650, 0.784)`` and ``N in (24, 60, 96, 384)`` to
   ``< 3e-3`` clean and ``< 0.02`` with 1% radial noise.
4. :class:`GraphDiffusionModel` ``compute_loss`` and ``sample`` run
   end-to-end on a temporary fake HDF5 ``"radial_arc"`` conditional dataset.
"""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from context import graph_diffusion  # noqa: F401
from torch_geometric.loader import DataLoader

from graph_diffusion.building_blocks.noise_schedule import NoiseSchedule
from graph_diffusion.data.pOnEllipse import _H5_N_TIMESTEPS, pOnEllipseDataset
from graph_diffusion.data.pOnEllipseConditional import pOnEllipseConditionalDataset
from graph_diffusion.data.transforms import ComputeAngularEdgeFeatures
from graph_diffusion.model.graph_diffusion_model import GraphDiffusionModel
from graph_diffusion.model.pressure_head import PressurePredictionHead
from graph_diffusion.model.score_network import ScoreNetwork
from graph_diffusion.postprocessing.inference import (
    arc_radial_to_xy,
    template_arclengths,
)


def _uniform_arclength_ellipse(
    a: float,
    b: float,
    n_nodes: int,
    theta_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``n_nodes`` uniformly by perimeter arc-length on an ellipse."""
    th_hi = np.linspace(0.0, 2.0 * np.pi, 20000, endpoint=False)
    x_hi = a * np.cos(th_hi + theta_offset)
    y_hi = b * np.sin(th_hi + theta_offset)
    ds_hi = np.hypot(np.roll(x_hi, -1) - x_hi, np.roll(y_hi, -1) - y_hi)
    s_hi = np.concatenate([[0.0], np.cumsum(ds_hi[:-1])]) / ds_hi.sum()
    s_target = np.linspace(0.0, 1.0, n_nodes, endpoint=False)
    x_out = np.interp(s_target, s_hi, x_hi).astype(np.float32)
    y_out = np.interp(s_target, s_hi, y_hi).astype(np.float32)
    return x_out, y_out


def _write_fake_h5(
    path: Path,
    ellipses: list[tuple[float, float, int]],
    shuffle_nodes: bool = False,
) -> np.ndarray:
    """Write a fake pOnEllipse HDF5 file and return its raw array."""
    rng = np.random.default_rng(7)
    n_sims = len(ellipses)
    max_nodes = max(n for _, _, n in ellipses)
    n_feat = 4 + _H5_N_TIMESTEPS
    data_arr = np.full((n_sims, max_nodes, n_feat), np.nan, dtype=np.float32)

    for i, (a, b, n_nodes) in enumerate(ellipses):
        x, y = _uniform_arclength_ellipse(a, b, n_nodes)
        re = np.full(n_nodes, 500.0 + 10.0 * i, dtype=np.float32)
        h_col = np.full(n_nodes, 5.5, dtype=np.float32)
        # Distinct spatially varying Cp so permutation alignment is testable.
        cp = (np.arange(n_nodes, dtype=np.float32)[:, None] / n_nodes) + (
            0.05 * rng.standard_normal((n_nodes, _H5_N_TIMESTEPS)).astype(np.float32)
        )
        rows = np.concatenate(
            [x[:, None], y[:, None], re[:, None], h_col[:, None], cp], axis=1
        )
        if shuffle_nodes:
            perm = rng.permutation(n_nodes)
            rows = rows[perm]
        data_arr[i, :n_nodes, :] = rows

    with h5py.File(path, "w") as fh:
        fh.create_dataset("data", data=data_arr)
    return data_arr


def _ellipse_aspect_ratio(xy: np.ndarray) -> float:
    """Rotation-invariant aspect ratio ``b/a`` from centred quadratic fit."""
    xc = xy - xy.mean(axis=0, keepdims=True)
    x_c, y_c = xc[:, 0], xc[:, 1]
    design = np.stack([x_c * x_c, x_c * y_c, y_c * y_c], axis=1)
    coeffs, *_ = np.linalg.lstsq(design, np.ones_like(x_c), rcond=None)
    a_c, b_c, c_c = coeffs
    mat = np.array([[a_c, 0.5 * b_c], [0.5 * b_c, c_c]], dtype=np.float64)
    eigvals = np.linalg.eigvalsh(mat)
    assert np.all(eigvals > 0.0)
    return float(np.sqrt(eigvals.min() / eigvals.max()))


def test_radial_arc_removes_spacing_leakage_vs_radial_norm() -> None:
    ellipses = [(1.0, 0.5, 64), (1.0, 0.85, 64)]

    with (
        tempfile.TemporaryDirectory() as tmp_arc,
        tempfile.TemporaryDirectory() as tmp_norm,
    ):
        raw_arc = Path(tmp_arc) / "raw"
        raw_norm = Path(tmp_norm) / "raw"
        raw_arc.mkdir(parents=True)
        raw_norm.mkdir(parents=True)
        _write_fake_h5(raw_arc / "pOnEllipseTrain.h5", ellipses)
        _write_fake_h5(raw_norm / "pOnEllipseTrain.h5", ellipses)

        ds_arc = pOnEllipseDataset(
            root=tmp_arc,
            feature_mode="radial_arc",
            k_neighbors=4,
            pre_transform=ComputeAngularEdgeFeatures(),
        )
        ds_norm = pOnEllipseDataset(
            root=tmp_norm,
            feature_mode="radial_norm",
            k_neighbors=4,
            pre_transform=ComputeAngularEdgeFeatures(),
        )

        pos_diff_arc = (ds_arc[0].pos - ds_arc[1].pos).norm(dim=-1).max().item()
        pcond_diff_arc = (ds_arc[0].p_cond - ds_arc[1].p_cond).norm(dim=-1).max().item()
        pos_diff_norm = (ds_norm[0].pos - ds_norm[1].pos).norm(dim=-1).max().item()

        assert pos_diff_arc < 1e-3
        assert pcond_diff_arc < 1e-3
        assert pos_diff_norm > 0.15


def test_radial_arc_ccw_ordering_and_nodal_cp_alignment() -> None:
    ellipses = [(1.0, 0.55, 32), (1.0, 0.80, 24)]
    with tempfile.TemporaryDirectory() as tmpdir:
        raw_dir = Path(tmpdir) / "raw"
        raw_dir.mkdir(parents=True)
        raw_arr = _write_fake_h5(
            raw_dir / "pOnEllipseTrain.h5", ellipses, shuffle_nodes=True
        )

        ds = pOnEllipseConditionalDataset(
            root=tmpdir,
            cond_mode="nodal",
            cond_norm="forward",
            k_modes=8,
            feature_mode="radial_arc",
            k_neighbors=2,
            global_dim=4,
            pre_transform=ComputeAngularEdgeFeatures(),
        )

        for i, (_, _, n_nodes) in enumerate(ellipses):
            graph = ds[i]
            sample = raw_arr[i, :n_nodes]
            perm = graph.node_perm.numpy()

            # Verify node_perm orders nodes monotonically CCW in [0, 2pi).
            xc = sample[:, 0] - sample[:, 0].mean()
            yc = sample[:, 1] - sample[:, 1].mean()
            theta_sorted = np.mod(np.arctan2(yc[perm], xc[perm]), 2.0 * np.pi)
            assert np.all(np.diff(theta_sorted) >= 0.0)

            # Verify ring edges connect true sequential spatial neighbours.
            src, dst = graph.edge_index.numpy()
            index_diff = np.minimum(
                (dst - src) % n_nodes,
                (src - dst) % n_nodes,
            )
            assert np.all(index_diff <= 2)

            # Verify cp_nodal follows node_perm ordering.
            expected_cp = sample[perm, 4:].mean(axis=-1)
            np.testing.assert_allclose(
                graph.cp_nodal[:, 0].numpy(), expected_cp, atol=1e-5
            )

            # Verify template_arclengths recovers s_frac in [0, 1).
            s_rec = template_arclengths(graph)
            assert s_rec.shape == (n_nodes,)
            assert np.all((s_rec >= 0.0) & (s_rec < 1.0))


@pytest.mark.parametrize("b_over_a", [0.511, 0.650, 0.784])
@pytest.mark.parametrize("n_nodes", [24, 60, 96, 384])
def test_arc_radial_to_xy_recovers_aspect_ratio(b_over_a: float, n_nodes: int) -> None:
    x, y = _uniform_arclength_ellipse(1.0, b_over_a, n_nodes)
    r = np.hypot(x, y)
    r_norm = r / r.mean()
    ds = np.hypot(np.roll(x, -1) - x, np.roll(y, -1) - y)
    s_frac = np.concatenate([[0.0], np.cumsum(ds[:-1])]) / ds.sum()

    # Clean recovery
    xy_clean = arc_radial_to_xy(r_norm, s_frac)
    ba_clean = _ellipse_aspect_ratio(xy_clean)
    assert abs(ba_clean - b_over_a) < 3e-3

    # 1% radial noise recovery
    rng = np.random.default_rng(0)
    r_noisy = r_norm * (1.0 + rng.normal(0.0, 0.01, size=n_nodes))
    xy_noisy = arc_radial_to_xy(r_noisy, s_frac)
    ba_noisy = _ellipse_aspect_ratio(xy_noisy)
    assert abs(ba_noisy - b_over_a) < 0.02


def test_radial_arc_end_to_end_loss_and_sample() -> None:
    torch.manual_seed(0)
    ellipses = [(1.0, 0.52, 24), (1.0, 0.68, 28), (1.0, 0.84, 24)]
    with tempfile.TemporaryDirectory() as tmpdir:
        raw_dir = Path(tmpdir) / "raw"
        raw_dir.mkdir(parents=True)
        _write_fake_h5(raw_dir / "pOnEllipseTrain.h5", ellipses)

        ds = pOnEllipseConditionalDataset(
            root=tmpdir,
            cond_mode="fourier",
            cond_norm="forward",
            k_modes=8,
            feature_mode="radial_arc",
            k_neighbors=4,
            global_dim=4,
            pre_transform=ComputeAngularEdgeFeatures(),
        )

        schedule = NoiseSchedule(T=6, schedule_type="cosine")
        score_net = ScoreNetwork(
            node_dim=8,
            edge_dim=2,
            global_dim=4,
            time_embed_dim=8,
            n_layers=2,
            hidden_dims=[8, 8],
            input_dim=3,
            output_dim=1,
            cond_dim=8,
            p_uncond=0.15,
        )
        pressure_head = PressurePredictionHead(
            in_dim=3,
            out_dim=8,
            node_hidden=[8],
            global_hidden=[8],
            node_embed_dim=8,
        )
        model = GraphDiffusionModel(
            score_network=score_net,
            noise_schedule=schedule,
            n_noise_channels=1,
            pressure_head=pressure_head,
            lambda_pressure=0.1,
        )

        batch = next(iter(DataLoader(ds, batch_size=3, shuffle=False)))
        loss = model.compute_loss(batch)
        assert torch.isfinite(loss)
        loss.backward()

        model.eval()
        template = copy.copy(ds[0])
        out = model.sample(template, clamp_range=(0.5, 2.0), guidance_scale=2.0)
        assert out.x.shape == template.x.shape
        assert torch.isfinite(out.x).all()
