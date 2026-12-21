"""Tests for graph_diffusion.data.airfoil_normal (MP-2 revamp)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from context import graph_diffusion  # noqa: F401
from torch_geometric.loader import DataLoader

from graph_diffusion.building_blocks.noise_schedule import NoiseSchedule
from graph_diffusion.data.airfoil_normal import (
    AirfoilNormalOffsetDataset,
    build_airfoil_sampling_template,
    naca0012_closed_xy,
    naca0012_template,
    project_airfoil_to_normal_offset,
    reconstruct_airfoil_from_normal_offset,
)
from graph_diffusion.data.transforms import ComputeAngularEdgeFeatures
from graph_diffusion.model.graph_diffusion_model import GraphDiffusionModel
from graph_diffusion.model.pressure_head import PressurePredictionHead
from graph_diffusion.model.score_network import ScoreNetwork
from graph_diffusion.postprocessing.cp_metrics import polygon_validity


def _signed_area(xy: np.ndarray) -> float:
    xy_next = np.roll(xy, -1, axis=0)
    return float(0.5 * np.sum(xy[:, 0] * xy_next[:, 1] - xy_next[:, 0] * xy[:, 1]))


def _naca4_closed_xy(m: float, p: float, t: float, n_dense: int = 2000) -> np.ndarray:
    """Closed-TE NACA 4-digit airfoil in CCW order (TE -> upper -> LE -> lower)."""
    n_half = n_dense // 2
    beta = np.linspace(0.0, np.pi, n_half + 1, dtype=np.float64)
    xc = 0.5 * (1.0 + np.cos(beta))  # 1 -> 0

    yt = (
        5.0
        * t
        * (
            0.2969 * np.sqrt(np.clip(xc, 0.0, 1.0))
            - 0.1260 * xc
            - 0.3516 * xc**2
            + 0.2843 * xc**3
            - 0.1036 * xc**4
        )
    )
    yt[0] = 0.0
    yt[-1] = 0.0

    yc = np.zeros_like(xc)
    dyc_dx = np.zeros_like(xc)
    if m > 0.0 and 0.0 < p < 1.0:
        front = xc < p
        back = ~front
        yc[front] = (m / p**2) * (2.0 * p * xc[front] - xc[front] ** 2)
        dyc_dx[front] = (2.0 * m / p**2) * (p - xc[front])
        yc[back] = (m / (1.0 - p) ** 2) * (
            (1.0 - 2.0 * p) + 2.0 * p * xc[back] - xc[back] ** 2
        )
        dyc_dx[back] = (2.0 * m / (1.0 - p) ** 2) * (p - xc[back])

    theta = np.arctan(dyc_dx)
    xu = xc - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = xc + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    # Upper TE->LE, then lower strictly interior LE->TE.
    xy = np.vstack(
        [
            np.column_stack([xu, yu]),
            np.column_stack([xl[-2:0:-1], yl[-2:0:-1]]),
        ]
    )
    if _signed_area(xy) < 0.0:
        xy = xy[::-1].copy()
    return xy


def _point_to_polyline_rms(points: np.ndarray, polyline: np.ndarray) -> float:
    """RMS Euclidean distance from ``points`` to closed ``polyline`` segments."""
    p_a = polyline
    p_b = np.roll(polyline, -1, axis=0)
    seg = p_b - p_a
    seg_len_sq = np.maximum(np.sum(seg**2, axis=1), 1e-18)

    min_sq = np.empty(points.shape[0], dtype=np.float64)
    for i, pt in enumerate(points):
        tau = np.clip(np.sum((pt[None, :] - p_a) * seg, axis=1) / seg_len_sq, 0.0, 1.0)
        closest = p_a + tau[:, None] * seg
        min_sq[i] = float(np.min(np.sum((closest - pt[None, :]) ** 2, axis=1)))
    return float(np.sqrt(np.mean(min_sq)))


def _write_fake_airfoil_npz(path: Path) -> None:
    bl_x = np.linspace(0.0, 1.0, 32, dtype=np.float32)
    airfoils = [
        _naca4_closed_xy(0.0, 0.0, 0.12, n_dense=400),
        _naca4_closed_xy(0.0, 0.0, 0.06, n_dense=400),
        _naca4_closed_xy(0.04, 0.4, 0.12, n_dense=400),
        _naca4_closed_xy(0.02, 0.4, 0.15, n_dense=400),
    ]
    coords = np.empty(len(airfoils), dtype=object)
    for i, xy in enumerate(airfoils):
        coords[i] = xy.astype(np.float32)

    # Identical analytic Cp across samples 0 and 1 to verify node-count invariance.
    cp_u_base = (1.0 - 2.2 * np.exp(-6.0 * bl_x) - 0.3 * bl_x).astype(np.float32)
    cp_l_base = (0.5 - 0.8 * np.exp(-4.0 * bl_x) + 0.2 * bl_x).astype(np.float32)
    cp_upper = np.stack([cp_u_base, cp_u_base, cp_u_base - 0.2, cp_u_base + 0.1])
    cp_lower = np.stack([cp_l_base, cp_l_base, cp_l_base + 0.15, cp_l_base - 0.05])

    np.savez(
        path,
        names=np.asarray(
            ["naca0012", "naca0006", "naca4412", "naca2415"], dtype=object
        ),
        coords=coords,
        bl_x=bl_x,
        cp_upper=cp_upper,
        cp_lower=cp_lower,
        cl=np.asarray([0.22, 0.20, 0.65, 0.45], dtype=np.float32),
        cd=np.asarray([0.015, 0.012, 0.018, 0.017], dtype=np.float32),
    )


def _tiny_diffusion_model() -> GraphDiffusionModel:
    schedule = NoiseSchedule(T=4, schedule_type="cosine")
    sn = ScoreNetwork(
        node_dim=8,
        edge_dim=2,
        global_dim=8,
        time_embed_dim=8,
        n_layers=2,
        hidden_dims=[8, 8],
        input_dim=3,
        output_dim=1,
        cond_dim=16,
        p_uncond=0.15,
    )
    head = PressurePredictionHead(
        in_dim=3,
        out_dim=16,
        node_hidden=[8],
        global_hidden=[8],
        node_embed_dim=8,
    )
    return GraphDiffusionModel(
        score_network=sn,
        noise_schedule=schedule,
        n_noise_channels=1,
        pressure_head=head,
        lambda_pressure=0.1,
    )


# ---------------------------------------------------------------------------
# Template & normal-offset geometry tests
# ---------------------------------------------------------------------------


def test_naca0012_closed_xy_winding_and_shape() -> None:
    xy = naca0012_closed_xy(n_dense=2000)
    assert xy.shape == (2000, 2)
    assert xy.dtype == np.float64
    assert _signed_area(xy) > 0.0
    assert np.allclose(xy[0], [1.0, 0.0], atol=1e-12)
    assert np.isclose(xy[:, 0].min(), 0.0, atol=1e-12)
    assert np.isclose(xy[:, 1].max(), 0.06, atol=5e-4)


def test_naca0012_template_orientation_and_offset_validity() -> None:
    n_nodes = 128
    x_0, n_reg, s_frac = naca0012_template(n_nodes, smooth_modes=8)
    assert x_0.shape == (n_nodes, 2)
    assert n_reg.shape == (n_nodes, 2)
    assert s_frac.shape == (n_nodes,)
    assert x_0.dtype == np.float64
    assert n_reg.dtype == np.float64
    assert s_frac.dtype == np.float64

    # CCW winding, unit-norm outward normals.
    assert _signed_area(x_0) > 0.0
    assert np.allclose(np.linalg.norm(n_reg, axis=1), 1.0, atol=1e-10)
    center = np.array([0.5, 0.0])
    assert float(np.sum((x_0 - center[None, :]) * n_reg)) > 0.0

    # Valid non-self-intersecting airfoils across admissible offsets in
    # [-0.035, +0.05]. Note: constant negative offsets cross the zero-thickness
    # closed TE; negative thickness offsets taper smoothly toward TE.
    angles = 2.0 * np.pi * s_frac
    taper = np.sin(np.pi * np.clip(x_0[:, 0], 0.0, 1.0))
    offsets = [
        -0.035 * taper,
        -0.015 * taper,
        np.zeros(n_nodes),
        np.full(n_nodes, 0.025),
        np.full(n_nodes, 0.05),
        0.035 * np.sin(angles),
        0.045 * np.sin(angles),
        0.02 * np.sin(2.0 * angles),
        0.0075 + 0.0425 * np.sin(angles),  # spans [-0.035, +0.05]
    ]
    for delta_n in offsets:
        xy_def = reconstruct_airfoil_from_normal_offset(delta_n, x_0, n_reg)
        validity = polygon_validity(xy_def, min_spacing_frac=0.05)
        msg = (
            f"self-intersection for offset range "
            f"[{delta_n.min():.3f}, {delta_n.max():.3f}]"
        )
        assert validity.is_simple, msg
        assert validity.is_valid


@pytest.mark.parametrize(
    "name,m,p,t",
    [
        ("naca0012", 0.0, 0.0, 0.12),
        ("naca0006", 0.0, 0.0, 0.06),
        ("naca4412", 0.04, 0.4, 0.12),
    ],
)
def test_analytic_airfoil_roundtrip_rms(
    name: str, m: float, p: float, t: float
) -> None:
    x_0, n_reg, _ = naca0012_template(128, smooth_modes=8)
    xy_target = _naca4_closed_xy(m, p, t, n_dense=2000)

    delta_n = project_airfoil_to_normal_offset(xy_target, x_0, n_reg)
    assert delta_n.shape == (128,)
    assert delta_n.dtype == np.float32
    assert np.all(np.isfinite(delta_n))

    xy_rec = reconstruct_airfoil_from_normal_offset(delta_n, x_0, n_reg)
    assert xy_rec.shape == (128, 2)
    rms = _point_to_polyline_rms(xy_rec, xy_target)
    assert rms < 8e-4, f"{name} round-trip RMS {rms:.3e} >= 8e-4"
    assert polygon_validity(xy_rec).is_simple


# ---------------------------------------------------------------------------
# Dataset, validation, training step & zero-shot sampling template tests
# ---------------------------------------------------------------------------


def test_dataset_validation_and_missing_raw_error() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(ValueError, match="k_modes"):
            AirfoilNormalOffsetDataset(root=tmpdir, k_modes=0)
        with pytest.raises(ValueError, match="cond_norm"):
            AirfoilNormalOffsetDataset(root=tmpdir, cond_norm="bad")
        with pytest.raises(ValueError, match="delta_n_scale"):
            AirfoilNormalOffsetDataset(root=tmpdir, delta_n_scale=0.0)
        with pytest.raises(ValueError, match="node_counts"):
            AirfoilNormalOffsetDataset(root=tmpdir, node_counts=())
        with pytest.raises(FileNotFoundError, match="mp2_prepare_airfoil_dataset.py"):
            AirfoilNormalOffsetDataset(root=tmpdir)


def test_dataset_variable_node_counts_loss_and_zeroshot_sample() -> None:
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir) / "airfoil"
        raw_dir = root / "raw"
        raw_dir.mkdir(parents=True)
        _write_fake_airfoil_npz(raw_dir / "toy_airfoils.npz")

        ds = AirfoilNormalOffsetDataset(
            root=str(root),
            npz_filename="toy_airfoils.npz",
            k_modes=8,
            cond_norm="forward",
            n_nodes=128,
            node_counts=(64, 96),
            delta_n_scale=0.05,
            smooth_modes=8,
            k_neighbors=6,
            global_dim=8,
            pre_transform=ComputeAngularEdgeFeatures(),
        )
        assert len(ds) == 4
        assert ds[0].x.shape == (64, 1)
        assert ds[1].x.shape == (96, 1)
        assert ds[2].x.shape == (64, 1)
        assert ds[3].x.shape == (96, 1)

        # Dual-surface cond is (1, 16) and invariant across N=64 vs N=96.
        assert ds[0].cond.shape == (1, 16)
        assert ds[1].cond.shape == (1, 16)
        assert torch.allclose(ds[0].cond, ds[1].cond, atol=1e-6)

        assert ds[0].p_cond.shape == (64, 2)
        assert ds[0].x0.shape == (64, 2)
        assert ds[0].n_reg.shape == (64, 2)
        assert ds[0].edge_attr.shape == (2 * 64 * 6, 2)
        assert ds[0].u.shape == (1, 8)
        assert torch.allclose(ds[0].delta_n_scale, torch.tensor([0.05]))

        # Compute loss on a batched variable-size graph.
        loader = DataLoader(list(ds), batch_size=2, shuffle=False)
        batch = next(iter(loader))
        model = _tiny_diffusion_model()
        loss = model.compute_loss(batch)
        assert loss.ndim == 0
        assert torch.isfinite(loss)
        loss.backward()

        # Zero-shot transfer sampling at N=192.
        template = build_airfoil_sampling_template(
            n_nodes=192,
            k_neighbors=6,
            k_modes=8,
            global_dim=8,
            delta_n_scale=0.05,
            smooth_modes=8,
            device="cpu",
        )
        # Verify edge features match ComputeAngularEdgeFeatures identically.
        recomputed = ComputeAngularEdgeFeatures()(template.clone())
        assert torch.allclose(template.edge_attr, recomputed.edge_attr, atol=1e-6)

        template.cond = ds[0].cond.clone()
        model.eval()
        with torch.no_grad():
            generated = model.sample(
                template,
                clamp_range=(-3.0, 3.0),
                guidance_scale=3.0,
            )
        assert generated.x.shape == (192, 1)
        assert torch.all(torch.isfinite(generated.x))

        delta_n_gen = generated.x.detach().cpu().numpy().reshape(-1) * float(
            template.delta_n_scale.item()
        )
        xy_gen = reconstruct_airfoil_from_normal_offset(
            delta_n_gen,
            template.x0.numpy(),
            template.n_reg.numpy(),
        )
        assert xy_gen.shape == (192, 2)
