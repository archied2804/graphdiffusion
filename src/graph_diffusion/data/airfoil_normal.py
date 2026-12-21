"""
graph_diffusion.data.airfoil_normal
====================================

Template-relative wall-normal offset dataset for UIUC/NeuralFoil airfoils
(MP-2 revamp).

Each airfoil boundary is represented as a 1-D scalar field ``delta_n(s)`` of
signed displacements along the regularised outward unit normals ``n_reg`` of a
closed trailing-edge NACA-0012 template curve ``x_0(s)`` sampled at uniform
arc-length midpoint stations ``s_frac = (i + 0.5) / n_nodes``:

    x(s_i) = x_0(s_i) + delta_n(s_i) * n_reg(s_i).

Graph attributes attached to each ``Data`` object:

- ``x`` — ``(n_nodes, 1)``, normalised wall-normal offset
  ``delta_n / delta_n_scale``.
- ``pos`` — ``(n_nodes, 2)``, periodic ring coordinates
  ``[cos(2*pi*s_frac), sin(2*pi*s_frac)]`` (compatible with
  ``ComputeAngularEdgeFeatures``).
- ``p_cond`` — ``(n_nodes, 2)``, clone of ``pos`` for fixed per-node
  positional conditioning alongside the noised scalar channel.
- ``x0`` — ``(n_nodes, 2)``, template station coordinates.
- ``n_reg`` — ``(n_nodes, 2)``, regularised outward unit normals.
- ``delta_n_scale`` — ``(1,)``, scalar normalisation factor.
- ``edge_index`` — ``(2, 2 * n_nodes * k_neighbors)``, bidirectional ring.
- ``u`` — ``(1, global_dim)``, zero-initialised global attribute.
- ``cond`` — ``(1, 2 * k_modes)``, concatenated quadrature-weighted DCT-II
  coefficients of ``cp_upper`` and ``cp_lower`` over ``bl_x``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from graph_diffusion.data.base_dataset import BaseGraphDataset
from graph_diffusion.data.pOnEllipse import _build_ring_edge_index
from graph_diffusion.data.pOnEllipseConditional import VALID_COND_NORMS, dct_ii

__all__ = [
    "AirfoilNormalOffsetDataset",
    "build_airfoil_sampling_template",
    "naca0012_closed_xy",
    "naca0012_template",
    "project_airfoil_to_normal_offset",
    "reconstruct_airfoil_from_normal_offset",
]


def _signed_area(xy: np.ndarray) -> float:
    """Compute the signed area of a closed 2-D polygon via the shoelace rule."""
    xy_next = np.roll(xy, -1, axis=0)
    return float(0.5 * np.sum(xy[:, 0] * xy_next[:, 1] - xy_next[:, 0] * xy[:, 1]))


def naca0012_closed_xy(n_dense: int = 2000) -> np.ndarray:
    """Sample a closed-trailing-edge NACA-0012 airfoil in CCW order.

    Uses cosine spacing in chordwise coordinate ``x`` for crisp leading-edge
    and trailing-edge resolution and the closed trailing-edge thickness
    coefficient ``-0.1036``. Points run from TE ``(1, 0)`` along the upper
    surface to LE ``(0, 0)`` and back along the lower surface toward TE
    (counter-clockwise winding, strictly positive signed area), without
    duplicating the closing trailing-edge vertex.

    Args:
        n_dense (int): Approximate total number of boundary vertices (rounded
            to an even integer >= 32). Defaults to ``2000``.

    Returns:
        np.ndarray: Boundary coordinates of shape ``(n_pts, 2)``, dtype
            ``float64``.

    Raises:
        ValueError: If ``n_dense < 32``.
    """
    if n_dense < 32:
        raise ValueError(f"n_dense must be >= 32, got {n_dense}")

    n_half = max(n_dense // 2, 16)
    beta = np.linspace(0.0, np.pi, n_half + 1, dtype=np.float64)
    x_upper = 0.5 * (1.0 + np.cos(beta))  # 1 -> 0

    thickness = 0.12
    y_upper = (
        5.0
        * thickness
        * (
            0.2969 * np.sqrt(np.clip(x_upper, 0.0, 1.0))
            - 0.1260 * x_upper
            - 0.3516 * x_upper**2
            + 0.2843 * x_upper**3
            - 0.1036 * x_upper**4
        )
    )
    y_upper[0] = 0.0
    y_upper[-1] = 0.0

    # Strictly interior points running from near-LE back toward TE.
    x_lower = x_upper[-2:0:-1]
    y_lower = -y_upper[-2:0:-1]

    xy = np.vstack(
        [
            np.column_stack([x_upper, y_upper]),
            np.column_stack([x_lower, y_lower]),
        ]
    )
    if _signed_area(xy) < 0.0:
        xy = xy[::-1].copy()
    return xy.astype(np.float64)


def _resample_closed_arclength(xy_closed: np.ndarray, s_frac: np.ndarray) -> np.ndarray:
    """Resample a closed polyline at fractional arc-length stations."""
    pts = np.vstack([xy_closed, xy_closed[0:1]])
    seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum_len = np.empty(pts.shape[0], dtype=np.float64)
    cum_len[0] = 0.0
    cum_len[1:] = np.cumsum(seg_len)
    total_len = cum_len[-1]
    if total_len <= 0.0:
        raise ValueError("xy_closed has zero perimeter")

    s_target = np.mod(s_frac, 1.0) * total_len
    x_res = np.interp(s_target, cum_len, pts[:, 0])
    y_res = np.interp(s_target, cum_len, pts[:, 1])
    return np.column_stack([x_res, y_res]).astype(np.float64)


def naca0012_template(
    n_nodes: int,
    smooth_modes: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the NACA-0012 reference template and regularised outward normals.

    The closed NACA-0012 contour is resampled at uniform arc-length midpoint
    stations ``s_frac = (i + 0.5) / n_nodes``. Raw periodic central-difference
    tangents are projected onto their first ``min(smooth_modes, n_nodes // 2 - 1)``
    periodic Fourier harmonics over ``s_frac``, rotated by ``-90`` degrees for
    CCW outward orientation, sign-checked against the chord midpoint
    ``(0.5, 0.0)``, and row-normalised to unit length.

    Args:
        n_nodes (int): Number of boundary nodes around the closed airfoil.
        smooth_modes (int): Maximum periodic Fourier harmonic index kept when
            smoothing the tangent field. Defaults to ``8``.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: ``(x_0, n_reg, s_frac)``
            with shapes ``(n_nodes, 2)``, ``(n_nodes, 2)``, and ``(n_nodes,)``,
            all dtype ``float64``.

    Raises:
        ValueError: If ``n_nodes < 8`` or ``smooth_modes < 0``.
    """
    if n_nodes < 8:
        raise ValueError(f"n_nodes must be >= 8, got {n_nodes}")
    if smooth_modes < 0:
        raise ValueError(f"smooth_modes must be >= 0, got {smooth_modes}")

    dense_xy = naca0012_closed_xy(n_dense=4000)
    s_frac = (np.arange(n_nodes, dtype=np.float64) + 0.5) / float(n_nodes)
    x_0 = _resample_closed_arclength(dense_xy, s_frac)

    tangent_raw = np.roll(x_0, -1, axis=0) - np.roll(x_0, 1, axis=0)
    k_max = min(smooth_modes, max(n_nodes // 2 - 1, 0))
    angles = 2.0 * np.pi * s_frac

    tangent_smooth = np.repeat(
        np.mean(tangent_raw, axis=0, keepdims=True), n_nodes, axis=0
    )
    for k_idx in range(1, k_max + 1):
        cos_k = np.cos(k_idx * angles)
        sin_k = np.sin(k_idx * angles)
        a_k = 2.0 * np.mean(tangent_raw * cos_k[:, None], axis=0)
        b_k = 2.0 * np.mean(tangent_raw * sin_k[:, None], axis=0)
        tangent_smooth += cos_k[:, None] * a_k[None, :] + sin_k[:, None] * b_k[None, :]

    # Rotate tangent -90 deg (CCW contour -> outward normal).
    n_raw = np.column_stack([tangent_smooth[:, 1], -tangent_smooth[:, 0]])
    center = np.array([0.5, 0.0], dtype=np.float64)
    if float(np.sum((x_0 - center[None, :]) * n_raw)) < 0.0:
        n_raw = -n_raw

    norms = np.linalg.norm(n_raw, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        # Defensive fallback to raw central-difference normal at any zero row.
        n_fallback = np.column_stack([tangent_raw[:, 1], -tangent_raw[:, 0]])
        if float(np.sum((x_0 - center[None, :]) * n_fallback)) < 0.0:
            n_fallback = -n_fallback
        bad = norms[:, 0] <= 1e-12
        n_raw[bad] = n_fallback[bad]
        norms = np.linalg.norm(n_raw, axis=1, keepdims=True)

    n_reg = n_raw / np.clip(norms, 1e-12, None)
    return (
        x_0.astype(np.float64),
        n_reg.astype(np.float64),
        s_frac.astype(np.float64),
    )


def _nearest_point_signed_offset(
    point: np.ndarray,
    normal: np.ndarray,
    p_a: np.ndarray,
    seg: np.ndarray,
    seg_len_sq: np.ndarray,
) -> float:
    """Return signed projection of the closest polygon point onto ``normal``."""
    rel = point[None, :] - p_a
    tau = np.clip(np.sum(rel * seg, axis=1) / seg_len_sq, 0.0, 1.0)
    closest = p_a + tau[:, None] * seg
    dist_sq = np.sum((closest - point[None, :]) ** 2, axis=1)
    best_idx = int(np.argmin(dist_sq))
    return float(np.dot(closest[best_idx] - point, normal))


def project_airfoil_to_normal_offset(
    xy_target: np.ndarray,
    x_0: np.ndarray,
    n_reg: np.ndarray,
) -> np.ndarray:
    """Project a closed CCW airfoil polygon onto template normal rays.

    For each template station ``(x_0[i], n_reg[i])``, intersects the line
    ``x_0[i] + delta * n_reg[i]`` with all non-degenerate boundary segments of
    ``xy_target``. Prefers intersections whose segment outward normal satisfies
    ``dot(seg_normal, n_reg[i]) > -0.2`` and selects the smallest ``|delta|``.
    If no preferred hit exists, takes the smallest ``|delta|`` over all valid
    intersections; if no segment is hit at all, falls back to the signed
    nearest-point projection along ``n_reg[i]``.

    Args:
        xy_target (np.ndarray): Closed CCW unit-chord airfoil vertices, shape
            ``(m_pts, 2)``.
        x_0 (np.ndarray): Template stations, shape ``(n_nodes, 2)``.
        n_reg (np.ndarray): Template unit outward normals, shape
            ``(n_nodes, 2)``.

    Returns:
        np.ndarray: Signed wall-normal offsets ``delta_n``, shape
            ``(n_nodes,)``, dtype ``float32``.

    Raises:
        ValueError: If array shapes are incompatible or ``xy_target`` has fewer
            than 3 non-degenerate segments.
    """
    xy_arr = np.asarray(xy_target, dtype=np.float64)
    x0_arr = np.asarray(x_0, dtype=np.float64)
    n_arr = np.asarray(n_reg, dtype=np.float64)

    if xy_arr.ndim != 2 or xy_arr.shape[1] != 2 or xy_arr.shape[0] < 3:
        raise ValueError(
            f"xy_target must be (m_pts, 2) with m_pts >= 3, got {xy_arr.shape}"
        )
    if x0_arr.ndim != 2 or x0_arr.shape[1] != 2 or n_arr.shape != x0_arr.shape:
        raise ValueError(
            "x_0 and n_reg must both be (n_nodes, 2), "
            f"got {x0_arr.shape} and {n_arr.shape}"
        )

    if _signed_area(xy_arr) < 0.0:
        xy_arr = xy_arr[::-1].copy()

    p_a = xy_arr
    p_b = np.roll(xy_arr, -1, axis=0)
    seg = p_b - p_a
    seg_len = np.linalg.norm(seg, axis=1)
    keep = seg_len > 1e-12
    if int(keep.sum()) < 3:
        raise ValueError("xy_target has fewer than 3 non-degenerate segments")

    p_a = p_a[keep]
    seg = seg[keep]
    seg_len = seg_len[keep]
    seg_len_sq = seg_len**2
    seg_normal = np.column_stack([seg[:, 1], -seg[:, 0]]) / seg_len[:, None]

    # Solve delta * n_reg[i] - tau * seg[j] = p_a[j] - x_0[i] in vectorised form.
    rhs = p_a[None, :, :] - x0_arr[:, None, :]  # (n_nodes, n_seg, 2)
    denom = n_arr[:, None, 0] * seg[None, :, 1] - n_arr[:, None, 1] * seg[None, :, 0]
    safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    delta_mat = (
        rhs[:, :, 0] * seg[None, :, 1] - rhs[:, :, 1] * seg[None, :, 0]
    ) / safe_denom
    tau_mat = (
        rhs[:, :, 0] * n_arr[:, None, 1] - rhs[:, :, 1] * n_arr[:, None, 0]
    ) / safe_denom

    valid_hit = (np.abs(denom) > 1e-12) & (tau_mat >= -1e-6) & (tau_mat <= 1.0 + 1e-6)
    normal_dot = n_arr @ seg_normal.T
    preferred_hit = valid_hit & (normal_dot > -0.2)

    n_nodes = x0_arr.shape[0]
    delta_out = np.empty(n_nodes, dtype=np.float64)
    abs_delta = np.abs(delta_mat)

    for i in range(n_nodes):
        pref_mask = preferred_hit[i]
        if np.any(pref_mask):
            cand = np.where(pref_mask, abs_delta[i], np.inf)
            delta_out[i] = delta_mat[i, int(np.argmin(cand))]
        elif np.any(valid_hit[i]):
            cand = np.where(valid_hit[i], abs_delta[i], np.inf)
            delta_out[i] = delta_mat[i, int(np.argmin(cand))]
        else:
            delta_out[i] = _nearest_point_signed_offset(
                x0_arr[i], n_arr[i], p_a, seg, seg_len_sq
            )

    return delta_out.astype(np.float32)


def reconstruct_airfoil_from_normal_offset(
    delta_n: np.ndarray,
    x_0: np.ndarray,
    n_reg: np.ndarray,
) -> np.ndarray:
    """Reconstruct airfoil boundary coordinates from wall-normal offsets.

    Args:
        delta_n (np.ndarray): Signed normal offsets, shape ``(n_nodes,)`` or
            ``(n_nodes, 1)``.
        x_0 (np.ndarray): Template station coordinates, shape ``(n_nodes, 2)``.
        n_reg (np.ndarray): Template unit outward normals, shape
            ``(n_nodes, 2)``.

    Returns:
        np.ndarray: Reconstructed boundary vertices ``x_0 + delta_n * n_reg``,
            shape ``(n_nodes, 2)``, dtype ``float64``.

    Raises:
        ValueError: If array shapes are incompatible.
    """
    dn_arr = np.asarray(delta_n, dtype=np.float64)
    x0_arr = np.asarray(x_0, dtype=np.float64)
    n_arr = np.asarray(n_reg, dtype=np.float64)

    if dn_arr.ndim == 2 and dn_arr.shape[1] == 1:
        dn_arr = dn_arr[:, 0]
    if dn_arr.ndim != 1:
        raise ValueError(
            f"delta_n must be (n_nodes,) or (n_nodes, 1), got {dn_arr.shape}"
        )
    if x0_arr.shape != (dn_arr.shape[0], 2) or n_arr.shape != x0_arr.shape:
        raise ValueError(
            f"x_0 and n_reg must be {(dn_arr.shape[0], 2)}, "
            f"got {x0_arr.shape} and {n_arr.shape}"
        )

    return (x0_arr + dn_arr[:, None] * n_arr).astype(np.float64)


def build_airfoil_sampling_template(
    n_nodes: int,
    k_neighbors: int = 6,
    k_modes: int = 8,
    global_dim: int = 8,
    delta_n_scale: float = 0.05,
    smooth_modes: int = 8,
    device: str = "cpu",
) -> Data:
    """Construct a PyG ``Data`` sampling template for arbitrary node count.

    Produces the exact edge connectivity, periodic ring positions, and
    ``[sin(dtheta), cos(dtheta)]`` edge attributes expected by a model trained
    on :class:`AirfoilNormalOffsetDataset` with ``ComputeAngularEdgeFeatures``.

    Args:
        n_nodes (int): Number of boundary nodes.
        k_neighbors (int): Ring neighbours on each side. Defaults to ``6``.
        k_modes (int): Number of DCT-II modes per surface (``cond`` width is
            ``2 * k_modes``). Defaults to ``8``.
        global_dim (int): Width of the global attribute ``u``. Defaults to ``8``.
        delta_n_scale (float): Offset normalisation factor stored on the
            template. Defaults to ``0.05``.
        smooth_modes (int): Fourier harmonics kept in the template normals.
            Defaults to ``8``.
        device (str): Target torch device string. Defaults to ``"cpu"``.

    Returns:
        Data: Template graph on ``device``.

    Raises:
        ValueError: If any size parameter is invalid.
    """
    if n_nodes < 8:
        raise ValueError(f"n_nodes must be >= 8, got {n_nodes}")
    if k_neighbors < 1:
        raise ValueError(f"k_neighbors must be >= 1, got {k_neighbors}")
    if k_modes < 1:
        raise ValueError(f"k_modes must be >= 1, got {k_modes}")
    if global_dim < 1:
        raise ValueError(f"global_dim must be >= 1, got {global_dim}")
    if delta_n_scale <= 0.0:
        raise ValueError(f"delta_n_scale must be > 0, got {delta_n_scale}")

    x_0, n_reg, s_frac = naca0012_template(n_nodes, smooth_modes=smooth_modes)
    theta = 2.0 * np.pi * s_frac
    pos_np = np.column_stack([np.cos(theta), np.sin(theta)]).astype(np.float32)

    pos = torch.tensor(pos_np, dtype=torch.float32)
    edge_index = _build_ring_edge_index(n_nodes, k_neighbors)
    theta_t = torch.atan2(pos[:, 1], pos[:, 0])
    src, dst = edge_index
    delta_theta = theta_t[dst] - theta_t[src]
    edge_attr = torch.stack([torch.sin(delta_theta), torch.cos(delta_theta)], dim=-1)

    template = Data(
        x=torch.zeros(n_nodes, 1, dtype=torch.float32),
        pos=pos,
        p_cond=pos.clone(),
        x0=torch.tensor(x_0, dtype=torch.float32),
        n_reg=torch.tensor(n_reg, dtype=torch.float32),
        delta_n_scale=torch.tensor([float(delta_n_scale)], dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
        u=torch.zeros(1, global_dim, dtype=torch.float32),
        cond=torch.zeros(1, 2 * k_modes, dtype=torch.float32),
    )
    return template.to(device)


class AirfoilNormalOffsetDataset(BaseGraphDataset):
    """UIUC/NeuralFoil airfoil dataset in NACA-0012 wall-normal offset coords.

    Reads a prepared ``.npz`` file from ``<root>/raw/<npz_filename>`` produced
    by ``scripts/revamp/mp2_prepare_airfoil_dataset.py`` and builds one ring
    graph per airfoil with normalised wall-normal offset ``delta_n`` and dual
    upper/lower quadrature-weighted DCT-II pressure conditioning.

    Args:
        root (str): Root dataset directory containing ``raw/<npz_filename>``.
        npz_filename (str): Raw archive filename under ``root/raw``.
            Defaults to ``"uiuc_neuralfoil_re1e5_aoa2.npz"``.
        k_modes (int): Number of DCT-II coefficients per surface (total
            ``cond`` width is ``2 * k_modes``). Defaults to ``8``.
        cond_norm (str): Normalisation convention for ``dct_ii``, one of
            :data:`VALID_COND_NORMS`. Defaults to ``"forward"``.
        n_nodes (int): Fixed node count used when ``node_counts`` is ``None``.
            Defaults to ``128``.
        node_counts (tuple[int, ...] | None): Optional cycle of node counts
            assigned round-robin as ``node_counts[i % len(node_counts)]``.
            Defaults to ``None``.
        delta_n_scale (float): Divisor normalising ``delta_n`` into ``Data.x``.
            Defaults to ``0.05``.
        smooth_modes (int): Periodic Fourier harmonics retained when smoothing
            the NACA-0012 template tangents. Defaults to ``8``.
        k_neighbors (int): Ring neighbours on each side. Defaults to ``6``.
        global_dim (int): Width of the global attribute ``u``. Defaults to ``8``.
        n_samples (int | None): Optional cap on loaded airfoils. Defaults to
            ``None``.
        transform (Callable[[Data], Data] | None): Runtime transform.
        pre_transform (Callable[[Data], Data] | None): Processing-time
            transform.

    Raises:
        ValueError: If any argument is out of range or invalid.
    """

    def __init__(
        self,
        root: str,
        npz_filename: str = "uiuc_neuralfoil_re1e5_aoa2.npz",
        k_modes: int = 8,
        cond_norm: str = "forward",
        n_nodes: int = 128,
        node_counts: tuple[int, ...] | None = None,
        delta_n_scale: float = 0.05,
        smooth_modes: int = 8,
        k_neighbors: int = 6,
        global_dim: int = 8,
        n_samples: int | None = None,
        transform: Callable[[Data], Data] | None = None,
        pre_transform: Callable[[Data], Data] | None = None,
    ) -> None:
        if not npz_filename:
            raise ValueError("npz_filename must be a non-empty string")
        if k_modes < 1:
            raise ValueError(f"k_modes must be >= 1, got {k_modes}")
        if cond_norm not in VALID_COND_NORMS:
            raise ValueError(
                f"cond_norm must be one of {VALID_COND_NORMS}, got '{cond_norm}'"
            )
        if n_nodes < 8:
            raise ValueError(f"n_nodes must be >= 8, got {n_nodes}")
        if node_counts is not None:
            if len(node_counts) == 0:
                raise ValueError("node_counts must be non-empty when provided")
            if any(c < 8 for c in node_counts):
                raise ValueError(
                    f"all entries in node_counts must be >= 8, got {node_counts}"
                )
        if delta_n_scale <= 0.0:
            raise ValueError(f"delta_n_scale must be > 0, got {delta_n_scale}")
        if smooth_modes < 0:
            raise ValueError(f"smooth_modes must be >= 0, got {smooth_modes}")
        if k_neighbors < 1:
            raise ValueError(f"k_neighbors must be >= 1, got {k_neighbors}")
        if global_dim < 1:
            raise ValueError(f"global_dim must be >= 1, got {global_dim}")
        if n_samples is not None and n_samples < 1:
            raise ValueError(f"n_samples must be >= 1 or None, got {n_samples}")

        self.npz_filename = npz_filename
        self.k_modes = k_modes
        self.cond_norm = cond_norm
        self.n_nodes = n_nodes
        self.node_counts = tuple(node_counts) if node_counts is not None else None
        self.delta_n_scale = float(delta_n_scale)
        self.smooth_modes = smooth_modes
        self.k_neighbors = k_neighbors
        self.global_dim = global_dim
        self.n_samples = n_samples

        super().__init__(root, transform=transform, pre_transform=pre_transform)

    @property
    def raw_file_names(self) -> list[str]:
        """Expected raw NPZ archive name inside ``raw_dir``."""
        return [self.npz_filename]

    @property
    def processed_file_names(self) -> list[str]:
        """Cache filename keyed on every option affecting graph construction."""
        stem = Path(self.npz_filename).stem
        nc_tag = (
            "nc" + "-".join(str(c) for c in self.node_counts)
            if self.node_counts is not None
            else f"n{self.n_nodes}"
        )
        scale_tag = f"{self.delta_n_scale:.6g}".replace(".", "p")
        ns_tag = f"_ns{self.n_samples}" if self.n_samples is not None else ""
        return [
            f"data_airfoil_{stem}_{nc_tag}_K{self.k_modes}_{self.cond_norm}"
            f"_s{scale_tag}_sm{self.smooth_modes}_k{self.k_neighbors}"
            f"_g{self.global_dim}{ns_tag}.pt"
        ]

    def download(self) -> None:
        """Verify that the prepared airfoil NPZ archive exists locally.

        Raises:
            FileNotFoundError: If the archive is missing from ``raw_dir``.
        """
        raw_path = Path(self.raw_dir) / self.npz_filename
        if not raw_path.exists():
            raise FileNotFoundError(
                f"Prepared airfoil archive not found at {raw_path}. "
                "Generate it first with: "
                "python scripts/revamp/mp2_prepare_airfoil_dataset.py"
            )

    def _build_graphs(self) -> list[Data]:
        """Load the airfoil NPZ archive and construct ring graph objects.

        Returns:
            list[Data]: One graph per airfoil sample.
        """
        raw_path = Path(self.raw_dir) / self.npz_filename
        if not raw_path.exists():
            raise FileNotFoundError(
                f"Prepared airfoil archive not found at {raw_path}. "
                "Generate it first with: "
                "python scripts/revamp/mp2_prepare_airfoil_dataset.py"
            )

        with np.load(raw_path, allow_pickle=True) as archive:
            coords_raw = archive["coords"]
            n_pts_arr = archive["n_pts"] if "n_pts" in archive.files else None
            bl_x = np.asarray(archive["bl_x"], dtype=np.float64)
            cp_upper = np.asarray(archive["cp_upper"], dtype=np.float64)
            cp_lower = np.asarray(archive["cp_lower"], dtype=np.float64)

        order_bl = np.argsort(bl_x)
        bl_x_sorted = bl_x[order_bl]
        cp_upper_sorted = cp_upper[:, order_bl]
        cp_lower_sorted = cp_lower[:, order_bl]

        n_available = len(coords_raw)
        limit = (
            min(self.n_samples, n_available)
            if self.n_samples is not None
            else n_available
        )

        template_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        edge_cache: dict[int, torch.Tensor] = {}
        graphs: list[Data] = []

        for i in range(limit):
            if coords_raw.ndim == 3:
                n_pts_i = (
                    int(n_pts_arr[i]) if n_pts_arr is not None else coords_raw.shape[1]
                )
                xy_i = np.asarray(coords_raw[i, :n_pts_i], dtype=np.float64)
            else:
                xy_i = np.asarray(coords_raw[i], dtype=np.float64)

            if self.node_counts is not None:
                n_i = self.node_counts[i % len(self.node_counts)]
            else:
                n_i = self.n_nodes

            if n_i not in template_cache:
                x_0, n_reg, s_frac = naca0012_template(
                    n_i, smooth_modes=self.smooth_modes
                )
                theta = 2.0 * np.pi * s_frac
                pos_np = np.column_stack([np.cos(theta), np.sin(theta)]).astype(
                    np.float32
                )
                template_cache[n_i] = (x_0, n_reg, pos_np)
                edge_cache[n_i] = _build_ring_edge_index(n_i, self.k_neighbors)

            x_0, n_reg, pos_np = template_cache[n_i]
            delta_n = project_airfoil_to_normal_offset(xy_i, x_0, n_reg)
            x_feat = torch.tensor(
                (delta_n / self.delta_n_scale)[:, None], dtype=torch.float32
            )
            pos = torch.tensor(pos_np, dtype=torch.float32)

            modes_upper = dct_ii(
                cp_upper_sorted[i],
                self.k_modes,
                positions=bl_x_sorted,
                norm=self.cond_norm,
            )
            modes_lower = dct_ii(
                cp_lower_sorted[i],
                self.k_modes,
                positions=bl_x_sorted,
                norm=self.cond_norm,
            )
            cond_np = np.concatenate([modes_upper, modes_lower], axis=0)

            graphs.append(
                Data(
                    x=x_feat,
                    edge_index=edge_cache[n_i].clone(),
                    pos=pos,
                    p_cond=pos.clone(),
                    x0=torch.tensor(x_0, dtype=torch.float32),
                    n_reg=torch.tensor(n_reg, dtype=torch.float32),
                    delta_n_scale=torch.tensor(
                        [self.delta_n_scale], dtype=torch.float32
                    ),
                    u=torch.zeros(1, self.global_dim, dtype=torch.float32),
                    cond=torch.tensor(cond_np[None, :], dtype=torch.float32),
                )
            )

        return graphs
