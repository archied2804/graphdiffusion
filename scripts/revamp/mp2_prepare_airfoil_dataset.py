"""Prepare the UIUC Selig + NeuralFoil airfoil dataset for MP-2.

Downloads the UIUC Selig airfoil coordinate archive if not cached, parses
both Selig and Lednicer ``.dat`` files into unit-chord CCW polygons, evaluates
NeuralFoil at ``Re=1e5, alpha=2 deg`` to obtain dual-surface ``Cp`` curves and
force coefficients, filters on geometry/confidence/normal-offset round-trip
quality, saves ``data/airfoil/raw/uiuc_neuralfoil_re1e5_aoa2.npz``, and writes
a thickness-stratified 80/10/10 partition to
``data/splits/mp2_airfoil_partition.json``.

Note: ``neuralfoil`` is an optional dependency used only at dataset-creation
time; labcomp training and tests read the saved ``.npz`` directly.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from graph_diffusion.data.airfoil_normal import (
    naca0012_template,
    project_airfoil_to_normal_offset,
    reconstruct_airfoil_from_normal_offset,
)
from graph_diffusion.postprocessing.cp_metrics import polygon_validity

UIUC_ZIP_URL = "https://m-selig.ae.illinois.edu/ads/archives/coord_seligFmt.zip"
_FLOAT_PAIR_RE = re.compile(
    r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?)"
    r"[\s,]+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][+-]?\d+)?)\s*$"
)


def _signed_area(xy: np.ndarray) -> float:
    """Compute signed area of a closed polygon via the shoelace formula."""
    xy_next = np.roll(xy, -1, axis=0)
    return float(0.5 * np.sum(xy[:, 0] * xy_next[:, 1] - xy_next[:, 0] * xy[:, 1]))


def _dedupe_consecutive(xy: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Drop consecutive duplicate points and a duplicate closing vertex."""
    if xy.shape[0] < 2:
        return xy
    keep = [0]
    for i in range(1, xy.shape[0]):
        if np.linalg.norm(xy[i] - xy[keep[-1]]) > tol:
            keep.append(i)
    arr = xy[keep]
    while arr.shape[0] > 1 and np.linalg.norm(arr[-1] - arr[0]) <= tol:
        arr = arr[:-1]
    return arr


def _is_lednicer_count_line(x_val: float, y_val: float) -> bool:
    """Detect optional Lednicer point-count header lines such as ``65. 65.``."""
    is_int_like = abs(x_val - round(x_val)) < 1e-6 and abs(y_val - round(y_val)) < 1e-6
    return is_int_like and x_val >= 3.0 and y_val >= 3.0


def parse_airfoil_dat(text: str) -> np.ndarray | None:
    """Parse a Selig or Lednicer ``.dat`` file into a CCW unit-chord loop.

    Args:
        text (str): Raw text contents of the ``.dat`` file.

    Returns:
        np.ndarray | None: Normalized CCW coordinates of shape ``(m_pts, 2)``
            or ``None`` if parsing fails.
    """
    blocks: list[list[tuple[float, float]]] = []
    current_block: list[tuple[float, float]] = []
    started_numeric = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if started_numeric and current_block:
                blocks.append(current_block)
                current_block = []
            continue

        match = _FLOAT_PAIR_RE.match(line)
        if match is None:
            if started_numeric and current_block:
                blocks.append(current_block)
                current_block = []
            continue

        x_val = float(match.group(1).replace("D", "E").replace("d", "e"))
        y_val = float(match.group(2).replace("D", "E").replace("d", "e"))
        if not (np.isfinite(x_val) and np.isfinite(y_val)):
            return None

        # Skip Lednicer count line appearing before coordinate blocks.
        if not started_numeric and _is_lednicer_count_line(x_val, y_val):
            continue

        started_numeric = True
        current_block.append((x_val, y_val))

    if current_block:
        blocks.append(current_block)

    if not blocks:
        return None

    # Split a single block into two if x jumps sharply from ~1 back to ~0.
    if len(blocks) == 1 and len(blocks[0]) >= 6:
        pts_single = np.asarray(blocks[0], dtype=np.float64)
        dx = np.diff(pts_single[:, 0])
        jump_idx = np.where((dx < -0.5) & (pts_single[:-1, 0] > 0.6))[0]
        if jump_idx.size == 1:
            split_at = int(jump_idx[0]) + 1
            blocks = [blocks[0][:split_at], blocks[0][split_at:]]

    if len(blocks) >= 2:
        upper = np.asarray(blocks[0], dtype=np.float64)
        lower = np.asarray(blocks[1], dtype=np.float64)
        if upper.shape[0] < 3 or lower.shape[0] < 3:
            return None
        # Classic Lednicer runs both surfaces from LE (0) -> TE (1).
        if upper[0, 0] < upper[-1, 0] and lower[0, 0] < lower[-1, 0]:
            upper = upper[::-1]
        elif upper[0, 0] > upper[-1, 0] and lower[0, 0] > lower[-1, 0]:
            lower = lower[::-1]
        # Avoid repeating the shared LE point.
        if np.linalg.norm(upper[-1] - lower[0]) < 1e-6:
            lower = lower[1:]
        xy = np.vstack([upper, lower])
    else:
        xy = np.asarray(blocks[0], dtype=np.float64)

    xy = _dedupe_consecutive(xy)
    if xy.shape[0] < 12:
        return None

    # Translate LE (min x) to origin, de-rotate chord line (LE -> TE_mid), scale.
    le_idx = int(np.argmin(xy[:, 0]))
    le_pt = xy[le_idx]
    max_x = float(xy[:, 0].max())
    if max_x - float(le_pt[0]) <= 1e-6:
        return None

    te_mask = xy[:, 0] >= max_x - 1e-3 * (max_x - float(le_pt[0]))
    te_mid = xy[te_mask].mean(axis=0)
    chord_vec = te_mid - le_pt
    chord_len = float(np.linalg.norm(chord_vec))
    if chord_len <= 1e-6:
        return None

    angle = float(np.arctan2(chord_vec[1], chord_vec[0]))
    cos_a, sin_a = float(np.cos(-angle)), float(np.sin(-angle))
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)
    xy_norm = ((xy - le_pt[None, :]) @ rot.T) / chord_len

    # Re-zero x at minimum and re-scale to exact unit chord.
    x_min = float(xy_norm[:, 0].min())
    x_span = float(xy_norm[:, 0].max() - x_min)
    if x_span <= 1e-6:
        return None
    xy_norm[:, 0] = (xy_norm[:, 0] - x_min) / x_span
    xy_norm[:, 1] /= x_span

    # Ensure CCW winding (positive signed area).
    if _signed_area(xy_norm) < 0.0:
        xy_norm = xy_norm[::-1].copy()

    # Roll so traversal starts closest to trailing edge (x ~ 1).
    te_start = int(np.argmax(xy_norm[:, 0]))
    xy_norm = np.roll(xy_norm, -te_start, axis=0)
    return xy_norm


def compute_thickness_and_camber(
    xy: np.ndarray, n_grid: int = 100
) -> tuple[float, float] | None:
    """Estimate maximum thickness-to-chord and absolute camber on a unit chord."""
    le_idx = int(np.argmin(xy[:, 0]))
    upper = xy[: le_idx + 1]
    lower = xy[le_idx:]
    if upper.shape[0] < 3 or lower.shape[0] < 3:
        return None

    u_order = np.argsort(upper[:, 0])
    l_order = np.argsort(lower[:, 0])
    x_grid = np.linspace(0.01, 0.99, n_grid, dtype=np.float64)
    y_u = np.interp(x_grid, upper[u_order, 0], upper[u_order, 1])
    y_l = np.interp(x_grid, lower[l_order, 0], lower[l_order, 1])
    if np.any(y_u < y_l - 1e-3):
        return None
    thickness = float(np.max(y_u - y_l))
    camber = float(np.max(np.abs(0.5 * (y_u + y_l))))
    return thickness, camber


def _download_uiuc_zip(zip_path: Path) -> None:
    """Download the UIUC Selig coordinate archive with timeout & user-agent."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        UIUC_ZIP_URL,
        headers={"User-Agent": "DGN_Sup-MP2-DatasetBuilder/1.0"},
    )
    print(f"Downloading {UIUC_ZIP_URL} -> {zip_path}")
    with urllib.request.urlopen(req, timeout=120) as resp, zip_path.open("wb") as fh:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            fh.write(chunk)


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
    val = aero[key]
    arr = np.asarray(val, dtype=np.float64).reshape(-1)
    return float(arr[0]) if arr.size >= 1 else float("nan")


def _stratified_split(
    thickness: np.ndarray,
    seed: int = 42,
    n_bins: int = 5,
) -> tuple[list[int], list[int], list[int]]:
    """Create a deterministic 80/10/10 split stratified by thickness quantile."""
    n_total = int(thickness.shape[0])
    rng = np.random.default_rng(seed)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(thickness, quantiles))
    if edges.size <= 2:
        bin_ids = np.zeros(n_total, dtype=np.int64)
    else:
        bin_ids = np.digitize(thickness, edges[1:-1], right=False)

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for b in np.unique(bin_ids):
        members = np.where(bin_ids == b)[0].copy()
        rng.shuffle(members)
        n_b = members.size
        n_val = max(1, int(round(0.10 * n_b))) if n_b >= 10 else int(n_b >= 5)
        n_test = max(1, int(round(0.10 * n_b))) if n_b >= 10 else int(n_b >= 6)
        n_train = max(n_b - n_val - n_test, 0)
        train_idx.extend(int(i) for i in members[:n_train])
        val_idx.extend(int(i) for i in members[n_train : n_train + n_val])
        test_idx.extend(int(i) for i in members[n_train + n_val :])

    train_idx.sort()
    val_idx.sort()
    test_idx.sort()
    return train_idx, val_idx, test_idx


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


def _roundtrip_check(
    xy_target: np.ndarray,
    x_0: np.ndarray,
    n_reg: np.ndarray,
) -> tuple[float, float, bool]:
    """Compute symmetric point-to-segment RMS, max |delta_n|, and simplicity."""
    delta_n = project_airfoil_to_normal_offset(xy_target, x_0, n_reg)
    xy_rec = reconstruct_airfoil_from_normal_offset(delta_n, x_0, n_reg)
    rms_fwd = _point_to_segment_rms(xy_rec, xy_target)
    rms_rev = _point_to_segment_rms(xy_target, xy_rec)
    sym_rms = 0.5 * (rms_fwd + rms_rev)
    max_abs_dn = float(np.max(np.abs(delta_n)))
    is_simple = bool(polygon_validity(xy_rec, min_spacing_frac=0.0).is_simple)
    return sym_rms, max_abs_dn, is_simple


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Build the UIUC Selig + NeuralFoil dataset for MP-2."
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=Path("data/airfoil/raw/coord_seligFmt.zip"),
        help="Path to cached or destination UIUC Selig zip archive.",
    )
    parser.add_argument(
        "--output-npz",
        type=Path,
        default=Path("data/airfoil/raw/uiuc_neuralfoil_re1e5_aoa2.npz"),
        help="Output NPZ archive path.",
    )
    parser.add_argument(
        "--partition-out",
        type=Path,
        default=Path("data/splits/mp2_airfoil_partition.json"),
        help="Output stratified train/val/test JSON split path.",
    )
    parser.add_argument("--re", type=float, default=1.0e5, help="Reynolds number.")
    parser.add_argument("--aoa", type=float, default=2.0, help="Angle of attack (deg).")
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.80,
        help="Minimum NeuralFoil analysis_confidence.",
    )
    parser.add_argument(
        "--max-roundtrip-rms",
        type=float,
        default=5.0e-3,
        help="Maximum allowed symmetric wall-normal round-trip RMS.",
    )
    parser.add_argument(
        "--max-abs-delta-n",
        type=float,
        default=0.15,
        help="Maximum allowed |delta_n| (bounds normalized feature to [-3, 3]).",
    )
    parser.add_argument(
        "--n-nodes",
        type=int,
        default=128,
        help="Template node count for round-trip filtering.",
    )
    parser.add_argument(
        "--smooth-modes",
        type=int,
        default=8,
        help="Fourier smoothing modes for NACA-0012 template normals.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Split RNG seed.")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Do not download UIUC zip if missing.",
    )
    return parser.parse_args()


def main() -> None:
    """Download, parse, evaluate with NeuralFoil, filter, and save dataset."""
    args = parse_args()

    try:
        import neuralfoil  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "neuralfoil is required to run mp2_prepare_airfoil_dataset.py. "
            "Install it in a separate environment (e.g. `pip install neuralfoil`) "
            "without modifying pyproject.toml."
        ) from exc

    if not args.zip_path.exists():
        if args.skip_download:
            raise FileNotFoundError(
                f"UIUC zip not found at {args.zip_path} and --skip-download was set."
            )
        _download_uiuc_zip(args.zip_path)

    get_aero = neuralfoil.get_aero_from_coordinates
    aero_sig = inspect.signature(get_aero)
    extra_kwargs: dict[str, Any] = {}
    if "model_size" in aero_sig.parameters:
        extra_kwargs["model_size"] = "xlarge"

    x_0, n_reg, _ = naca0012_template(args.n_nodes, smooth_modes=args.smooth_modes)

    n_total_dat = 0
    n_parsed = 0
    n_valid_geom = 0
    n_confident = 0
    n_roundtrip = 0

    names_out: list[str] = []
    coords_out: list[np.ndarray] = []
    cp_upper_out: list[np.ndarray] = []
    cp_lower_out: list[np.ndarray] = []
    cl_out: list[float] = []
    cd_out: list[float] = []
    conf_out: list[float] = []
    thick_out: list[float] = []
    camber_out: list[float] = []
    rms_out: list[float] = []
    bl_x_ref: np.ndarray | None = None

    with zipfile.ZipFile(args.zip_path, "r") as zf:
        dat_members = sorted(
            info.filename
            for info in zf.infolist()
            if not info.is_dir() and info.filename.lower().endswith(".dat")
        )
        n_total_dat = len(dat_members)

        for member in dat_members:
            name = Path(member).stem
            try:
                raw_bytes = zf.read(member)
                text = raw_bytes.decode("latin-1", errors="ignore")
                xy = parse_airfoil_dat(text)
            except Exception:
                continue
            if xy is None:
                continue
            n_parsed += 1

            tc = compute_thickness_and_camber(xy)
            if tc is None:
                continue
            thickness, camber = tc
            if not (0.03 <= thickness <= 0.28 and camber <= 0.12):
                continue

            validity = polygon_validity(xy, min_spacing_frac=0.0)
            if not validity.is_simple:
                continue
            n_valid_geom += 1

            try:
                aero = get_aero(
                    coordinates=xy,
                    alpha=float(args.aoa),
                    Re=float(args.re),
                    **extra_kwargs,
                )
            except Exception:
                continue

            if (
                "analysis_confidence" not in aero
                or "CL" not in aero
                or "CD" not in aero
            ):
                continue
            confidence = _get_scalar(aero, "analysis_confidence")
            cl_val = _get_scalar(aero, "CL")
            cd_val = _get_scalar(aero, "CD")
            ue_upper = _extract_bl_ue(aero, "upper")
            ue_lower = _extract_bl_ue(aero, "lower")
            if ue_upper is None or ue_lower is None or ue_upper.shape != ue_lower.shape:
                continue

            if not (
                np.isfinite(confidence)
                and np.isfinite(cl_val)
                and np.isfinite(cd_val)
                and np.all(np.isfinite(ue_upper))
                and np.all(np.isfinite(ue_lower))
            ):
                continue
            if confidence < float(args.min_confidence):
                continue
            n_confident += 1

            if bl_x_ref is None:
                if hasattr(neuralfoil, "bl_x_points"):
                    bl_x_raw = np.asarray(
                        neuralfoil.bl_x_points, dtype=np.float64
                    ).reshape(-1)
                    if bl_x_raw.size == ue_upper.size:
                        bl_x_ref = bl_x_raw
                    else:
                        bl_x_ref = np.linspace(0.0, 1.0, ue_upper.size)
                else:
                    bl_x_ref = np.linspace(0.0, 1.0, ue_upper.size)
                order_bl = np.argsort(bl_x_ref)
                bl_x_ref = bl_x_ref[order_bl]
            else:
                if ue_upper.size != bl_x_ref.size:
                    continue
                order_bl = np.argsort(
                    np.asarray(neuralfoil.bl_x_points, dtype=np.float64).reshape(-1)
                    if hasattr(neuralfoil, "bl_x_points")
                    and np.asarray(neuralfoil.bl_x_points).size == ue_upper.size
                    else np.linspace(0.0, 1.0, ue_upper.size)
                )

            ue_u_sorted = ue_upper[order_bl]
            ue_l_sorted = ue_lower[order_bl]
            cp_u = 1.0 - ue_u_sorted**2
            cp_l = 1.0 - ue_l_sorted**2
            if not (np.all(np.isfinite(cp_u)) and np.all(np.isfinite(cp_l))):
                continue

            rms_val, max_abs_dn, is_simple = _roundtrip_check(xy, x_0, n_reg)
            if (
                not np.isfinite(rms_val)
                or rms_val >= float(args.max_roundtrip_rms)
                or max_abs_dn > float(args.max_abs_delta_n)
                or not is_simple
            ):
                continue
            n_roundtrip += 1

            names_out.append(name)
            coords_out.append(xy.astype(np.float32))
            cp_upper_out.append(cp_u.astype(np.float32))
            cp_lower_out.append(cp_l.astype(np.float32))
            cl_out.append(cl_val)
            cd_out.append(cd_val)
            conf_out.append(confidence)
            thick_out.append(thickness)
            camber_out.append(camber)
            rms_out.append(rms_val)

    n_saved = len(names_out)
    print(f"Total .dat files     : {n_total_dat}")
    print(f"Parsed polygons      : {n_parsed}")
    print(f"Valid geometry       : {n_valid_geom}")
    print(f"NeuralFoil confident : {n_confident}")
    print(f"Round-trip passing   : {n_roundtrip}")
    print(f"Final saved count    : {n_saved}")

    if n_saved == 0 or bl_x_ref is None:
        raise RuntimeError("No valid airfoils survived filtering; nothing written.")

    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    coords_obj = np.empty(n_saved, dtype=object)
    for i, arr in enumerate(coords_out):
        coords_obj[i] = arr

    np.savez(
        args.output_npz,
        names=np.asarray(names_out, dtype=object),
        coords=coords_obj,
        bl_x=bl_x_ref.astype(np.float32),
        cp_upper=np.stack(cp_upper_out, axis=0),
        cp_lower=np.stack(cp_lower_out, axis=0),
        cl=np.asarray(cl_out, dtype=np.float32),
        cd=np.asarray(cd_out, dtype=np.float32),
        confidence=np.asarray(conf_out, dtype=np.float32),
        thickness=np.asarray(thick_out, dtype=np.float32),
        camber=np.asarray(camber_out, dtype=np.float32),
        roundtrip_rms=np.asarray(rms_out, dtype=np.float32),
    )

    thickness_arr = np.asarray(thick_out, dtype=np.float64)
    train_idx, val_idx, test_idx = _stratified_split(thickness_arr, seed=args.seed)
    partition = {
        "train_indices": train_idx,
        "val_indices": val_idx,
        "test_indices": test_idx,
        "seed": int(args.seed),
        "n_total": n_saved,
        "source": (f"UIUC Selig + NeuralFoil Re={args.re:g} alpha={args.aoa:g}deg"),
    }
    args.partition_out.parent.mkdir(parents=True, exist_ok=True)
    args.partition_out.write_text(json.dumps(partition, indent=2) + "\n")

    print(f"Saved NPZ       -> {args.output_npz}")
    print(
        f"Saved partition -> {args.partition_out} "
        f"(train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)})"
    )


if __name__ == "__main__":
    main()
