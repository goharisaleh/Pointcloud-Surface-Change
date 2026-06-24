"""
Detect surface change between a reference scan (epoch 1) and a co-registered later scan
(epoch 2, already aligned by register_icp.py).

Two measures:
  - C2C  : unsigned cloud-to-cloud nearest-neighbour distance (Open3D).
  - signed normal change (M3C2-lite): nearest-neighbour displacement projected onto the
    local surface normal of the reference, giving deposition (+) vs erosion (-).

Outputs:
  outputs/change_signed.npy     per-point signed change for the aligned epoch-2 cloud
  outputs/change_map.png        top-down map coloured by signed change
  outputs/change_hist.png       histogram of signed change
  prints estimated deposited / eroded volume

Usage:
  python src/change_detection.py --ref data/scan_epoch1.ply --moved outputs/epoch2_aligned.ply
"""
import argparse
import os
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from viz import change_map, change_histogram


def dem_of_difference(ref_pts, mov_pts, cell=0.3):
    """Rasterise both clouds to a grid (median z per cell) and difference them.
    DoD is the standard, volume-unbiased way to quantify deposition/erosion, whereas
    point-to-point C2C underestimates volume on steep features."""
    xmin, ymin = ref_pts[:, :2].min(0)
    xmax, ymax = ref_pts[:, :2].max(0)
    nx = int((xmax - xmin) / cell) + 1
    ny = int((ymax - ymin) / cell) + 1

    def grid(pts):
        gx = np.clip(((pts[:, 0] - xmin) / cell).astype(int), 0, nx - 1)
        gy = np.clip(((pts[:, 1] - ymin) / cell).astype(int), 0, ny - 1)
        key = gy * nx + gx
        order = np.argsort(key)
        key_s, z_s = key[order], pts[order, 2]
        out = np.full(nx * ny, np.nan)
        uniq, start = np.unique(key_s, return_index=True)
        for u, s, e in zip(uniq, start, list(start[1:]) + [len(key_s)]):
            out[u] = np.median(z_s[s:e])
        return out

    zr, zm = grid(ref_pts), grid(mov_pts)
    dod = zm - zr
    valid = ~np.isnan(dod)
    # cell-centre coordinates for de-trending
    ci = np.arange(nx * ny)
    cx = xmin + (ci % nx) * cell
    cy = ymin + (ci // nx) * cell
    # Residual co-registration error is not just an offset but a low tilt; fit a plane
    # (a + b*x + c*y) over STABLE cells and remove it. This handles the tilt that a
    # constant correction cannot, which otherwise fakes deposition/erosion volume.
    b0 = np.nanmedian(dod[valid])
    stable = valid & (np.abs(dod - b0) < 0.06)
    A = np.column_stack([np.ones(stable.sum()), cx[stable], cy[stable]])
    coef, *_ = np.linalg.lstsq(A, dod[stable], rcond=None)
    trend = coef[0] + coef[1] * cx + coef[2] * cy
    dod = np.where(valid, dod - trend, 0.0)
    cell_area = cell * cell
    vol_dep = float(np.sum(np.clip(dod, 0, None)) * cell_area)
    vol_ero = float(np.sum(np.clip(dod, None, 0)) * cell_area)
    return vol_dep, vol_ero


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="data/scan_epoch1.ply")
    ap.add_argument("--moved", default="outputs/epoch2_aligned.ply")
    ap.add_argument("--outdir", default="outputs")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    ref = o3d.io.read_point_cloud(args.ref)
    mov = o3d.io.read_point_cloud(args.moved)
    ref.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.6, max_nn=30))

    ref_pts = np.asarray(ref.points)
    ref_nrm = np.asarray(ref.normals)
    mov_pts = np.asarray(mov.points)

    # unsigned C2C distance (Open3D built-in)
    c2c = np.asarray(mov.compute_point_cloud_distance(ref))

    # signed change: for each moved point, vector to nearest ref point, projected on ref normal
    tree = cKDTree(ref_pts)
    _, idx = tree.query(mov_pts, k=1)
    vec = mov_pts - ref_pts[idx]              # displacement from ref surface to moved point
    n = ref_nrm[idx]
    n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    n[n[:, 2] < 0] *= -1                       # orient normals upward so + = deposition
    signed = np.einsum("ij,ij->i", vec, n)

    # Residual co-registration bias: estimate it from STABLE ground only (the large deposit
    # would skew a plain median), then subtract. A tiny offset over a large area otherwise
    # fakes large volumes, so this step is essential for trustworthy volume estimates.
    b0 = np.median(signed)
    stable = np.abs(signed - b0) < 0.06            # exclude deposit/erosion regions
    bias = float(np.mean(signed[stable]))
    signed = signed - bias

    np.save(os.path.join(args.outdir, "change_signed.npy"), signed.astype(np.float32))

    # volumes via per-point footprint area (domain area / point count)
    footprint = (np.ptp(mov_pts[:, 0]) * np.ptp(mov_pts[:, 1])) / len(mov_pts)
    vol_dep = float(np.sum(np.clip(signed, 0, None)) * footprint)
    vol_ero = float(np.sum(np.clip(signed, None, 0)) * footprint)

    print(f"C2C distance      mean {c2c.mean():.4f}  max {c2c.max():.4f} m")
    print(f"Co-reg bias removed: {bias:+.4f} m (stable-area median)")
    print(f"Signed change     min {signed.min():+.3f}  max {signed.max():+.3f} m")
    print(f"[C2C/M3C2] volume deposited {vol_dep:+.2f}  eroded {vol_ero:+.2f} m^3")

    # DEM-of-difference: the volume-unbiased estimate
    dod_dep, dod_ero = dem_of_difference(ref_pts, mov_pts)
    np.savez(os.path.join(args.outdir, "volumes.npz"),
             c2c_dep=vol_dep, c2c_ero=vol_ero, dod_dep=dod_dep, dod_ero=dod_ero)
    print(f"[DoD]      volume deposited {dod_dep:+.2f}  eroded {dod_ero:+.2f} m^3")

    change_map(mov_pts, signed, os.path.join(args.outdir, "change_map.png"))
    change_histogram(signed, os.path.join(args.outdir, "change_hist.png"))
    print(f"Wrote change map + histogram to {args.outdir}/")


if __name__ == "__main__":
    main()
