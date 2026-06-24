"""
Generate two synthetic LiDAR-style scans of a channel surface at two epochs, with:
  (1) a KNOWN rigid misalignment between epochs (as if the scanner was re-set up), and
  (2) a KNOWN surface change (a debris deposit lobe + an erosion scar).

Because both are known, we can validate the full pipeline quantitatively:
  - ICP should recover the rigid misalignment,
  - change detection should recover the deposit/erosion field and its volume.

This mimics the core task in geophysical surface monitoring: co-register repeat scans,
then measure the real surface change (displacement / deposition / erosion) between them.

Outputs (in --outdir):
  scan_epoch1.ply        "before"  cloud (world frame)
  scan_epoch2.ply        "after"   cloud (sensor frame = world + known misalignment)
  ground_truth.npz       T_gt (4x4 misalignment), per-point true change for epoch2,
                         and true net deposited volume

Run:
  python src/generate_synthetic_scans.py --nx 200 --ny 120
"""
import argparse
import os
import numpy as np
import open3d as o3d


def smooth_noise(shape, scale, rng):
    ch = max(2, shape[0] // scale)
    cw = max(2, shape[1] // scale)
    coarse = rng.standard_normal((ch, cw))
    # bilinear upsample
    ys = np.linspace(0, ch - 1, shape[0])
    xs = np.linspace(0, cw - 1, shape[1])
    yi = np.clip(ys.astype(int), 0, ch - 2)
    xi = np.clip(xs.astype(int), 0, cw - 2)
    fy = (ys - yi)[:, None]
    fx = (xs - xi)[None, :]
    c = coarse
    top = c[yi][:, xi] * (1 - fx) + c[yi][:, xi + 1] * fx
    bot = c[yi + 1][:, xi] * (1 - fx) + c[yi + 1][:, xi + 1] * fx
    return top * (1 - fy) + bot * fy


def _boulders(X, Y, rng):
    """A fixed set of boulders (sharp bumps) present in BOTH epochs -> stable ICP features."""
    b = np.zeros_like(X)
    centres = rng.uniform([1, 1], [19, 9], size=(14, 2))
    for cx, cy in centres:
        s = rng.uniform(0.3, 0.6)
        h = rng.uniform(0.18, 0.40)
        b += h * np.exp(-(((X - cx) ** 2 + (Y - cy) ** 2) / (2 * s ** 2)))
    return b


def base_surface(X, Y, rng):
    """Channel bed: downstream slope + parabolic cross-section (thalweg) + roughness + boulders."""
    z = -0.06 * X                                   # gentle downstream slope
    y_centre = (Y.max() + Y.min()) / 2.0
    half = (Y.max() - Y.min()) / 2.0
    z += 0.5 * ((Y - y_centre) / half) ** 2          # banks higher than thalweg
    z += 0.15 * smooth_noise(X.shape, 16, rng)       # coarse bed roughness
    z += 0.06 * smooth_noise(X.shape, 6, rng)        # fine bed roughness
    z += _boulders(X, Y, np.random.default_rng(2024))  # deterministic, stable across epochs
    return z


def change_field(X, Y):
    """True surface change Delta z: a positive deposit lobe + a negative erosion scar."""
    # deposit lobe (debris deposited downstream-centre)
    deposit = 0.45 * np.exp(-(((X - 13.0) ** 2) / (2 * 2.2 ** 2) +
                              ((Y - 5.0) ** 2) / (2 * 1.6 ** 2)))
    # erosion scar (material removed upstream)
    erosion = -0.30 * np.exp(-(((X - 5.5) ** 2) / (2 * 1.5 ** 2) +
                               ((Y - 4.2) ** 2) / (2 * 1.2 ** 2)))
    return deposit + erosion


def make_transform(deg_z=1.6, deg_x=0.7, t=(0.15, -0.10, 0.05)):
    rz = np.deg2rad(deg_z); rx = np.deg2rad(deg_x)
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0],
                   [np.sin(rz),  np.cos(rz), 0],
                   [0, 0, 1.0]])
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(rx), -np.sin(rx)],
                   [0, np.sin(rx),  np.cos(rx)]])
    T = np.eye(4)
    T[:3, :3] = Rz @ Rx
    T[:3, 3] = t
    return T


def to_pcd(pts):
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(pts)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--nx", type=int, default=200)
    ap.add_argument("--ny", type=int, default=120)
    ap.add_argument("--noise", type=float, default=0.015, help="sensor noise std (m)")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    xs = np.linspace(0, 20, args.nx)
    ys = np.linspace(0, 10, args.ny)
    X, Y = np.meshgrid(xs, ys)

    z1 = base_surface(X, Y, rng)
    dz = change_field(X, Y)
    z2 = z1 + dz

    def stack(Z, n):
        pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        pts = pts + rng.normal(0, n, pts.shape)
        return pts

    pts1 = stack(z1, args.noise)                       # epoch 1, world frame
    pts2_world = stack(z2, args.noise)                 # epoch 2 surface, world frame

    # apply known misalignment to epoch-2 (as if scanner re-set up)
    T_gt = make_transform()
    pts2 = (T_gt[:3, :3] @ pts2_world.T).T + T_gt[:3, 3]

    o3d.io.write_point_cloud(os.path.join(args.outdir, "scan_epoch1.ply"), to_pcd(pts1))
    o3d.io.write_point_cloud(os.path.join(args.outdir, "scan_epoch2.ply"), to_pcd(pts2))

    # true net deposited volume on a fine grid (positive part of change * cell area)
    fx = np.linspace(0, 20, 600); fy = np.linspace(0, 10, 300)
    FX, FY = np.meshgrid(fx, fy)
    fine = change_field(FX, FY)
    cell = (fx[1] - fx[0]) * (fy[1] - fy[0])
    vol_deposit = float(np.sum(np.clip(fine, 0, None)) * cell)
    vol_erosion = float(np.sum(np.clip(fine, None, 0)) * cell)

    np.savez(os.path.join(args.outdir, "ground_truth.npz"),
             T_gt=T_gt,
             change_epoch2=dz.ravel().astype(np.float32),   # per-point true change (epoch2 order)
             vol_deposit=vol_deposit, vol_erosion=vol_erosion)

    print(f"Wrote {pts1.shape[0]} pts/scan to '{args.outdir}/'")
    print(f"True deposited volume: {vol_deposit:.2f} m^3 | eroded: {vol_erosion:.2f} m^3")
    print("Known misalignment T_gt:\n", np.round(T_gt, 4))


if __name__ == "__main__":
    main()
