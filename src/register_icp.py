"""
Co-register epoch-2 onto epoch-1 with ICP, removing the rigid scanner misalignment so
that any residual difference is *real* surface change.

Pipeline: voxel downsample -> estimate normals -> (optional) FPFH+RANSAC global
init -> point-to-plane ICP refinement. The recovered transform is applied to the
full-resolution epoch-2 cloud and saved for change detection.

Usage:
  python src/register_icp.py --src data/scan_epoch2.ply --tgt data/scan_epoch1.ply \
         --out outputs/epoch2_aligned.ply --voxel 0.25
"""
import argparse
import os
import numpy as np
import open3d as o3d


def prep(pcd, voxel):
    d = pcd.voxel_down_sample(voxel)
    d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 2.5, max_nn=30))
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        d, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 5, max_nn=100))
    return d, fpfh


def global_init(src_d, tgt_d, src_f, tgt_f, voxel):
    dist = voxel * 1.5
    return o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src_d, tgt_d, src_f, tgt_f, True, dist,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False), 3,
        [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
         o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist)],
        o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999),
    ).transformation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/scan_epoch2.ply")
    ap.add_argument("--tgt", default="data/scan_epoch1.ply")
    ap.add_argument("--out", default="outputs/epoch2_aligned.ply")
    ap.add_argument("--voxel", type=float, default=0.25)
    ap.add_argument("--global_init", action="store_true",
                    help="use FPFH+RANSAC for a coarse start (for large misalignments)")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    src = o3d.io.read_point_cloud(args.src)
    tgt = o3d.io.read_point_cloud(args.tgt)
    src_d, src_f = prep(src, args.voxel)
    tgt_d, tgt_f = prep(tgt, args.voxel)

    init = np.eye(4)
    if args.global_init:
        init = global_init(src_d, tgt_d, src_f, tgt_f, args.voxel)
        print("Global (RANSAC) init:\n", np.round(init, 4))

    reg = o3d.pipelines.registration.registration_icp(
        src_d, tgt_d, args.voxel * 2.0, init,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80),
    )
    print(f"ICP fitness {reg.fitness:.3f}  inlier_rmse {reg.inlier_rmse:.4f}")
    print("Recovered transform (epoch2 -> epoch1):\n", np.round(reg.transformation, 4))

    src.transform(reg.transformation)
    o3d.io.write_point_cloud(args.out, src)
    np.save(os.path.splitext(args.out)[0] + "_T.npy", reg.transformation)
    print(f"Aligned cloud -> {args.out}")


if __name__ == "__main__":
    main()
