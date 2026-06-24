"""
Validate the pipeline against the synthetic ground truth.

Registration metric:
  - rotation error (deg) and translation error (m) of the recovered transform vs the
    known misalignment T_gt (ICP should recover T_gt^{-1}).

Change-detection metrics (on the aligned epoch-2 cloud):
  - RMSE of estimated signed change vs true change
  - precision / recall / IoU for detecting the changed region (|change| > threshold)
  - estimated vs true deposited and eroded volume

Usage:
  python src/evaluate.py --gt data/ground_truth.npz \
      --recovered outputs/epoch2_aligned_T.npy \
      --signed outputs/change_signed.npy \
      --moved outputs/epoch2_aligned.ply --report outputs/metrics.md
"""
import argparse
import os
import numpy as np
import open3d as o3d


def rotation_angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/ground_truth.npz")
    ap.add_argument("--recovered", default="outputs/epoch2_aligned_T.npy")
    ap.add_argument("--signed", default="outputs/change_signed.npy")
    ap.add_argument("--moved", default="outputs/epoch2_aligned.ply")
    ap.add_argument("--thresh", type=float, default=0.08, help="|change| threshold for 'changed' (m)")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    gt = np.load(args.gt)
    T_gt = gt["T_gt"]
    true_dz = gt["change_epoch2"]
    vol_dep_true, vol_ero_true = float(gt["vol_deposit"]), float(gt["vol_erosion"])

    # ---- registration error ----
    T_rec = np.load(args.recovered)
    T_err = T_rec @ T_gt                  # should be identity if perfect
    rot_err = rotation_angle(T_err[:3, :3])
    trans_err = float(np.linalg.norm(T_err[:3, 3]))

    # ---- change detection error ----
    est = np.load(args.signed)
    n = min(len(est), len(true_dz))
    est, td = est[:n], true_dz[:n]
    rmse = float(np.sqrt(np.mean((est - td) ** 2)))

    true_changed = np.abs(td) > args.thresh
    pred_changed = np.abs(est) > args.thresh
    tp = int(np.sum(true_changed & pred_changed))
    fp = int(np.sum(~true_changed & pred_changed))
    fn = int(np.sum(true_changed & ~pred_changed))
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    iou = tp / (tp + fp + fn + 1e-9)

    mov = o3d.io.read_point_cloud(args.moved)
    pts = np.asarray(mov.points)
    vols = np.load(os.path.join(os.path.dirname(args.signed), "volumes.npz"))
    vol_dep_est, vol_ero_est = float(vols["dod_dep"]), float(vols["dod_ero"])

    print("=== Registration ===")
    print(f"Rotation error    : {rot_err:.3f} deg")
    print(f"Translation error : {trans_err:.4f} m")
    print("=== Change detection ===")
    print(f"Signed change RMSE: {rmse:.4f} m")
    print(f"Precision / Recall / IoU : {precision:.3f} / {recall:.3f} / {iou:.3f}")
    print(f"Deposited volume est/true: {vol_dep_est:.2f} / {vol_dep_true:.2f} m^3  (DoD)")
    print(f"Eroded   volume est/true : {vol_ero_est:.2f} / {vol_ero_true:.2f} m^3  (DoD)")

    # optional truth-vs-estimate figure
    try:
        from viz import truth_vs_estimate
        truth_vs_estimate(pts[:n], td, est, os.path.join(os.path.dirname(args.signed), "truth_vs_estimate.png"))
    except Exception as e:
        print("(figure skipped:", e, ")")

    if args.report:
        with open(args.report, "w") as f:
            f.write("## Validation against synthetic ground truth\n\n")
            f.write("| Quantity | Value |\n|---|---|\n")
            f.write(f"| Rotation error (deg) | {rot_err:.3f} |\n")
            f.write(f"| Translation error (m) | {trans_err:.4f} |\n")
            f.write(f"| Signed-change RMSE (m) | {rmse:.4f} |\n")
            f.write(f"| Change-region precision / recall / IoU | {precision:.3f} / {recall:.3f} / {iou:.3f} |\n")
            f.write(f"| Deposited volume est / true — DoD (m^3) | {vol_dep_est:.2f} / {vol_dep_true:.2f} |\n")
            f.write(f"| Eroded volume est / true — DoD (m^3) | {vol_ero_est:.2f} / {vol_ero_true:.2f} |\n")
        print("Wrote", args.report)


if __name__ == "__main__":
    main()
