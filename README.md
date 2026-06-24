# Point-Cloud Surface-Change Detection

Co-register two repeat 3D scans of a channel surface and measure the **real surface change**
between them — deposition, erosion, and the displaced volume. A compact, validated stand-in
for the repeat-survey workflow used to monitor debris flows, landslides and river beds.

![3d change](examples/change_3d.gif)

*A later scan, co-registered to an earlier one and coloured by detected change:
red = deposition (a debris lobe), blue = erosion (a scour scar) on the channel bed.*

---

## Why this exists

Geophysical surface monitoring repeats a 3D scan of the same terrain over time and asks
two questions: **(1)** how do I align scans taken from slightly different sensor set-ups,
and **(2)** once aligned, what changed, and by how much? The hard part is separating *real*
ground change from *apparent* change caused by imperfect alignment — a millimetre-scale
co-registration error, integrated over a large surface, can fake cubic metres of volume.

This repo implements the full loop on a synthetic scene **with known ground truth**, so every
stage is scored against the true answer instead of judged by eye.

## What it does

1. **Synthesise** two scans (`src/generate_synthetic_scans.py`): a rough channel bed with
   boulders, scanned at two epochs. Between epochs it injects **(a)** a known rigid
   misalignment (as if the scanner moved) and **(b)** a known surface change — a deposit lobe
   and an erosion scar. Ground truth (transform, per-point change, true volumes) is saved.
2. **Register** epoch 2 onto epoch 1 (`src/register_icp.py`): voxel downsample → normals →
   optional FPFH+RANSAC coarse init → point-to-plane ICP.
3. **Detect change** (`src/change_detection.py`): unsigned cloud-to-cloud (C2C) distance and
   a signed normal-projected change (M3C2-lite) for the spatial map, plus a
   **DEM-of-difference** for volume. Includes a stable-area co-registration correction.
4. **Evaluate** (`src/evaluate.py`): recovered-vs-true transform error, change RMSE,
   detection precision/recall/IoU, and estimated-vs-true volumes.

## Results (synthetic benchmark)

| Quantity | Value |
|---|---|
| ICP rotation error | **0.41°** |
| ICP translation error | **0.071 m** |
| Signed-change RMSE | **0.048 m** |
| Change-region precision / recall / IoU | 0.87 / 0.76 / 0.68 |
| Deposited volume — est / true (DoD) | 8.2 / 9.7 m³ |
| Eroded volume — est / true (DoD) | 4.9 / 3.1 m³ |

ICP recovers the sensor misalignment to a fraction of a degree and a few centimetres, and the
change map localises both features cleanly. Deposit volume is recovered to ~85%. The erosion
scar — small and close to the sensor-noise floor — is over-estimated, which is the expected
and instructive failure mode: residual co-registration error concentrates at sharp features
(here, boulders) and low-magnitude change is the hardest to separate from noise. This is why
operational volume estimates lean on careful co-registration plus DEM-of-difference rather
than raw point-to-point distance.

| co-registered epochs | detected change | truth vs estimate |
|---|---|---|
| ![](examples/elevation_views.png) | ![](examples/change_map.png) | ![](examples/truth_vs_estimate.png) |

## Quickstart

```bash
git clone https://github.com/goharisaleh/pointcloud-surface-change.git
cd pointcloud-surface-change
pip install -r requirements.txt

python src/generate_synthetic_scans.py --nx 200 --ny 120
python src/register_icp.py            # epoch2 -> epoch1, saves aligned cloud + transform
python src/change_detection.py        # C2C + signed change + DoD volume + figures
python src/evaluate.py --report outputs/metrics.md
```

For a large initial misalignment, add a coarse global start:

```bash
python src/register_icp.py --global_init
```

## Use your own scans

Point the scripts at real `.ply` / `.pcd` files (any format Open3D reads):

```bash
python src/register_icp.py --src after.ply --tgt before.ply --out outputs/after_aligned.ply --voxel 0.25
python src/change_detection.py --ref before.ply --moved outputs/after_aligned.ply
```

Ground-truth metrics only apply to the synthetic scene; on real scans the scripts still
produce the aligned cloud, change map and volume estimates.

## Repository layout

```
src/
  generate_synthetic_scans.py   two epochs: known misalignment + known surface change
  register_icp.py               FPFH/RANSAC + point-to-plane ICP co-registration
  change_detection.py           C2C, signed M3C2-lite change, DEM-of-difference volume
  evaluate.py                   transform error, change RMSE, IoU, volume vs ground truth
  viz.py                        matplotlib elevation / change-map / 3D helpers (headless)
data/                           generated .ply scans + ground truth (gitignored)
outputs/                        aligned cloud, change arrays, figures, metrics
examples/                       figures used in this README
```

## Notes and next steps

- **C2C vs M3C2 vs DoD.** C2C is simple but underestimates volume on steep features; M3C2
  adds a signed, normal-aware distance; DEM-of-difference is the volume-unbiased choice. All
  three appear here so the trade-offs are explicit.
- **Co-registration dominates the error budget.** The repo removes a residual planar trend
  over stable ground; robust ICP that excludes change regions would tighten volumes further.
- **3D counterpart to optical flow.** Where 2D optical flow gives surface *velocity* from
  video, repeat-scan differencing gives surface *displacement and volume* from 3D — the two
  together cover the kinematics of a flowing surface.

## License

MIT — see [LICENSE](LICENSE).
