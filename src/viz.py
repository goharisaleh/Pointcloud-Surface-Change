"""Matplotlib-based visualisation (no GUI / OpenGL needed, works headless)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def elevation_views(pts1, pts2, path):
    """Side-by-side top-down elevation maps of the two epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, p, title in zip(axes, (pts1, pts2), ("Epoch 1 (before)", "Epoch 2 (after, aligned)")):
        s = ax.scatter(p[:, 0], p[:, 1], c=p[:, 2], s=3, cmap="terrain")
        ax.set_title(title); ax.set_xlabel("downstream x (m)"); ax.set_ylabel("cross y (m)")
        ax.set_aspect("equal")
        fig.colorbar(s, ax=ax, label="elevation (m)", shrink=0.8)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def change_map(pts, signed, path, vlim=None):
    """Top-down map coloured by signed surface change (deposition +, erosion -)."""
    if vlim is None:
        vlim = float(np.percentile(np.abs(signed), 99)) or 1e-3
    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    s = ax.scatter(pts[:, 0], pts[:, 1], c=signed, s=4, cmap="RdBu_r",
                   vmin=-vlim, vmax=vlim)
    ax.set_title("Detected surface change (epoch 2 − epoch 1)")
    ax.set_xlabel("downstream x (m)"); ax.set_ylabel("cross y (m)")
    ax.set_aspect("equal")
    fig.colorbar(s, ax=ax, label="change along normal (m)\n+ deposition  /  − erosion", shrink=0.85)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def change_histogram(signed, path):
    fig, ax = plt.subplots(figsize=(6, 3.4), constrained_layout=True)
    ax.hist(signed, bins=80, color="#3b6ea5")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("signed change (m)"); ax.set_ylabel("point count")
    ax.set_title("Distribution of detected change")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def truth_vs_estimate(pts, true_dz, est_dz, path):
    """Three panels: true change, estimated change, error."""
    vlim = max(float(np.percentile(np.abs(true_dz), 99)), 1e-3)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    data = [(true_dz, "True change", "RdBu_r", -vlim, vlim),
            (est_dz, "Estimated change", "RdBu_r", -vlim, vlim),
            (est_dz - true_dz, "Error (est − true)", "coolwarm", -vlim/2, vlim/2)]
    for ax, (c, title, cmap, lo, hi) in zip(axes, data):
        s = ax.scatter(pts[:, 0], pts[:, 1], c=c, s=4, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.set_aspect("equal")
        fig.colorbar(s, ax=ax, shrink=0.8)
    fig.savefig(path, dpi=130)
    plt.close(fig)
