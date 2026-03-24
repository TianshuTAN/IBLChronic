"""Lightweight plot helpers extracted from video-spike/src/utils/plot_utils.py.

Only depends on numpy, matplotlib, sklearn, and cv2 — all available in beast env.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from sklearn.metrics import r2_score
from sklearn.cluster import SpectralClustering


def compute_psth(neural):
    return np.mean(neural, axis=0)


def plot_neuron_scatter(x_dict, y_dict, x_name='Base Model', y_name='New Model',
                        metric='bps', ax=None):
    base_vals = x_dict[metric]
    new_vals  = y_dict[metric]
    assert len(base_vals) == len(new_vals), "Neuron counts must match."
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4))
    else:
        fig = ax.get_figure()
    x_mean = np.mean(base_vals)
    y_mean = np.mean(new_vals)
    ax.scatter(base_vals, new_vals, alpha=0.5, s=8, rasterized=True)
    ax.set_xlabel(x_name)
    ax.set_ylabel(y_name)
    ax.set_title(f"{metric}  {x_name}: {x_mean:.2f}  {y_name}: {y_mean:.2f}")
    mn = min(np.nanmin(base_vals), np.nanmin(new_vals))
    mx = max(np.nanmax(base_vals), np.nanmax(new_vals))
    ax.set_xlim(mn, mx); ax.set_ylim(mn, mx)
    ax.plot([mn, mx], [mn, mx], color='red', linestyle='--', lw=1)
    plt.tight_layout()
    return fig, ax


def plot_neuron_raster(x_dict, y_dict, x_name='Base Model', y_name='New Model',
                       neuron_idx=None, subtract='global', n_clus=8, n_neighbors=5,
                       ax=None):
    gt, x_pred, y_pred = x_dict['gt'], x_dict['pred'], y_dict['pred']
    if neuron_idx is None:
        neuron_idx = np.argmax(np.mean(gt, axis=(0, 1)))

    gt     = gt    [:, :, neuron_idx]
    x_pred = x_pred[:, :, neuron_idx]
    y_pred = y_pred[:, :, neuron_idx]

    x_r2 = r2_score(gt.flatten(), x_pred.flatten())
    y_r2 = r2_score(gt.flatten(), y_pred.flatten())

    if subtract == 'global':
        gt     = gt     - gt.mean(0)
        x_pred = x_pred - x_pred.mean(0)
        y_pred = y_pred - y_pred.mean(0)
    else:
        raise ValueError("Invalid subtraction method.")

    n_clus_eff = min(n_clus, gt.shape[0] - 1)
    clustering = SpectralClustering(
        n_clusters=n_clus_eff, n_neighbors=min(n_neighbors, gt.shape[0] - 1),
        affinity='nearest_neighbors', assign_labels='discretize', random_state=0,
    ).fit(y_pred)
    t_sort = np.argsort(clustering.labels_)
    gt, x_pred, y_pred = gt[t_sort], x_pred[t_sort], y_pred[t_sort]

    vmin = np.percentile(y_pred, 10)
    vmax = np.percentile(y_pred, 90)
    # ensure vmin < 0 < vmax for TwoSlopeNorm
    vmin = min(vmin, -1e-6)
    vmax = max(vmax,  1e-6)
    norm = colors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)

    if ax is None:
        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    else:
        fig = ax[0].get_figure()
        axes = ax

    axes[0].set_title(f"Neuron {neuron_idx}  {x_name} R²={x_r2:.2f}  {y_name} R²={y_r2:.2f}")
    im1 = axes[0].imshow(gt,     aspect='auto', cmap='bwr', origin='lower', norm=norm)
    axes[0].set_ylabel(f"GT (PSTH-sub)\nTrial"); fig.colorbar(im1, ax=axes[0])

    im2 = axes[1].imshow(x_pred, aspect='auto', cmap='bwr', origin='lower', norm=norm)
    axes[1].set_ylabel(f"{x_name}\nTrial");      fig.colorbar(im2, ax=axes[1])

    im3 = axes[2].imshow(y_pred, aspect='auto', cmap='bwr', origin='lower', norm=norm)
    axes[2].set_ylabel(f"{y_name}\nTrial");      fig.colorbar(im3, ax=axes[2])
    axes[2].set_xlabel("Time bin")

    plt.tight_layout()
    return fig, axes


def plot_psth(x_dict, y_dict, x_name='Base Model', y_name='New Model',
              neuron_idx=None, ax=None):
    gt, x_pred, y_pred = x_dict['gt'], x_dict['pred'], y_dict['pred']
    if neuron_idx is None:
        neuron_idx = np.argmax(np.mean(gt, axis=(0, 1)))

    gt     = gt    [:, :, neuron_idx]
    x_pred = x_pred[:, :, neuron_idx]
    y_pred = y_pred[:, :, neuron_idx]

    gt_psth     = compute_psth(gt)
    x_pred_psth = compute_psth(x_pred)
    y_pred_psth = compute_psth(y_pred)

    def _norm(a):
        lo, hi = a.min(), a.max()
        return (a - lo) / (hi - lo + 1e-10)

    gt_psth     = _norm(gt_psth)
    x_pred_psth = _norm(x_pred_psth)
    y_pred_psth = _norm(y_pred_psth)

    x_r2 = r2_score(gt_psth, x_pred_psth)
    y_r2 = r2_score(gt_psth, y_pred_psth)

    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4))
    else:
        fig = ax.get_figure()

    ax.plot(gt_psth,     label='GT')
    ax.plot(x_pred_psth, label=f"{x_name} (R²={x_r2:.2f})")
    ax.plot(y_pred_psth, label=f"{y_name} (R²={y_r2:.2f})", ls='--')
    ax.set_title(f"PSTH  neuron {neuron_idx}")
    ax.set_xlabel("Time bin")
    ax.set_ylabel("Normalized firing rate")
    ax.legend(fontsize=8)
    plt.tight_layout()
    return fig, ax


def create_video_from_frame_list(frame_list, output_path, framerate=10):
    import cv2
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    height, width, _ = frame_list[0].shape
    writer = cv2.VideoWriter(output_path, fourcc, framerate, (width, height))
    for frame in frame_list:
        writer.write(frame)
    writer.release()
