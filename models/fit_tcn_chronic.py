"""
Fit TCN (KeypointsNetwork) encoding models across chronic recording sessions.
Uses the same data pipeline as fit_rrr_chronic.py but replaces RRR with
the facemap KeypointsNetwork (gabor wavelet Conv1d architecture), following
the video-spike paper's approach.

Usage:
    conda activate beast
    python fit_tcn_chronic.py [--lr 1e-3] [--epochs 100] [--hidden 256]
    python fit_tcn_chronic.py --plot_only --checkpoint results/tcn_checkpoint.json
"""

import argparse
import json
import logging
import sys
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import KFold
import torch
import torch.nn as nn
import warnings
warnings.filterwarnings("ignore")

from facemap.neural_prediction.neural_model import KeypointsNetwork

# Reuse data loading from the RRR script
from fit_rrr_chronic import (
    DATA_ROOT, SUBJECT_DIR, DEFAULT_BIN_SIZE, DEFAULT_SMOOTH_SIGMA,
    DEFAULT_MIN_LABEL, DEFAULT_ALIGN, TRIAL_WINDOW,
    load_session_data, poisson_log_likelihood,
    filter_bad_sessions, _BAD_SESSIONS,
)

OUTPUT_DIR = DATA_ROOT / "results" / "tcn_v1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════════════════════
# Metrics (consistent with brainwide/src/utils/metrics.py)
# ═══════════════════════════════════════════════════════════════════════════

def compute_bps(y_true, y_pred, eps=1e-8):
    """
    Bits per spike (Neural Latents Benchmark, Pei et al. NeurIPS 2021).
    Returns per-neuron BPS array.
    """
    mean_rates = np.clip(y_true.mean(axis=0, keepdims=True), eps, None)
    model_ll = poisson_log_likelihood(y_pred, y_true, eps)
    null_ll = poisson_log_likelihood(mean_rates, y_true, eps)
    total_spikes = np.clip(y_true.sum(axis=0), 1.0, None)
    bps = (model_ll.sum(axis=0) - null_ll.sum(axis=0)) / (total_spikes * np.log(2))
    return bps


def compute_r2(y_true, y_pred):
    """Per-neuron R²."""
    ss_res = ((y_true - y_pred) ** 2).sum(axis=0)
    ss_tot = ((y_true - y_true.mean(axis=0)) ** 2).sum(axis=0)
    return 1 - ss_res / np.clip(ss_tot, 1e-10, None)


# ═══════════════════════════════════════════════════════════════════════════
# TCN training for one session
# ═══════════════════════════════════════════════════════════════════════════

def fit_session_tcn(X, y, n_folds=5, smooth_sigma=DEFAULT_SMOOTH_SIGMA,
                    min_fr=0.5, bin_size=DEFAULT_BIN_SIZE,
                    lr=1e-3, wd=1e-4, epochs=100, n_latents=256,
                    n_filt=10, kernel_size=201, smoothing_penalty=0.5):
    """
    Fit KeypointsNetwork encoding model with cross-validation.

    Parameters
    ----------
    X : (n_trials, n_bins, n_features)
    y : (n_trials, n_bins, n_neurons) — raw spike counts
    """
    n_trials, n_bins, n_feat = X.shape
    _, _, n_neurons_orig = y.shape
    trial_len = TRIAL_WINDOW[1] - TRIAL_WINDOW[0]

    # Smooth spikes for training targets
    y_smooth = gaussian_filter1d(y.astype(np.float64), smooth_sigma, axis=1)

    # Filter neurons by minimum firing rate
    mean_fr = y.sum(axis=(0, 1)) / (n_trials * trial_len)
    good_neurons = mean_fr >= min_fr
    y_smooth = y_smooth[:, :, good_neurons]
    y_raw = y[:, :, good_neurons]
    n_neurons = y_smooth.shape[2]
    if n_neurons < 10:
        return None

    # Normalize X
    X_flat = X.reshape(-1, n_feat)
    X_mean, X_std = X_flat.mean(axis=0), np.clip(X_flat.std(axis=0), 1e-8, None)
    X_norm = (X - X_mean) / X_std

    # Normalize y_smooth for training
    y_flat = y_smooth.reshape(-1, n_neurons)
    y_mean, y_std = y_flat.mean(axis=0), np.clip(y_flat.std(axis=0), 1e-8, None)
    y_norm = (y_smooth - y_mean) / y_std

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_r2s, fold_bps = [], []
    fold_feat_importance = {fi: [] for fi in range(n_feat)}

    for fold_i, (train_idx, test_idx) in enumerate(kf.split(np.arange(n_trials))):
        X_tr = torch.tensor(X_norm[train_idx], dtype=torch.float32).to(DEVICE)
        y_tr = torch.tensor(y_norm[train_idx], dtype=torch.float32).to(DEVICE)
        X_te = torch.tensor(X_norm[test_idx], dtype=torch.float32).to(DEVICE)
        y_te_raw = y_raw[test_idx]  # raw spike counts for BPS

        model = KeypointsNetwork(
            n_in=n_feat, n_out=n_neurons,
            n_filt=n_filt, kernel_size=min(kernel_size, n_bins),
            n_latents=n_latents,
        ).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        # LR annealing at epoch 50
        anneal_epoch = epochs // 2

        best_loss = np.inf
        best_pred = None
        patience_count = 0

        for epoch in range(epochs):
            if epoch == anneal_epoch:
                for pg in optimizer.param_groups:
                    pg["lr"] /= 10.0

            model.train()
            optimizer.zero_grad()
            y_pred, _ = model(X_tr)
            y_pred = y_pred[:, :y_tr.shape[1], :]
            loss = ((y_pred - y_tr) ** 2).mean()
            # Smoothing penalty on wavelet filters
            loss += smoothing_penalty * (
                torch.diff(model.core.features[1].weight) ** 2
            ).sum()
            loss.backward()
            optimizer.step()

            # Evaluate on test fold
            with torch.no_grad():
                model.eval()
                te_pred, _ = model(X_te)
                te_pred = te_pred[:, :y_tr.shape[1], :]
                te_loss = ((te_pred - torch.tensor(y_norm[test_idx], dtype=torch.float32).to(DEVICE)) ** 2).mean().item()

            if te_loss < best_loss:
                best_loss = te_loss
                # Denormalize predictions for metric computation
                best_pred = te_pred.cpu().numpy() * y_std + y_mean
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= 15:
                    break

        best_pred = np.clip(best_pred, 1e-3, None)
        best_pred = np.nan_to_num(best_pred, nan=1e-3)

        pred_flat = best_pred.reshape(-1, n_neurons)
        raw_flat = y_te_raw.reshape(-1, n_neurons)

        fold_r2 = np.nanmean(compute_r2(raw_flat, pred_flat))
        fold_r2s.append(fold_r2)

        bps_arr = compute_bps(
            y_te_raw.reshape(-1, n_neurons),
            best_pred.reshape(-1, n_neurons),
        )
        fold_bps.append(np.nanmean(bps_arr))

        # Zero-out feature importance: set each feature to 0 (=mean after norm)
        with torch.no_grad():
            model.eval()
            for fi in range(n_feat):
                X_te_abl = X_te.clone()
                X_te_abl[:, :, fi] = 0.0
                abl_pred, _ = model(X_te_abl)
                abl_pred = abl_pred[:, :n_bins, :]
                abl_pred_np = abl_pred.cpu().numpy() * y_std + y_mean
                abl_pred_np = np.clip(abl_pred_np, 1e-3, None)
                abl_r2 = np.nanmean(compute_r2(
                    raw_flat, abl_pred_np.reshape(-1, n_neurons)))
                fold_feat_importance[fi].append(fold_r2 - abl_r2)

    feat_importance = np.array([np.mean(v) for v in fold_feat_importance.values()])

    return {
        "best_r2": np.mean(fold_r2s),
        "best_bps": np.nanmean(fold_bps),
        "feat_importance": feat_importance,
        "n_neurons": n_neurons,
        "n_neurons_orig": n_neurons_orig,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Run across all sessions
# ═══════════════════════════════════════════════════════════════════════════

def run_all_sessions(bin_size, min_label, smooth_sigma, align_event,
                     lr, wd, epochs, n_latents, n_filt, kernel_size):
    """Fit TCN across all chronic sessions."""
    all_results = []

    for date_dir in sorted(SUBJECT_DIR.iterdir()):
        if not date_dir.is_dir():
            continue
        try:
            session_date = datetime.strptime(date_dir.name, "%Y-%m-%d")
        except ValueError:
            continue

        for session_dir in sorted(date_dir.iterdir()):
            alf_dir = session_dir / "alf"
            if not alf_dir.exists():
                continue

            session_id = f"{date_dir.name}/{session_dir.name}"
            if (date_dir.name, session_dir.name) in _BAD_SESSIONS:
                print(f"  SKIPPED (bad session): {session_id}")
                continue
            print(f"\n{'='*60}")
            print(f"Session: {session_id}")
            print(f"{'='*60}")

            X, y, feat_names, n_per_probe = load_session_data(
                alf_dir, bin_size, TRIAL_WINDOW, min_label, align_event=align_event
            )
            if X is None:
                print(f"  SKIPPED (missing data)")
                continue

            n_trials, n_bins, n_feat = X.shape
            n_neurons = y.shape[2]
            print(f"  X: ({n_trials}, {n_bins}, {n_feat}), "
                  f"y: ({n_trials}, {n_bins}, {n_neurons})")
            print(f"  Features ({n_feat}): {feat_names}")

            if n_neurons < 10:
                print(f"  SKIPPED (too few neurons: {n_neurons})")
                continue

            result = fit_session_tcn(
                X, y, smooth_sigma=smooth_sigma, bin_size=bin_size,
                lr=lr, wd=wd, epochs=epochs, n_latents=n_latents,
                n_filt=n_filt, kernel_size=kernel_size,
            )
            if result is None:
                print(f"  SKIPPED (too few active neurons)")
                continue

            result["date"] = date_dir.name
            result["session"] = session_dir.name
            result["session_date"] = session_date
            result["n_trials"] = n_trials
            result["n_features"] = n_feat
            result["feature_names"] = feat_names
            result["n_per_probe"] = n_per_probe

            print(f"  R²: {result['best_r2']:.4f}, BPS: {result['best_bps']:.4f}",
                  flush=True)
            fi = result.get("feat_importance")
            if fi is not None and len(feat_names) == len(fi):
                top3_idx = np.argsort(fi)[::-1][:3]
                top3 = ", ".join(f"{feat_names[i]}={fi[i]:.4f}" for i in top3_idx)
                print(f"  Top features: {top3}", flush=True)

            all_results.append(result)
            _save_checkpoint(all_results)

    return all_results


# ═══════════════════════════════════════════════════════════════════════════
# Checkpoint I/O
# ═══════════════════════════════════════════════════════════════════════════

def _make_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_serializable(v) for v in obj]
    return obj


def _save_checkpoint(all_results):
    ckpt_path = OUTPUT_DIR / "tcn_checkpoint.json"
    with open(ckpt_path, "w") as f:
        json.dump(_make_serializable(all_results), f)


def _load_checkpoint(ckpt_path=None):
    if ckpt_path is None:
        ckpt_path = OUTPUT_DIR / "tcn_checkpoint.json"
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        print(f"No checkpoint at {ckpt_path}")
        return None
    with open(ckpt_path) as f:
        data = json.load(f)
    for r in data:
        if "session_date" in r and isinstance(r["session_date"], str):
            r["session_date"] = datetime.fromisoformat(r["session_date"])
    print(f"Loaded {len(data)} sessions from {ckpt_path}")
    return data


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

FEATURE_GROUPS = {
    "Wheel":        ["wheel_velocity"],
    "Motion Energy": ["motion_energy_left", "motion_energy_right"],
    "Paw Speed":    ["paw_speed_l_l", "paw_speed_r_l", "paw_speed_l_r", "paw_speed_r_r"],
    "Nose Speed":   ["nose_speed_l", "nose_speed_r"],
    "Paw States":   ["paw_r_still", "paw_r_move", "paw_r_wheel_turn", "paw_r_groom",
                      "paw_l_still", "paw_l_move", "paw_l_wheel_turn", "paw_l_groom"],
    "Task":         ["choice", "signed_contrast", "feedback", "block_prob"],
}


def _get_feature_importance_matrix(all_results):
    """Build (n_sessions, n_features) matrix from results."""
    common_names = all_results[0].get("feature_names", [])
    n_feat = len(common_names)
    mat = np.full((len(all_results), n_feat), np.nan)
    for i, r in enumerate(all_results):
        fi = np.asarray(r.get("feat_importance", []))
        names = r.get("feature_names", [])
        if len(fi) == len(names) == n_feat and names == common_names:
            mat[i] = fi
        elif len(fi) == len(names):
            for j, n in enumerate(names):
                if n in common_names:
                    mat[i, common_names.index(n)] = fi[j]
    return mat, common_names


def plot_results(all_results):
    all_results = filter_bad_sessions(all_results)
    dates = [r["date"] for r in all_results]
    x = list(range(len(dates)))

    _plot_encoding_quality(all_results, dates, x)
    _plot_feature_importance(all_results, dates, x)
    _plot_feature_group_importance(all_results, dates, x)
    _plot_feature_correlation(all_results)


def _plot_encoding_quality(all_results, dates, x):
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

    r2s = [r["best_r2"] for r in all_results]
    axes[0].plot(x, r2s, "o-", color="#1565C0", linewidth=2, markersize=5)
    axes[0].set_ylabel("R² (cross-validated)", fontsize=11)
    axes[0].set_title("TCN Encoding Quality Over Sessions (Mouse MM008)",
                      fontsize=14, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    bps_vals = [r.get("best_bps", np.nan) for r in all_results]
    axes[1].plot(x, bps_vals, "o-", color="#756bb1", linewidth=2, markersize=5)
    axes[1].set_ylabel("BPS (cross-validated)", fontsize=11)
    axes[1].set_title("Bits Per Spike Over Sessions", fontsize=14, fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    n_neurons = [r["n_neurons"] for r in all_results]
    axes[2].bar(x, n_neurons, color="#43A047", alpha=0.7, edgecolor="white")
    axes[2].set_ylabel("# neurons", fontsize=11)
    axes[2].set_title("Number of Neurons Per Session", fontsize=14, fontweight="bold")
    axes[2].grid(True, alpha=0.3, axis="y")

    axes[2].set_xticks(x)
    axes[2].set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    axes[2].set_xlabel("Session date", fontsize=11)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "tcn_encoding_quality.png", dpi=150, bbox_inches="tight")
    print(f"Saved: tcn_encoding_quality.png")
    plt.close()


def _plot_feature_importance(all_results, dates, x):
    mat, feat_names = _get_feature_importance_matrix(all_results)
    if np.all(np.isnan(mat)):
        print("No feature importance data — skipping plot")
        return

    # Relative importance per session (sum to 1), like RRR
    mat_rel = np.nan_to_num(mat, nan=0.0)
    row_sum = mat_rel.sum(axis=1, keepdims=True)
    row_sum = np.where(row_sum == 0, 1, row_sum)
    importance_matrix = (mat_rel / row_sum).T  # (n_feat, n_sessions)

    fig, ax = plt.subplots(figsize=(16, 6))
    bottom = np.zeros(len(all_results))
    colors = plt.cm.Set2(np.linspace(0, 1, len(feat_names)))
    for i, fname in enumerate(feat_names):
        ax.bar(x, importance_matrix[i], bottom=bottom, color=colors[i],
               label=fname, edgecolor="white", linewidth=0.3)
        bottom += importance_matrix[i]

    ax.set_xticks(x)
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)
    ax.set_ylabel("Relative feature importance", fontsize=11)
    ax.set_title("Feature Importance Over Sessions (from TCN zero-out)",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "tcn_feature_importance.png", dpi=150, bbox_inches="tight")
    print(f"Saved: tcn_feature_importance.png")
    plt.close()


def _plot_feature_group_importance(all_results, dates, x):
    mat, feat_names = _get_feature_importance_matrix(all_results)
    if np.all(np.isnan(mat)):
        return

    n_sessions = len(all_results)
    groups_present = {}
    for gname, members in FEATURE_GROUPS.items():
        idxs = [feat_names.index(m) for m in members if m in feat_names]
        if idxs:
            groups_present[gname] = np.nansum(mat[:, idxs], axis=1)

    if not groups_present:
        return

    fig, axes = plt.subplots(2, 1, figsize=(16, 12), sharex=True)
    cmap = plt.cm.get_cmap("tab10", len(groups_present))

    # Stacked area chart
    ax = axes[0]
    ys = np.array(list(groups_present.values()))
    ys = np.clip(ys, 0, None)
    ax.stackplot(x, ys, labels=list(groups_present.keys()),
                 colors=[cmap(i) for i in range(len(groups_present))], alpha=0.8)
    ax.legend(loc="upper left", fontsize=9, ncol=3)
    ax.set_ylabel("Sum ΔR²", fontsize=11)
    ax.set_title("TCN Feature Group Importance Over Learning",
                 fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    # Normalized (proportion) stacked area
    ax = axes[1]
    totals = ys.sum(axis=0)
    totals = np.where(totals == 0, 1, totals)
    ys_norm = ys / totals
    ax.stackplot(x, ys_norm, labels=list(groups_present.keys()),
                 colors=[cmap(i) for i in range(len(groups_present))], alpha=0.8)
    ax.legend(loc="upper left", fontsize=9, ncol=3)
    ax.set_ylabel("Proportion of total ΔR²", fontsize=11)
    ax.set_title("Feature Group Proportion Over Learning",
                 fontsize=14, fontweight="bold")

    ax.set_xticks(x[::2])
    ax.set_xticklabels([dates[i] for i in x[::2]], rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "tcn_feature_group_importance.png",
                dpi=150, bbox_inches="tight")
    print(f"Saved: tcn_feature_group_importance.png")
    plt.close()


def _plot_feature_correlation(all_results):
    mat, feat_names = _get_feature_importance_matrix(all_results)
    valid = ~np.any(np.isnan(mat), axis=1)
    mat = mat[valid]
    if mat.shape[0] < 5:
        print("Too few sessions with full features for correlation — skipping")
        return

    corr = np.corrcoef(mat.T)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(feat_names)))
    ax.set_xticklabels(feat_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(feat_names)))
    ax.set_yticklabels(feat_names, fontsize=8)
    ax.set_title("Feature Importance Correlation Across Sessions (TCN)",
                 fontsize=14, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Pearson r")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "tcn_feature_correlation.png", dpi=150, bbox_inches="tight")
    print(f"Saved: tcn_feature_correlation.png")
    plt.close()


def save_summary(all_results):
    records = []
    for r in all_results:
        rec = {
            "date": r["date"],
            "session": r["session"],
            "n_trials": r["n_trials"],
            "n_neurons": r["n_neurons"],
            "n_features": r["n_features"],
            "best_r2": r["best_r2"],
            "best_bps": r.get("best_bps", np.nan),
        }
        fi = np.asarray(r.get("feat_importance", []))
        names = r.get("feature_names", [])
        for j, n in enumerate(names):
            if j < len(fi):
                rec[f"fi_{n}"] = fi[j]
        records.append(rec)
    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_DIR / "tcn_session_summary.csv", index=False)
    print(f"Saved: tcn_session_summary.csv")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fit TCN (KeypointsNetwork) encoding across chronic sessions"
    )
    parser.add_argument("--bin_size", type=float, default=DEFAULT_BIN_SIZE)
    parser.add_argument("--min_label", type=float, default=DEFAULT_MIN_LABEL)
    parser.add_argument("--smooth_sigma", type=float, default=DEFAULT_SMOOTH_SIGMA)
    parser.add_argument("--align", type=str, default=DEFAULT_ALIGN)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--n_latents", type=int, default=256)
    parser.add_argument("--n_filt", type=int, default=10)
    parser.add_argument("--kernel_size", type=int, default=201)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--plot_only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    LOG_DIR = DATA_ROOT / "logs"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"tcn_chronic_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger()

    log.info("=" * 60)
    log.info("TCN (KeypointsNetwork) Encoding — Chronic Recording Analysis")
    log.info("=" * 60)
    log.info(f"  Device: {DEVICE}")
    log.info(f"  Align: {args.align}, Window: {TRIAL_WINDOW}")
    log.info(f"  Bin: {args.bin_size}s, Smooth: {args.smooth_sigma}")
    log.info(f"  LR: {args.lr}, WD: {args.wd}, Epochs: {args.epochs}")
    log.info(f"  Latents: {args.n_latents}, Filters: {args.n_filt}, "
             f"Kernel: {args.kernel_size}")
    log.info(f"  Output: {OUTPUT_DIR}")

    if args.plot_only:
        all_results = _load_checkpoint(args.checkpoint)
        if all_results is None:
            sys.exit(1)
    else:
        all_results = run_all_sessions(
            args.bin_size, args.min_label, args.smooth_sigma, args.align,
            args.lr, args.wd, args.epochs, args.n_latents,
            args.n_filt, args.kernel_size,
        )

    log.info(f"\nCompleted {len(all_results)} sessions")
    save_summary(all_results)
    plot_results(all_results)
    log.info(f"All outputs saved to: {OUTPUT_DIR}")
    log.info("Done!")
