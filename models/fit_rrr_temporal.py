"""
Fit Temporal RRR encoding models following Shuqi's approach across chronic sessions.

Key differences from fit_rrr_chronic.py (v3):
  1. Spike counts → firing rates (Hz) → Gaussian smooth → z-score per (neuron, time bin)
  2. Features z-scored per (feature, time bin) across trials
  3. Per-time-bin OLS regression + temporal SVD truncation (shared temporal bases)
  4. R² computed on z-scored data (measures trial-to-trial variability prediction)

Reference: Shuqi's RRR uses β^v_n = U^v_n · V where V ∈ R^{d×T} are shared
low-rank temporal bases, d = temporal rank.

Usage:
    python fit_rrr_temporal.py [--ranks 1,2,3,5,7,10] [--bin_size 0.05]
    python fit_rrr_temporal.py --plot_only
"""

import argparse
import json
import logging
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings("ignore")

from fit_rrr_chronic import (
    DATA_ROOT, SUBJECT_DIR, DEFAULT_BIN_SIZE, DEFAULT_SMOOTH_SIGMA,
    DEFAULT_MIN_LABEL, DEFAULT_ALIGN, TRIAL_WINDOW,
    load_session_data, _make_serializable, poisson_log_likelihood,
    filter_bad_sessions, _BAD_SESSIONS,
)

OUTPUT_DIR = DATA_ROOT / "results" / "rrr_temporal_v1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# Preprocessing (Shuqi's pipeline)
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_neural(y, smooth_sigma, bin_size, min_fr=0.5):
    """
    Smooth → firing rate (Hz) → z-score per (neuron, time bin) across trials.

    Returns z-scored firing rates and neuron filter mask.
    The z-scoring removes the PSTH so the model predicts trial-to-trial variability.
    """
    n_trials = y.shape[0]
    trial_len = TRIAL_WINDOW[1] - TRIAL_WINDOW[0]

    y_smooth = gaussian_filter1d(y.astype(np.float64), smooth_sigma, axis=1)
    y_smooth /= bin_size

    mean_fr = y.sum(axis=(0, 1)) / (n_trials * trial_len)
    good_neurons = mean_fr >= min_fr
    y_smooth = y_smooth[:, :, good_neurons]

    y_mean = y_smooth.mean(axis=0)   # (T, N)
    y_std = np.clip(y_smooth.std(axis=0), 1e-8, None)
    y_z = (y_smooth - y_mean[None]) / y_std[None]

    return y_z, good_neurons, y_mean, y_std


def preprocess_features(X):
    """Z-score features per (feature, time bin) across trials."""
    X_mean = X.mean(axis=0)   # (T, V)
    X_std = np.clip(X.std(axis=0), 1e-8, None)
    X_z = (X - X_mean[None]) / X_std[None]
    return X_z, X_mean, X_std


# ═══════════════════════════════════════════════════════════════════════════
# Temporal RRR core
# ═══════════════════════════════════════════════════════════════════════════

def fit_rrr_temporal(X, y, rank, l2=1.0):
    """
    Per-time-bin OLS + temporal SVD truncation (batch-vectorized).

    At each time bin t, solve W_t = (X_t'X_t + λI)^{-1} X_t'y_t independently.
    Then stack W across time, apply SVD, and truncate to rank d shared
    temporal basis vectors.

    Parameters
    ----------
    X : (K, T, V) — z-scored features
    y : (K, T, N) — z-scored firing rates
    rank : int — temporal rank
    l2 : float — ridge penalty

    Returns
    -------
    W_reduced : (V+1, N, T) — low-rank weight tensor (with intercept)
    temporal_bases : (d, T) — shared temporal basis vectors
    temporal_sv : array — temporal singular values
    """
    K, T, V = X.shape
    N = y.shape[2]
    V1 = V + 1

    X_aug = np.concatenate([X, np.ones((K, T, 1))], axis=2)  # (K, T, V+1)

    # Batch all T time-bin OLS solves into single numpy calls
    XtX = np.einsum('kti,ktj->tij', X_aug, X_aug)  # (T, V+1, V+1)
    XtX += l2 * np.eye(V1)[None, :, :]
    Xty = np.einsum('kti,ktn->tin', X_aug, y)       # (T, V+1, N)
    W_per_t = np.linalg.solve(XtX, Xty)             # (T, V+1, N) — batch solve
    W_per_t = W_per_t.transpose(1, 2, 0)            # (V+1, N, T)

    W_flat = W_per_t.reshape(-1, T)
    U_full, S_full, Zt = np.linalg.svd(W_flat, full_matrices=False)

    d = min(rank, len(S_full))
    W_reduced = (U_full[:, :d] @ np.diag(S_full[:d]) @ Zt[:d, :]).reshape(V1, N, T)

    return W_reduced, Zt[:d, :], S_full


def predict_temporal(X, W):
    """Predict y = X_aug @ W using temporal weight tensor via einsum."""
    K, T, _ = X.shape
    X_aug = np.concatenate([X, np.ones((K, T, 1))], axis=2)
    return np.einsum('ktv,vnt->ktn', X_aug, W)


def compute_r2_3d(y_true, y_pred):
    """Per-neuron R² from 3D arrays (K, T, N), flattening K×T."""
    y_f = y_true.reshape(-1, y_true.shape[2])
    p_f = y_pred.reshape(-1, y_pred.shape[2])
    ss_res = ((y_f - p_f) ** 2).sum(axis=0)
    ss_tot = ((y_f - y_f.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    return 1 - ss_res / np.clip(ss_tot, 1e-10, None)


def compute_bps(y_true, y_pred, eps=1e-8):
    """
    Bits per spike (Pei et al. NeurIPS 2021).
    y_true: (n_obs, n_neurons) raw spike counts
    y_pred: (n_obs, n_neurons) predicted Poisson rates (expected spike counts)
    Returns per-neuron BPS array.
    """
    mean_rates = np.clip(y_true.mean(axis=0, keepdims=True), eps, None)
    model_ll = poisson_log_likelihood(y_pred, y_true, eps)
    null_ll = poisson_log_likelihood(mean_rates, y_true, eps)
    total_spikes = np.clip(y_true.sum(axis=0), 1.0, None)
    return (model_ll.sum(axis=0) - null_ll.sum(axis=0)) / (total_spikes * np.log(2))


# ═══════════════════════════════════════════════════════════════════════════
# Session fitting with cross-validation
# ═══════════════════════════════════════════════════════════════════════════

def _cv_sweep(X_z, y_z, ranks, l2_values, n_folds=5,
              y_raw=None, y_mean=None, y_std=None, bin_size=DEFAULT_BIN_SIZE):
    """
    Run CV sweep over ranks and L2 on pre-processed data.

    If y_raw/y_mean/y_std are provided, also computes BPS by inverting the
    z-score transform: pred_z → pred_FR (Hz) → expected counts → Poisson BPS.
    Hyperparameter selection is always driven by z-scored R².
    """
    n_trials = X_z.shape[0]
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    do_bps = (y_raw is not None and y_mean is not None and y_std is not None)
    N = y_z.shape[2]

    results_by_rank = {}
    best_score = -np.inf
    best_rank = ranks[0]
    best_l2 = l2_values[0]
    best_bps = np.nan

    for rank in ranks:
        rank_best_r2 = -np.inf
        rank_best_l2 = l2_values[0]
        rank_best_std = 0
        rank_best_bps = np.nan

        for l2 in l2_values:
            fold_r2s = []
            fold_bps_list = []
            for train_idx, test_idx in kf.split(np.arange(n_trials)):
                W_red, _, _ = fit_rrr_temporal(
                    X_z[train_idx], y_z[train_idx], rank, l2=l2,
                )
                y_pred = predict_temporal(X_z[test_idx], W_red)
                r2 = compute_r2_3d(y_z[test_idx], y_pred)
                fold_r2s.append(np.nanmean(r2))

                if do_bps:
                    # Invert z-score: pred_z → smoothed FR (Hz) → expected counts
                    pred_fr = y_pred * y_std[None] + y_mean[None]
                    pred_rate = np.clip(pred_fr * bin_size, 1e-3, None)
                    bps_arr = compute_bps(
                        y_raw[test_idx].reshape(-1, N),
                        pred_rate.reshape(-1, N),
                    )
                    fold_bps_list.append(np.nanmean(bps_arr))

            mean_r2 = np.mean(fold_r2s)
            mean_bps = np.nanmean(fold_bps_list) if fold_bps_list else np.nan
            if mean_r2 > rank_best_r2:
                rank_best_r2 = mean_r2
                rank_best_l2 = l2
                rank_best_std = np.std(fold_r2s)
                rank_best_bps = mean_bps

        results_by_rank[rank] = {
            "r2_mean": rank_best_r2,
            "r2_std": rank_best_std,
            "best_l2": rank_best_l2,
            "best_bps": rank_best_bps,
        }
        if rank_best_r2 > best_score:
            best_score = rank_best_r2
            best_rank = rank
            best_l2 = rank_best_l2
            best_bps = rank_best_bps

    return results_by_rank, best_rank, best_l2, best_score, best_bps


def fit_session(X, y, ranks, n_folds=5, l2_values=(0.1, 1.0, 10.0, 100.0),
                smooth_sigma=2, min_fr=0.5, bin_size=DEFAULT_BIN_SIZE,
                y_z_precomputed=None):
    """
    Fit temporal RRR with CV over ranks and L2 for one session.

    Z-scoring is applied on ALL trials before CV splitting (following Shuqi).
    Pass y_z_precomputed to skip redundant neural preprocessing (for ablation).
    """
    n_trials, n_bins, n_feat = X.shape
    n_neurons_orig = y.shape[2]

    if y_z_precomputed is not None:
        y_z = y_z_precomputed
        # Still need y_mean/y_std for BPS inversion — recompute from scratch
        _, good_neurons_tmp, y_mean, y_std = preprocess_neural(y, smooth_sigma, bin_size, min_fr)
        y_raw = y[:, :, good_neurons_tmp]
    else:
        y_z, good_neurons_tmp, y_mean, y_std = preprocess_neural(y, smooth_sigma, bin_size, min_fr)
        y_raw = y[:, :, good_neurons_tmp]
    n_neurons = y_z.shape[2]
    if n_neurons < 10:
        return None

    X_z, _, _ = preprocess_features(X)

    results_by_rank, best_rank, best_l2, best_score, best_bps = _cv_sweep(
        X_z, y_z, ranks, l2_values, n_folds,
        y_raw=y_raw, y_mean=y_mean, y_std=y_std, bin_size=bin_size,
    )

    # Final model on all data
    W_full, temporal_bases, temporal_sv = fit_rrr_temporal(
        X_z, y_z, best_rank, l2=best_l2,
    )
    y_pred_all = predict_temporal(X_z, W_full)
    r2_per_neuron = compute_r2_3d(y_z, y_pred_all)

    feat_weight_energy = (W_full[:-1, :, :] ** 2).sum(axis=(1, 2))

    return {
        "results_by_rank": results_by_rank,
        "best_rank": best_rank,
        "best_l2": best_l2,
        "best_r2": best_score,
        "best_bps": best_bps,
        "r2_per_neuron": r2_per_neuron,
        "temporal_bases": temporal_bases,
        "temporal_sv": temporal_sv,
        "feat_weight_energy": feat_weight_energy,
        "n_neurons": n_neurons,
        "n_neurons_orig": n_neurons_orig,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Run across all sessions
# ═══════════════════════════════════════════════════════════════════════════

def run_all_sessions(ranks, bin_size, min_label, smooth_sigma,
                     l2_values=(0.1, 1.0, 10.0, 100.0), align_event=DEFAULT_ALIGN,
                     drop_features=None):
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
                print(f"  SKIPPED (bad session): {session_id}", flush=True)
                continue

            t0_sess = time.time()
            print(f"\n{'='*60}", flush=True)
            print(f"Session: {session_id}", flush=True)
            print(f"{'='*60}", flush=True)

            X, y, feat_names, n_per_probe = load_session_data(
                alf_dir, bin_size, TRIAL_WINDOW, min_label, align_event=align_event,
                drop_features=drop_features,
            )
            if X is None:
                print("  SKIPPED (missing data)", flush=True)
                continue

            n_trials, n_bins, n_feat = X.shape
            n_neurons = y.shape[2]
            print(f"  X: ({n_trials}, {n_bins}, {n_feat})  "
                  f"y: ({n_trials}, {n_bins}, {n_neurons})", flush=True)
            print(f"  Temporal RRR: per-bin OLS W_t ∈ R^({n_feat+1}×{n_neurons}) "
                  f"× {n_bins} bins, then temporal SVD", flush=True)
            print(f"  Features ({n_feat}): {feat_names}", flush=True)

            if n_neurons < 10:
                print(f"  SKIPPED (too few neurons: {n_neurons})", flush=True)
                continue

            valid_ranks = [r for r in ranks if r <= n_bins]
            if not valid_ranks:
                valid_ranks = [min(ranks)]

            # Preprocess y once — reuse for main fit and all ablation runs
            y_z, good_neurons, _, _ = preprocess_neural(
                y, smooth_sigma, bin_size, min_fr=0.5,
            )
            if y_z.shape[2] < 10:
                print("  SKIPPED (too few active neurons after filtering)", flush=True)
                continue

            result = fit_session(X, y, valid_ranks, smooth_sigma=smooth_sigma,
                                 l2_values=l2_values, bin_size=bin_size,
                                 y_z_precomputed=y_z)
            if result is None:
                print("  SKIPPED (fitting failed)", flush=True)
                continue

            # Feature ablation (reuse y_z to skip redundant preprocessing)
            ablation = {}
            for fi, fname in enumerate(feat_names):
                keep = [j for j in range(n_feat) if j != fi]
                X_abl = X[:, :, keep]
                ab_res = fit_session(X_abl, y, valid_ranks, smooth_sigma=smooth_sigma,
                                     bin_size=bin_size, y_z_precomputed=y_z)
                if ab_res is not None:
                    ablation[fname] = {
                        "r2_without": ab_res["best_r2"],
                        "r2_drop": result["best_r2"] - ab_res["best_r2"],
                    }
            result["ablation"] = ablation

            result["date"] = date_dir.name
            result["session"] = session_dir.name
            result["session_date"] = session_date
            result["n_trials"] = n_trials
            result["n_features"] = n_feat
            result["feature_names"] = feat_names
            result["n_per_probe"] = n_per_probe

            elapsed = time.time() - t0_sess
            bps_str = f"{result['best_bps']:.4f}" if not np.isnan(result['best_bps']) else "n/a"
            print(f"  Best rank: {result['best_rank']} (L2={result['best_l2']}), "
                  f"R²(z-scored): {result['best_r2']:.4f}, BPS: {bps_str}", flush=True)
            print(f"  Temporal SVs: {result['temporal_sv'][:5].round(3)}", flush=True)
            if ablation:
                top = sorted(ablation.items(), key=lambda x: -x[1]["r2_drop"])
                print(f"  Ablation (R² drop): " +
                      ", ".join(f"{k}={v['r2_drop']:+.4f}" for k, v in top[:5]),
                      flush=True)
            print(f"  Session time: {elapsed:.1f}s", flush=True)

            all_results.append(result)
            _save_checkpoint(all_results)

    return all_results


# ═══════════════════════════════════════════════════════════════════════════
# Checkpoint I/O
# ═══════════════════════════════════════════════════════════════════════════

def _save_checkpoint(all_results):
    ckpt_path = OUTPUT_DIR / "rrr_checkpoint.json"
    save_data = []
    for r in all_results:
        entry = {k: v for k, v in r.items()
                 if k not in ("W_temporal",)}
        save_data.append(entry)
    with open(ckpt_path, "w") as f:
        json.dump(_make_serializable(save_data), f)


def _load_checkpoint(ckpt_path=None):
    if ckpt_path is None:
        ckpt_path = OUTPUT_DIR / "rrr_checkpoint.json"
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        print(f"No checkpoint at {ckpt_path}")
        return None
    with open(ckpt_path) as f:
        data = json.load(f)
    for r in data:
        for key in ("temporal_bases", "temporal_sv", "feat_weight_energy", "r2_per_neuron"):
            if key in r and isinstance(r[key], list):
                r[key] = np.array(r[key])
        if "session_date" in r and isinstance(r["session_date"], str):
            r["session_date"] = datetime.fromisoformat(r["session_date"])
        if "results_by_rank" in r:
            r["results_by_rank"] = {int(k): v for k, v in r["results_by_rank"].items()}
    print(f"Loaded {len(data)} sessions from {ckpt_path}")
    return data


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

def plot_results(all_results, ranks, bin_size):
    all_results = filter_bad_sessions(all_results)
    dates = [r["date"] for r in all_results]
    x = range(len(dates))
    n_bins = int(round((TRIAL_WINDOW[1] - TRIAL_WINDOW[0]) / bin_size))
    t_axis = np.linspace(TRIAL_WINDOW[0] + bin_size / 2,
                         TRIAL_WINDOW[1] - bin_size / 2, n_bins)

    # ── Plot 1: Encoding quality ────────────────────────────────────────
    fig, axes = plt.subplots(4, 1, figsize=(16, 16), sharex=True)

    ax = axes[0]
    r2s = [r["best_r2"] for r in all_results]
    ax.plot(x, r2s, "o-", color="#1565C0", linewidth=2, markersize=5)
    ax.set_ylabel("R² (z-scored, CV)", fontsize=11)
    ax.set_title("Temporal RRR — Encoding Quality Over Sessions (Mouse MM008)",
                 fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    bps_vals = [r.get("best_bps", np.nan) for r in all_results]
    ax.plot(x, bps_vals, "o-", color="#756bb1", linewidth=2, markersize=5)
    ax.set_ylabel("BPS (CV, via z-score inversion)", fontsize=11)
    ax.set_title("Bits Per Spike Over Sessions", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    best_ranks = [r["best_rank"] for r in all_results]
    ax.plot(x, best_ranks, "s-", color="#E65100", linewidth=2, markersize=6)
    ax.set_ylabel("Best temporal rank", fontsize=11)
    ax.set_title("Optimal Temporal Rank Over Sessions", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    ax = axes[3]
    n_neurons_list = [r["n_neurons"] for r in all_results]
    ax.bar(x, n_neurons_list, color="#43A047", alpha=0.7, edgecolor="white")
    ax.set_ylabel("# neurons", fontsize=11)
    ax.set_title("Number of Neurons Per Session", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")

    ax.set_xticks(list(x))
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "encoding_quality_over_sessions.png", dpi=150, bbox_inches="tight")
    print("Saved: encoding_quality_over_sessions.png")
    plt.close()

    # ── Plot 2: Rank sweep heatmap ──────────────────────────────────────
    valid_ranks = sorted(set(r for res in all_results for r in res["results_by_rank"]))
    r2_matrix = np.full((len(valid_ranks), len(all_results)), np.nan)
    for j, res in enumerate(all_results):
        for i, rank in enumerate(valid_ranks):
            if rank in res["results_by_rank"]:
                r2_matrix[i, j] = res["results_by_rank"][rank]["r2_mean"]

    fig, ax = plt.subplots(figsize=(16, 6))
    masked = np.ma.masked_invalid(r2_matrix)
    cmap = plt.colormaps["viridis"].copy()
    cmap.set_bad(color="#e0e0e0")
    im = ax.imshow(masked, aspect="auto", cmap=cmap, interpolation="nearest", origin="lower")
    ax.set_yticks(range(len(valid_ranks)))
    ax.set_yticklabels(valid_ranks)
    ax.set_xticks(range(len(dates)))
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Temporal rank", fontsize=11)
    ax.set_xlabel("Session date", fontsize=11)
    ax.set_title("R² (z-scored) by Temporal Rank × Session", fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8, label="R² (CV)")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "rank_sweep_heatmap.png", dpi=150, bbox_inches="tight")
    print("Saved: rank_sweep_heatmap.png")
    plt.close()

    # ── Plot 3: Temporal singular value spectrum ────────────────────────
    fig, ax = plt.subplots(figsize=(16, 6))
    n_sv = min(10, min(len(r["temporal_sv"]) for r in all_results))
    sv_matrix = np.array([r["temporal_sv"][:n_sv] for r in all_results]).T
    sv_norm = sv_matrix / sv_matrix.sum(axis=0, keepdims=True)

    for i in range(n_sv):
        alpha = 1.0 if i < 5 else 0.4
        ax.plot(x, sv_norm[i], "o-", label=f"TSV {i+1}", alpha=alpha, markersize=4)
    ax.set_xticks(list(x))
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)
    ax.set_ylabel("Normalized temporal SV", fontsize=11)
    ax.set_title("Temporal Singular Value Spectrum Over Sessions", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, ncol=5, loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "temporal_sv_over_sessions.png", dpi=150, bbox_inches="tight")
    print("Saved: temporal_sv_over_sessions.png")
    plt.close()

    # ── Plot 4: Temporal basis vectors (shared temporal kernels) ────────
    max_bases = min(5, min(r["temporal_bases"].shape[0] for r in all_results
                           if r["temporal_bases"].shape[0] > 0))
    if max_bases > 0:
        fig, axes_tb = plt.subplots(max_bases, 1, figsize=(14, 3.5 * max_bases), sharex=True)
        if max_bases == 1:
            axes_tb = [axes_tb]

        cmap_sess = plt.cm.viridis(np.linspace(0, 1, len(all_results)))
        for k in range(max_bases):
            ax = axes_tb[k]
            for j, res in enumerate(all_results):
                tb = res["temporal_bases"]
                if tb.shape[0] <= k:
                    continue
                vec = tb[k]
                if len(vec) != len(t_axis):
                    continue
                # Sign-flip for consistency with first session
                if j > 0:
                    ref = all_results[0]["temporal_bases"]
                    if ref.shape[0] > k and np.dot(vec, ref[k]) < 0:
                        vec = -vec
                ax.plot(t_axis, vec, color=cmap_sess[j], alpha=0.6, linewidth=1)
            ax.axvline(0, color="gray", linestyle="--", alpha=0.4)
            ax.set_ylabel(f"Basis {k+1}", fontsize=10)
            ax.set_title(f"Temporal Basis Vector {k+1} Across Sessions",
                         fontsize=12, fontweight="bold")
            ax.grid(True, alpha=0.3)

        axes_tb[-1].set_xlabel(f"Time relative to {DEFAULT_ALIGN} (s)", fontsize=11)

        sm = plt.cm.ScalarMappable(cmap="viridis",
                                   norm=plt.Normalize(0, len(all_results) - 1))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes_tb, shrink=0.6, pad=0.02)
        cbar.set_label("Session index", fontsize=10)

        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "temporal_bases_over_sessions.png", dpi=150, bbox_inches="tight")
        print("Saved: temporal_bases_over_sessions.png")
        plt.close()

    # ── Plot 5: Feature importance (from weight energy) ─────────────────
    all_feat_names = all_results[0]["feature_names"]
    n_feat = len(all_feat_names)
    importance_matrix = np.zeros((n_feat, len(all_results)))
    for j, res in enumerate(all_results):
        we = res["feat_weight_energy"]
        if len(we) == n_feat:
            total = we.sum()
            importance_matrix[:, j] = we / total if total > 0 else 0

    fig, ax = plt.subplots(figsize=(16, 6))
    bottom = np.zeros(len(all_results))
    colors = plt.cm.Set2(np.linspace(0, 1, n_feat))
    for i, fname in enumerate(all_feat_names):
        ax.bar(x, importance_matrix[i], bottom=bottom, color=colors[i],
               label=fname, edgecolor="white", linewidth=0.3)
        bottom += importance_matrix[i]
    ax.set_xticks(list(x))
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)
    ax.set_ylabel("Relative feature importance", fontsize=11)
    ax.set_title("Feature Importance Over Sessions (temporal weight energy)",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=7, loc="upper right", ncol=3)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_importance_over_sessions.png", dpi=150, bbox_inches="tight")
    print("Saved: feature_importance_over_sessions.png")
    plt.close()

    # ── Plot 6: Feature ablation (R² drop) ──────────────────────────────
    ablation_matrix = np.full((n_feat, len(all_results)), np.nan)
    for j, res in enumerate(all_results):
        abl = res.get("ablation", {})
        for i, fname in enumerate(all_feat_names):
            if fname in abl:
                ablation_matrix[i, j] = abl[fname]["r2_drop"]

    fig, ax = plt.subplots(figsize=(16, 7))
    for i, fname in enumerate(all_feat_names):
        vals = ablation_matrix[i]
        valid = ~np.isnan(vals)
        if valid.any():
            ax.plot(np.array(list(x))[valid], vals[valid], "o-", color=colors[i],
                    label=fname, linewidth=2, markersize=5, alpha=0.85)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.4)
    ax.set_xticks(list(x))
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)
    ax.set_ylabel("R² drop when feature removed", fontsize=11)
    ax.set_title("Feature Ablation: Unique Contribution Per Feature (z-scored R²)",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=7, loc="best", ncol=3)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_ablation_over_sessions.png", dpi=150, bbox_inches="tight")
    print("Saved: feature_ablation_over_sessions.png")
    plt.close()

    # ── Plot 7: Grouped feature importance ──────────────────────────────
    FEATURE_GROUPS = {
        "Movement": ["wheel_velocity", "motion_energy_left", "motion_energy_right",
                      "paw_speed_l_l", "paw_speed_r_l", "paw_speed_l_r", "paw_speed_r_r",
                      "nose_speed_l", "nose_speed_r"],
        "Paw states": [f"paw_{p}_{s}" for p in ["r", "l"]
                        for s in ["still", "move", "wheel_turn", "groom"]],
        "Task variables": ["signed_contrast", "feedback", "block_prob"],
        "Decision": ["choice"],
    }
    group_colors = {"Movement": "#1f77b4", "Paw states": "#ff7f0e",
                    "Task variables": "#2ca02c", "Decision": "#d62728"}

    fig, ax = plt.subplots(figsize=(16, 7))
    x_arr = np.array(list(x))
    for grp_name, grp_feats in FEATURE_GROUPS.items():
        grp_vals = np.zeros(len(all_results))
        for fname in grp_feats:
            if fname in all_feat_names:
                fi = all_feat_names.index(fname)
                grp_vals += importance_matrix[fi]
        valid_mask = grp_vals > 0
        if valid_mask.any():
            ax.plot(x_arr[valid_mask], grp_vals[valid_mask], "o-",
                    color=group_colors.get(grp_name, "gray"),
                    label=grp_name, linewidth=2.5, markersize=5, alpha=0.85)
            if valid_mask.sum() >= 5:
                smoothed = gaussian_filter1d(grp_vals[valid_mask], sigma=3)
                ax.plot(x_arr[valid_mask], smoothed, "--",
                        color=group_colors.get(grp_name, "gray"),
                        linewidth=1.5, alpha=0.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)
    ax.set_ylabel("Summed relative importance", fontsize=11)
    ax.set_title("Feature Group Importance Over Learning (Temporal RRR)",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_group_importance_learning.png", dpi=150, bbox_inches="tight")
    print("Saved: feature_group_importance_learning.png")
    plt.close()

    # ── Plot 8: Feature correlation across sessions ─────────────────────
    corr = np.corrcoef(importance_matrix)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(n_feat))
    ax.set_xticklabels(all_feat_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n_feat))
    ax.set_yticklabels(all_feat_names, fontsize=8)
    for i in range(n_feat):
        for j in range(n_feat):
            ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center",
                    fontsize=5, color="white" if abs(corr[i, j]) > 0.5 else "black")
    ax.set_title("Feature Importance Correlation Across Sessions (Temporal RRR)",
                 fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_correlation_across_sessions.png", dpi=150, bbox_inches="tight")
    print("Saved: feature_correlation_across_sessions.png")
    plt.close()


def plot_slide_temporal_bases(all_results, bin_size):
    """Generate slide-quality temporal basis vectors: mean ± std band across sessions.

    Saves to slide_plots/0d_temporal_basis_vectors.png (up to 5 basis subplots).
    """
    all_results = filter_bad_sessions(all_results)
    if not all_results:
        print("No results to plot slide temporal bases.")
        return

    n_bins = int(round((TRIAL_WINDOW[1] - TRIAL_WINDOW[0]) / bin_size))
    t_axis = np.linspace(TRIAL_WINDOW[0] + bin_size / 2,
                         TRIAL_WINDOW[1] - bin_size / 2, n_bins)

    valid = [r for r in all_results if r["temporal_bases"].shape[0] > 0]
    if not valid:
        print("No temporal bases found in results.")
        return

    max_bases = min(5, min(r["temporal_bases"].shape[0] for r in valid))

    slide_dir = Path(__file__).parent / "slide_plots"
    slide_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, max_bases, figsize=(4 * max_bases, 4), sharey=False)
    if max_bases == 1:
        axes = [axes]

    colors = ["#1565C0", "#C62828", "#2E7D32", "#6A1B9A", "#E65100"]

    for k in range(max_bases):
        ax = axes[k]
        vecs = []
        for j, res in enumerate(valid):
            tb = res["temporal_bases"]
            if tb.shape[0] <= k or len(tb[k]) != len(t_axis):
                continue
            vec = tb[k].copy()
            # Sign-flip for consistency with first valid session
            if vecs:
                if np.dot(vec, vecs[0]) < 0:
                    vec = -vec
            vecs.append(vec)

        if not vecs:
            ax.set_visible(False)
            continue

        vecs = np.array(vecs)  # (n_sessions, n_bins)
        mu = vecs.mean(0)
        sd = vecs.std(0)

        col = colors[k % len(colors)]
        ax.fill_between(t_axis, mu - sd, mu + sd, alpha=0.25, color=col)
        ax.plot(t_axis, mu, color=col, lw=2)
        ax.axvline(0, color="gray", linestyle="--", lw=0.8, alpha=0.6)
        ax.axhline(0, color="gray", linestyle="-", lw=0.4, alpha=0.4)
        ax.set_title(f"Basis {k + 1}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Time (s)", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        if k == 0:
            ax.set_ylabel("Weight (a.u.)", fontsize=9)

    fig.suptitle(
        f"Temporal Basis Vectors — mean ± std across {len(valid)} sessions",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    out_path = slide_dir / "0d_temporal_basis_vectors.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close()


def save_summary(all_results):
    records = []
    for r in all_results:
        row = {
            "date": r["date"],
            "session": r["session"],
            "n_trials": r["n_trials"],
            "n_neurons": r["n_neurons"],
            "n_features": r["n_features"],
            "best_rank": r["best_rank"],
            "best_l2": r.get("best_l2", 1.0),
            "best_r2": r["best_r2"],
            "best_bps": r.get("best_bps", np.nan),
        }
        for rank, metrics in r["results_by_rank"].items():
            row[f"r2_rank{rank}"] = metrics["r2_mean"]
        for i, s in enumerate(r["temporal_sv"][:10]):
            row[f"tsv_{i+1}"] = s
        for k, v in r.get("n_per_probe", {}).items():
            row[f"neurons_{k}"] = v
        for fname, abl in r.get("ablation", {}).items():
            row[f"ablation_{fname}"] = abl["r2_drop"]
        records.append(row)

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_DIR / "rrr_temporal_summary.csv", index=False)
    print("Saved: rrr_temporal_summary.csv")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fit Temporal RRR (Shuqi's approach) across chronic sessions"
    )
    parser.add_argument("--min_label", type=float, default=DEFAULT_MIN_LABEL)
    parser.add_argument("--bin_size", type=float, default=DEFAULT_BIN_SIZE)
    parser.add_argument("--ranks", type=str, default="1,2,3,5,7,10",
                        help="Temporal ranks to sweep")
    parser.add_argument("--smooth_sigma", type=float, default=DEFAULT_SMOOTH_SIGMA)
    parser.add_argument("--l2", type=str, default="0.1,1.0,10.0,100.0")
    parser.add_argument("--align", type=str, default=DEFAULT_ALIGN)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--plot_only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--drop_features", type=str, default=None,
                        help="Comma-separated feature names to drop (e.g. motion_energy_right)")
    parser.add_argument("--slide_plots", action="store_true",
                        help="Generate slide-quality temporal basis vectors plot")
    args = parser.parse_args()

    ranks = [int(r) for r in args.ranks.split(",")]
    l2_values = tuple(float(v) for v in args.l2.split(","))

    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    LOG_DIR = DATA_ROOT / "logs"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"rrr_temporal_{timestamp}.log"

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
    log.info("Temporal RRR Encoding (Shuqi's approach)")
    log.info("=" * 60)
    log.info(f"  Align: {args.align}, Window: {TRIAL_WINDOW}")
    log.info(f"  Bin: {args.bin_size}s, Smooth: {args.smooth_sigma} bins")
    log.info(f"  Temporal ranks: {ranks}")
    log.info(f"  L2 values: {l2_values}")
    log.info(f"  Preprocessing: smooth → rate (Hz) → z-score per (neuron, time bin)")
    log.info(f"  Output: {OUTPUT_DIR}")

    drop_features = (
        [f.strip() for f in args.drop_features.split(",")]
        if args.drop_features else None
    )

    if args.plot_only:
        all_results = _load_checkpoint(args.checkpoint)
        if all_results is None:
            sys.exit(1)
    else:
        all_results = run_all_sessions(
            ranks, args.bin_size, args.min_label, args.smooth_sigma,
            l2_values=l2_values, align_event=args.align,
            drop_features=drop_features,
        )

    log.info(f"\nCompleted {len(all_results)} sessions")
    save_summary(all_results)
    plot_results(all_results, ranks, args.bin_size)
    if args.slide_plots:
        plot_slide_temporal_bases(all_results, args.bin_size)
    log.info(f"All outputs saved to: {OUTPUT_DIR}")
    log.info("Done!")
