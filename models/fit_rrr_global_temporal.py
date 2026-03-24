"""fit_rrr_global_temporal.py

Global Temporal RRR across chronic recording sessions.

Combines:
  - Temporal RRR (fit_rrr_temporal.py): z-scores data to predict trial-to-trial
    variability; per-time-bin OLS + temporal SVD.
  - Global RRR (fit_rrr_global.py): consensus structure shared across all sessions
    via averaged cross-session covariance.

Algorithm:
  Phase 1 – Global temporal bases (from all sessions):
    For each session s:
        z-score Y per (neuron, time bin) across trials  [removes PSTH]
        z-score X per (feature, time bin) across trials
        Per-time-bin OLS:  W_t^s = (X_t'X_t + λ₁I)^{-1} X_t'y_t   (T, V+1, N_s)
        Temporal covariance: C_s = W_flat_s.T @ W_flat_s / ((V+1)·N_s)  (T, T)
    C_global = mean_s(C_s)
    Z_global (T, T), S_global (T,) = SVD(C_global)   [rows = temporal basis vectors]

  Phase 2 – Per-session fit conditioned on Z_global (5-fold CV over rank and L2):
    Given Z_d = Z_global[:d]  (d, T):
        tilde_X[k, t, v, dim] = X_aug[k, t, v] * Z_d[dim, t]  → (K·T, (V+1)·d)
        A_s = ridge_lstsq(tilde_X, y_flat)                      → ((V+1)·d, N_s)
        y_pred = tilde_X @ A_s                                  [z-scored space]
    R² measures trial-to-trial variability prediction.

Usage:
    python fit_rrr_global_temporal.py [--ranks 1,2,3,5,7,10]
    python fit_rrr_global_temporal.py --skip_phase1   # load Z_global from checkpoint_phase1.json
    python fit_rrr_global_temporal.py --plot_only --checkpoint /path/to/checkpoint.json
"""

import argparse
import json
import sys
import time
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from datetime import datetime
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import KFold
warnings.filterwarnings("ignore")

from fit_rrr_chronic import (
    DATA_ROOT, SUBJECT_DIR, DEFAULT_BIN_SIZE, DEFAULT_SMOOTH_SIGMA,
    DEFAULT_MIN_LABEL, DEFAULT_ALIGN, TRIAL_WINDOW,
    load_session_data, _make_serializable, poisson_log_likelihood,
    filter_bad_sessions, _BAD_SESSIONS,
)

OUTPUT_DIR = DATA_ROOT / "results" / "rrr_global_temporal"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_GROUPS = {
    "Movement":   ["wheel_velocity", "motion_energy_left", "motion_energy_right",
                   "paw_speed_l_l", "paw_speed_r_l", "nose_speed_l",
                   "paw_speed_l_r", "paw_speed_r_r", "nose_speed_r"],
    "Paw states": ["paw_r_still", "paw_r_move", "paw_r_wheel_turn", "paw_r_groom",
                   "paw_l_still", "paw_l_move", "paw_l_wheel_turn", "paw_l_groom"],
    "Task":       ["signed_contrast", "feedback", "block_prob"],
    "Decision":   ["choice"],
}


# ═══════════════════════════════════════════════════════════════════════════
# Preprocessing (mirrors fit_rrr_temporal, self-contained to avoid coupling)
# ═══════════════════════════════════════════════════════════════════════════

def _preprocess_neural(y, smooth_sigma, bin_size, min_fr=0.5):
    """Smooth → FR (Hz) → z-score per (neuron, time bin) across trials.
    Returns y_z (K,T,N), good_mask (N_orig,), y_mean (T,N), y_std (T,N).
    The z-scoring removes the PSTH so R² measures trial-to-trial variability.
    """
    n_trials = y.shape[0]
    trial_len = TRIAL_WINDOW[1] - TRIAL_WINDOW[0]
    y_sm = gaussian_filter1d(y.astype(np.float64), smooth_sigma, axis=1)
    y_sm /= bin_size
    mean_fr = y.sum(axis=(0, 1)) / (n_trials * trial_len)
    good = mean_fr >= min_fr
    y_sm = y_sm[:, :, good]
    y_mean = y_sm.mean(axis=0)           # (T, N)
    y_std  = np.clip(y_sm.std(axis=0), 1e-8, None)
    y_z    = (y_sm - y_mean[None]) / y_std[None]
    return y_z, good, y_mean, y_std


def _preprocess_features(X):
    """Z-score features per (feature, time bin) across trials."""
    X_mean = X.mean(axis=0)              # (T, V)
    X_std  = np.clip(X.std(axis=0), 1e-8, None)
    return (X - X_mean[None]) / X_std[None], X_mean, X_std


# ═══════════════════════════════════════════════════════════════════════════
# Phase 1: global temporal bases
# ═══════════════════════════════════════════════════════════════════════════

def _temporal_covariance(X_z, y_z, l2):
    """Per-bin ridge OLS → temporal covariance C = W_flat.T @ W_flat / ((V+1)·N).
    Returns C: (T, T).
    """
    K, T, V = X_z.shape
    N  = y_z.shape[2]
    V1 = V + 1
    X_aug = np.concatenate([X_z, np.ones((K, T, 1))], axis=2)   # (K, T, V+1)
    XtX   = np.einsum('kti,ktj->tij', X_aug, X_aug)              # (T, V+1, V+1)
    XtX  += l2 * np.eye(V1)[None]
    Xty   = np.einsum('kti,ktn->tin', X_aug, y_z)                # (T, V+1, N)
    W_per_t = np.linalg.solve(XtX, Xty)                          # (T, V+1, N)
    W_flat  = W_per_t.transpose(1, 2, 0).reshape(V1 * N, T)      # ((V+1)*N, T)
    return (W_flat.T @ W_flat) / max(V1 * N, 1)                  # (T, T)


def _filter_consistent_sessions(sessions):
    """Keep sessions with the most common (n_feat, n_bins) tuple."""
    from collections import Counter
    counts = Counter((s["X_z"].shape[2], s["X_z"].shape[1]) for s in sessions)
    modal = counts.most_common(1)[0][0]
    kept    = [s for s in sessions if (s["X_z"].shape[2], s["X_z"].shape[1]) == modal]
    dropped = len(sessions) - len(kept)
    if dropped:
        print(f"  [phase1] dropped {dropped} session(s) with non-standard (V,T); "
              f"kept V={modal[0]}, T={modal[1]}, n={len(kept)}")
    return kept


def compute_global_temporal_bases(sessions, l2=1.0):
    """Average per-session temporal covariances, SVD → global temporal bases.

    Returns
    -------
    Z_global : (T, T)  — rows are temporal basis vectors (descending singular value)
    S_global : (T,)    — singular values
    """
    sessions = _filter_consistent_sessions(sessions)
    T = sessions[0]["X_z"].shape[1]
    C_sum = np.zeros((T, T))
    for sess in sessions:
        C_sum += _temporal_covariance(sess["X_z"], sess["y_z"], l2)
    C_global = C_sum / len(sessions)
    _, S_global, Vh = np.linalg.svd(C_global, full_matrices=False)
    Z_global = Vh  # rows = temporal basis vectors (right singular vectors of C_global)
    # Fix sign: max-abs element positive
    for k in range(Z_global.shape[0]):
        if Z_global[k, np.argmax(np.abs(Z_global[k]))] < 0:
            Z_global[k] *= -1
    print(f"Global temporal bases: top-5 singular values = {S_global[:5].round(4)}")
    return Z_global, S_global


# ═══════════════════════════════════════════════════════════════════════════
# Phase 2: per-session fit conditioned on Z_global
# ═══════════════════════════════════════════════════════════════════════════

def _build_projected_features(X_z, Z_d):
    """Construct temporally projected features.

    X_z : (K, T, V)
    Z_d : (d, T)  — top-d global temporal bases
    Returns tilde_X : (K*T, (V+1)*d)
    """
    K, T, V = X_z.shape
    d = Z_d.shape[0]
    X_aug = np.concatenate([X_z, np.ones((K, T, 1))], axis=2)   # (K, T, V+1)
    # tilde[k, t, v, dim] = X_aug[k,t,v] * Z_d[dim,t]
    tilde = np.einsum('ktv,dt->ktvd', X_aug, Z_d)               # (K, T, V+1, d)
    return tilde.reshape(K * T, (V + 1) * d)


def _ridge_solve(tilde_X_tr, y_flat_tr, tilde_X_te, l2):
    """Ridge regression: fit on train, predict on test. Returns y_pred_flat, A."""
    n_col = tilde_X_tr.shape[1]
    XtX = tilde_X_tr.T @ tilde_X_tr + l2 * np.eye(n_col)
    XtY = tilde_X_tr.T @ y_flat_tr
    A   = np.linalg.solve(XtX, XtY)
    return tilde_X_te @ A, A


def _r2_neurons(y_true, y_pred):
    """Per-neuron R² from (K,T,N) arrays."""
    y_f = y_true.reshape(-1, y_true.shape[2])
    p_f = y_pred.reshape(-1, y_pred.shape[2])
    ss_res = ((y_f - p_f) ** 2).sum(0)
    ss_tot = ((y_f - y_f.mean(0)) ** 2).sum(0)
    return 1.0 - ss_res / np.clip(ss_tot, 1e-10, None)


def _compute_bps(y_raw, y_pred_z, y_mean, y_std, bin_size, eps=1e-8):
    """Convert z-scored predictions → expected spike counts → BPS.
    All arrays: (K, T, N).
    """
    pred_fr   = y_pred_z * y_std[None] + y_mean[None]           # (K,T,N) Hz
    pred_rate = np.clip(pred_fr * bin_size, 1e-3, None)          # expected counts
    y_flat    = y_raw.reshape(-1, y_raw.shape[2])
    r_flat    = pred_rate.reshape(-1, pred_rate.shape[2])
    mean_r    = np.clip(y_flat.mean(0, keepdims=True), eps, None)
    model_ll  = poisson_log_likelihood(r_flat, y_flat, eps)
    null_ll   = poisson_log_likelihood(mean_r,  y_flat, eps)
    n_spikes  = np.clip(y_flat.sum(0), 1.0, None)
    return (model_ll.sum(0) - null_ll.sum(0)) / (n_spikes * np.log(2))


def _cv_sweep(X_z, y_z, Z_global, ranks, l2_values, n_folds=5,
              y_raw=None, y_mean=None, y_std=None, bin_size=DEFAULT_BIN_SIZE):
    """5-fold CV over rank and L2. Returns results_by_rank, best_rank, best_l2,
    best_r2, best_bps.
    """
    K, T, N = y_z.shape
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    do_bps = (y_raw is not None and y_mean is not None and y_std is not None)

    best_score = -np.inf
    best_rank, best_l2 = ranks[0], l2_values[0]
    best_bps = np.nan
    results_by_rank = {}

    for rank in ranks:
        Z_d = Z_global[:rank]
        rank_best = -np.inf
        rank_best_l2 = l2_values[0]
        rank_best_std = 0.0
        rank_best_bps = np.nan

        for l2 in l2_values:
            fold_r2s, fold_bps = [], []
            for tr_idx, te_idx in kf.split(np.arange(K)):
                tX_tr = _build_projected_features(X_z[tr_idx], Z_d)
                tX_te = _build_projected_features(X_z[te_idx], Z_d)
                y_pred_flat, _ = _ridge_solve(
                    tX_tr, y_z[tr_idx].reshape(-1, N),
                    tX_te, l2,
                )
                y_pred = y_pred_flat.reshape(len(te_idx), T, N)
                r2 = _r2_neurons(y_z[te_idx], y_pred)
                fold_r2s.append(np.nanmean(r2))
                if do_bps:
                    bps = _compute_bps(y_raw[te_idx], y_pred, y_mean, y_std, bin_size)
                    fold_bps.append(np.nanmean(bps))

            mean_r2 = np.mean(fold_r2s)
            mean_bps = np.nanmean(fold_bps) if fold_bps else np.nan
            if mean_r2 > rank_best:
                rank_best     = mean_r2
                rank_best_l2  = l2
                rank_best_std = np.std(fold_r2s)
                rank_best_bps = mean_bps

        results_by_rank[rank] = {
            "r2_mean": rank_best,
            "r2_std":  rank_best_std,
            "best_l2": rank_best_l2,
            "best_bps": rank_best_bps,
        }
        if rank_best > best_score:
            best_score = rank_best
            best_rank  = rank
            best_l2    = rank_best_l2
            best_bps   = rank_best_bps

    return results_by_rank, best_rank, best_l2, best_score, best_bps


def fit_session(sess, Z_global, ranks, l2_values, bin_size=DEFAULT_BIN_SIZE):
    """Fit Phase 2 for one session. sess must contain X_z, y_z, y_raw, y_mean, y_std."""
    X_z, y_z = sess["X_z"], sess["y_z"]
    y_raw, y_mean, y_std = sess["y_raw"], sess["y_mean"], sess["y_std"]
    K, T, V = X_z.shape
    N = y_z.shape[2]

    valid_ranks = [r for r in ranks if r <= T]
    if not valid_ranks:
        valid_ranks = [min(ranks)]

    results_by_rank, best_rank, best_l2, best_r2, best_bps = _cv_sweep(
        X_z, y_z, Z_global, valid_ranks, l2_values,
        y_raw=y_raw, y_mean=y_mean, y_std=y_std, bin_size=bin_size,
    )

    # Final model on all data
    Z_d    = Z_global[:best_rank]
    tX     = _build_projected_features(X_z, Z_d)               # (K*T, (V+1)*rank)
    _, A   = _ridge_solve(tX, y_z.reshape(K * T, N), tX, best_l2)
    y_pred = (tX @ A).reshape(K, T, N)
    r2_per_neuron = _r2_neurons(y_z, y_pred)

    # Feature weight energy: A reshaped to (V+1, rank, N); drop bias row
    A_3d = A.reshape(V + 1, best_rank, N)
    feat_weight_energy = (A_3d[:-1] ** 2).sum(axis=(1, 2)).tolist()

    return {
        "results_by_rank":   results_by_rank,
        "best_rank":         best_rank,
        "best_l2":           best_l2,
        "best_r2":           float(best_r2),
        "best_bps":          float(best_bps) if not np.isnan(best_bps) else None,
        "r2_per_neuron":     r2_per_neuron,
        "feat_weight_energy": feat_weight_energy,
        "A_s":               A,
        "n_neurons":         N,
        "n_neurons_orig":    sess["n_neurons_orig"],
    }


# ═══════════════════════════════════════════════════════════════════════════
# Data loading + full two-phase run
# ═══════════════════════════════════════════════════════════════════════════

def load_and_preprocess_all_sessions(bin_size, min_label, smooth_sigma,
                                     align_event, drop_features=None):
    """Load all sessions, preprocess, return list of dicts with X_z, y_z, etc."""
    sessions = []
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
            if (date_dir.name, session_dir.name) in _BAD_SESSIONS:
                print(f"  SKIPPED (bad): {date_dir.name}/{session_dir.name}")
                continue

            X, y, feat_names, n_per_probe = load_session_data(
                alf_dir, bin_size, TRIAL_WINDOW, min_label,
                align_event=align_event, drop_features=drop_features,
            )
            if X is None:
                continue
            K, T, V = X.shape
            n_neurons_orig = y.shape[2]

            y_z, good, y_mean, y_std = _preprocess_neural(y, smooth_sigma, bin_size)
            if y_z.shape[2] < 10:
                print(f"  SKIPPED (too few neurons): {date_dir.name}/{session_dir.name}")
                continue

            y_raw = y[:, :, good].astype(np.float64)
            X_z, _, _ = _preprocess_features(X)

            sessions.append({
                "date":          date_dir.name,
                "session":       session_dir.name,
                "session_date":  session_date,
                "n_trials":      K,
                "n_features":    V,
                "n_neurons_orig": n_neurons_orig,
                "feature_names": feat_names,
                "n_per_probe":   n_per_probe,
                "X_z":           X_z,
                "y_z":           y_z,
                "y_raw":         y_raw,
                "y_mean":        y_mean,
                "y_std":         y_std,
            })
            print(f"  {date_dir.name}/{session_dir.name}: "
                  f"X_z={X_z.shape}, y_z={y_z.shape}")
    return sessions


def run_global_temporal_rrr(ranks, bin_size, min_label, smooth_sigma,
                             l2_values, align_event, phase1_l2=1.0,
                             skip_phase1=False, drop_features=None):
    """Full two-phase run. Returns (Z_global, S_global, all_session_results)."""
    print("Loading and preprocessing all sessions...")
    sessions = load_and_preprocess_all_sessions(
        bin_size, min_label, smooth_sigma, align_event, drop_features,
    )
    if len(sessions) < 2:
        raise ValueError(f"Need ≥ 2 sessions; found {len(sessions)}.")

    # ── Phase 1 ──────────────────────────────────────────────────────────
    phase1_path = OUTPUT_DIR / "checkpoint_phase1.json"
    if skip_phase1 and phase1_path.exists():
        print("\nLoading Phase 1 from checkpoint_phase1.json ...")
        with open(phase1_path) as f:
            p1 = json.load(f)
        Z_global = np.array(p1["Z_global"])
        S_global = np.array(p1["S_global"])
        print(f"  Top-5 SVs: {S_global[:5].round(4)}")
    else:
        print(f"\nPhase 1: computing global temporal bases "
              f"({len(sessions)} sessions, phase1_l2={phase1_l2}) ...")
        Z_global, S_global = compute_global_temporal_bases(sessions, l2=phase1_l2)
        meta = {"phase1_l2": phase1_l2, "bin_size": bin_size,
                "align_event": align_event, "trial_window": list(TRIAL_WINDOW),
                "n_sessions_phase1": len(sessions)}
        _save_phase1_checkpoint(Z_global, S_global, meta)

    # ── Phase 2 ──────────────────────────────────────────────────────────
    print(f"\nPhase 2: per-session fit (ranks={ranks}, l2_values={l2_values}) ...")
    all_results = []
    for sess in sessions:
        t0 = time.time()
        sid = f"{sess['date']}/{sess['session']}"
        print(f"\n{'='*55}\nSession: {sid}", flush=True)
        print(f"  X_z={sess['X_z'].shape}, y_z={sess['y_z'].shape}", flush=True)

        result = fit_session(sess, Z_global, ranks, l2_values, bin_size)

        # Feature ablation (refit Phase 2 only; Z_global held fixed)
        n_feat = sess["n_features"]
        feat_names = sess["feature_names"]
        ablation = {}
        for fi, fname in enumerate(feat_names):
            keep = [j for j in range(n_feat) if j != fi]
            sess_abl = dict(sess)
            sess_abl["X_z"] = sess["X_z"][:, :, keep]
            sess_abl["n_features"] = n_feat - 1
            ab = fit_session(sess_abl, Z_global, ranks, l2_values, bin_size)
            if ab is not None:
                ablation[fname] = {
                    "r2_without": ab["best_r2"],
                    "r2_drop":    result["best_r2"] - ab["best_r2"],
                }
        result["ablation"] = ablation

        # Add session metadata
        result["date"]         = sess["date"]
        result["session"]      = sess["session"]
        result["session_date"] = sess["session_date"]
        result["n_trials"]     = sess["n_trials"]
        result["n_features"]   = n_feat
        result["feature_names"] = feat_names
        result["n_per_probe"]  = sess["n_per_probe"]

        elapsed = time.time() - t0
        bps_str = f"{result['best_bps']:.4f}" if result["best_bps"] is not None else "n/a"
        print(f"  Best rank={result['best_rank']}, L2={result['best_l2']}, "
              f"R²={result['best_r2']:.4f}, BPS={bps_str}, t={elapsed:.1f}s", flush=True)
        top_abl = sorted(ablation.items(), key=lambda x: -x[1]["r2_drop"])[:4]
        print(f"  Ablation top-4: " +
              ", ".join(f"{k}={v['r2_drop']:+.4f}" for k, v in top_abl), flush=True)

        all_results.append(result)
        meta = {"phase1_l2": phase1_l2, "bin_size": bin_size,
                "align_event": align_event, "trial_window": list(TRIAL_WINDOW),
                "ranks_swept": ranks, "l2_values_swept": list(l2_values)}
        _save_checkpoint(Z_global, S_global, meta, all_results)

    return Z_global, S_global, all_results


# ═══════════════════════════════════════════════════════════════════════════
# Checkpoint I/O
# ═══════════════════════════════════════════════════════════════════════════

def _save_phase1_checkpoint(Z_global, S_global, meta):
    path = OUTPUT_DIR / "checkpoint_phase1.json"
    with open(path, "w") as f:
        json.dump({"Z_global": Z_global.tolist(),
                   "S_global": S_global.tolist(),
                   "meta": meta}, f)
    print(f"Phase 1 checkpoint saved: {path}")


def _save_checkpoint(Z_global, S_global, meta, sessions):
    path = OUTPUT_DIR / "rrr_checkpoint.json"
    ckpt = {
        "Z_global":  Z_global.tolist(),
        "S_global":  S_global.tolist(),
        "meta":      meta,
        "sessions":  _make_serializable(sessions),
    }
    with open(path, "w") as f:
        json.dump(ckpt, f)


def load_checkpoint(path=None):
    path = Path(path) if path else (OUTPUT_DIR / "rrr_checkpoint.json")
    if not path.exists():
        print(f"No checkpoint at {path}")
        return None
    with open(path) as f:
        ckpt = json.load(f)
    ckpt["Z_global"] = np.array(ckpt["Z_global"])
    ckpt["S_global"] = np.array(ckpt["S_global"])
    for s in ckpt.get("sessions", []):
        for key in ("r2_per_neuron", "feat_weight_energy", "A_s"):
            if key in s and isinstance(s[key], list):
                s[key] = np.array(s[key])
        if "session_date" in s and isinstance(s["session_date"], str):
            s["session_date"] = datetime.fromisoformat(s["session_date"])
        if "results_by_rank" in s:
            s["results_by_rank"] = {int(k): v for k, v in s["results_by_rank"].items()}
    print(f"Loaded checkpoint: {path} ({len(ckpt.get('sessions',[]))} sessions)")
    return ckpt


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

def _t_axis(T, bin_size):
    return np.linspace(TRIAL_WINDOW[0] + bin_size / 2,
                       TRIAL_WINDOW[1] - bin_size / 2, T)


def plot_global_bases(Z_global, S_global, best_rank, bin_size, out_dir):
    """Singular value spectrum + temporal basis waveforms."""
    T = Z_global.shape[1]
    t = _t_axis(T, bin_size)
    n_show = min(best_rank, 8)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Spectrum
    ax = axes[0]
    sv_norm = S_global / S_global.sum()
    ax.bar(range(1, T + 1), sv_norm, color="#1565C0", alpha=0.8)
    ax.axvline(best_rank + 0.5, color="r", ls="--", lw=2,
               label=f"Best rank = {best_rank}")
    ax.set_xlim(0.5, min(T, 20) + 0.5)
    ax.set_xlabel("Temporal component index")
    ax.set_ylabel("Normalized singular value")
    ax.set_title("Global temporal singular value spectrum")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Basis waveforms
    ax = axes[1]
    cmap = cm.get_cmap("tab10", n_show)
    for k in range(n_show):
        ax.plot(t, Z_global[k], color=cmap(k), lw=1.8, label=f"Z{k+1}")
    ax.axvline(0, color="k", ls="--", lw=1, alpha=0.5)
    ax.axhline(0, color="k", ls="-",  lw=0.5, alpha=0.4)
    ax.set_xlabel("Time from event (s)")
    ax.set_ylabel("Basis weight")
    ax.set_title(f"Top {n_show} global temporal basis vectors")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.suptitle("Global Temporal RRR: Shared Temporal Bases", fontsize=13,
                 fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "global_temporal_bases.png", dpi=150, bbox_inches="tight")
    print("Saved: global_temporal_bases.png")
    plt.close()


def plot_encoding_quality(sessions, out_dir):
    """R², BPS, and neuron count over sessions."""
    sessions = filter_bad_sessions(sessions)
    dates   = [s["date"] for s in sessions]
    r2s     = [s["best_r2"] for s in sessions]
    bpss    = [s["best_bps"] if s["best_bps"] is not None else np.nan
               for s in sessions]
    n_neur  = [s["n_neurons"] for s in sessions]
    x = np.arange(len(sessions))
    step = max(1, len(x) // 12)

    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
    axes[0].plot(x, r2s, "o-", color="#6A1B9A", lw=2, ms=5)
    axes[0].set_ylabel("R² (z-scored)")
    axes[0].set_title(f"Global Temporal RRR — encoding quality ({len(sessions)} sessions)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x, bpss, "s-", color="#E65100", lw=2, ms=5)
    axes[1].set_ylabel("BPS")
    axes[1].grid(True, alpha=0.3)

    axes[2].bar(x, n_neur, color="#43A047", alpha=0.7, edgecolor="white")
    axes[2].set_ylabel("# neurons")
    axes[2].set_xticks(x[::step])
    axes[2].set_xticklabels([dates[i] for i in range(0, len(dates), step)],
                            rotation=45, ha="right", fontsize=7)
    axes[2].set_xlabel("Session date")
    axes[2].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    fig.savefig(out_dir / "encoding_quality_over_sessions.png",
                dpi=150, bbox_inches="tight")
    print("Saved: encoding_quality_over_sessions.png")
    plt.close()


def plot_rank_sweep(sessions, out_dir):
    """R² vs rank heatmap across sessions."""
    sessions = filter_bad_sessions(sessions)
    all_ranks_set = set()
    for s in sessions:
        all_ranks_set.update(s["results_by_rank"].keys())
    ranks = sorted(all_ranks_set)
    mat = np.full((len(sessions), len(ranks)), np.nan)
    for i, s in enumerate(sessions):
        for j, r in enumerate(ranks):
            if r in s["results_by_rank"]:
                mat[i, j] = s["results_by_rank"][r]["r2_mean"]

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(mat.T, aspect="auto", cmap="viridis", interpolation="nearest",
                   origin="lower")
    best_ranks = [s["best_rank"] for s in sessions]
    for i, br in enumerate(best_ranks):
        if br in ranks:
            ax.plot(i, ranks.index(br), "r*", ms=6, zorder=5)
    plt.colorbar(im, ax=ax, label="CV R² (z-scored)")
    ax.set_yticks(range(len(ranks)))
    ax.set_yticklabels(ranks)
    ax.set_ylabel("Rank")
    step = max(1, len(sessions) // 12)
    ax.set_xticks(range(0, len(sessions), step))
    ax.set_xticklabels([sessions[i]["date"] for i in range(0, len(sessions), step)],
                       rotation=45, ha="right", fontsize=7)
    ax.set_title("Global Temporal RRR: R² vs rank per session  (★ = best rank)")
    plt.tight_layout()
    fig.savefig(out_dir / "rank_sweep_heatmap.png", dpi=150, bbox_inches="tight")
    print("Saved: rank_sweep_heatmap.png")
    plt.close()


def plot_feature_importance(sessions, out_dir):
    """Per-feature weight energy (normalized) per session."""
    sessions = filter_bad_sessions(sessions)
    feat_names = sessions[0]["feature_names"]
    V = len(feat_names)
    mat = np.zeros((len(sessions), V))
    for i, s in enumerate(sessions):
        e = np.array(s["feat_weight_energy"][:V])
        total = e.sum()
        mat[i] = e / max(total, 1e-10)

    fig, ax = plt.subplots(figsize=(16, 5))
    cmap = cm.get_cmap("tab20", V)
    bottom = np.zeros(len(sessions))
    for j in range(V):
        ax.bar(range(len(sessions)), mat[:, j], bottom=bottom,
               color=cmap(j), label=feat_names[j], alpha=0.9)
        bottom += mat[:, j]
    ax.set_ylabel("Normalised weight energy")
    ax.set_title("Feature weight energy per session (Global Temporal RRR)")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7, ncol=1)
    step = max(1, len(sessions) // 12)
    ax.set_xticks(range(0, len(sessions), step))
    ax.set_xticklabels([sessions[i]["date"] for i in range(0, len(sessions), step)],
                       rotation=45, ha="right", fontsize=7)
    plt.tight_layout()
    fig.savefig(out_dir / "feature_importance_over_sessions.png",
                dpi=150, bbox_inches="tight")
    print("Saved: feature_importance_over_sessions.png")
    plt.close()


def plot_feature_ablation(sessions, out_dir):
    """R² drop per feature per session."""
    sessions = filter_bad_sessions(sessions)
    sessions = [s for s in sessions if s.get("ablation")]
    if not sessions:
        return
    feat_names = sessions[0]["feature_names"]
    x = np.arange(len(sessions))
    step = max(1, len(x) // 12)
    cmap = cm.get_cmap("tab20", len(feat_names))

    fig, ax = plt.subplots(figsize=(16, 5))
    for j, fname in enumerate(feat_names):
        vals = [s["ablation"].get(fname, {}).get("r2_drop", np.nan) for s in sessions]
        ax.plot(x, vals, lw=1.2, color=cmap(j), alpha=0.85, label=fname)
    ax.axhline(0, color="k", ls="--", lw=0.8, alpha=0.5)
    ax.set_ylabel("R² drop when feature removed")
    ax.set_title("Feature ablation — Global Temporal RRR")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=7, ncol=1)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([sessions[i]["date"] for i in range(0, len(sessions), step)],
                       rotation=45, ha="right", fontsize=7)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "feature_ablation_over_sessions.png",
                dpi=150, bbox_inches="tight")
    print("Saved: feature_ablation_over_sessions.png")
    plt.close()


def plot_feature_group_importance(sessions, out_dir):
    """Grouped feature importance (movement / paw / task / decision) over sessions."""
    sessions = filter_bad_sessions(sessions)
    sessions = [s for s in sessions if s.get("ablation")]
    if not sessions:
        return
    x = np.arange(len(sessions))
    step = max(1, len(x) // 12)
    colors = {"Movement": "#1565C0", "Paw states": "#43A047",
              "Task": "#E65100", "Decision": "#6A1B9A"}

    fig, ax = plt.subplots(figsize=(14, 5))
    for grp_name, members in FEATURE_GROUPS.items():
        vals = []
        for s in sessions:
            drops = [s["ablation"].get(m, {}).get("r2_drop", 0.0) for m in members
                     if m in s["ablation"]]
            vals.append(np.sum(drops) if drops else np.nan)
        smooth = np.array(vals, dtype=float)
        valid = ~np.isnan(smooth)
        if valid.sum() > 3:
            from scipy.ndimage import gaussian_filter1d as gf
            smooth[valid] = gf(smooth[valid], sigma=3)
        ax.plot(x, vals, "o", color=colors.get(grp_name, "gray"),
                ms=4, alpha=0.5)
        ax.plot(x, smooth, "-", color=colors.get(grp_name, "gray"),
                lw=2.5, label=grp_name)

    ax.axhline(0, color="k", ls="--", lw=0.8, alpha=0.5)
    ax.set_ylabel("Summed R² drop (feature group)")
    ax.set_title("Feature group importance — Global Temporal RRR")
    ax.legend(fontsize=10)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([sessions[i]["date"] for i in range(0, len(sessions), step)],
                       rotation=45, ha="right", fontsize=7)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "feature_group_importance.png", dpi=150, bbox_inches="tight")
    print("Saved: feature_group_importance.png")
    plt.close()


def plot_all(ckpt, out_dir, bin_size=DEFAULT_BIN_SIZE):
    Z_global = ckpt["Z_global"]
    S_global = ckpt["S_global"]
    sessions = ckpt["sessions"]
    # infer best_rank as mode across sessions
    best_ranks = [s["best_rank"] for s in sessions]
    from collections import Counter
    best_rank = Counter(best_ranks).most_common(1)[0][0]

    plot_global_bases(Z_global, S_global, best_rank,
                      bin_size=ckpt.get("meta", {}).get("bin_size", bin_size),
                      out_dir=out_dir)
    plot_encoding_quality(sessions, out_dir)
    plot_rank_sweep(sessions, out_dir)
    plot_feature_importance(sessions, out_dir)
    plot_feature_ablation(sessions, out_dir)
    plot_feature_group_importance(sessions, out_dir)


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Global Temporal RRR")
    parser.add_argument("--ranks",        type=str,   default="1,2,3,5,7,10")
    parser.add_argument("--l2",           type=str,   default="0.1,1.0,10.0,100.0",
                        help="Comma-separated L2 values for Phase 2 CV")
    parser.add_argument("--phase1_l2",    type=float, default=1.0,
                        help="Fixed L2 for per-bin OLS in Phase 1")
    parser.add_argument("--bin_size",     type=float, default=DEFAULT_BIN_SIZE)
    parser.add_argument("--min_label",    type=float, default=DEFAULT_MIN_LABEL)
    parser.add_argument("--smooth_sigma", type=float, default=DEFAULT_SMOOTH_SIGMA)
    parser.add_argument("--align",        type=str,   default=DEFAULT_ALIGN)
    parser.add_argument("--tmin",         type=float, default=None)
    parser.add_argument("--tmax",         type=float, default=None)
    parser.add_argument("--output_dir",   type=str,   default=None)
    parser.add_argument("--plot_only",    action="store_true")
    parser.add_argument("--checkpoint",   type=str,   default=None)
    parser.add_argument("--skip_phase1",  action="store_true",
                        help="Load Z_global from checkpoint_phase1.json, skip Phase 1")
    parser.add_argument("--drop_features", type=str, default=None)
    args = parser.parse_args()

    if args.tmin is not None or args.tmax is not None:
        import fit_rrr_global_temporal as _self
        import fit_rrr_chronic as _base
        tmin = args.tmin if args.tmin is not None else TRIAL_WINDOW[0]
        tmax = args.tmax if args.tmax is not None else TRIAL_WINDOW[1]
        _self.TRIAL_WINDOW = (tmin, tmax)
        _base.TRIAL_WINDOW = (tmin, tmax)

    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ranks      = [int(r) for r in args.ranks.split(",")]
    l2_values  = tuple(float(v) for v in args.l2.split(","))
    drop_feats = ([f.strip() for f in args.drop_features.split(",")]
                  if args.drop_features else None)

    if args.plot_only:
        ckpt = load_checkpoint(args.checkpoint)
        if ckpt is None:
            sys.exit(1)
    else:
        Z_global, S_global, all_results = run_global_temporal_rrr(
            ranks=ranks,
            bin_size=args.bin_size,
            min_label=args.min_label,
            smooth_sigma=args.smooth_sigma,
            l2_values=l2_values,
            align_event=args.align,
            phase1_l2=args.phase1_l2,
            skip_phase1=args.skip_phase1,
            drop_features=drop_feats,
        )
        meta = {"phase1_l2": args.phase1_l2, "bin_size": args.bin_size,
                "align_event": args.align, "trial_window": list(TRIAL_WINDOW),
                "ranks_swept": ranks, "l2_values_swept": list(l2_values)}
        ckpt = {"Z_global": Z_global, "S_global": S_global,
                "meta": meta, "sessions": all_results}

    plot_all(ckpt, OUTPUT_DIR, bin_size=ckpt.get("meta", {}).get("bin_size", DEFAULT_BIN_SIZE))
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")
    print("Done!")
