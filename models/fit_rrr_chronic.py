"""
Fit Reduced Rank Regression (RRR) encoding models across chronic recording sessions.
Tracks how encoding quality and model parameters (rank, temporal components) change over days.

Usage:
    python fit_rrr_chronic.py [--min_label 0.5] [--bin_size 0.05] [--ranks 1,2,3,5,10,15,20]
"""

import argparse
import json
import logging
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d
from sklearn.model_selection import KFold
from brainbox.behavior.dlc import get_speed, likelihood_threshold
import warnings
warnings.filterwarnings("ignore")

DATA_ROOT = Path("/projects/bezq/ttan5/IBL_Chronic_Data")
SUBJECT_DIR = DATA_ROOT / "churchlandlab_ucla" / "Subjects" / "MM008"
OUTPUT_DIR = DATA_ROOT / "results" / "rrr_v3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Trial window and binning ────────────────────────────────────────────────
DEFAULT_ALIGN = "feedback_times"  # or "stimOn_times"
TRIAL_WINDOW = (-1.0, 0.5)       # seconds relative to alignment event
DEFAULT_BIN_SIZE = 0.05           # 50ms bins → 30 bins per trial
DEFAULT_SMOOTH_SIGMA = 2          # Gaussian smoothing sigma (in bins)
DEFAULT_MIN_LABEL = 0.5           # minimum cluster quality label

# ── Session exclusion list ───────────────────────────────────────────────────
# Sessions with catastrophically negative R² (model failure, not biology).
# Identified by (date, session) to handle duplicate dates.
# Edit bad_sessions.json to update.
_BAD_SESSIONS_FILE = Path(__file__).parent / "bad_sessions.json"
_BAD_SESSIONS: set = set()
if _BAD_SESSIONS_FILE.exists():
    import json as _json
    _BAD_SESSIONS = {
        (e["date"], e["session"])
        for e in _json.load(open(_BAD_SESSIONS_FILE))["excluded"]
    }


def filter_bad_sessions(sessions: list) -> list:
    """Return sessions with bad (date, session) pairs removed.

    Works on any list of dicts that has 'date' and 'session' keys —
    i.e. standard RRR, temporal RRR, global RRR inner sessions, TCN.
    Prints a warning for each excluded session.
    """
    if not _BAD_SESSIONS:
        return sessions
    kept, dropped = [], []
    for s in sessions:
        key = (s.get("date", ""), s.get("session", ""))
        if key in _BAD_SESSIONS:
            dropped.append(s.get("date", key))
        else:
            kept.append(s)
    if dropped:
        print(f"[filter_bad_sessions] Excluded {len(dropped)} session(s): {dropped}")
    return kept


# ═══════════════════════════════════════════════════════════════════════════
# RRR Implementation (analytical SVD-based)
# ═══════════════════════════════════════════════════════════════════════════

def fit_rrr(X_train, y_train, rank, l2=1.0):
    """
    Fit Reduced Rank Regression via regularized OLS + SVD truncation.

    Parameters
    ----------
    X_train : (n_samples, n_features)
    y_train : (n_samples, n_neurons)
    rank : int
    l2 : float, ridge penalty

    Returns
    -------
    B_rr : (n_features, n_neurons) — low-rank weight matrix
    U, S, Vt : SVD components of B_ols for analysis
    """
    n_feat = X_train.shape[1]
    # Ridge regression: B_ols = (X'X + l2*I)^{-1} X'y
    XtX = X_train.T @ X_train + l2 * np.eye(n_feat)
    Xty = X_train.T @ y_train
    B_ols = np.linalg.solve(XtX, Xty)

    # Truncate to rank r via SVD
    U, S, Vt = np.linalg.svd(B_ols, full_matrices=False)
    B_rr = U[:, :rank] @ np.diag(S[:rank]) @ Vt[:rank, :]
    return B_rr, U, S, Vt


def predict_rrr(X, B):
    """Predict y = X @ B."""
    return X @ B


def poisson_log_likelihood(rates, spikes, eps=1e-8):
    """Poisson log-likelihood: spikes * log(rates) - rates (dropping constant term)."""
    rates = np.clip(rates, eps, None)
    return spikes * np.log(rates) - rates


def compute_bps(y_true, y_pred, eps=1e-8):
    """
    Bits per spike (Neural Latents Benchmark, Pei et al. NeurIPS 2021).

    Measures how much better (in bits) the model predicts each spike vs.
    a homogeneous Poisson null model (mean firing rate per neuron).
    Returns per-neuron BPS and population mean BPS.
    """
    mean_rates = np.clip(y_true.mean(axis=0, keepdims=True), eps, None)

    model_ll = poisson_log_likelihood(y_pred, y_true, eps)
    null_ll = poisson_log_likelihood(mean_rates, y_true, eps)

    total_spikes_per_neuron = np.clip(y_true.sum(axis=0), 1.0, None)

    model_ll_per_spike = model_ll.sum(axis=0) / total_spikes_per_neuron
    null_ll_per_spike = null_ll.sum(axis=0) / total_spikes_per_neuron

    bps_per_neuron = (model_ll_per_spike - null_ll_per_spike) / np.log(2)
    return bps_per_neuron


def compute_metrics(y_true, y_pred, bin_size_sec=None):
    """Compute R² and BPS per neuron."""
    ss_res = ((y_true - y_pred) ** 2).sum(axis=0)
    ss_tot = ((y_true - y_true.mean(axis=0)) ** 2).sum(axis=0)
    r2 = 1 - ss_res / np.clip(ss_tot, 1e-10, None)

    result = {
        "r2_per_neuron": r2,
        "r2_mean": np.nanmean(r2),
    }
    if bin_size_sec is not None:
        bps = compute_bps(y_true, y_pred)
        result["bps_per_neuron"] = bps
        result["bps_mean"] = np.nanmean(bps)
    return result


# ═══════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════

def load_spikes(alf_dir, probe_name, min_label=0.5):
    """Load spike times and cluster IDs, filtered by quality label."""
    pyks_dir = alf_dir / probe_name / "pykilosort"
    if not pyks_dir.exists():
        return None, None, 0

    required = [pyks_dir / "spikes.times.npy", pyks_dir / "spikes.clusters.npy",
                pyks_dir / "clusters.metrics.pqt"]
    if not all(f.exists() for f in required):
        return None, None, 0

    spike_times = np.load(pyks_dir / "spikes.times.npy").flatten()
    spike_clusters = np.load(pyks_dir / "spikes.clusters.npy").flatten()

    metrics = pd.read_parquet(pyks_dir / "clusters.metrics.pqt")
    good_mask = metrics["label"] >= min_label
    good_ids = metrics.loc[good_mask, "cluster_id"].values

    keep = np.isin(spike_clusters, good_ids)
    spike_times = spike_times[keep]
    spike_clusters = spike_clusters[keep]

    # Remap cluster IDs to 0..N-1
    unique_clusters = np.unique(spike_clusters)
    remap = {old: new for new, old in enumerate(unique_clusters)}
    spike_clusters = np.array([remap[c] for c in spike_clusters])

    return spike_times, spike_clusters, len(unique_clusters)


def bin_spikes_trial_aligned(spike_times, spike_clusters, n_clusters,
                              trial_starts, bin_size, window):
    """
    Bin spikes into trial-aligned matrices.

    Returns
    -------
    spike_matrix : (n_trials, n_bins, n_clusters)
    """
    t_start, t_end = window
    n_bins = int(round((t_end - t_start) / bin_size))
    n_trials = len(trial_starts)
    spike_matrix = np.zeros((n_trials, n_bins, n_clusters), dtype=np.float32)

    for i, t0 in enumerate(trial_starts):
        t_lo = t0 + t_start
        t_hi = t0 + t_end
        mask = (spike_times >= t_lo) & (spike_times < t_hi)
        if not np.any(mask):
            continue
        times_rel = spike_times[mask] - t0 - t_start
        bins = np.clip((times_rel / bin_size).astype(int), 0, n_bins - 1)
        clusters = spike_clusters[mask]
        for b, c in zip(bins, clusters):
            spike_matrix[i, b, c] += 1

    return spike_matrix


def interp_continuous_to_trials(times, values, trial_starts, bin_size, window):
    """
    Interpolate a continuous signal to trial-aligned time bins.

    Returns
    -------
    result : (n_trials, n_bins) or (n_trials, n_bins, n_channels)
    """
    t_start, t_end = window
    n_bins = int(round((t_end - t_start) / bin_size))
    bin_centers = np.linspace(t_start + bin_size / 2, t_end - bin_size / 2, n_bins)

    if values.ndim == 1:
        values = values[:, None]
    n_channels = values.shape[1]

    result = np.zeros((len(trial_starts), n_bins, n_channels), dtype=np.float32)

    for ch in range(n_channels):
        valid = ~np.isnan(values[:, ch])
        if valid.sum() < 2:
            continue
        f = interp1d(times[valid], values[valid, ch],
                     kind="linear", bounds_error=False, fill_value="extrapolate")
        for i, t0 in enumerate(trial_starts):
            result[i, :, ch] = f(t0 + bin_centers)

    if n_channels == 1:
        result = result[:, :, 0]
    return result


def load_session_data(alf_dir, bin_size, window, min_label, align_event=DEFAULT_ALIGN,
                      drop_features=None):
    """
    Load all data for a single session.

    Returns
    -------
    X : (n_trials, n_bins, n_features) — behavioral features
    y : (n_trials, n_bins, n_neurons) — spike counts
    feature_names : list of str
    n_neurons_per_probe : dict
    """
    # Load trials
    trials_path = alf_dir / "_ibl_trials.table.pqt"
    if not trials_path.exists():
        return None, None, None, None
    trials = pd.read_parquet(trials_path)

    # Filter valid trials
    valid = trials["stimOn_times"].notna() & trials["feedback_times"].notna()
    if "choice" in trials.columns:
        valid &= trials["choice"] != 0
    if align_event in trials.columns:
        valid &= trials[align_event].notna()
    trials = trials[valid].reset_index(drop=True)
    if len(trials) < 50:
        return None, None, None, None

    stim_on = trials[align_event].values
    n_bins = int(round((window[1] - window[0]) / bin_size))

    # ── Load spikes from all probes ─────────────────────────────────────
    all_spike_times = []
    all_spike_clusters = []
    cluster_offset = 0
    n_neurons_per_probe = {}

    for probe_dir in sorted(alf_dir.glob("probe*")):
        probe_name = probe_dir.name
        st, sc, n_c = load_spikes(alf_dir, probe_name, min_label)
        if st is None or n_c == 0:
            continue
        sc = sc + cluster_offset
        all_spike_times.append(st)
        all_spike_clusters.append(sc)
        n_neurons_per_probe[probe_name] = n_c
        cluster_offset += n_c

    if not all_spike_times:
        return None, None, None, None

    spike_times = np.concatenate(all_spike_times)
    spike_clusters = np.concatenate(all_spike_clusters)
    n_neurons = cluster_offset

    # Sort by time
    sort_idx = np.argsort(spike_times)
    spike_times = spike_times[sort_idx]
    spike_clusters = spike_clusters[sort_idx]

    y = bin_spikes_trial_aligned(spike_times, spike_clusters, n_neurons,
                                  stim_on, bin_size, window)

    # ── Construct behavioral features ───────────────────────────────────
    features = []
    feature_names = []

    # 1. Wheel velocity (time-varying)
    wheel_ts_path = alf_dir / "_ibl_wheel.timestamps.npy"
    wheel_pos_path = alf_dir / "_ibl_wheel.position.npy"
    if wheel_ts_path.exists() and wheel_pos_path.exists():
        wt = np.load(wheel_ts_path).flatten()
        wp = np.load(wheel_pos_path).flatten()
        dt = np.diff(wt)
        dt = np.clip(dt, 1e-6, None)
        wv = np.abs(np.diff(wp) / dt)
        wheel_feat = interp_continuous_to_trials(wt[:-1], wv, stim_on, bin_size, window)
        features.append(wheel_feat[:, :, None] if wheel_feat.ndim == 2 else wheel_feat)
        feature_names.append("wheel_velocity")

    # 2. Motion energy — left camera
    me_left_path = alf_dir / "leftCamera.ROIMotionEnergy.npy"
    me_left_times_path = alf_dir / "_ibl_leftCamera.times.npy"
    if me_left_path.exists() and me_left_times_path.exists():
        me = np.load(me_left_path).flatten()
        mt = np.load(me_left_times_path).flatten()
        if len(me) == len(mt):
            me_feat = interp_continuous_to_trials(mt, me, stim_on, bin_size, window)
            features.append(me_feat[:, :, None] if me_feat.ndim == 2 else me_feat)
            feature_names.append("motion_energy_left")

    # 3. Motion energy — right camera
    me_right_path = alf_dir / "rightCamera.ROIMotionEnergy.npy"
    me_right_times_path = alf_dir / "_ibl_rightCamera.times.npy"
    if me_right_path.exists() and me_right_times_path.exists():
        me = np.load(me_right_path).flatten()
        mt = np.load(me_right_times_path).flatten()
        if len(me) == len(mt):
            me_feat = interp_continuous_to_trials(mt, me, stim_on, bin_size, window)
            features.append(me_feat[:, :, None] if me_feat.ndim == 2 else me_feat)
            feature_names.append("motion_energy_right")

    # 4. Paw speed & nose speed from Lightning Pose (time-varying)
    for cam_side in ["left", "right"]:
        lp_path = alf_dir / f"_ibl_{cam_side}Camera.lightningPose.pqt"
        lp_times_path = alf_dir / f"_ibl_{cam_side}Camera.times.npy"
        if lp_path.exists() and lp_times_path.exists():
            lp_df = pd.read_parquet(lp_path)
            lp_times = np.load(lp_times_path).flatten()
            if len(lp_df) != len(lp_times):
                continue
            lp_thresh = likelihood_threshold(lp_df, threshold=0.9)

            for feature, fname in [("paw_l", f"paw_speed_l_{cam_side[0]}"),
                                   ("paw_r", f"paw_speed_r_{cam_side[0]}"),
                                   ("nose_tip", f"nose_speed_{cam_side[0]}")]:
                speed = get_speed(lp_thresh, lp_times, cam_side, feature=feature)
                speed = np.abs(np.nan_to_num(speed, nan=0.0))
                feat = interp_continuous_to_trials(lp_times, speed, stim_on, bin_size, window)
                features.append(feat[:, :, None] if feat.ndim == 2 else feat)
                feature_names.append(fname)

    # 5. Paw states from Lightning Action (time-varying)
    paw_state_names = ["still", "move", "wheel_turn", "groom"]
    for cam_side in ["left"]:
        ps_path = alf_dir / "lightningaction" / f"_ibl_{cam_side}Camera.pawstates.pqt"
        lp_times_path = alf_dir / f"_ibl_{cam_side}Camera.times.npy"
        if ps_path.exists() and lp_times_path.exists():
            ps_df = pd.read_parquet(ps_path)
            ps_times = np.load(lp_times_path).flatten()
            if len(ps_df) != len(ps_times):
                continue
            for paw in ["paw_r", "paw_l"]:
                for state in paw_state_names:
                    col = f"{paw}_{state}"
                    if col not in ps_df.columns:
                        continue
                    vals = ps_df[col].values.astype(np.float64)
                    vals = np.nan_to_num(vals, nan=0.0)
                    feat = interp_continuous_to_trials(ps_times, vals, stim_on, bin_size, window)
                    features.append(feat[:, :, None] if feat.ndim == 2 else feat)
                    feature_names.append(f"{col}")

    # 6. Choice (trial-constant, repeated across time bins)
    if "choice" in trials.columns:
        choice = trials["choice"].values  # -1 or 1
        choice_feat = np.repeat(choice[:, None], n_bins, axis=1)
        features.append(choice_feat[:, :, None])
        feature_names.append("choice")

    # 7. Signed contrast (trial-constant)
    if "contrastLeft" in trials.columns and "contrastRight" in trials.columns:
        signed_c = np.where(
            trials["contrastRight"].notna(), trials["contrastRight"],
            np.where(trials["contrastLeft"].notna(), -trials["contrastLeft"], 0)
        )
        sc_feat = np.repeat(signed_c[:, None], n_bins, axis=1)
        features.append(sc_feat[:, :, None])
        feature_names.append("signed_contrast")

    # 8. Reward / feedback (trial-constant)
    if "feedbackType" in trials.columns:
        fb = trials["feedbackType"].values
        fb_feat = np.repeat(fb[:, None], n_bins, axis=1)
        features.append(fb_feat[:, :, None])
        feature_names.append("feedback")

    # 9. Block probability (trial-constant)
    if "probabilityLeft" in trials.columns:
        block = trials["probabilityLeft"].values
        block_feat = np.repeat(block[:, None], n_bins, axis=1)
        features.append(block_feat[:, :, None])
        feature_names.append("block_prob")

    if not features:
        return None, None, None, None

    X = np.concatenate(features, axis=2)  # (n_trials, n_bins, n_features)

    if drop_features:
        keep = [i for i, n in enumerate(feature_names) if n not in drop_features]
        X = X[:, :, keep]
        feature_names = [feature_names[i] for i in keep]

    return X, y, feature_names, n_neurons_per_probe


# ═══════════════════════════════════════════════════════════════════════════
# Cross-validated RRR fitting with rank sweep
# ═══════════════════════════════════════════════════════════════════════════

def fit_session(X, y, ranks, n_folds=5, l2_values=(0.1, 1.0, 10.0, 100.0),
                smooth_sigma=2, min_fr=0.5, bin_size=DEFAULT_BIN_SIZE):
    """
    Fit RRR with cross-validation over ranks and L2 for one session.

    Parameters
    ----------
    X : (n_trials, n_bins, n_features)
    y : (n_trials, n_bins, n_neurons)
    ranks : list of int
    l2_values : tuple of float, L2 penalties to sweep
    min_fr : float, minimum mean firing rate (Hz) to keep a neuron
    bin_size : float, bin size in seconds (for BPS computation)
    """
    n_trials, n_bins, n_feat = X.shape
    _, _, n_neurons_orig = y.shape
    trial_len = (TRIAL_WINDOW[1] - TRIAL_WINDOW[0])

    # Smooth spike counts
    y_smooth = gaussian_filter1d(y.astype(np.float64), smooth_sigma, axis=1)

    # Filter neurons by minimum firing rate
    mean_fr = y.sum(axis=(0, 1)) / (n_trials * trial_len)
    good_neurons = mean_fr >= min_fr
    y_smooth = y_smooth[:, :, good_neurons]
    y_raw = y[:, :, good_neurons].astype(np.float64)  # raw counts, same neurons (for comparable metrics)
    n_neurons = y_smooth.shape[2]
    if n_neurons < 10:
        return None

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    trial_indices = np.arange(n_trials)

    # Joint sweep over rank and L2
    results_by_rank = {}
    best_score = -np.inf
    best_rank = ranks[0]
    best_l2 = l2_values[0]

    for rank in ranks:
        rank_best_r2 = -np.inf
        rank_best_l2 = l2_values[0]
        rank_best_std = 0
        rank_best_bps = np.nan
        rank_best_r2_raw = np.nan
        rank_best_bps_raw = np.nan

        for l2 in l2_values:
            fold_r2s = []
            fold_bps = []
            fold_r2s_raw = []
            fold_bps_raw = []
            for train_idx, test_idx in kf.split(trial_indices):
                X_train = X[train_idx].reshape(-1, n_feat)
                X_test = X[test_idx].reshape(-1, n_feat)
                y_train = y_smooth[train_idx].reshape(-1, n_neurons)
                y_test = y_smooth[test_idx].reshape(-1, n_neurons)
                y_test_raw = y_raw[test_idx].reshape(-1, n_neurons)

                X_mean = X_train.mean(axis=0, keepdims=True)
                X_std = np.clip(X_train.std(axis=0, keepdims=True), 1e-8, None)
                X_train = (X_train - X_mean) / X_std
                X_test = (X_test - X_mean) / X_std

                X_train = np.hstack([X_train, np.ones((X_train.shape[0], 1))])
                X_test = np.hstack([X_test, np.ones((X_test.shape[0], 1))])

                B_rr, _, _, _ = fit_rrr(X_train, y_train, rank, l2=l2)
                y_pred = predict_rrr(X_test, B_rr)
                y_pred_clip = np.clip(y_pred, 1e-3, None)  # for BPS on raw counts
                m = compute_metrics(y_test, y_pred, bin_size_sec=bin_size)
                fold_r2s.append(m["r2_mean"])
                fold_bps.append(m.get("bps_mean", np.nan))
                # Same model, evaluated on raw test counts (apples-to-apples with TCN)
                m_raw = compute_metrics(y_test_raw, y_pred_clip, bin_size_sec=bin_size)
                fold_r2s_raw.append(m_raw["r2_mean"])
                fold_bps_raw.append(m_raw.get("bps_mean", np.nan))

            mean_r2 = np.mean(fold_r2s)
            if mean_r2 > rank_best_r2:
                rank_best_r2 = mean_r2
                rank_best_l2 = l2
                rank_best_std = np.std(fold_r2s)
                rank_best_bps = np.nanmean(fold_bps)
                rank_best_r2_raw = np.nanmean(fold_r2s_raw)
                rank_best_bps_raw = np.nanmean(fold_bps_raw)

        results_by_rank[rank] = {
            "r2_mean": rank_best_r2,
            "r2_std": rank_best_std,
            "bps_mean": rank_best_bps,
            "best_l2": rank_best_l2,
            "r2_mean_raw": rank_best_r2_raw,
            "bps_mean_raw": rank_best_bps_raw,
        }
        if rank_best_r2 > best_score:
            best_score = rank_best_r2
            best_rank = rank
            best_l2 = rank_best_l2

    # Fit final model on all data
    X_all = X.reshape(-1, n_feat)
    y_all = y_smooth.reshape(-1, n_neurons)
    X_mean = X_all.mean(axis=0, keepdims=True)
    X_std = np.clip(X_all.std(axis=0, keepdims=True), 1e-8, None)
    X_all = (X_all - X_mean) / X_std
    X_all = np.hstack([X_all, np.ones((X_all.shape[0], 1))])
    B_rr, U, S, Vt = fit_rrr(X_all, y_all, best_rank, l2=best_l2)

    y_pred_all = predict_rrr(X_all, B_rr)
    final_metrics = compute_metrics(y_all, y_pred_all, bin_size_sec=bin_size)
    best_bps = results_by_rank[best_rank].get("bps_mean", np.nan)
    best_r2_raw = results_by_rank[best_rank].get("r2_mean_raw", np.nan)
    best_bps_raw = results_by_rank[best_rank].get("bps_mean_raw", np.nan)

    return {
        "results_by_rank": results_by_rank,
        "best_rank": best_rank,
        "best_l2": best_l2,
        "best_r2": best_score,
        "best_bps": best_bps,
        "best_r2_raw": best_r2_raw,
        "best_bps_raw": best_bps_raw,
        "bps_per_neuron": final_metrics.get("bps_per_neuron", np.array([])),
        "r2_per_neuron": final_metrics.get("r2_per_neuron", np.array([])),
        "mean_fr_per_neuron": mean_fr[good_neurons],
        "singular_values": S,
        "B_rr": B_rr,
        "U": U,
        "Vt": Vt,
        "n_neurons": n_neurons,
        "n_neurons_orig": n_neurons_orig,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Run across all sessions
# ═══════════════════════════════════════════════════════════════════════════

def run_all_sessions(ranks, bin_size, min_label, smooth_sigma,
                     l2_values=(0.1, 1.0, 10.0, 100.0), align_event=DEFAULT_ALIGN,
                     drop_features=None):
    """Fit RRR across all chronic sessions."""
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
                alf_dir, bin_size, TRIAL_WINDOW, min_label, align_event=align_event,
                drop_features=drop_features,
            )
            if X is None:
                print(f"  SKIPPED (missing data)")
                continue

            n_trials, n_bins, n_feat = X.shape
            n_neurons = y.shape[2]
            print(f"  X shape: ({n_trials}, {n_bins}, {n_feat}) — "
                  f"(trials, time_bins, features)")
            print(f"  y shape: ({n_trials}, {n_bins}, {n_neurons}) — "
                  f"(trials, time_bins, neurons)")
            print(f"  RRR input: X reshaped to ({n_trials*n_bins}, {n_feat}), "
                  f"y reshaped to ({n_trials*n_bins}, {n_neurons})")
            print(f"  Features ({n_feat}): {feat_names}")
            print(f"  Neurons per probe: {n_per_probe}")

            if n_neurons < 10:
                print(f"  SKIPPED (too few neurons: {n_neurons})")
                continue

            # Cap ranks at number of features
            valid_ranks = [r for r in ranks if r <= n_feat]
            if not valid_ranks:
                valid_ranks = [min(ranks)]

            result = fit_session(X, y, valid_ranks, smooth_sigma=smooth_sigma,
                                l2_values=l2_values, bin_size=bin_size)
            if result is None:
                print(f"  SKIPPED (too few active neurons after filtering)")
                continue

            # Feature ablation: drop each feature and measure R² drop
            ablation = {}
            for fi, fname in enumerate(feat_names):
                keep = [j for j in range(n_feat) if j != fi]
                X_ablated = X[:, :, keep]
                ab_ranks = [r for r in valid_ranks if r <= len(keep)]
                if not ab_ranks:
                    ab_ranks = [1]
                ab_result = fit_session(X_ablated, y, ab_ranks,
                                        smooth_sigma=smooth_sigma,
                                        bin_size=bin_size)
                if ab_result is not None:
                    ablation[fname] = {
                        "r2_without": ab_result["best_r2"],
                        "r2_drop": result["best_r2"] - ab_result["best_r2"],
                        "bps_without": ab_result["best_bps"],
                        "bps_drop": result["best_bps"] - ab_result["best_bps"],
                    }
            result["ablation"] = ablation

            result["date"] = date_dir.name
            result["session"] = session_dir.name
            result["session_date"] = session_date
            result["n_trials"] = n_trials
            result["n_neurons"] = result["n_neurons"]
            result["n_features"] = n_feat
            result["feature_names"] = feat_names
            result["n_per_probe"] = n_per_probe

            print(f"  Best rank: {result['best_rank']} (L2={result['best_l2']}), "
                  f"R²: {result['best_r2']:.4f}, BPS: {result['best_bps']:.4f}")
            print(f"  Singular values: {result['singular_values'][:5].round(3)}")
            if ablation:
                top = sorted(ablation.items(), key=lambda x: -x[1]["r2_drop"])
                print(f"  Feature ablation (R² drop): " +
                      ", ".join(f"{k}={v['r2_drop']:+.4f}" for k, v in top))

            all_results.append(result)

            # Checkpoint: save after each session
            _save_checkpoint(all_results)

    return all_results


def _make_serializable(obj):
    """Convert numpy types to Python native for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_serializable(v) for v in obj]
    return obj


def _save_checkpoint(all_results):
    """Save intermediate results as JSON checkpoint."""
    ckpt_path = OUTPUT_DIR / "rrr_checkpoint.json"
    data = _make_serializable(all_results)
    with open(ckpt_path, "w") as f:
        json.dump(data, f)


def _load_checkpoint(ckpt_path=None):
    """Load results from checkpoint file."""
    if ckpt_path is None:
        ckpt_path = OUTPUT_DIR / "rrr_checkpoint.json"
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        print(f"No checkpoint found at {ckpt_path}")
        return None
    with open(ckpt_path) as f:
        data = json.load(f)
    for r in data:
        r["singular_values"] = np.array(r["singular_values"])
        r["B_rr"] = np.array(r["B_rr"])
        r["U"] = np.array(r["U"])
        r["Vt"] = np.array(r["Vt"])
        if "session_date" in r and isinstance(r["session_date"], str):
            r["session_date"] = datetime.fromisoformat(r["session_date"])
        if "results_by_rank" in r:
            r["results_by_rank"] = {
                int(k): v for k, v in r["results_by_rank"].items()
            }
    print(f"Loaded checkpoint with {len(data)} sessions from {ckpt_path}")
    return data


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

def plot_results(all_results, ranks):
    """Generate all analysis plots."""
    all_results = filter_bad_sessions(all_results)
    dates = [r["date"] for r in all_results]
    x = range(len(dates))

    # ── Plot 1: Encoding quality over sessions ──────────────────────────
    fig, axes = plt.subplots(4, 1, figsize=(16, 16), sharex=True)

    ax = axes[0]
    r2s = [r["best_r2"] for r in all_results]
    ax.plot(x, r2s, "o-", color="#1565C0", linewidth=2, markersize=5)
    ax.set_ylabel("R² (cross-validated)", fontsize=11)
    ax.set_title("RRR Encoding Quality Over Sessions (Mouse MM008)", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    bps_vals = [r.get("best_bps", np.nan) for r in all_results]
    ax.plot(x, bps_vals, "o-", color="#756bb1", linewidth=2, markersize=5)
    ax.set_ylabel("BPS (cross-validated)", fontsize=11)
    ax.set_title("Bits Per Spike Over Sessions", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    best_ranks = [r["best_rank"] for r in all_results]
    ax.plot(x, best_ranks, "s-", color="#E65100", linewidth=2, markersize=6)
    ax.set_ylabel("Best rank (CV)", fontsize=11)
    ax.set_title("Optimal Rank Over Sessions", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    ax = axes[3]
    n_neurons = [r["n_neurons"] for r in all_results]
    ax.bar(x, n_neurons, color="#43A047", alpha=0.7, edgecolor="white")
    ax.set_ylabel("# neurons", fontsize=11)
    ax.set_title("Number of Neurons Per Session", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")

    ax.set_xticks(x)
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "encoding_quality_over_sessions.png", dpi=150, bbox_inches="tight")
    print(f"Saved: encoding_quality_over_sessions.png")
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
    ax.set_ylabel("Rank", fontsize=11)
    ax.set_xlabel("Session date", fontsize=11)
    ax.set_title("R² by Rank × Session (higher = better encoding)", fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8, label="R² (CV)")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "rank_sweep_heatmap.png", dpi=150, bbox_inches="tight")
    print(f"Saved: rank_sweep_heatmap.png")
    plt.close()

    # ── Plot 3: Singular value spectrum over sessions ───────────────────
    fig, ax = plt.subplots(figsize=(16, 6))
    n_sv = min(10, min(len(r["singular_values"]) for r in all_results))
    sv_matrix = np.array([r["singular_values"][:n_sv] for r in all_results]).T
    # Normalize per session
    sv_norm = sv_matrix / sv_matrix.sum(axis=0, keepdims=True)

    for i in range(n_sv):
        alpha = 1.0 if i < 5 else 0.4
        ax.plot(x, sv_norm[i], "o-", label=f"SV {i+1}", alpha=alpha, markersize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)
    ax.set_ylabel("Normalized singular value", fontsize=11)
    ax.set_title("Singular Value Spectrum Over Sessions (fraction of total)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, ncol=5, loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "singular_values_over_sessions.png", dpi=150, bbox_inches="tight")
    print(f"Saved: singular_values_over_sessions.png")
    plt.close()

    # ── Plot 4: Singular vectors (feature loadings) across sessions ─────
    n_sv_plot = min(5, min(len(r["singular_values"]) for r in all_results))
    all_feat_names_sv = all_results[0]["feature_names"]
    n_feat_sv = len(all_feat_names_sv)

    fig, axes = plt.subplots(n_sv_plot, 1, figsize=(16, 4 * n_sv_plot), sharex=True)
    if n_sv_plot == 1:
        axes = [axes]
    for k in range(n_sv_plot):
        ax = axes[k]
        loading_matrix = np.full((n_feat_sv, len(all_results)), np.nan)
        for j, res in enumerate(all_results):
            u = np.array(res["U"])
            if u.shape[0] - 1 >= n_feat_sv and u.shape[1] > k:
                vec = u[:n_feat_sv, k]
                # Sign-flip for consistency: align to first session
                if j > 0 and not np.isnan(loading_matrix[:, 0]).all():
                    ref = loading_matrix[:, 0]
                    if np.dot(vec, ref[~np.isnan(ref)]) < 0:
                        vec = -vec
                loading_matrix[:, j] = vec

        for i, fname in enumerate(all_feat_names_sv):
            vals = loading_matrix[i]
            valid = ~np.isnan(vals)
            ax.plot(np.array(list(x))[valid], vals[valid], "o-",
                    label=fname, linewidth=1.5, markersize=4, alpha=0.8)
        ax.set_ylabel(f"SV {k+1} loading", fontsize=10)
        ax.set_title(f"Left Singular Vector {k+1} — Feature Loadings Across Sessions",
                     fontsize=12, fontweight="bold")
        ax.legend(fontsize=6, ncol=4, loc="best", framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="gray", linestyle="--", alpha=0.3)

    axes[-1].set_xticks(list(x))
    axes[-1].set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    axes[-1].set_xlabel("Session date", fontsize=11)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "singular_vectors_over_sessions.png", dpi=150, bbox_inches="tight")
    print(f"Saved: singular_vectors_over_sessions.png")
    plt.close()

    # ── Plot 4b: Singular vector heatmaps (features × sessions) — clearer than 21 lines
    loading_mats = []
    for k in range(n_sv_plot):
        lm = np.full((n_feat_sv, len(all_results)), np.nan)
        for j, res in enumerate(all_results):
            u = np.array(res["U"])
            if u.shape[0] - 1 >= n_feat_sv and u.shape[1] > k:
                vec = u[:n_feat_sv, k].astype(float)
                if j > 0 and not np.isnan(lm[:, 0]).all():
                    ref = lm[:, 0]
                    if np.dot(vec[~np.isnan(ref)], ref[~np.isnan(ref)]) < 0:
                        vec = -vec
                lm[:, j] = vec
        loading_mats.append(lm)

    fig, axes = plt.subplots(n_sv_plot, 1, figsize=(16, 3 * n_sv_plot), sharex=True)
    if n_sv_plot == 1:
        axes = [axes]
    v = max(abs(np.nanmin([lm.min() for lm in loading_mats])),
            abs(np.nanmax([lm.max() for lm in loading_mats])), 0.01)
    for k, ax in enumerate(axes):
        im = ax.imshow(loading_mats[k], aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v,
                       interpolation="nearest")
        ax.set_yticks(range(n_feat_sv))
        ax.set_yticklabels(all_feat_names_sv, fontsize=8)
        ax.set_ylabel("Feature", fontsize=10)
        ax.set_title(f"SV{k+1} — Feature loadings across sessions (red = +, blue = −)",
                     fontsize=12, fontweight="bold")
        step = max(1, len(dates) // 12)
        ax.set_xticks(range(0, len(dates), step))
        ax.set_xticklabels([dates[i] for i in range(0, len(dates), step)],
                           rotation=45, ha="right", fontsize=7)
        plt.colorbar(im, ax=ax, shrink=0.8, label="Loading")
    axes[-1].set_xlabel("Session date", fontsize=11)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "singular_vectors_heatmap.png", dpi=150, bbox_inches="tight")
    print(f"Saved: singular_vectors_heatmap.png")
    plt.close()

    # ── Plot 4c: Singular vector stability (correlation with session 0)
    fig, ax = plt.subplots(figsize=(14, 5))
    for k in range(n_sv_plot):
        lm = loading_mats[k]
        ref = lm[:, 0]
        valid_ref = ~np.isnan(ref)
        stab = []
        for j in range(lm.shape[1]):
            vj = lm[:, j]
            valid = valid_ref & ~np.isnan(vj)
            if valid.sum() >= 3:
                r = np.corrcoef(ref[valid], vj[valid])[0, 1]
                stab.append(r)
            else:
                stab.append(np.nan)
        ax.plot(x, stab, "o-", label=f"SV{k+1}", linewidth=2, markersize=4)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xticks(list(x)[::max(1, len(x) // 12)])
    ax.set_xticklabels([dates[i] for i in range(0, len(dates), max(1, len(dates) // 12))],
                       rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("Session date", fontsize=11)
    ax.set_ylabel("Correlation with session 1", fontsize=11)
    ax.set_title("Singular vector stability across days (same encoding axis?)",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-0.2, 1.05)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "singular_vectors_stability.png", dpi=150, bbox_inches="tight")
    print(f"Saved: singular_vectors_stability.png")
    plt.close()

    # ── Plot 5: Feature importance (from B_rr weights) ──────────────────
    # Collect feature importance across sessions
    all_feat_names = all_results[0]["feature_names"]
    n_feat = len(all_feat_names)
    importance_matrix = np.zeros((n_feat, len(all_results)))

    for j, res in enumerate(all_results):
        B = res["B_rr"]
        # Feature importance = sum of squared weights per feature (exclude bias)
        feat_importance = (B[:-1, :] ** 2).sum(axis=1)
        feat_importance = feat_importance / feat_importance.sum()
        if len(feat_importance) == n_feat:
            importance_matrix[:, j] = feat_importance

    fig, ax = plt.subplots(figsize=(16, 6))
    bottom = np.zeros(len(all_results))
    colors = plt.cm.Set2(np.linspace(0, 1, n_feat))
    for i, fname in enumerate(all_feat_names):
        ax.bar(x, importance_matrix[i], bottom=bottom, color=colors[i],
               label=fname, edgecolor="white", linewidth=0.3)
        bottom += importance_matrix[i]

    ax.set_xticks(x)
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)
    ax.set_ylabel("Relative feature importance", fontsize=11)
    ax.set_title("Feature Importance Over Sessions (from RRR weights)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_importance_over_sessions.png", dpi=150, bbox_inches="tight")
    print(f"Saved: feature_importance_over_sessions.png")
    plt.close()

    # ── Plot 6: Feature ablation (R² drop when removing each feature) ───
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
        ax.plot(np.array(list(x))[valid], vals[valid], "o-", color=colors[i],
                label=fname, linewidth=2, markersize=5, alpha=0.85)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.4)
    ax.set_xticks(list(x))
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)
    ax.set_ylabel("R² drop when feature removed", fontsize=11)
    ax.set_title("Feature Ablation Analysis: Unique Contribution Per Feature Over Sessions",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_ablation_over_sessions.png", dpi=150, bbox_inches="tight")
    print(f"Saved: feature_ablation_over_sessions.png")
    plt.close()

    # ── Plot 7: Grouped feature importance — learning interpretation ──
    FEATURE_GROUPS = {
        "Movement (continuous)": ["wheel_velocity", "motion_energy_left", "motion_energy_right",
                                  "paw_speed_l_l", "paw_speed_r_l", "paw_speed_l_r", "paw_speed_r_r",
                                  "nose_speed_l", "nose_speed_r"],
        "Paw states": [f"paw_{p}_{s}" for p in ["r", "l"]
                       for s in ["still", "move", "wheel_turn", "groom"]],
        "Task variables": ["signed_contrast", "feedback", "block_prob"],
        "Decision": ["choice"],
    }
    group_colors = {"Movement (continuous)": "#1f77b4", "Paw states": "#ff7f0e",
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
    ax.set_title("Feature Group Importance Over Learning — Movement vs Task vs Decision",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_group_importance_learning.png", dpi=150, bbox_inches="tight")
    print(f"Saved: feature_group_importance_learning.png")
    plt.close()

    # ── Plot 8: Behavioral feature correlation across sessions ────────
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
                    fontsize=6, color="white" if abs(corr[i,j]) > 0.5 else "black")
    ax.set_title("Feature Importance Correlation Across Sessions",
                 fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_correlation_across_sessions.png", dpi=150, bbox_inches="tight")
    print(f"Saved: feature_correlation_across_sessions.png")
    plt.close()


def save_summary(all_results):
    """Save a summary CSV of results across sessions."""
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
            "best_r2_raw": r.get("best_r2_raw", np.nan),
            "best_bps_raw": r.get("best_bps_raw", np.nan),
        }
        for rank, metrics in r["results_by_rank"].items():
            row[f"r2_rank{rank}"] = metrics["r2_mean"]
        for i, s in enumerate(r["singular_values"][:10]):
            row[f"sv_{i+1}"] = s
        for k, v in r.get("n_per_probe", {}).items():
            row[f"neurons_{k}"] = v
        for fname, abl in r.get("ablation", {}).items():
            row[f"ablation_{fname}"] = abl["r2_drop"]
        records.append(row)

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_DIR / "rrr_session_summary.csv", index=False)
    print(f"Saved: rrr_session_summary.csv")
    return df


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit RRR encoding models across chronic sessions")
    parser.add_argument("--min_label", type=float, default=DEFAULT_MIN_LABEL,
                        help="Minimum cluster quality label (0-1)")
    parser.add_argument("--bin_size", type=float, default=DEFAULT_BIN_SIZE,
                        help="Bin size in seconds")
    parser.add_argument("--ranks", type=str, default="1,2,3,5,7,10,15",
                        help="Comma-separated list of ranks to sweep")
    parser.add_argument("--smooth_sigma", type=float, default=DEFAULT_SMOOTH_SIGMA,
                        help="Gaussian smoothing sigma in bins")
    parser.add_argument("--l2", type=str, default="0.1,1.0,10.0,100.0",
                        help="Comma-separated L2 values to sweep")
    parser.add_argument("--align", type=str, default=DEFAULT_ALIGN,
                        help="Trial alignment event (feedback_times, stimOn_times, firstMovement_times)")
    parser.add_argument("--tmin", type=float, default=None,
                        help="Trial window start (s), e.g. -0.5 for movement onset")
    parser.add_argument("--tmax", type=float, default=None,
                        help="Trial window end (s), e.g. 1.0 for movement onset")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Override output directory")
    parser.add_argument("--plot_only", action="store_true",
                        help="Skip fitting; load checkpoint and regenerate plots/summary")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint file (for --plot_only)")
    parser.add_argument("--drop_features", type=str, default=None,
                        help="Comma-separated feature names to drop (e.g. motion_energy_right)")
    args = parser.parse_args()

    ranks = [int(r) for r in args.ranks.split(",")]
    l2_values = tuple(float(v) for v in args.l2.split(","))

    if args.tmin is not None or args.tmax is not None:
        import fit_rrr_chronic as _self
        tmin = args.tmin if args.tmin is not None else TRIAL_WINDOW[0]
        tmax = args.tmax if args.tmax is not None else TRIAL_WINDOW[1]
        _self.TRIAL_WINDOW = (tmin, tmax)
        TRIAL_WINDOW = (tmin, tmax)

    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Set up logging to both file and stdout
    LOG_DIR = DATA_ROOT / "logs"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"rrr_chronic_{timestamp}.log"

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
    log.info("RRR Encoding Model — Chronic Recording Analysis")
    log.info("=" * 60)
    log.info(f"  Align event: {args.align}")
    log.info(f"  Window: {TRIAL_WINDOW} seconds relative to {args.align}")
    log.info(f"  Bin size: {args.bin_size}s ({int(round((TRIAL_WINDOW[1]-TRIAL_WINDOW[0])/args.bin_size))} bins)")
    log.info(f"  Ranks: {ranks}")
    log.info(f"  L2 values: {l2_values}")
    log.info(f"  Min cluster label: {args.min_label}")
    log.info(f"  Smooth sigma: {args.smooth_sigma} bins")
    log.info(f"  Output: {OUTPUT_DIR}")
    log.info(f"  Log: {log_path}")
    log.info("=" * 60)

    if args.plot_only:
        all_results = _load_checkpoint(args.checkpoint)
        if all_results is None:
            log.error("Cannot plot: no checkpoint found. Run without --plot_only first.")
            sys.exit(1)
    else:
        drop_features = (
            [f.strip() for f in args.drop_features.split(",")]
            if args.drop_features else None
        )
        all_results = run_all_sessions(
            ranks, args.bin_size, args.min_label, args.smooth_sigma,
            l2_values=l2_values, align_event=args.align,
            drop_features=drop_features,
        )

    log.info(f"\n\n{'='*60}")
    log.info(f"Completed {len(all_results)} sessions")
    log.info(f"{'='*60}")

    summary_df = save_summary(all_results)
    plot_results(all_results, ranks)

    log.info(f"\nAll outputs saved to: {OUTPUT_DIR}")
    log.info(f"Log saved to: {log_path}")
    log.info("Done!")
