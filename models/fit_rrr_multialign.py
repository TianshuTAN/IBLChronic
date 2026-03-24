"""
Multi-Alignment RRR: simultaneous stim-, movement-, and feedback-aligned encoding model.

Design:
    Y(t) = B_stim @ X_stim(t) + B_move @ X_move(t) + B_feed @ X_feed(t)

All features are mapped to a master stim-aligned axis (-0.5 to +2.0s, 50ms bins → 50 bins).
Per-alignment features are extracted in a ±event_window around each event and placed at the
correct offset in the master timeline.  Trials with missing events (e.g. no movement) get a
zero block for that alignment.

After fitting a single RRR on X_combined = [X_stim | X_move | X_feed], the weight matrix
B_rr is split into 3 × n_feat blocks for interpretability.

Usage:
    python fit_rrr_multialign.py [--ranks 1,2,3,5,10] [--tmin -0.5] [--tmax 2.0]
                                  [--event_window 0.5] [--drop_features motion_energy_right]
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
from scipy.interpolate import interp1d
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings("ignore")

from fit_rrr_chronic import (
    DATA_ROOT, SUBJECT_DIR, DEFAULT_BIN_SIZE, DEFAULT_SMOOTH_SIGMA,
    DEFAULT_MIN_LABEL,
    load_session_data, fit_rrr, predict_rrr, _make_serializable,
    poisson_log_likelihood, filter_bad_sessions, _BAD_SESSIONS,
    load_spikes, bin_spikes_trial_aligned, interp_continuous_to_trials,
)
from brainbox.behavior.dlc import get_speed, likelihood_threshold

OUTPUT_DIR = DATA_ROOT / "results" / "rrr_multialign_v1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MASTER_TMIN = -0.5
MASTER_TMAX = 2.0
DEFAULT_EVENT_WINDOW = 0.5   # ±0.5s around each event


# ═══════════════════════════════════════════════════════════════════════════
# Data loading: build multi-alignment feature tensor
# ═══════════════════════════════════════════════════════════════════════════

def _build_event_block(continuous_feat_name_pairs, stim_on, event_times,
                       event_window, master_tmin, bin_size, n_bins_master,
                       n_trials):
    """
    Build a feature block (n_trials, n_bins_master, n_feat_continuous) for one
    alignment event.

    For each trial, continuous features are interpolated in [event - window, event + window]
    and placed into the correct offset bins of the master timeline.

    Trials where event_times[i] is NaN get a zero block.

    Parameters
    ----------
    continuous_feat_name_pairs : list of (times_array, values_array, name)
    stim_on : (n_trials,) — master-timeline anchor (t=0 in master frame)
    event_times : (n_trials,) — event timestamps; NaN = missing
    event_window : float — half-width around event (s)
    master_tmin : float — start of master window relative to stim_on
    bin_size : float
    n_bins_master : int
    n_trials : int

    Returns
    -------
    block : (n_trials, n_bins_master, n_feat)
    feat_names : list of str
    """
    n_feat = len(continuous_feat_name_pairs)
    block = np.zeros((n_trials, n_bins_master, n_feat), dtype=np.float32)
    feat_names = [pair[2] for pair in continuous_feat_name_pairs]

    event_n_bins = int(round(2 * event_window / bin_size))
    event_bin_centers = np.linspace(
        -event_window + bin_size / 2,
        event_window - bin_size / 2,
        event_n_bins,
    )

    for fi, (feat_times, feat_vals, _) in enumerate(continuous_feat_name_pairs):
        if len(feat_times) < 2:
            continue
        valid_mask = ~np.isnan(feat_vals)
        if valid_mask.sum() < 2:
            continue
        interp_fn = interp1d(
            feat_times[valid_mask], feat_vals[valid_mask],
            kind="linear", bounds_error=False, fill_value=0.0,
        )

        for i in range(n_trials):
            evt = event_times[i]
            if np.isnan(evt):
                continue  # leave zeros

            # Absolute time of event-centered bin centers
            abs_bin_centers = evt + event_bin_centers

            # Map to master-frame bin indices
            master_bin_indices = np.round(
                (abs_bin_centers - (stim_on[i] + master_tmin)) / bin_size
            ).astype(int)

            vals = interp_fn(abs_bin_centers)

            for b_evt, b_master in enumerate(master_bin_indices):
                if 0 <= b_master < n_bins_master:
                    block[i, b_master, fi] += vals[b_evt]

    return block, feat_names


def load_multialign_session(alf_dir, bin_size, master_tmin, master_tmax,
                             event_window, min_label, drop_features=None):
    """
    Load a single session and build multi-alignment feature tensor.

    Returns
    -------
    X_combined : (n_trials, n_bins_master, 3 * n_feat_continuous)
    y           : (n_trials, n_bins_master, n_neurons)
    feat_names  : list of str  (len = 3 * n_feat_continuous)
    n_neurons_per_probe : dict
    block_sizes : (n_feat_stim, n_feat_move, n_feat_feed) — for post-hoc B split
    """
    trials_path = alf_dir / "_ibl_trials.table.pqt"
    if not trials_path.exists():
        return None, None, None, None, None

    trials = pd.read_parquet(trials_path)

    # Require stimOn; drop trials without it or with choice==0
    valid = trials["stimOn_times"].notna()
    if "choice" in trials.columns:
        valid &= trials["choice"] != 0
    trials = trials[valid].reset_index(drop=True)
    if len(trials) < 50:
        return None, None, None, None, None

    stim_on = trials["stimOn_times"].values
    move_on = trials["firstMovement_times"].values if "firstMovement_times" in trials.columns \
              else np.full(len(trials), np.nan)
    feed_on = trials["feedback_times"].values if "feedback_times" in trials.columns \
              else np.full(len(trials), np.nan)

    n_trials = len(trials)
    master_window = (master_tmin, master_tmax)
    n_bins_master = int(round((master_tmax - master_tmin) / bin_size))

    # ── Load spikes (aligned to stim_on, master window) ──────────────────
    all_spike_times, all_spike_clusters, cluster_offset = [], [], 0
    n_neurons_per_probe = {}
    for probe_dir in sorted(alf_dir.glob("probe*")):
        st, sc, n_c = load_spikes(alf_dir, probe_dir.name, min_label)
        if st is None or n_c == 0:
            continue
        sc = sc + cluster_offset
        all_spike_times.append(st)
        all_spike_clusters.append(sc)
        n_neurons_per_probe[probe_dir.name] = n_c
        cluster_offset += n_c

    if not all_spike_times:
        return None, None, None, None, None

    spike_times = np.concatenate(all_spike_times)
    spike_clusters = np.concatenate(all_spike_clusters)
    sort_idx = np.argsort(spike_times)
    spike_times = spike_times[sort_idx]
    spike_clusters = spike_clusters[sort_idx]

    y = bin_spikes_trial_aligned(
        spike_times, spike_clusters, cluster_offset,
        stim_on, bin_size, master_window,
    )

    # ── Build continuous feature time-series list ────────────────────────
    # We build the same continuous features as load_session_data (wheel + cameras)
    # and will pass them to _build_event_block three times (stim / move / feed).
    continuous_features = []   # list of (times_array, values_1d, name)

    # Wheel velocity
    wt_path = alf_dir / "_ibl_wheel.timestamps.npy"
    wp_path = alf_dir / "_ibl_wheel.position.npy"
    if wt_path.exists() and wp_path.exists():
        wt = np.load(wt_path).flatten()
        wp = np.load(wp_path).flatten()
        dt = np.clip(np.diff(wt), 1e-6, None)
        wv = np.abs(np.diff(wp) / dt)
        continuous_features.append((wt[:-1], wv, "wheel_velocity"))

    # Motion energy — left camera
    me_l_path = alf_dir / "leftCamera.ROIMotionEnergy.npy"
    me_l_times = alf_dir / "_ibl_leftCamera.times.npy"
    if me_l_path.exists() and me_l_times.exists():
        me = np.load(me_l_path).flatten()
        mt = np.load(me_l_times).flatten()
        if len(me) == len(mt):
            continuous_features.append((mt, me, "motion_energy_left"))

    # Motion energy — right camera (dropped if in drop_features)
    if not (drop_features and "motion_energy_right" in drop_features):
        me_r_path = alf_dir / "rightCamera.ROIMotionEnergy.npy"
        me_r_times = alf_dir / "_ibl_rightCamera.times.npy"
        if me_r_path.exists() and me_r_times.exists():
            me = np.load(me_r_path).flatten()
            mt = np.load(me_r_times).flatten()
            if len(me) == len(mt):
                continuous_features.append((mt, me, "motion_energy_right"))

    # Paw / nose speeds from Lightning Pose
    for cam_side in ["left", "right"]:
        lp_path  = alf_dir / f"_ibl_{cam_side}Camera.lightningPose.pqt"
        lp_times = alf_dir / f"_ibl_{cam_side}Camera.times.npy"
        if lp_path.exists() and lp_times.exists():
            lp_df = pd.read_parquet(lp_path)
            lp_t  = np.load(lp_times).flatten()
            if len(lp_df) != len(lp_t):
                continue
            lp_thresh = likelihood_threshold(lp_df, threshold=0.9)
            for feature, fname in [
                ("paw_l",    f"paw_speed_l_{cam_side[0]}"),
                ("paw_r",    f"paw_speed_r_{cam_side[0]}"),
                ("nose_tip", f"nose_speed_{cam_side[0]}"),
            ]:
                if drop_features and fname in drop_features:
                    continue
                speed = get_speed(lp_thresh, lp_t, cam_side, feature=feature)
                speed = np.abs(np.nan_to_num(speed, nan=0.0))
                continuous_features.append((lp_t, speed, fname))

    if not continuous_features:
        return None, None, None, None, None

    # ── Build per-alignment blocks ────────────────────────────────────────
    X_stim, names_stim = _build_event_block(
        continuous_features, stim_on, stim_on,
        event_window, master_tmin, bin_size, n_bins_master, n_trials,
    )
    X_move, names_move = _build_event_block(
        continuous_features, stim_on, move_on,
        event_window, master_tmin, bin_size, n_bins_master, n_trials,
    )
    X_feed, names_feed = _build_event_block(
        continuous_features, stim_on, feed_on,
        event_window, master_tmin, bin_size, n_bins_master, n_trials,
    )

    # Append block-suffixed names
    feat_names = (
        [f"{n}__stim" for n in names_stim] +
        [f"{n}__move" for n in names_move] +
        [f"{n}__feed" for n in names_feed]
    )
    block_sizes = (X_stim.shape[2], X_move.shape[2], X_feed.shape[2])

    X_combined = np.concatenate([X_stim, X_move, X_feed], axis=2)

    return X_combined, y, feat_names, n_neurons_per_probe, block_sizes


# ═══════════════════════════════════════════════════════════════════════════
# Cross-validated fitting (rank sweep)
# ═══════════════════════════════════════════════════════════════════════════

def _cv_sweep(X_flat, y_smooth, y_raw, ranks, l2_values, n_folds, bin_size,
              active_mask=None):
    """Sweep over ranks and L2; return best params and per-rank metrics.

    active_mask : boolean array of shape (n_samples,), True for rows where at
        least one non-bias feature is non-zero.  R² and BPS are evaluated only
        over these rows so that the long 'dead' bins in the multi-alignment
        master window (where X=0 between events) do not dilute the metrics.
        If None, all rows are used (backward-compatible).
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    n_samples = X_flat.shape[0]
    sample_indices = np.arange(n_samples)

    # Default: use every row
    if active_mask is None:
        active_mask = np.ones(n_samples, dtype=bool)

    results_by_rank = {}
    best_score = -np.inf
    best_rank = ranks[0]
    best_l2 = l2_values[0]
    best_bps = np.nan

    for rank in ranks:
        rank_best_r2 = -np.inf
        rank_best_l2 = l2_values[0]
        rank_best_bps = np.nan

        for l2 in l2_values:
            fold_r2s = []
            for train_idx, val_idx in kf.split(sample_indices):
                X_tr, X_val = X_flat[train_idx], X_flat[val_idx]
                y_tr, y_val = y_smooth[train_idx], y_smooth[val_idx]

                B, *_ = fit_rrr(X_tr, y_tr, rank, l2=l2)
                y_hat = predict_rrr(X_val, B)

                # Evaluate only on active (non-dead) validation bins
                act = active_mask[val_idx]
                y_val_a, y_hat_a = y_val[act], y_hat[act]
                ss_res = ((y_val_a - y_hat_a) ** 2).sum(axis=0)
                ss_tot = ((y_val_a - y_val_a.mean(axis=0)) ** 2).sum(axis=0)
                r2 = np.nanmean(1 - ss_res / np.clip(ss_tot, 1e-10, None))
                fold_r2s.append(r2)

            mean_r2 = np.nanmean(fold_r2s)
            if mean_r2 > rank_best_r2:
                rank_best_r2 = mean_r2
                rank_best_l2 = l2

        # Compute BPS with best L2 at this rank using full data for a rough estimate
        B_full, *_ = fit_rrr(X_flat, y_smooth, rank, l2=rank_best_l2)
        y_hat_full = predict_rrr(X_flat, B_full)
        # Restrict to active bins for both numerator and denominator
        y_hat_a  = y_hat_full[active_mask]
        y_raw_a  = y_raw[active_mask]
        bps_vals = poisson_log_likelihood(
            np.clip(y_hat_a, 1e-8, None), y_raw_a
        ).sum(axis=0) / np.clip(y_raw_a.sum(axis=0), 1, None)
        null_bps = poisson_log_likelihood(
            np.clip(y_raw_a.mean(axis=0, keepdims=True), 1e-8, None), y_raw_a
        ).sum(axis=0) / np.clip(y_raw_a.sum(axis=0), 1, None)
        rank_bps = np.nanmean((bps_vals - null_bps) / np.log(2))

        results_by_rank[rank] = {
            "r2_mean": rank_best_r2,
            "best_l2": rank_best_l2,
            "bps_mean": rank_bps,
        }

        if rank_best_r2 > best_score:
            best_score = rank_best_r2
            best_rank = rank
            best_l2 = rank_best_l2
            best_bps = rank_bps

    return results_by_rank, best_rank, best_l2, best_score, best_bps


def fit_session_multialign(X, y, ranks, smooth_sigma=DEFAULT_SMOOTH_SIGMA,
                            l2_values=(0.1, 1.0, 10.0, 100.0),
                            bin_size=DEFAULT_BIN_SIZE, min_fr=0.5):
    """Fit multi-alignment RRR on one session with CV rank sweep."""
    n_trials, n_bins, n_feat = X.shape
    trial_len = n_bins * bin_size

    # Smooth spikes
    y_smooth = gaussian_filter1d(y.astype(np.float64), smooth_sigma, axis=1)

    # Filter low-FR neurons
    mean_fr = y.sum(axis=(0, 1)) / (n_trials * trial_len)
    good = mean_fr >= min_fr
    y_smooth = y_smooth[:, :, good]
    y_raw = y[:, :, good].astype(np.float64)
    n_neurons = y_smooth.shape[2]
    if n_neurons < 10:
        return None

    # Flatten: (n_trials * n_bins, n_feat+1) with bias
    X_flat = X.reshape(-1, n_feat)
    X_flat = np.hstack([X_flat, np.ones((X_flat.shape[0], 1))])
    y_sm_flat = y_smooth.reshape(-1, n_neurons)
    y_raw_flat = y_raw.reshape(-1, n_neurons)

    # Rows where at least one non-bias feature is non-zero ("active" bins).
    # Dead bins (between event windows) have X[:,:-1]==0 and would dilute R²/BPS.
    active_mask = (X_flat[:, :-1] != 0).any(axis=1)
    if active_mask.sum() < 10:          # fallback: use all rows
        active_mask = np.ones(len(X_flat), dtype=bool)

    valid_ranks = [r for r in ranks if r <= n_feat]
    if not valid_ranks:
        valid_ranks = [min(ranks)]

    results_by_rank, best_rank, best_l2, best_r2, best_bps = _cv_sweep(
        X_flat, y_sm_flat, y_raw_flat, valid_ranks, l2_values, 5, bin_size,
        active_mask=active_mask,
    )

    # Final model on all data
    B_rr, U, S, Vt = fit_rrr(X_flat, y_sm_flat, best_rank, l2=best_l2)
    y_hat = predict_rrr(X_flat, B_rr)

    # Evaluate final metrics over active bins only
    y_sm_a   = y_sm_flat[active_mask]
    y_raw_a  = y_raw_flat[active_mask]
    y_hat_a  = y_hat[active_mask]

    ss_res = ((y_sm_a - y_hat_a) ** 2).sum(axis=0)
    ss_tot = ((y_sm_a - y_sm_a.mean(axis=0)) ** 2).sum(axis=0)
    r2_per_neuron_smooth = 1 - ss_res / np.clip(ss_tot, 1e-10, None)

    ss_res_raw = ((y_raw_a - y_hat_a) ** 2).sum(axis=0)
    ss_tot_raw = ((y_raw_a - y_raw_a.mean(axis=0)) ** 2).sum(axis=0)
    r2_per_neuron_raw = 1 - ss_res_raw / np.clip(ss_tot_raw, 1e-10, None)

    bps_per_neuron = poisson_log_likelihood(
        np.clip(y_hat_a, 1e-8, None), y_raw_a
    ).sum(axis=0) / np.clip(y_raw_a.sum(axis=0), 1, None)
    null_bps = poisson_log_likelihood(
        np.clip(y_raw_a.mean(axis=0, keepdims=True), 1e-8, None), y_raw_a
    ).sum(axis=0) / np.clip(y_raw_a.sum(axis=0), 1, None)
    bps_per_neuron = (bps_per_neuron - null_bps) / np.log(2)

    return {
        "results_by_rank":     results_by_rank,
        "best_rank":           best_rank,
        "best_l2":             best_l2,
        "best_r2":             best_r2,
        "best_bps":            best_bps,
        "r2_per_neuron":       r2_per_neuron_smooth.tolist(),
        "r2_per_neuron_raw":   r2_per_neuron_raw.tolist(),
        "r2_mean_raw":         float(np.nanmean(r2_per_neuron_raw)),
        "bps_per_neuron":      bps_per_neuron.tolist(),
        "bps_mean":            float(np.nanmean(bps_per_neuron)),
        "B_rr":                B_rr,
        "singular_values":     S.tolist(),
        "n_neurons":           n_neurons,
        "good_neuron_indices": np.where(good)[0].tolist(),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Run across all sessions
# ═══════════════════════════════════════════════════════════════════════════

def run_all_sessions(ranks, bin_size, min_label, smooth_sigma,
                     l2_values=(0.1, 1.0, 10.0, 100.0),
                     master_tmin=MASTER_TMIN, master_tmax=MASTER_TMAX,
                     event_window=DEFAULT_EVENT_WINDOW, drop_features=None):
    all_results = []
    ckpt_path = OUTPUT_DIR / "rrr_multialign_checkpoint.json"

    # Resume from checkpoint if it exists
    if ckpt_path.exists():
        with open(ckpt_path) as f:
            all_results = json.load(f)
        done_keys = {(r["date"], r["session"]) for r in all_results}
        print(f"Resuming from checkpoint: {len(all_results)} sessions done.")
    else:
        done_keys = set()

    for date_dir in sorted(SUBJECT_DIR.iterdir()):
        if not date_dir.is_dir():
            continue
        try:
            datetime.strptime(date_dir.name, "%Y-%m-%d")
        except ValueError:
            continue

        for session_dir in sorted(date_dir.iterdir()):
            alf_dir = session_dir / "alf"
            if not alf_dir.exists():
                continue

            key = (date_dir.name, session_dir.name)
            if key in done_keys:
                print(f"  Skipping (already done): {key[0]}/{key[1]}")
                continue
            if key in _BAD_SESSIONS:
                print(f"  SKIPPED (bad session): {key[0]}/{key[1]}", flush=True)
                continue

            session_id = f"{date_dir.name}/{session_dir.name}"
            t0 = time.time()
            print(f"\n{'='*60}", flush=True)
            print(f"Session: {session_id}", flush=True)

            X, y, feat_names, n_per_probe, block_sizes = load_multialign_session(
                alf_dir, bin_size, master_tmin, master_tmax,
                event_window, min_label, drop_features=drop_features,
            )
            if X is None:
                print("  SKIPPED (missing data)", flush=True)
                continue

            n_trials, n_bins, n_feat = X.shape
            print(f"  X: ({n_trials}, {n_bins}, {n_feat})  "
                  f"y: ({n_trials}, {n_bins}, {y.shape[2]})", flush=True)
            print(f"  Block sizes (stim/move/feed): {block_sizes}", flush=True)

            result = fit_session_multialign(
                X, y, ranks, smooth_sigma=smooth_sigma,
                l2_values=l2_values, bin_size=bin_size,
            )
            if result is None:
                print("  SKIPPED (too few active neurons)", flush=True)
                continue

            result.update({
                "date":        date_dir.name,
                "session":     session_dir.name,
                "n_trials":    n_trials,
                "n_features":  n_feat,
                "feature_names": feat_names,
                "block_sizes": list(block_sizes),
                "master_tmin": master_tmin,
                "master_tmax": master_tmax,
                "event_window": event_window,
                "n_per_probe": n_per_probe,
            })
            print(f"  best_rank={result['best_rank']}  "
                  f"R²={result['best_r2']:.3f}  "
                  f"BPS={result['best_bps']:.3f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)

            all_results.append(result)

            # Checkpoint
            with open(ckpt_path, "w") as f:
                json.dump(_make_serializable(all_results), f)

    return all_results


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

def plot_comparison(multialign_results, baseline_results, baseline_label, slug):
    """
    Side-by-side comparison of multi-alignment RRR vs a baseline model.

    For each session matched by (date, session), plots:
      - R² for both models (line plot)
      - ΔR² = multialign − baseline (bar chart; positive = multialign helps)
      - Same for BPS

    Parameters
    ----------
    baseline_label : str   e.g. "Standard RRR (feedback-aligned)" or "TCN"
    slug           : str   file suffix, e.g. "standard_rrr" or "tcn"
    """
    ma_by_key = {(r["date"], r["session"]): r for r in multialign_results}
    bl_by_key = {(r["date"], r["session"]): r for r in baseline_results}
    common = sorted(set(ma_by_key) & set(bl_by_key))
    if not common:
        print("[comparison] No sessions in common — skipping comparison plot")
        return

    dates = [k[0] for k in common]
    r2_ma = np.array([ma_by_key[k]["best_r2"] for k in common])
    r2_bl = np.array([bl_by_key[k]["best_r2"] for k in common])
    bps_ma = np.array([ma_by_key[k].get("best_bps", np.nan) for k in common])
    bps_bl = np.array([bl_by_key[k].get("best_bps", np.nan) for k in common])
    x = np.arange(len(common))

    # R² comparison + delta
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

    ax = axes[0]
    ax.plot(x, r2_bl, "o-", color="#1565C0", linewidth=2, markersize=5,
            label=baseline_label)
    ax.plot(x, r2_ma, "s--", color="#E65100", linewidth=2, markersize=5,
            label="Multi-alignment RRR (stim+move+feed)")
    ax.set_ylabel("R² (CV)", fontsize=11)
    ax.set_title(f"Multi-alignment vs {baseline_label} — R² Comparison (Mouse MM008)",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    delta = r2_ma - r2_bl
    bar_colors = ["#43A047" if d >= 0 else "#C62828" for d in delta]
    ax.bar(x, delta, color=bar_colors, alpha=0.8, edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_ylabel(f"ΔR² (multialign − {slug})", fontsize=11)
    ax.set_title(
        f"Gain from multi-alignment (mean Δ = {np.nanmean(delta):+.4f}; "
        f"positive = multialign helps)",
        fontsize=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out = OUTPUT_DIR / f"comparison_vs_{slug}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close()

    # BPS comparison
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(x, bps_bl, "o-", color="#1565C0", linewidth=2, markersize=5,
            label=baseline_label)
    ax.plot(x, bps_ma, "s--", color="#E65100", linewidth=2, markersize=5,
            label="Multi-alignment RRR")
    ax.set_xticks(x)
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)
    ax.set_ylabel("BPS (CV)", fontsize=11)
    ax.set_title(f"Multi-alignment vs {baseline_label} — BPS Comparison",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    bps_out = OUTPUT_DIR / f"comparison_bps_vs_{slug}.png"
    fig.savefig(bps_out, dpi=150, bbox_inches="tight")
    print(f"Saved: {bps_out}")
    plt.close()

    # Summary stats
    n_better = int((delta > 0).sum())
    print(f"[comparison] {n_better}/{len(common)} sessions where multialign > {baseline_label}")
    print(f"[comparison] Mean ΔR²  = {np.nanmean(delta):+.4f}  "
          f"(median {np.nanmedian(delta):+.4f})")
    bps_delta = bps_ma - bps_bl
    print(f"[comparison] Mean ΔBPS = {np.nanmean(bps_delta):+.4f}")


# keep old name as alias for backward compatibility
def plot_comparison_with_rrr(multialign_results, rrr_results):
    plot_comparison(multialign_results, rrr_results,
                    baseline_label="Standard RRR (feedback-aligned)",
                    slug="standard_rrr")


def _load_baseline_checkpoint(ckpt_path, label="checkpoint"):
    """Load a baseline model checkpoint (RRR, TCN, etc.)."""
    p = Path(ckpt_path)
    if not p.exists():
        print(f"[comparison] {label} checkpoint not found: {p}")
        return None
    with open(p) as f:
        data = json.load(f)
    print(f"[comparison] Loaded {len(data)} sessions from {label} checkpoint")
    return data


# backward-compatible alias
def _load_rrr_checkpoint(rrr_ckpt_path):
    return _load_baseline_checkpoint(rrr_ckpt_path, label="standard RRR")


def plot_results(all_results, ranks, rrr_ckpt=None, tcn_ckpt=None):
    all_results = filter_bad_sessions(all_results)
    if not all_results:
        print("No results to plot.")
        return

    dates = [r["date"] for r in all_results]
    x = range(len(dates))

    # ── Plot 1: Encoding quality ─────────────────────────────────────────
    fig, axes = plt.subplots(4, 1, figsize=(16, 16), sharex=True)

    axes[0].plot(x, [r["best_r2"] for r in all_results], "o-", color="#1565C0", lw=2, ms=5)
    axes[0].set_ylabel("R² (smoothed, CV)", fontsize=11)
    axes[0].set_title("Multi-Alignment RRR — Encoding Quality (Mouse MM008)",
                       fontsize=14, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x, [r.get("best_bps", np.nan) for r in all_results],
                 "o-", color="#756bb1", lw=2, ms=5)
    axes[1].set_ylabel("BPS (CV)", fontsize=11)
    axes[1].set_title("Bits Per Spike", fontsize=14, fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(x, [r["best_rank"] for r in all_results],
                 "s-", color="#E65100", lw=2, ms=6)
    axes[2].set_ylabel("Best rank (CV)", fontsize=11)
    axes[2].set_title("Optimal Rank Over Sessions", fontsize=14, fontweight="bold")
    axes[2].grid(True, alpha=0.3)

    axes[3].bar(x, [r["n_neurons"] for r in all_results],
                color="#43A047", alpha=0.7, edgecolor="white")
    axes[3].set_ylabel("# neurons", fontsize=11)
    axes[3].set_title("Number of Neurons Per Session", fontsize=14, fontweight="bold")
    axes[3].grid(True, alpha=0.3, axis="y")
    axes[3].set_xticks(list(x))
    axes[3].set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    axes[3].set_xlabel("Session date", fontsize=11)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "encoding_quality_over_sessions.png", dpi=150, bbox_inches="tight")
    print("Saved: encoding_quality_over_sessions.png")
    plt.close()

    # ── Plot 2: Per-block weight energy ──────────────────────────────────
    block_labels = ["stim", "move", "feed"]
    block_energies = {lbl: [] for lbl in block_labels}

    for res in all_results:
        B = np.array(res["B_rr"])  # (n_feat+1, n_neurons)
        bs = res["block_sizes"]    # [n_stim, n_move, n_feed]
        boundaries = [0, bs[0], bs[0] + bs[1], bs[0] + bs[1] + bs[2]]
        total_e = (B[:-1, :] ** 2).sum()
        if total_e < 1e-12:
            for lbl in block_labels:
                block_energies[lbl].append(0.0)
            continue
        for lbl, lo, hi in zip(block_labels, boundaries[:-1], boundaries[1:]):
            e = (B[lo:hi, :] ** 2).sum() / total_e
            block_energies[lbl].append(float(e))

    fig, ax = plt.subplots(figsize=(16, 5))
    bottom = np.zeros(len(all_results))
    block_colors = {"stim": "#1565C0", "move": "#C62828", "feed": "#2E7D32"}
    for lbl in block_labels:
        vals = np.array(block_energies[lbl])
        ax.bar(x, vals, bottom=bottom, color=block_colors[lbl],
               label=lbl, edgecolor="white", linewidth=0.3)
        bottom += vals
    ax.set_xticks(list(x))
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Relative weight energy", fontsize=11)
    ax.set_title("Multi-Alignment Block Weight Energy Over Sessions",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "block_weight_energy.png", dpi=150, bbox_inches="tight")
    print("Saved: block_weight_energy.png")
    plt.close()

    if rrr_ckpt is not None:
        rrr_results = _load_baseline_checkpoint(rrr_ckpt, label="standard RRR")
        if rrr_results is not None:
            rrr_results = filter_bad_sessions(rrr_results)
            plot_comparison(all_results, rrr_results,
                            baseline_label="Standard RRR (feedback-aligned)",
                            slug="standard_rrr")
    if tcn_ckpt is not None:
        tcn_results = _load_baseline_checkpoint(tcn_ckpt, label="TCN")
        if tcn_results is not None:
            tcn_results = filter_bad_sessions(tcn_results)
            plot_comparison(all_results, tcn_results,
                            baseline_label="TCN",
                            slug="tcn")


# ═══════════════════════════════════════════════════════════════════════════
# Checkpoint I/O
# ═══════════════════════════════════════════════════════════════════════════

def _load_checkpoint(ckpt_path=None):
    if ckpt_path is None:
        ckpt_path = OUTPUT_DIR / "rrr_multialign_checkpoint.json"
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        print(f"No checkpoint at {ckpt_path}")
        return None
    with open(ckpt_path) as f:
        data = json.load(f)
    for r in data:
        r["B_rr"] = np.array(r["B_rr"])
    print(f"Loaded {len(data)} sessions from {ckpt_path}")
    return data


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-Alignment RRR: stim + movement + feedback aligned features"
    )
    parser.add_argument("--ranks", type=str, default="1,2,3,5,10",
                        help="Comma-separated ranks to sweep")
    parser.add_argument("--tmin", type=float, default=MASTER_TMIN,
                        help="Master window start (s) relative to stimOn")
    parser.add_argument("--tmax", type=float, default=MASTER_TMAX,
                        help="Master window end (s) relative to stimOn")
    parser.add_argument("--event_window", type=float, default=DEFAULT_EVENT_WINDOW,
                        help="Half-width of per-event feature window (s)")
    parser.add_argument("--bin_size", type=float, default=DEFAULT_BIN_SIZE)
    parser.add_argument("--min_label", type=float, default=DEFAULT_MIN_LABEL)
    parser.add_argument("--smooth_sigma", type=float, default=DEFAULT_SMOOTH_SIGMA)
    parser.add_argument("--l2", type=str, default="0.1,1.0,10.0,100.0")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--plot_only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--drop_features", type=str, default=None,
                        help="Comma-separated feature names to drop")
    parser.add_argument("--rrr_ckpt", type=str, default=None,
                        help="Path to standard RRR checkpoint for direct comparison plots")
    parser.add_argument("--tcn_ckpt", type=str, default=None,
                        help="Path to TCN checkpoint for direct comparison plots")
    args = parser.parse_args()

    ranks = [int(r) for r in args.ranks.split(",")]
    l2_values = tuple(float(v) for v in args.l2.split(","))
    drop_features = (
        [f.strip() for f in args.drop_features.split(",")]
        if args.drop_features else None
    )

    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    LOG_DIR = DATA_ROOT / "logs"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"rrr_multialign_{timestamp}.log"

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
    log.info("Multi-Alignment RRR")
    log.info("=" * 60)
    log.info(f"  Master window: {args.tmin} to {args.tmax}s (stim-aligned)")
    log.info(f"  Event window: ±{args.event_window}s")
    log.info(f"  Bin size: {args.bin_size}s")
    log.info(f"  Ranks: {ranks}")
    log.info(f"  L2 values: {l2_values}")
    log.info(f"  Drop features: {drop_features}")
    log.info(f"  RRR checkpoint for comparison: {args.rrr_ckpt}")
    log.info(f"  TCN checkpoint for comparison: {args.tcn_ckpt}")
    log.info(f"  Output: {OUTPUT_DIR}")

    if args.plot_only:
        all_results = _load_checkpoint(args.checkpoint)
        if all_results is None:
            sys.exit(1)
    else:
        all_results = run_all_sessions(
            ranks, args.bin_size, args.min_label, args.smooth_sigma,
            l2_values=l2_values,
            master_tmin=args.tmin, master_tmax=args.tmax,
            event_window=args.event_window,
            drop_features=drop_features,
        )

    log.info(f"\nCompleted {len(all_results)} sessions")
    plot_results(all_results, ranks, rrr_ckpt=args.rrr_ckpt, tcn_ckpt=args.tcn_ckpt)
    log.info(f"All outputs saved to: {OUTPUT_DIR}")
    log.info("Done!")
