"""Comprehensive analysis of RRR and TCN chronic recording results.

Tasks:
  rrr_tcn    – Enhanced RRR vs TCN comparison (scatter, histogram, traces)
  vis_V      – Visualize learned V matrices (neural weight space per session)
  fr_scatter – Per-neuron firing rate vs prediction accuracy scatter
  example    – Example cell predicted vs actual traces (one session)
  umap       – UMAP/PCA of model weights (U: feature space, V: neural space)
  all        – Run all tasks (default)

Usage:
    python analyze_chronic.py [--task all]
    python analyze_chronic.py --task example [--session 2023-01-15]
    python analyze_chronic.py --task umap
    python analyze_chronic.py --rrr_ckpt PATH --tcn_ckpt PATH
"""

import argparse
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from datetime import datetime
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA

try:
    import umap as umap_lib
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

# Shared plot helpers (extracted from video-spike/src/utils/plot_utils.py)
_HAS_PLOT_UTILS = False
try:
    from plot_helpers import (
        plot_neuron_raster,
        plot_psth,
        plot_neuron_scatter,
        create_video_from_frame_list,
    )
    _HAS_PLOT_UTILS = True
    print("plot_helpers loaded.")
except Exception as _e:
    print(f"plot_helpers not available ({_e}); falling back to built-in plots.")

sys.path.insert(0, str(Path(__file__).parent.parent / "models"))

from fit_rrr_chronic import (
    load_session_data, fit_rrr, predict_rrr,
    DATA_ROOT, SUBJECT_DIR, DEFAULT_BIN_SIZE, DEFAULT_SMOOTH_SIGMA,
    DEFAULT_MIN_LABEL, DEFAULT_ALIGN, TRIAL_WINDOW,
    filter_bad_sessions,
)

RRR_CKPT_DEFAULT = DATA_ROOT / "results" / "rrr_v3" / "rrr_checkpoint.json"
# TCN checkpoint may be in tcn_v1 or tcn_v2
_TCN_V2 = DATA_ROOT / "results" / "tcn_v2" / "tcn_checkpoint.json"
_TCN_V1 = DATA_ROOT / "results" / "tcn_v1" / "tcn_checkpoint.json"
TCN_CKPT_DEFAULT = _TCN_V2 if _TCN_V2.exists() else _TCN_V1

OUTPUT_DIR = DATA_ROOT / "results" / "analysis"


# ═══════════════════════════════════════════════════════════════════════════
# Checkpoint loading
# ═══════════════════════════════════════════════════════════════════════════

def _arr(v):
    return np.array(v) if isinstance(v, list) else v


def load_rrr_checkpoint(path=None):
    path = Path(path) if path else RRR_CKPT_DEFAULT
    if not path.exists():
        print(f"RRR checkpoint not found: {path}")
        return None
    with open(path) as f:
        data = json.load(f)
    for r in data:
        for key in ("U", "Vt", "B_rr", "singular_values",
                    "r2_per_neuron", "bps_per_neuron", "mean_fr_per_neuron"):
            if key in r:
                r[key] = _arr(r[key])
        if "session_date" in r and isinstance(r["session_date"], str):
            r["session_date"] = datetime.fromisoformat(r["session_date"])
    data = filter_bad_sessions(data)
    print(f"Loaded RRR: {len(data)} sessions from {path}")
    return data


def load_tcn_checkpoint(path=None):
    path = Path(path) if path else TCN_CKPT_DEFAULT
    if not path.exists():
        print(f"TCN checkpoint not found: {path}")
        return None
    with open(path) as f:
        data = json.load(f)
    for r in data:
        if "feat_importance" in r:
            r["feat_importance"] = _arr(r["feat_importance"])
        if "session_date" in r and isinstance(r["session_date"], str):
            r["session_date"] = datetime.fromisoformat(r["session_date"])
    data = filter_bad_sessions(data)
    print(f"Loaded TCN: {len(data)} sessions from {path}")
    return data


# ═══════════════════════════════════════════════════════════════════════════
# Task 1: RRR vs TCN discrepancy
# ═══════════════════════════════════════════════════════════════════════════

def task_rrr_tcn(rrr_results, tcn_results, out_dir):
    if rrr_results is None or tcn_results is None:
        print("Need both RRR and TCN checkpoints for rrr_tcn task.")
        return

    rrr_by = {r["date"]: r for r in rrr_results}
    tcn_by = {r["date"]: r for r in tcn_results}
    common = sorted(set(rrr_by) & set(tcn_by))
    if not common:
        print("No common sessions between RRR and TCN.")
        return

    # Use raw metrics for fair comparison (both evaluated on raw spike counts)
    rrr_r2  = np.array([rrr_by[d].get("best_r2_raw", rrr_by[d]["best_r2"]) for d in common])
    rrr_bps = np.array([rrr_by[d].get("best_bps_raw", rrr_by[d].get("best_bps", np.nan)) for d in common])
    tcn_r2  = np.array([tcn_by[d]["best_r2"] for d in common])
    tcn_bps = np.array([tcn_by[d].get("best_bps", np.nan) for d in common])

    days = np.arange(len(common))
    step = max(1, len(common) // 12)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # A: session traces R²
    ax = axes[0, 0]
    ax.plot(days, rrr_r2, "s-", color="#E65100", lw=2, ms=5, label="RRR (raw)")
    ax.plot(days, tcn_r2, "o-", color="#1565C0", lw=2, ms=5, label="TCN (raw)")
    ax.set_ylabel("R² (cross-validated, raw spikes)")
    ax.set_title("Encoding Quality Over Sessions")
    ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_xticks(days[::step])
    ax.set_xticklabels([common[i] for i in range(0, len(common), step)],
                       rotation=45, ha="right", fontsize=7)

    # B: session traces BPS
    ax = axes[0, 1]
    ax.plot(days, rrr_bps, "s-", color="#E65100", lw=2, ms=5, label="RRR")
    ax.plot(days, tcn_bps, "o-", color="#1565C0", lw=2, ms=5, label="TCN")
    ax.set_ylabel("Bits per spike (cross-validated)")
    ax.set_title("BPS Over Sessions")
    ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_xticks(days[::step])
    ax.set_xticklabels([common[i] for i in range(0, len(common), step)],
                       rotation=45, ha="right", fontsize=7)

    # C: scatter RRR vs TCN R²
    ax = axes[1, 0]
    sc = ax.scatter(rrr_r2, tcn_r2, c=days, cmap="viridis",
                    s=60, zorder=3, edgecolors="k", lw=0.5)
    plt.colorbar(sc, ax=ax, label="Session index")
    mn = min(np.nanmin(rrr_r2), np.nanmin(tcn_r2))
    mx = max(np.nanmax(rrr_r2), np.nanmax(tcn_r2))
    ax.plot([mn, mx], [mn, mx], "k--", lw=1, label="y = x")
    valid = ~(np.isnan(rrr_r2) | np.isnan(tcn_r2))
    corr = np.corrcoef(rrr_r2[valid], tcn_r2[valid])[0, 1] if valid.sum() > 2 else np.nan
    ax.set_xlabel("RRR R² (raw)"); ax.set_ylabel("TCN R² (raw)")
    ax.set_title(f"Session-wise scatter (r = {corr:.2f})")
    ax.legend(); ax.grid(True, alpha=0.3)

    # D: difference TCN - RRR
    ax = axes[1, 1]
    diff = tcn_r2 - rrr_r2
    ax.bar(days, diff, color=["#1565C0" if d > 0 else "#E65100" for d in diff], alpha=0.8)
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("Session index")
    ax.set_ylabel("TCN R² − RRR R²")
    ax.set_title(f"TCN advantage (mean = {np.nanmean(diff):.3f}, "
                 f"TCN>RRR in {(diff > 0).sum()}/{len(diff)} sessions)")
    ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle("RRR vs TCN Discrepancy — MM008", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "rrr_tcn_discrepancy.png", dpi=150, bbox_inches="tight")
    print(f"Saved: rrr_tcn_discrepancy.png")
    plt.close()

    print(f"\nRRR vs TCN Summary ({len(common)} sessions):")
    print(f"  RRR R²:  mean={np.nanmean(rrr_r2):.3f}, median={np.nanmedian(rrr_r2):.3f}")
    print(f"  TCN R²:  mean={np.nanmean(tcn_r2):.3f}, median={np.nanmedian(tcn_r2):.3f}")
    print(f"  Diff:    mean={np.nanmean(diff):.3f}, "
          f"TCN>RRR in {(diff > 0).sum()}/{len(diff)} sessions")
    if not np.isnan(corr):
        print(f"  Pearson r(RRR, TCN): {corr:.3f}")

    # ── Per-neuron scatter (pooled across sessions) ─────────────────────────
    rrr_r2_pn, tcn_r2_pn = [], []
    rrr_bps_pn, tcn_bps_pn = [], []
    for d in common:
        rn = np.array(rrr_by[d].get("r2_per_neuron",  []))
        tn = np.array(tcn_by[d].get("r2_per_neuron",  []))
        rb = np.array(rrr_by[d].get("bps_per_neuron", []))
        tb = np.array(tcn_by[d].get("bps_per_neuron", []))
        if rn.size and tn.size and rn.size == tn.size:
            rrr_r2_pn.extend(rn.tolist()); tcn_r2_pn.extend(tn.tolist())
        if rb.size and tb.size and rb.size == tb.size:
            rrr_bps_pn.extend(rb.tolist()); tcn_bps_pn.extend(tb.tolist())

    if rrr_r2_pn and _HAS_PLOT_UTILS:
        metrics = []
        if rrr_r2_pn:  metrics.append("r2")
        if rrr_bps_pn: metrics.append("bps")
        rrr_dict = {"r2": np.array(rrr_r2_pn),  "bps": np.array(rrr_bps_pn) if rrr_bps_pn else np.array([])}
        tcn_dict = {"r2": np.array(tcn_r2_pn), "bps": np.array(tcn_bps_pn) if tcn_bps_pn else np.array([])}
        fig2, axes2 = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 5))
        if len(metrics) == 1:
            axes2 = [axes2]
        for ax2, m in zip(axes2, metrics):
            plot_neuron_scatter(rrr_dict, tcn_dict, x_name="RRR", y_name="TCN", metric=m, ax=ax2)
        plt.suptitle(f"Per-neuron RRR vs TCN — MM008 ({len(rrr_r2_pn)} neurons pooled)",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        fig2.savefig(out_dir / "rrr_tcn_per_neuron_scatter.png", dpi=150, bbox_inches="tight")
        print("Saved: rrr_tcn_per_neuron_scatter.png")
        plt.close()
    elif rrr_r2_pn:
        # fallback without plot_utils
        fig2, ax2 = plt.subplots(figsize=(5, 5))
        ax2.scatter(rrr_r2_pn, tcn_r2_pn, alpha=0.3, s=8, rasterized=True)
        mn2 = min(np.nanmin(rrr_r2_pn), np.nanmin(tcn_r2_pn))
        mx2 = max(np.nanmax(rrr_r2_pn), np.nanmax(tcn_r2_pn))
        ax2.plot([mn2, mx2], [mn2, mx2], "r--", lw=1)
        ax2.set_xlabel("RRR R² (per neuron)"); ax2.set_ylabel("TCN R² (per neuron)")
        ax2.set_title(f"Per-neuron scatter ({len(rrr_r2_pn)} neurons)")
        plt.tight_layout()
        fig2.savefig(out_dir / "rrr_tcn_per_neuron_scatter.png", dpi=150, bbox_inches="tight")
        print("Saved: rrr_tcn_per_neuron_scatter.png")
        plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# Task 2: Visualize V matrices
# ═══════════════════════════════════════════════════════════════════════════

def task_vis_V(rrr_results, out_dir):
    sessions = [r for r in rrr_results
                if "Vt" in r and r["Vt"] is not None and np.array(r["Vt"]).ndim == 2]
    if not sessions:
        print("No Vt data in checkpoint — skipping vis_V.")
        return

    dates = [r["date"] for r in sessions]
    n_sess = len(sessions)

    # ── Panel 1: Heatmap of V for representative sessions ──────────────────
    n_show = min(6, n_sess)
    step = max(1, n_sess // n_show)
    sel_idx = list(range(0, n_sess, step))[:n_show]

    fig, axes = plt.subplots(1, n_show, figsize=(4 * n_show, 5), sharey=False)
    if n_show == 1:
        axes = [axes]
    for i, si in enumerate(sel_idx):
        r = sessions[si]
        Vt = np.array(r["Vt"])
        V = Vt.T  # (n_neurons, rank)
        order = np.argsort(V[:, 0])
        V_sorted = V[order]
        vmax = np.percentile(np.abs(V_sorted), 95)
        im = axes[i].imshow(V_sorted, aspect="auto", cmap="RdBu_r",
                            vmin=-vmax, vmax=vmax, interpolation="nearest")
        axes[i].set_xlabel("Latent dim")
        axes[i].set_title(f"{dates[si]}\nn={V.shape[0]}", fontsize=9)
        if i == 0:
            axes[i].set_ylabel("Neurons (sorted by V₁)")
        plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)

    plt.suptitle("V matrices (neural weights) — sorted by 1st component",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "vis_V_heatmaps.png", dpi=150, bbox_inches="tight")
    print(f"Saved: vis_V_heatmaps.png")
    plt.close()

    # ── Panel 2: Singular values + mean |V[:,0]| over sessions ─────────────
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    svs, v1_means = [], []
    for r in sessions:
        S = np.array(r.get("singular_values", []))
        pad = max(0, 5 - len(S))
        svs.append(np.concatenate([S[:5], np.zeros(pad)]))
        Vt = np.array(r["Vt"])
        v1_means.append(np.abs(Vt[0]).mean() if Vt.shape[0] > 0 else np.nan)

    svs = np.array(svs)
    x = np.arange(n_sess)
    step_x = max(1, n_sess // 12)
    cmap10 = cm.get_cmap("tab10", 5)
    for k in range(min(5, svs.shape[1])):
        sv_norm = svs[:, k] / np.clip(svs[:, 0], 1e-10, None)
        axes[0].plot(x, sv_norm, "o-", color=cmap10(k), lw=1.5, ms=4, label=f"SV {k+1}")
    axes[0].set_ylabel("Normalized singular value (SV_k / SV_1)")
    axes[0].set_title("Singular value spectrum over sessions")
    axes[0].legend(ncol=5, fontsize=9); axes[0].grid(True, alpha=0.3)

    axes[1].plot(x, v1_means, "o-", color="#6A1B9A", lw=2, ms=5)
    axes[1].set_ylabel("Mean |V[0, :]| (strength of 1st latent dim)")
    axes[1].set_title("Neural 1st component strength over sessions")
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(x[::step_x])
    axes[1].set_xticklabels([dates[i] for i in range(0, n_sess, step_x)],
                            rotation=45, ha="right", fontsize=7)
    axes[1].set_xlabel("Session date")

    plt.tight_layout()
    fig.savefig(out_dir / "vis_V_over_sessions.png", dpi=150, bbox_inches="tight")
    print(f"Saved: vis_V_over_sessions.png")
    plt.close()

    # ── Panel 3: Violin of V[:,0] distribution per session ─────────────────
    v1_lists = [np.array(r["Vt"])[0] for r in sessions
                if np.array(r["Vt"]).shape[0] > 0]
    if v1_lists:
        fig, ax = plt.subplots(figsize=(max(14, n_sess * 0.4), 5))
        colors = cm.viridis(np.linspace(0, 1, len(v1_lists)))
        parts = ax.violinplot(v1_lists, positions=np.arange(len(v1_lists)),
                              showmedians=True, showextrema=False)
        for pc, col in zip(parts["bodies"], colors):
            pc.set_facecolor(col); pc.set_alpha(0.7)
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_xticks(np.arange(len(v1_lists))[::step_x])
        ax.set_xticklabels([dates[i] for i in range(0, len(v1_lists), step_x)],
                           rotation=45, ha="right", fontsize=7)
        ax.set_xlabel("Session date")
        ax.set_ylabel("V[0, :] neural weight")
        ax.set_title("Distribution of 1st latent neural weights over sessions")
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        fig.savefig(out_dir / "vis_V_distribution.png", dpi=150, bbox_inches="tight")
        print(f"Saved: vis_V_distribution.png")
        plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# Task 3: FR vs prediction accuracy scatter
# ═══════════════════════════════════════════════════════════════════════════

def task_fr_scatter(rrr_results, out_dir):
    all_r2, all_bps, all_fr, all_day = [], [], [], []
    for di, r in enumerate(rrr_results):
        r2_pn  = np.array(r.get("r2_per_neuron",  []))
        bps_pn = np.array(r.get("bps_per_neuron", []))
        fr_pn  = np.array(r.get("mean_fr_per_neuron", []))
        if len(r2_pn) == 0:
            continue
        n = len(r2_pn)
        all_r2.extend(r2_pn.tolist())
        all_bps.extend(bps_pn.tolist() if len(bps_pn) == n else [np.nan] * n)
        all_fr.extend(fr_pn.tolist()  if len(fr_pn)  == n else [np.nan] * n)
        all_day.extend([di] * n)

    all_r2  = np.array(all_r2)
    all_bps = np.array(all_bps)
    all_fr  = np.array(all_fr)
    all_day = np.array(all_day)

    if len(all_r2) == 0:
        print("No per-neuron data — skipping fr_scatter.")
        return

    has_fr = ~np.isnan(all_fr)
    n_sess = all_day.max() + 1 if len(all_day) > 0 else 1

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # A: R² histogram
    ax = axes[0]
    ax.hist(all_r2, bins=60, color="#1565C0", alpha=0.7, edgecolor="white")
    ax.axvline(np.nanmedian(all_r2), color="r", ls="--", lw=2,
               label=f"Median = {np.nanmedian(all_r2):.3f}")
    ax.set_xlabel("R² per neuron"); ax.set_ylabel("Count")
    ax.set_title(f"R² distribution ({len(all_r2)} neurons, {n_sess} sessions)")
    ax.legend(); ax.grid(True, alpha=0.3)

    # B: BPS histogram
    ax = axes[1]
    valid_bps = all_bps[~np.isnan(all_bps)]
    if len(valid_bps) > 0:
        ax.hist(valid_bps, bins=60, color="#E65100", alpha=0.7, edgecolor="white")
        ax.axvline(np.nanmedian(valid_bps), color="b", ls="--", lw=2,
                   label=f"Median = {np.nanmedian(valid_bps):.4f}")
        ax.set_xlabel("BPS per neuron")
        ax.set_title(f"BPS distribution ({len(valid_bps)} neurons)")
        ax.legend()
    ax.grid(True, alpha=0.3)

    # C: FR vs R² scatter (if FR available)
    ax = axes[2]
    if has_fr.sum() > 10:
        sc = ax.scatter(all_fr[has_fr], all_r2[has_fr], c=all_day[has_fr],
                        cmap="viridis", s=4, alpha=0.5, rasterized=True)
        plt.colorbar(sc, ax=ax, label="Session index")
        fr_range = all_fr[has_fr].max() / (all_fr[has_fr].min() + 1e-6)
        if fr_range > 50:
            ax.set_xscale("log")
        ax.set_xlabel("Mean firing rate (Hz)"); ax.set_ylabel("R² per neuron")
        ax.set_title("Firing rate vs prediction accuracy")
    else:
        ax.text(0.5, 0.5,
                "mean_fr_per_neuron not in checkpoint.\n"
                "Re-run fit_rrr_chronic.py to populate this field.",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=10, color="gray")
        ax.set_title("FR vs R² (data not yet available)")
    ax.grid(True, alpha=0.3)

    plt.suptitle("Per-neuron prediction accuracy — MM008", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "fr_scatter.png", dpi=150, bbox_inches="tight")
    print(f"Saved: fr_scatter.png")
    plt.close()

    print(f"\nPer-neuron stats ({len(all_r2)} neurons, {n_sess} sessions):")
    print(f"  R²:  mean={np.nanmean(all_r2):.3f}, median={np.nanmedian(all_r2):.3f}")
    if len(valid_bps) > 0:
        print(f"  BPS: mean={np.nanmean(valid_bps):.4f}, median={np.nanmedian(valid_bps):.4f}")
    if has_fr.sum() > 0:
        print(f"  FR:  {np.nanmin(all_fr[has_fr]):.1f}–{np.nanmax(all_fr[has_fr]):.1f} Hz")


# ═══════════════════════════════════════════════════════════════════════════
# Task 4: Example cell predictions
# ═══════════════════════════════════════════════════════════════════════════

def _find_feat_idx(feat_names, keywords):
    """Return index of first feature whose name contains any of the keywords."""
    for kw in keywords:
        for i, fn in enumerate(feat_names):
            if kw.lower() in fn.lower():
                return i
    return None


def plot_example_neuron(y_actual, y_pred, X, feat_names, neuron_idx,
                        t_ax, r2_val, rank, date):
    """Combined PSTH-by-condition + raster figure for one neuron.

    Layout (GridSpec 5 rows × 3 cols):
      Row 0 (short, 3 cols): PSTH split by block | choice | reward
      Row 1 (tall, full width): obs raster  (PSTH-subtracted, clustered)
      Row 2 (tall, full width): pred raster (PSTH-subtracted)
      Row 3 (tall, full width): residual    (same sort order)
      Row 4 (tall, full width): residual    (re-clustered)
    """
    import matplotlib.gridspec as gridspec
    from sklearn.cluster import SpectralClustering
    import matplotlib.colors as mcolors

    n_trials, n_bins = y_actual.shape[:2]
    yt = y_actual[:, :, neuron_idx].astype(np.float64)
    yp = y_pred  [:, :, neuron_idx].astype(np.float64)

    # Use middle time-bin for trial-constant features (block, choice, reward)
    X_tc = X[:, n_bins // 2, :]  # (n_trials, n_feat)

    block_idx  = _find_feat_idx(feat_names, ["block_prob", "block"])
    choice_idx = _find_feat_idx(feat_names, ["choice"])
    reward_idx = _find_feat_idx(feat_names, ["feedback", "reward"])

    # ── Figure layout ───────────────────────────────────────────────────────
    fig = plt.figure(figsize=(12, 14))
    gs  = gridspec.GridSpec(5, 3, height_ratios=[1.5, 2, 2, 2, 2],
                            hspace=0.4, wspace=0.35)

    ax_block  = fig.add_subplot(gs[0, 0])
    ax_choice = fig.add_subplot(gs[0, 1])
    ax_reward = fig.add_subplot(gs[0, 2])
    ax_obs    = fig.add_subplot(gs[1, :])
    ax_pred   = fig.add_subplot(gs[2, :])
    ax_res    = fig.add_subplot(gs[3, :])
    ax_res2   = fig.add_subplot(gs[4, :])

    psth_r2 = r2_val  # single-trial R²; PSTH R² computed below

    # ── PSTH traces by condition ────────────────────────────────────────────
    def _psth_panel(ax, feat_idx, title, cmap_name):
        if feat_idx is None:
            ax.set_visible(False)
            return
        vals_raw = X_tc[:, feat_idx]
        uniq = np.unique(np.round(vals_raw, 2))
        cmap = plt.get_cmap(cmap_name)
        cols = [cmap(0.3 + 0.5 * i / max(len(uniq) - 1, 1)) for i in range(len(uniq))]
        for uv, col in zip(uniq, cols):
            mask = np.abs(vals_raw - uv) < 0.15
            if mask.sum() < 3:
                continue
            mu  = yt[mask].mean(0)
            sem = yt[mask].std(0) / np.sqrt(mask.sum())
            ax.fill_between(t_ax, mu - sem, mu + sem, alpha=0.2, color=col)
            ax.plot(t_ax, mu, color=col, lw=1.5, label=f"{title}: {uv:.2f}")
            mu_pred = yp[mask].mean(0)
            ax.plot(t_ax, mu_pred, color=col, lw=1.5, linestyle='--', alpha=0.8)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Time (s)", fontsize=7)
        ax.legend(fontsize=6, loc="upper right", framealpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)

    _psth_panel(ax_block,  block_idx,  "block",  "Greens")
    _psth_panel(ax_choice, choice_idx, "choice", "Blues")
    _psth_panel(ax_reward, reward_idx, "reward", "Oranges")

    # PSTH R²: predicted vs actual mean trace
    mu_gt = yt.mean(0); mu_pred = yp.mean(0)
    ss_res = ((mu_gt - mu_pred) ** 2).sum()
    ss_tot = ((mu_gt - mu_gt.mean()) ** 2).sum()
    psth_r2_val = 1 - ss_res / max(ss_tot, 1e-10)
    fig.text(0.01, 0.985,
             f"Neuron #{neuron_idx}  |  PSTH R²: {psth_r2_val:.2f}  "
             f"Avg_SingleTrial R²: {r2_val:.2f}",
             fontsize=8, va="top", transform=fig.transFigure)

    # ── Rasters ─────────────────────────────────────────────────────────────
    psth     = yt.mean(0)
    obs_sub  = yt - psth
    pred_sub = yp - yp.mean(0)
    residual = yt - yp

    n_clus  = min(8, max(2, n_trials - 1))
    n_neigh = min(5, n_trials - 1)
    clust1  = SpectralClustering(
        n_clusters=n_clus, n_neighbors=n_neigh,
        affinity="nearest_neighbors", assign_labels="discretize", random_state=0,
    ).fit(pred_sub)
    sort1 = np.argsort(clust1.labels_)

    clust2 = SpectralClustering(
        n_clusters=n_clus, n_neighbors=n_neigh,
        affinity="nearest_neighbors", assign_labels="discretize", random_state=0,
    ).fit(residual)
    sort2 = np.argsort(clust2.labels_)

    def _raster(ax, data, sort, ylabel):
        vmax = max(np.percentile(np.abs(data), 95), 1e-6)
        im = ax.imshow(data[sort], aspect="auto", cmap="bwr", origin="lower",
                       vmin=-vmax, vmax=vmax,
                       extent=[t_ax[0], t_ax[-1], 0, n_trials])
        ax.axvline(0, color="k", lw=0.8, ls="--")
        ax.set_ylabel(ylabel, fontsize=7)
        ax.tick_params(labelsize=7)
        fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01)

    _raster(ax_obs,  obs_sub,  sort1,
            f"obs_act\n(subtract_psth=task)\n(#trials={n_trials})")
    _raster(ax_pred, pred_sub, sort1,
            f"pred_act\n(subtract_psth=task)\n(#trials={n_trials})")
    _raster(ax_res,  residual, sort1,
            f"residual act.\n(#trials={n_trials})")
    _raster(ax_res2, residual, sort2,
            f"residual act. (re-clustered)\n(#trials={n_trials})")
    ax_res2.set_xlabel("Time (s)", fontsize=8)

    plt.suptitle(f"Session {date}  —  Neuron {neuron_idx}  rank={rank}",
                 fontsize=9, fontweight="bold", y=1.0)
    return fig


def _example_cells_one_session(r_meta, cell_dir, n_example):
    """Load data, refit RRR, and save example neuron plots for one session."""
    alf_dir = SUBJECT_DIR / r_meta["date"] / r_meta["session"] / "alf"
    if not alf_dir.exists():
        print(f"  Data not found: {alf_dir} — skipping.")
        return 0

    X, y, feat_names, _ = load_session_data(
        alf_dir, DEFAULT_BIN_SIZE, TRIAL_WINDOW, DEFAULT_MIN_LABEL
    )
    if X is None:
        print(f"  Failed to load {r_meta['date']} — skipping.")
        return 0

    n_trials, n_bins, n_feat = X.shape
    trial_len = TRIAL_WINDOW[1] - TRIAL_WINDOW[0]

    y_sm = gaussian_filter1d(y.astype(np.float64), DEFAULT_SMOOTH_SIGMA, axis=1)
    mean_fr = y.sum(axis=(0, 1)) / (n_trials * trial_len)
    good = mean_fr >= 0.5
    y_sm  = y_sm[:, :, good]
    y_raw = y[:, :, good].astype(np.float64)
    n_neurons = y_sm.shape[2]
    if n_neurons < 3:
        print(f"  Too few neurons ({n_neurons}) in {r_meta['date']} — skipping.")
        return 0

    X_flat = X.reshape(-1, n_feat)
    X_norm = (X_flat - X_flat.mean(0)) / np.clip(X_flat.std(0), 1e-8, None)
    X_norm = np.hstack([X_norm, np.ones((X_norm.shape[0], 1))])

    Y_flat    = y_sm.reshape(-1, n_neurons)
    best_rank = r_meta.get("best_rank", 5)
    best_l2   = r_meta.get("best_l2", 1.0)

    B_rr, _, _, _ = fit_rrr(X_norm, Y_flat, best_rank, l2=best_l2)
    y_pred = predict_rrr(X_norm, B_rr)

    ss_res = ((Y_flat - y_pred) ** 2).sum(0)
    ss_tot = ((Y_flat - Y_flat.mean(0)) ** 2).sum(0)
    r2_pn  = 1 - ss_res / np.clip(ss_tot, 1e-10, None)

    # Select top / mid / bottom neurons
    order  = np.argsort(r2_pn)
    n_ex   = min(n_example, n_neurons)
    n_bot  = max(1, n_ex // 3)
    n_top  = max(1, n_ex - 2 * n_bot)
    n_mid  = n_ex - n_top - n_bot
    mid_c  = len(order) // 2
    ex_idx = np.concatenate([
        order[-n_top:][::-1],
        order[mid_c - n_mid // 2: mid_c + (n_mid - n_mid // 2)],
        order[:n_bot],
    ])[:n_ex]

    y_t3 = y_raw.reshape(n_trials, n_bins, n_neurons)
    y_p3 = y_pred.reshape(n_trials, n_bins, n_neurons)
    t_ax = np.linspace(TRIAL_WINDOW[0], TRIAL_WINDOW[1], n_bins)

    sess_dir = cell_dir / r_meta["date"]
    sess_dir.mkdir(parents=True, exist_ok=True)

    for ni in ex_idx:
        fig = plot_example_neuron(
            y_t3, y_p3, X, feat_names, int(ni),
            t_ax, float(r2_pn[ni]), best_rank, r_meta["date"],
        )
        plt.tight_layout()
        fname = sess_dir / f"n{ni}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close()
    print(f"  {r_meta['date']}: saved {len(ex_idx)} neurons → example_cells/{r_meta['date']}/")
    return len(ex_idx)


def task_example_cells(rrr_results, out_dir, session_date=None, n_example=3):
    """Re-run RRR and save example neuron plots.

    If session_date is given, run only that session (n_example defaults to 6).
    Otherwise, loop over all sessions (n_example defaults to 3).
    """
    if not rrr_results:
        print("No RRR results — skipping example_cells.")
        return

    cell_dir = out_dir / "example_cells"
    cell_dir.mkdir(parents=True, exist_ok=True)

    if session_date:
        matches = [r for r in rrr_results if r["date"] == session_date]
        if not matches:
            print(f"Session {session_date} not found.")
            return
        sessions = matches
        n_per = max(n_example, 6)   # show more for a single session
    else:
        sessions = sorted(rrr_results, key=lambda r: r["date"])
        n_per = n_example           # 3 by default when doing all sessions

    total = 0
    for i, r_meta in enumerate(sessions):
        print(f"[{i+1}/{len(sessions)}] {r_meta['date']} "
              f"(R²={r_meta.get('best_r2', float('nan')):.3f})")
        total += _example_cells_one_session(r_meta, cell_dir, n_per)

    print(f"\nDone. {total} neuron plots saved to {cell_dir}")


# ═══════════════════════════════════════════════════════════════════════════
# Task 5: UMAP / PCA on model weights
# ═══════════════════════════════════════════════════════════════════════════

def _embed2d(mat, n_neighbors=15, min_dist=0.3, rs=42):
    """Embed (n, d) → (n, 2) via UMAP or PCA fallback."""
    if HAS_UMAP and mat.shape[0] >= 10:
        nn = min(n_neighbors, mat.shape[0] - 1)
        emb = umap_lib.UMAP(n_components=2, n_neighbors=nn,
                            min_dist=min_dist, random_state=rs).fit_transform(mat)
        return emb, "UMAP"
    pca = PCA(n_components=2, random_state=rs)
    return pca.fit_transform(mat), "PCA"


def task_umap_weights(rrr_results, out_dir):
    sess_U = [r for r in rrr_results if "U" in r  and r["U"]  is not None]
    sess_V = [r for r in rrr_results if "Vt" in r and r["Vt"] is not None]

    if not sess_U:
        print("No U data in checkpoint — skipping umap.")
        return

    dates = [r["date"] for r in sess_U]
    n_sess = len(sess_U)

    # ── U space: each session is a point ───────────────────────────────────
    max_rank = max(r.get("best_rank", 1) for r in sess_U)
    max_feat = max(np.array(r["U"]).shape[0] - 1 for r in sess_U)  # excl. bias row
    U_vecs = []
    for r in sess_U:
        U = np.array(r["U"])          # (n_feat+1, n_cols)
        br = r.get("best_rank", 1)
        U_f = U[:-1, :br]            # drop bias row, keep best_rank cols
        # pad feature dimension
        if U_f.shape[0] < max_feat:
            U_f = np.vstack([U_f, np.zeros((max_feat - U_f.shape[0], U_f.shape[1]))])
        # pad rank dimension
        if U_f.shape[1] < max_rank:
            U_f = np.hstack([U_f, np.zeros((U_f.shape[0], max_rank - U_f.shape[1]))])
        U_vecs.append(U_f.flatten())

    U_mat = np.array(U_vecs)
    U_mat = U_mat / np.clip(np.linalg.norm(U_mat, axis=1, keepdims=True), 1e-10, None)
    day_idx = np.arange(n_sess)

    if U_mat.shape[0] < 3:
        print("Too few sessions for embedding — skipping umap.")
        return

    emb_U, method_U = _embed2d(U_mat)

    # ── V space: each neuron is a point, color = session ───────────────────
    V_vecs, V_cols = [], []
    for di, r in enumerate(sess_V):
        Vt = np.array(r["Vt"])   # (rank, n_neurons)
        V  = Vt.T                # (n_neurons, rank)
        V_vecs.append(V)
        V_cols.extend([di] * V.shape[0])

    if V_vecs:
        max_vr = max(V.shape[1] for V in V_vecs)
        V_padded = []
        for V in V_vecs:
            if V.shape[1] < max_vr:
                V = np.hstack([V, np.zeros((V.shape[0], max_vr - V.shape[1]))])
            V_padded.append(V)
        V_mat  = np.vstack(V_padded)
        V_cols = np.array(V_cols)
        V_mat  = V_mat / np.clip(np.linalg.norm(V_mat, axis=1, keepdims=True), 1e-10, None)
        do_V   = V_mat.shape[0] >= 10
    else:
        do_V = False

    emb_V = method_V = None
    if do_V:
        emb_V, method_V = _embed2d(V_mat, n_neighbors=min(30, V_mat.shape[0] // 3))

    # ── Figure ──────────────────────────────────────────────────────────────
    n_panels = 2 if do_V else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 6))
    if n_panels == 1:
        axes = [axes]

    ax = axes[0]
    sc = ax.scatter(emb_U[:, 0], emb_U[:, 1], c=day_idx, cmap="viridis",
                    s=80, zorder=3, edgecolors="k", lw=0.5)
    ax.plot(emb_U[:, 0], emb_U[:, 1], "-", color="gray", lw=0.8, alpha=0.5, zorder=2)
    plt.colorbar(sc, ax=ax, label="Session index")
    ax.annotate("start", emb_U[0],  fontsize=8, color="green", fontweight="bold")
    ax.annotate("end",   emb_U[-1], fontsize=8, color="red",   fontweight="bold")
    ax.set_xlabel(f"{method_U} 1"); ax.set_ylabel(f"{method_U} 2")
    ax.set_title(f"Feature weight space (U) over sessions\n"
                 f"Each point = 1 session  ({method_U})")
    ax.grid(True, alpha=0.3)

    if do_V:
        ax = axes[1]
        sc = ax.scatter(emb_V[:, 0], emb_V[:, 1], c=V_cols, cmap="viridis",
                        s=3, alpha=0.4, rasterized=True)
        plt.colorbar(sc, ax=ax, label="Session index")
        ax.set_xlabel(f"{method_V} 1"); ax.set_ylabel(f"{method_V} 2")
        ax.set_title(f"Neural weight space (V) — all neurons pooled\n"
                     f"Each point = 1 neuron  ({method_V})")
        ax.grid(True, alpha=0.3)

    plt.suptitle(f"{'UMAP' if HAS_UMAP else 'PCA'} of RRR model weights — MM008",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "umap_weights.png", dpi=150, bbox_inches="tight")
    print(f"Saved: umap_weights.png")
    plt.close()

    # ── UMAP video: animate session trajectory in U space ───────────────────
    # Renders each session as a cumulative trail frame, assembles into mp4
    # using create_video_from_frame_list from plot_utils.
    if _HAS_PLOT_UTILS and n_sess >= 4:
        import cv2 as _cv2
        trail_frames = []
        fig_v, ax_v = plt.subplots(figsize=(5, 5))
        ax_v.set_xlim(emb_U[:, 0].min() - 0.5, emb_U[:, 0].max() + 0.5)
        ax_v.set_ylim(emb_U[:, 1].min() - 0.5, emb_U[:, 1].max() + 0.5)
        ax_v.set_xlabel(f"{method_U} 1"); ax_v.set_ylabel(f"{method_U} 2")
        ax_v.grid(True, alpha=0.3)
        cmap_v = cm.viridis(np.linspace(0, 1, n_sess))
        for si in range(n_sess):
            ax_v.scatter(emb_U[si, 0], emb_U[si, 1],
                         color=cmap_v[si], s=60, zorder=3, edgecolors="k", lw=0.5)
            if si > 0:
                ax_v.plot(emb_U[si-1:si+1, 0], emb_U[si-1:si+1, 1],
                          "-", color="gray", lw=0.8, alpha=0.5, zorder=2)
            ax_v.set_title(f"Session {si+1}/{n_sess}: {dates[si]}", fontsize=9)
            fig_v.canvas.draw()
            buf = np.frombuffer(fig_v.canvas.buffer_rgba(), dtype=np.uint8)
            buf = buf.reshape(fig_v.canvas.get_width_height()[::-1] + (4,))
            trail_frames.append(_cv2.cvtColor(buf, _cv2.COLOR_RGBA2BGR))
        plt.close(fig_v)
        video_path = str(out_dir / "umap_weights_video.mp4")
        create_video_from_frame_list(trail_frames, video_path, framerate=5)
        print(f"Saved: umap_weights_video.mp4")

    # ── Per-session U₁ feature loading bar charts ───────────────────────────
    feat_names = sess_U[0].get("feature_names", [])
    if feat_names and n_sess >= 2:
        n_per_row = 6
        n_rows = (n_sess + n_per_row - 1) // n_per_row
        fig, axes = plt.subplots(n_rows, n_per_row,
                                 figsize=(3 * n_per_row, 3.5 * n_rows))
        axes = np.array(axes).flatten()
        n_feat = len(feat_names)
        for i, r in enumerate(sess_U):
            U = np.array(r["U"])
            br = r.get("best_rank", 1)
            # U may have fewer rows than n_feat if features varied; clip or pad
            U_rows = min(U.shape[0] - 1, n_feat)  # exclude bias row
            vals_raw = U[:U_rows, :br][:, 0]
            vals = np.zeros(n_feat)
            vals[:U_rows] = vals_raw
            ax = axes[i]
            bar_colors = ["#1565C0" if v >= 0 else "#E65100" for v in vals]
            ax.barh(range(n_feat), vals, color=bar_colors, alpha=0.8)
            ax.set_yticks(range(n_feat))
            if i % n_per_row == 0:
                ax.set_yticklabels(feat_names, fontsize=5)
            else:
                ax.set_yticklabels([])
            ax.axvline(0, color="k", lw=0.8)
            ax.set_title(f"{r['date']}", fontsize=7)
            ax.grid(True, alpha=0.3, axis="x")
        for j in range(n_sess, len(axes)):
            axes[j].set_visible(False)
        plt.suptitle("Feature loadings U₁ (1st component) per session",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        fig.savefig(out_dir / "U_loadings_per_session.png", dpi=120, bbox_inches="tight")
        print(f"Saved: U_loadings_per_session.png")
        plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Analyze chronic RRR/TCN results")
    parser.add_argument("--task", default="all",
                        choices=["all", "rrr_tcn", "vis_V", "fr_scatter", "example", "umap"])
    parser.add_argument("--rrr_ckpt",    type=str, default=None)
    parser.add_argument("--tcn_ckpt",    type=str, default=None)
    parser.add_argument("--session",     type=str, default=None,
                        help="Session date YYYY-MM-DD for example_cells task")
    parser.add_argument("--output_dir",  type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out_dir}")

    rrr_results = load_rrr_checkpoint(args.rrr_ckpt)

    if rrr_results is None:
        if args.task not in ("rrr_tcn",):
            print(f"ERROR: RRR checkpoint not found. "
                  f"Provide --rrr_ckpt or run fit_rrr_chronic.py first.")
            sys.exit(1)

    if args.task in ("all", "rrr_tcn"):
        print("\n=== Task: RRR vs TCN Comparison ===")
        tcn_results = load_tcn_checkpoint(args.tcn_ckpt)
        task_rrr_tcn(rrr_results, tcn_results, out_dir)

    if args.task in ("all", "vis_V"):
        print("\n=== Task: Visualize V Matrices ===")
        task_vis_V(rrr_results, out_dir)

    if args.task in ("all", "fr_scatter"):
        print("\n=== Task: FR vs Accuracy Scatter ===")
        task_fr_scatter(rrr_results, out_dir)

    if args.task in ("all", "example"):
        print("\n=== Task: Example Cell Predictions ===")
        task_example_cells(rrr_results, out_dir, session_date=args.session)

    if args.task in ("all", "umap"):
        print("\n=== Task: UMAP on Model Weights ===")
        task_umap_weights(rrr_results, out_dir)

    print(f"\nDone. Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
