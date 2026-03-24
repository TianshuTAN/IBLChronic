"""Fit a global RRR model across all chronic recording sessions.

Finds a consensus feature→latent direction matrix (U_global) shared across
all sessions, enabling direct comparison of feature weights over days.
Neural weights (V) are then fit per-session conditioned on U_global.

Algorithm (shared_U mode):
  For each session s:
      B_ols_s = (X_s'X_s + l2*I)^{-1} X_s' Y_s    # (n_feat, n_neurons_s)
      C_s     = B_ols_s @ B_ols_s.T / n_neurons_s  # feature-space covariance
  C_global = mean_s(C_s)
  U_global, S_global, _ = svd(C_global)             # shared feature directions
  For each session s:
      z_s = X_s @ U_global[:, :rank]                # latent projections
      V_s = lstsq(z_s, Y_s)                         # per-session neural weights

Usage:
    python fit_rrr_global.py [--ranks 1,2,3,5,10] [--l2 1.0]
    python fit_rrr_global.py --plot_only
    python fit_rrr_global.py --plot_only --checkpoint /path/to/rrr_global_checkpoint.json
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
import warnings
warnings.filterwarnings("ignore")

from fit_rrr_chronic import (
    DATA_ROOT, SUBJECT_DIR, DEFAULT_BIN_SIZE, DEFAULT_SMOOTH_SIGMA,
    DEFAULT_MIN_LABEL, DEFAULT_ALIGN, TRIAL_WINDOW,
    load_session_data, _make_serializable, filter_bad_sessions, _BAD_SESSIONS,
)

try:
    import umap as umap_lib
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

OUTPUT_DIR = DATA_ROOT / "results" / "rrr_global"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_FR = 0.5


# ═══════════════════════════════════════════════════════════════════════════
# Session loading + preprocessing
# ═══════════════════════════════════════════════════════════════════════════

def load_all_sessions(bin_size, min_label, smooth_sigma, align_event, drop_features=None):
    """Load, smooth and normalize all sessions.  Returns list of dicts."""
    sessions = []
    trial_len = TRIAL_WINDOW[1] - TRIAL_WINDOW[0]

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
                print(f"  SKIPPED (bad session): {date_dir.name}/{session_dir.name}")
                continue

            X, y, feat_names, n_per_probe = load_session_data(
                alf_dir, bin_size, TRIAL_WINDOW, min_label, align_event=align_event,
                drop_features=drop_features,
            )
            if X is None:
                continue

            n_trials, n_bins, n_feat = X.shape

            # Smooth spikes and filter neurons
            y_sm = gaussian_filter1d(y.astype(np.float64), smooth_sigma, axis=1)
            mean_fr = y.sum(axis=(0, 1)) / (n_trials * trial_len)
            good = mean_fr >= MIN_FR
            y_sm  = y_sm[:, :, good]
            y_raw = y[:, :, good].astype(np.float64)
            n_neurons = y_sm.shape[2]
            if n_neurons < 10:
                continue

            # Normalize X per-session
            X_flat = X.reshape(-1, n_feat)
            X_mu  = X_flat.mean(0, keepdims=True)
            X_sig = np.clip(X_flat.std(0, keepdims=True), 1e-8, None)
            X_norm = (X_flat - X_mu) / X_sig
            X_norm = np.hstack([X_norm, np.ones((X_norm.shape[0], 1))])  # + bias

            Y_flat     = y_sm.reshape(-1, n_neurons)
            Y_raw_flat = y_raw.reshape(-1, n_neurons)

            sessions.append({
                "date":         date_dir.name,
                "session":      session_dir.name,
                "session_date": session_date,
                "X":            X_norm,       # (n_samples, n_feat+1)
                "Y":            Y_flat,       # (n_samples, n_neurons)
                "Y_raw":        Y_raw_flat,
                "n_trials":     n_trials,
                "n_neurons":    n_neurons,
                "n_feat":       n_feat,
                "feat_names":   feat_names,
                "mean_fr":      mean_fr[good],
            })
            print(f"  {date_dir.name}/{session_dir.name}: "
                  f"X={X_norm.shape}, Y={Y_flat.shape}")

    return sessions


# ═══════════════════════════════════════════════════════════════════════════
# Global U via averaged feature-space covariance
# ═══════════════════════════════════════════════════════════════════════════

def compute_global_U(sessions, l2=1.0):
    """
    Average per-session B_ols @ B_ols.T to get a consensus feature-space
    covariance, then SVD for the global directions U_global.

    Returns
    -------
    U_global : (n_feat+1, n_feat+1)  — columns are global feature directions
    S_global : (n_feat+1,)           — corresponding singular values
    """
    n_feat_bias = sessions[0]["X"].shape[1]
    C_sum = np.zeros((n_feat_bias, n_feat_bias))

    for sess in sessions:
        X, Y = sess["X"], sess["Y"]
        n_neurons = Y.shape[1]
        XtX = X.T @ X + l2 * np.eye(n_feat_bias)
        XtY = X.T @ Y
        B_ols = np.linalg.solve(XtX, XtY)           # (n_feat+1, n_neurons)
        C_s   = (B_ols @ B_ols.T) / max(n_neurons, 1)
        C_sum += C_s

    C_global = C_sum / len(sessions)
    U_global, S_global, _ = np.linalg.svd(C_global, full_matrices=False)
    print(f"Global U: top-5 singular values = {S_global[:5]}")
    return U_global, S_global


# ═══════════════════════════════════════════════════════════════════════════
# Per-session V conditioned on global U
# ═══════════════════════════════════════════════════════════════════════════

def _r2_per_neuron(Y_true, Y_pred):
    ss_res = ((Y_true - Y_pred) ** 2).sum(0)
    ss_tot = ((Y_true - Y_true.mean(0)) ** 2).sum(0)
    return 1 - ss_res / np.clip(ss_tot, 1e-10, None)


def fit_session_global(sess, U_global, rank):
    """Project X onto global latents, regress Y to get V."""
    X, Y, Y_raw = sess["X"], sess["Y"], sess["Y_raw"]
    z = X @ U_global[:, :rank]                           # (n_samples, rank)
    ztZ = z.T @ z + 1e-6 * np.eye(rank)
    V   = np.linalg.solve(ztZ, z.T @ Y)                  # (rank, n_neurons)
    Y_pred = z @ V                                        # (n_samples, n_neurons)

    r2_sm  = _r2_per_neuron(Y, Y_pred)
    r2_raw = _r2_per_neuron(Y_raw, np.clip(Y_pred, 1e-3, None))

    return {
        "V":             V,
        "r2_per_neuron": r2_sm,
        "r2_raw_neuron": r2_raw,
        "r2_mean":       float(r2_sm.mean()),
        "r2_mean_raw":   float(r2_raw.mean()),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Full global RRR run
# ═══════════════════════════════════════════════════════════════════════════

def _filter_consistent_sessions(sessions):
    """Keep only sessions with the most common feature dimensionality."""
    from collections import Counter
    counts = Counter(s["X"].shape[1] for s in sessions)
    modal_n = counts.most_common(1)[0][0]
    kept = [s for s in sessions if s["X"].shape[1] == modal_n]
    dropped = len(sessions) - len(kept)
    if dropped:
        print(f"  Dropped {dropped} sessions with non-standard n_feat "
              f"(kept n_feat_bias={modal_n}, {len(kept)} sessions)")
    return kept


def run_global_rrr(sessions, ranks, l2=1.0):
    sessions = _filter_consistent_sessions(sessions)
    if len(sessions) < 2:
        raise ValueError("Fewer than 2 sessions with consistent features.")
    U_global, S_global = compute_global_U(sessions, l2=l2)

    all_results = []
    for rank in ranks:
        print(f"\n--- Rank {rank} ---")
        rank_sessions = []
        for sess in sessions:
            res = fit_session_global(sess, U_global, rank)
            entry = {
                "date":         sess["date"],
                "session":      sess["session"],
                "session_date": sess["session_date"],
                "n_neurons":    sess["n_neurons"],
                "n_trials":     sess["n_trials"],
                "feat_names":   sess["feat_names"],
                "rank":         rank,
                **res,
            }
            rank_sessions.append(entry)
            print(f"  {sess['date']}: R²(sm)={res['r2_mean']:.4f}, "
                  f"R²(raw)={res['r2_mean_raw']:.4f}")

        mean_r2 = np.mean([r["r2_mean"] for r in rank_sessions])
        all_results.append({
            "rank":         rank,
            "sessions":     rank_sessions,
            "r2_mean_all":  float(mean_r2),
        })

    best_rank = max(all_results, key=lambda x: x["r2_mean_all"])["rank"]
    print(f"\nBest rank: {best_rank}")
    return U_global, S_global, all_results, best_rank


# ═══════════════════════════════════════════════════════════════════════════
# Checkpoint I/O
# ═══════════════════════════════════════════════════════════════════════════

def save_checkpoint(U_global, S_global, all_results, best_rank):
    ckpt = {
        "U_global":  U_global.tolist(),
        "S_global":  S_global.tolist(),
        "best_rank": best_rank,
        "results":   _make_serializable(all_results),
    }
    path = OUTPUT_DIR / "rrr_global_checkpoint.json"
    with open(path, "w") as f:
        json.dump(ckpt, f)
    print(f"Checkpoint saved: {path}")


def load_checkpoint(path=None):
    path = Path(path) if path else (OUTPUT_DIR / "rrr_global_checkpoint.json")
    if not path.exists():
        print(f"No checkpoint found: {path}")
        return None
    with open(path) as f:
        ckpt = json.load(f)
    ckpt["U_global"] = np.array(ckpt["U_global"])
    ckpt["S_global"] = np.array(ckpt["S_global"])
    for rank_entry in ckpt["results"]:
        for sess in rank_entry["sessions"]:
            for key in ("V", "r2_per_neuron", "r2_raw_neuron"):
                if key in sess and isinstance(sess[key], list):
                    sess[key] = np.array(sess[key])
            if "session_date" in sess and isinstance(sess["session_date"], str):
                sess["session_date"] = datetime.fromisoformat(sess["session_date"])
    print(f"Loaded checkpoint: {path}")
    return ckpt


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

def plot_global_U(U_global, S_global, feat_names, best_rank, out_dir):
    n_feat = len(feat_names)
    U_feat = U_global[:n_feat, :]   # (n_feat, n_feat+1), drop bias row

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Singular value spectrum
    ax = axes[0]
    sv_norm = S_global / S_global.sum()
    n_sv = min(20, len(sv_norm))
    ax.bar(range(1, n_sv + 1), sv_norm[:n_sv], color="#1565C0", alpha=0.8)
    ax.axvline(best_rank + 0.5, color="r", ls="--", lw=2,
               label=f"Best rank = {best_rank}")
    ax.set_xlabel("Component index"); ax.set_ylabel("Normalized singular value")
    ax.set_title("Global U: singular value spectrum")
    ax.legend(); ax.grid(True, alpha=0.3)

    # Feature loading heatmap
    ax = axes[1]
    n_show = min(best_rank, 10)
    data = U_feat[:, :n_show].T    # (n_show, n_feat)
    vabs = np.abs(data).max()
    im = ax.imshow(data, aspect="auto", cmap="RdBu_r",
                   vmin=-vabs, vmax=vabs, interpolation="nearest")
    ax.set_yticks(range(n_show))
    ax.set_yticklabels([f"U{k+1}" for k in range(n_show)], fontsize=9)
    ax.set_xticks(range(n_feat))
    ax.set_xticklabels(feat_names, rotation=45, ha="right", fontsize=8)
    ax.set_title(f"Global feature loadings (top {n_show} components)")
    plt.colorbar(im, ax=ax, label="Loading weight")

    plt.suptitle("Global RRR: Shared Feature Directions (U_global)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "global_U.png", dpi=150, bbox_inches="tight")
    print(f"Saved: global_U.png")
    plt.close()


def plot_U_per_component(U_global, S_global, feat_names, best_rank, out_dir):
    """Bar chart of feature loadings for each global component."""
    n_feat = len(feat_names)
    U_feat = U_global[:n_feat, :]
    n_show = min(best_rank, 8)

    fig, axes = plt.subplots(1, n_show, figsize=(3.5 * n_show, 5), sharey=True)
    if n_show == 1:
        axes = [axes]

    for k, ax in enumerate(axes[:n_show]):
        vals = U_feat[:, k]
        colors = ["#1565C0" if v >= 0 else "#E65100" for v in vals]
        ax.barh(range(n_feat), vals, color=colors, alpha=0.85)
        ax.set_yticks(range(n_feat))
        if k == 0:
            ax.set_yticklabels(feat_names, fontsize=8)
        ax.axvline(0, color="k", lw=0.8)
        sv_frac = S_global[k] / S_global.sum()
        ax.set_title(f"U{k+1}\n({sv_frac:.1%} var)", fontsize=10)
        ax.grid(True, alpha=0.3, axis="x")

    plt.suptitle("Global feature loadings — shared across all sessions",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "global_U_loadings.png", dpi=150, bbox_inches="tight")
    print(f"Saved: global_U_loadings.png")
    plt.close()


def plot_quality_over_sessions(sessions_best, dates, best_rank, out_dir):
    r2s     = [s["r2_mean"]     for s in sessions_best]
    r2s_raw = [s["r2_mean_raw"] for s in sessions_best]
    nn      = [s["n_neurons"]   for s in sessions_best]
    x = np.arange(len(sessions_best))
    step = max(1, len(x) // 12)

    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)

    axes[0].plot(x, r2s,     "o-", color="#6A1B9A", lw=2, ms=5, label="Smoothed")
    axes[0].plot(x, r2s_raw, "s-", color="#E65100", lw=2, ms=5, label="Raw counts")
    axes[0].set_ylabel("R² (global U)")
    axes[0].set_title(f"Global RRR encoding quality — rank={best_rank}")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].bar(x, nn, color="#43A047", alpha=0.7, edgecolor="white")
    axes[1].set_ylabel("# neurons")
    axes[1].set_xticks(x[::step])
    axes[1].set_xticklabels([dates[i] for i in range(0, len(dates), step)],
                            rotation=45, ha="right", fontsize=7)
    axes[1].set_xlabel("Session date")
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.suptitle("Global RRR — Encoding Quality Over Sessions",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "global_quality.png", dpi=150, bbox_inches="tight")
    print(f"Saved: global_quality.png")
    plt.close()


def plot_V_analysis(sessions_best, dates, best_rank, out_dir):
    n_sess = len(sessions_best)
    x = np.arange(n_sess)
    step = max(1, n_sess // 12)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Mean |V_k| per latent dim over sessions
    ax = axes[0]
    cmap = cm.get_cmap("tab10", min(best_rank, 5))
    for k in range(min(best_rank, 5)):
        vals = []
        for s in sessions_best:
            V = np.array(s["V"])   # (rank, n_neurons)
            vals.append(np.abs(V[k]).mean() if k < V.shape[0] else np.nan)
        ax.plot(x, vals, "o-", color=cmap(k), lw=1.5, ms=4, label=f"V{k+1}")
    ax.set_ylabel("Mean |V_k| (neural loading strength)")
    ax.set_title("Neural component strengths under global U")
    ax.legend(ncol=3, fontsize=9); ax.grid(True, alpha=0.3)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([dates[i] for i in range(0, n_sess, step)],
                       rotation=45, ha="right", fontsize=7)

    # Frobenius cosine similarity of V between consecutive sessions
    ax = axes[1]
    sims = []
    for i in range(1, n_sess):
        V_p = np.array(sessions_best[i-1]["V"])
        V_c = np.array(sessions_best[i]["V"])
        if V_p.shape == V_c.shape:
            fn_p = np.linalg.norm(V_p, "fro")
            fn_c = np.linalg.norm(V_c, "fro")
            sim  = np.trace(V_p.T @ V_c) / (fn_p * fn_c + 1e-10)
        else:
            sim = np.nan
        sims.append(sim)
    ax.plot(x[1:], sims, "o-", color="#1565C0", lw=2, ms=5)
    ax.axhline(1.0, color="k", ls="--", lw=1, alpha=0.4, label="perfect stability")
    ax.set_ylabel("V cosine similarity (session i vs i−1)")
    ax.set_title("Neural weight stability between consecutive sessions")
    ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_xticks(x[1::step])
    ax.set_xticklabels([dates[i] for i in range(1, n_sess, step)],
                       rotation=45, ha="right", fontsize=7)

    plt.suptitle("Global RRR: Neural Weight (V) Dynamics",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "global_V_analysis.png", dpi=150, bbox_inches="tight")
    print(f"Saved: global_V_analysis.png")
    plt.close()

    # UMAP / PCA on V matrices (neurons as points)
    V_vecs, V_cols = [], []
    for di, s in enumerate(sessions_best):
        V = np.array(s["V"]).T   # (n_neurons, rank)
        V_vecs.append(V)
        V_cols.extend([di] * V.shape[0])

    max_r = max(V.shape[1] for V in V_vecs)
    V_padded = [np.hstack([V, np.zeros((V.shape[0], max_r - V.shape[1]))])
                if V.shape[1] < max_r else V for V in V_vecs]
    V_mat  = np.vstack(V_padded)
    V_cols = np.array(V_cols)
    V_norm = V_mat / np.clip(np.linalg.norm(V_mat, axis=1, keepdims=True), 1e-10, None)

    if V_mat.shape[0] >= 10:
        if HAS_UMAP and V_mat.shape[0] >= 15:
            nn = min(30, V_mat.shape[0] // 3)
            emb = umap_lib.UMAP(n_components=2, n_neighbors=nn,
                                min_dist=0.3, random_state=42).fit_transform(V_norm)
            method = "UMAP"
        else:
            emb = PCA(n_components=2).fit_transform(V_norm)
            method = "PCA"

        fig, ax = plt.subplots(figsize=(7, 6))
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=V_cols, cmap="viridis",
                        s=4, alpha=0.4, rasterized=True)
        plt.colorbar(sc, ax=ax, label="Session index")
        ax.set_xlabel(f"{method} 1"); ax.set_ylabel(f"{method} 2")
        ax.set_title(f"Global-U neural weight space (V) — all sessions\n"
                     f"each point = 1 neuron  ({method})")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(out_dir / "global_V_umap.png", dpi=150, bbox_inches="tight")
        print(f"Saved: global_V_umap.png")
        plt.close()


def plot_rank_sweep(all_results, out_dir):
    ranks   = [e["rank"]        for e in all_results]
    r2_vals = [e["r2_mean_all"] for e in all_results]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ranks, r2_vals, "o-", color="#6A1B9A", lw=2, ms=6)
    best_r = ranks[int(np.argmax(r2_vals))]
    ax.axvline(best_r, color="r", ls="--", lw=1.5, label=f"Best rank = {best_r}")
    ax.set_xlabel("Rank"); ax.set_ylabel("Mean R² across sessions")
    ax.set_title("Global RRR rank sweep")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "global_rank_sweep.png", dpi=150, bbox_inches="tight")
    print(f"Saved: global_rank_sweep.png")
    plt.close()


def plot_all(ckpt, out_dir):
    U_global  = ckpt["U_global"]
    S_global  = ckpt["S_global"]
    best_rank = ckpt["best_rank"]
    all_results = ckpt["results"]

    best_entry = next(e for e in all_results if e["rank"] == best_rank)
    sessions   = filter_bad_sessions(best_entry["sessions"])
    dates      = [s["date"] for s in sessions]
    feat_names = sessions[0].get("feat_names", [])

    plot_rank_sweep(all_results, out_dir)
    if feat_names:
        plot_global_U(U_global, S_global, feat_names, best_rank, out_dir)
        plot_U_per_component(U_global, S_global, feat_names, best_rank, out_dir)
    plot_quality_over_sessions(sessions, dates, best_rank, out_dir)
    plot_V_analysis(sessions, dates, best_rank, out_dir)


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Global RRR across chronic sessions")
    parser.add_argument("--ranks",        type=str,   default="1,2,3,5,10")
    parser.add_argument("--l2",           type=float, default=1.0,
                        help="L2 regularization for per-session B_ols computation")
    parser.add_argument("--bin_size",     type=float, default=DEFAULT_BIN_SIZE)
    parser.add_argument("--min_label",    type=float, default=DEFAULT_MIN_LABEL)
    parser.add_argument("--smooth_sigma", type=float, default=DEFAULT_SMOOTH_SIGMA)
    parser.add_argument("--align",        type=str,   default=DEFAULT_ALIGN,
                        help="Trial alignment event (feedback_times, stimOn_times, "
                             "firstMovement_times)")
    parser.add_argument("--tmin", type=float, default=None,
                        help="Trial window start (s), e.g. -0.5 for movement onset")
    parser.add_argument("--tmax", type=float, default=None,
                        help="Trial window end (s), e.g. 1.0 for movement onset")
    parser.add_argument("--output_dir",   type=str,   default=None)
    parser.add_argument("--plot_only",    action="store_true")
    parser.add_argument("--checkpoint",   type=str,   default=None)
    parser.add_argument("--drop_features", type=str, default=None,
                        help="Comma-separated feature names to drop (e.g. motion_energy_right)")
    args = parser.parse_args()

    if args.tmin is not None or args.tmax is not None:
        import fit_rrr_global as _self
        tmin = args.tmin if args.tmin is not None else TRIAL_WINDOW[0]
        tmax = args.tmax if args.tmax is not None else TRIAL_WINDOW[1]
        _self.TRIAL_WINDOW = (tmin, tmax)
        # Also patch the imported constant
        import fit_rrr_chronic as _rrr
        _rrr.TRIAL_WINDOW = (tmin, tmax)

    if args.output_dir:
        OUTPUT_DIR = Path(args.output_dir)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ranks = [int(r) for r in args.ranks.split(",")]

    drop_features = (
        [f.strip() for f in args.drop_features.split(",")]
        if args.drop_features else None
    )

    if args.plot_only:
        ckpt = load_checkpoint(args.checkpoint)
        if ckpt is None:
            sys.exit(1)
    else:
        print("Loading all sessions...")
        sessions = load_all_sessions(
            args.bin_size, args.min_label, args.smooth_sigma, args.align,
            drop_features=drop_features,
        )
        if len(sessions) < 2:
            print(f"Need ≥ 2 sessions; found {len(sessions)}.")
            sys.exit(1)

        print(f"\nFitting global RRR on {len(sessions)} sessions, "
              f"ranks={ranks}, l2={args.l2}")
        U_global, S_global, all_results, best_rank = run_global_rrr(
            sessions, ranks, l2=args.l2
        )
        save_checkpoint(U_global, S_global, all_results, best_rank)
        ckpt = {
            "U_global":  U_global,
            "S_global":  S_global,
            "best_rank": best_rank,
            "results":   all_results,
        }

    plot_all(ckpt, OUTPUT_DIR)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")
    print("Done!")
