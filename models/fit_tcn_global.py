"""
Fit TCN with shared temporal core across sessions (global TCN).

Three-phase pipeline:
  Phase 1 — Per-session training:
    Train one KeypointsNetwork per session (80/20 train/test split).
    Save full model.state_dict() as .pt files.
    Record R²/BPS as per-session baseline.

  Phase 2 — Global core aggregation:
    Load all Phase 1 state dicts.
    Average core.* weights element-wise → global_core.pt.

  Phase 3 — Fine-tune readout with frozen global core:
    For each session: load Phase 1 model, replace core with global core,
    freeze core weights, fine-tune non-core (readout) parameters.
    Record R²/BPS → compare to Phase 1 to measure sharing cost/benefit.

Usage:
    python fit_tcn_global.py [--epochs 100] [--epochs_ft 20] [--n_latents 256]
    python fit_tcn_global.py --plot_only --checkpoint results/tcn_global_v1/checkpoint.json
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import warnings
warnings.filterwarnings("ignore")

from scipy.ndimage import gaussian_filter1d
from facemap.neural_prediction.neural_model import KeypointsNetwork

from fit_tcn_chronic import compute_r2, compute_bps, DEVICE
from fit_rrr_chronic import (
    DATA_ROOT, SUBJECT_DIR, DEFAULT_BIN_SIZE, DEFAULT_SMOOTH_SIGMA,
    DEFAULT_MIN_LABEL, DEFAULT_ALIGN, TRIAL_WINDOW,
    load_session_data, _make_serializable,
    filter_bad_sessions, _BAD_SESSIONS,
)

OUTPUT_DIR = DATA_ROOT / "results" / "tcn_global_v1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = OUTPUT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SMOOTHING_PENALTY = 0.5


# ═══════════════════════════════════════════════════════════════════════════
# Preprocessing
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_session(X, y, smooth_sigma=DEFAULT_SMOOTH_SIGMA,
                       bin_size=DEFAULT_BIN_SIZE, min_fr=0.5):
    """Smooth, filter neurons, normalize X and y.  Returns dict or None."""
    n_trials, n_bins, n_feat = X.shape
    trial_len = TRIAL_WINDOW[1] - TRIAL_WINDOW[0]

    y_smooth = gaussian_filter1d(y.astype(np.float64), smooth_sigma, axis=1)
    mean_fr = y.sum(axis=(0, 1)) / (n_trials * trial_len)
    good = mean_fr >= min_fr
    if good.sum() < 10:
        return None

    y_smooth = y_smooth[:, :, good]
    y_raw = y[:, :, good]
    n_neurons = int(good.sum())

    X_flat = X.reshape(-1, n_feat)
    X_mean = X_flat.mean(axis=0)
    X_std = np.clip(X_flat.std(axis=0), 1e-8, None)
    X_norm = (X - X_mean) / X_std

    y_flat = y_smooth.reshape(-1, n_neurons)
    y_mean = y_flat.mean(axis=0)
    y_std = np.clip(y_flat.std(axis=0), 1e-8, None)
    y_norm = (y_smooth - y_mean) / y_std

    return dict(
        X_norm=X_norm, y_norm=y_norm, y_raw=y_raw,
        X_mean=X_mean, X_std=X_std,
        y_mean=y_mean, y_std=y_std,
        good_neurons=good, n_neurons=n_neurons,
        n_feat=n_feat, n_bins=n_bins, n_trials=n_trials,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Shared training loop
# ═══════════════════════════════════════════════════════════════════════════

def _train_loop(model, X_tr_t, y_tr_t, y_norm_te_t, X_te_t,
                y_mean, y_std, optimizer, epochs, n_bins):
    """Train model with early stopping; return best denormalized test predictions."""
    anneal_epoch = epochs // 2
    best_loss = np.inf
    best_pred = None
    patience = 0

    for epoch in range(epochs):
        if epoch == anneal_epoch:
            for pg in optimizer.param_groups:
                pg["lr"] /= 10.0

        model.train()
        optimizer.zero_grad()
        pred, _ = model(X_tr_t)
        pred = pred[:, :n_bins, :]
        loss = ((pred - y_tr_t) ** 2).mean()
        loss += SMOOTHING_PENALTY * (
            torch.diff(model.core.features[1].weight) ** 2
        ).sum()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            model.eval()
            te_pred, _ = model(X_te_t)
            te_pred = te_pred[:, :n_bins, :]
            te_loss = ((te_pred - y_norm_te_t) ** 2).mean().item()

        if te_loss < best_loss:
            best_loss = te_loss
            best_pred = te_pred.cpu().numpy() * y_std + y_mean
            patience = 0
        else:
            patience += 1
            if patience >= 15:
                break

    best_pred = np.clip(np.nan_to_num(best_pred, nan=1e-3), 1e-3, None)
    return best_pred


def _split_idx(n_trials, seed=42):
    rng = np.random.default_rng(seed)
    idx = np.arange(n_trials)
    rng.shuffle(idx)
    split = int(0.8 * n_trials)
    return idx[:split], idx[split:]


# ═══════════════════════════════════════════════════════════════════════════
# Phase 1: Per-session training + save state dict
# ═══════════════════════════════════════════════════════════════════════════

def train_and_save_full_session(session_id, prep, lr, wd, epochs,
                                n_latents, n_filt, kernel_size):
    """Train one model per session, save state_dict, return R²/BPS metrics."""
    n_bins = prep["n_bins"]
    n_feat = prep["n_feat"]
    n_neurons = prep["n_neurons"]

    tr_idx, te_idx = _split_idx(prep["n_trials"])

    X_tr_t = torch.tensor(prep["X_norm"][tr_idx], dtype=torch.float32).to(DEVICE)
    y_tr_t = torch.tensor(prep["y_norm"][tr_idx], dtype=torch.float32).to(DEVICE)
    X_te_t = torch.tensor(prep["X_norm"][te_idx], dtype=torch.float32).to(DEVICE)
    y_norm_te_t = torch.tensor(prep["y_norm"][te_idx], dtype=torch.float32).to(DEVICE)
    y_raw_te = prep["y_raw"][te_idx]

    model = KeypointsNetwork(
        n_in=n_feat, n_out=n_neurons,
        n_filt=n_filt, kernel_size=min(kernel_size, n_bins),
        n_latents=n_latents,
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    best_pred = _train_loop(
        model, X_tr_t, y_tr_t, y_norm_te_t, X_te_t,
        prep["y_mean"], prep["y_std"], optimizer, epochs, n_bins,
    )

    safe_id = session_id.replace("/", "_")
    model_path = MODELS_DIR / f"{safe_id}_model.pt"
    torch.save(model.state_dict(), model_path)

    raw_flat = y_raw_te.reshape(-1, n_neurons)
    pred_flat = best_pred.reshape(-1, n_neurons)
    r2 = float(np.nanmean(compute_r2(raw_flat, pred_flat)))
    bps = float(np.nanmean(compute_bps(raw_flat, pred_flat)))

    print(f"  [Phase1] {session_id}: R²={r2:.4f}, BPS={bps:.4f} → {model_path.name}")
    return {"r2": r2, "bps": bps, "model_path": str(model_path), "n_neurons": n_neurons}


# ═══════════════════════════════════════════════════════════════════════════
# Phase 2: Global core aggregation
# ═══════════════════════════════════════════════════════════════════════════

def aggregate_global_core(model_paths):
    """Average core.* parameters across all session models → global_core.pt."""
    core_keys = None
    accum = {}
    count = 0

    for path in model_paths:
        sd = torch.load(path, map_location="cpu")
        if core_keys is None:
            core_keys = [k for k in sd.keys() if k.startswith("core.")]
            for k in core_keys:
                accum[k] = torch.zeros_like(sd[k], dtype=torch.float32)
        for k in core_keys:
            accum[k] += sd[k].float()
        count += 1

    if count == 0:
        raise ValueError("No models to aggregate")

    global_core_sd = {k: v / count for k, v in accum.items()}
    out_path = OUTPUT_DIR / "global_core.pt"
    torch.save(global_core_sd, out_path)
    print(f"[Phase2] Averaged core weights from {count} sessions → {out_path}")
    return global_core_sd


# ═══════════════════════════════════════════════════════════════════════════
# Phase 3: Fine-tune readout with frozen global core
# ═══════════════════════════════════════════════════════════════════════════

def finetune_readout(session_id, prep, global_core_sd, model_path,
                     lr, wd, epochs_ft, n_latents, n_filt, kernel_size):
    """Load Phase 1 model, replace core with global core (frozen), fine-tune readout."""
    n_bins = prep["n_bins"]
    n_feat = prep["n_feat"]
    n_neurons = prep["n_neurons"]

    tr_idx, te_idx = _split_idx(prep["n_trials"])  # same split as Phase 1

    X_tr_t = torch.tensor(prep["X_norm"][tr_idx], dtype=torch.float32).to(DEVICE)
    y_tr_t = torch.tensor(prep["y_norm"][tr_idx], dtype=torch.float32).to(DEVICE)
    X_te_t = torch.tensor(prep["X_norm"][te_idx], dtype=torch.float32).to(DEVICE)
    y_norm_te_t = torch.tensor(prep["y_norm"][te_idx], dtype=torch.float32).to(DEVICE)
    y_raw_te = prep["y_raw"][te_idx]

    model = KeypointsNetwork(
        n_in=n_feat, n_out=n_neurons,
        n_filt=n_filt, kernel_size=min(kernel_size, n_bins),
        n_latents=n_latents,
    ).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))

    # Replace core with global core and freeze it
    current_sd = model.state_dict()
    for k, v in global_core_sd.items():
        current_sd[k] = v.to(DEVICE)
    model.load_state_dict(current_sd)
    model.core.requires_grad_(False)

    # Fine-tune only non-core parameters (readout / linear head)
    ft_params = [p for name, p in model.named_parameters()
                 if not name.startswith("core.")]
    if not ft_params:
        ft_params = list(model.parameters())

    optimizer = torch.optim.AdamW(ft_params, lr=lr, weight_decay=wd)

    best_pred = _train_loop(
        model, X_tr_t, y_tr_t, y_norm_te_t, X_te_t,
        prep["y_mean"], prep["y_std"], optimizer, epochs_ft, n_bins,
    )

    raw_flat = y_raw_te.reshape(-1, n_neurons)
    pred_flat = best_pred.reshape(-1, n_neurons)
    r2 = float(np.nanmean(compute_r2(raw_flat, pred_flat)))
    bps = float(np.nanmean(compute_bps(raw_flat, pred_flat)))

    print(f"  [Phase3] {session_id}: R²={r2:.4f}, BPS={bps:.4f}")
    return {"r2": r2, "bps": bps, "n_neurons": n_neurons}


# ═══════════════════════════════════════════════════════════════════════════
# Orchestration
# ═══════════════════════════════════════════════════════════════════════════

def _collect_sessions():
    sessions = []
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
            if key in _BAD_SESSIONS:
                print(f"SKIPPED (bad session): {date_dir.name}/{session_dir.name}")
                continue
            sessions.append(dict(
                date=date_dir.name,
                session=session_dir.name,
                alf_dir=alf_dir,
                session_id=f"{date_dir.name}/{session_dir.name}",
            ))
    return sessions


def run_phase1(sessions, bin_size, min_label, smooth_sigma, align_event,
               lr, wd, epochs, n_latents, n_filt, kernel_size):
    print("\n" + "=" * 60)
    print("PHASE 1: Per-session training")
    print("=" * 60)
    phase1_results = []
    for s in sessions:
        session_id = s["session_id"]
        X, y, feat_names, n_per_probe = load_session_data(
            s["alf_dir"], bin_size, TRIAL_WINDOW, min_label, align_event=align_event
        )
        if X is None:
            print(f"  SKIPPED (missing data): {session_id}")
            continue
        prep = preprocess_session(X, y, smooth_sigma, bin_size)
        if prep is None:
            print(f"  SKIPPED (too few neurons): {session_id}")
            continue
        metrics = train_and_save_full_session(
            session_id, prep, lr, wd, epochs, n_latents, n_filt, kernel_size
        )
        metrics.update(dict(
            date=s["date"], session=s["session"],
            session_id=session_id, feature_names=feat_names,
            n_per_probe=n_per_probe,
        ))
        phase1_results.append(metrics)
        _save_checkpoint({"phase": "phase1", "results": phase1_results})
    return phase1_results


def run_phase2(phase1_results):
    print("\n" + "=" * 60)
    print("PHASE 2: Global core aggregation")
    print("=" * 60)
    model_paths = [Path(r["model_path"]) for r in phase1_results
                   if Path(r["model_path"]).exists()]
    return aggregate_global_core(model_paths)


def run_phase3(sessions, phase1_results, global_core_sd, bin_size, min_label,
               smooth_sigma, align_event, lr, wd, epochs_ft,
               n_latents, n_filt, kernel_size):
    print("\n" + "=" * 60)
    print("PHASE 3: Fine-tune readout with frozen global core")
    print("=" * 60)
    p1_by_id = {r["session_id"]: r for r in phase1_results}
    phase3_results = []
    for s in sessions:
        session_id = s["session_id"]
        if session_id not in p1_by_id:
            continue
        p1 = p1_by_id[session_id]
        X, y, feat_names, n_per_probe = load_session_data(
            s["alf_dir"], bin_size, TRIAL_WINDOW, min_label, align_event=align_event
        )
        if X is None:
            continue
        prep = preprocess_session(X, y, smooth_sigma, bin_size)
        if prep is None:
            continue
        metrics = finetune_readout(
            session_id, prep, global_core_sd, p1["model_path"],
            lr, wd, epochs_ft, n_latents, n_filt, kernel_size,
        )
        metrics.update(dict(
            date=s["date"], session=s["session"], session_id=session_id,
        ))
        phase3_results.append(metrics)
        _save_checkpoint({
            "phase": "phase3",
            "phase1": phase1_results,
            "phase3": phase3_results,
        })
    return phase3_results


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

def plot_results(phase1_results, phase3_results):
    """Side-by-side R² and BPS comparison: per-session vs global core."""
    p1_by_id = {r["session_id"]: r for r in phase1_results}
    p3_by_id = {r["session_id"]: r for r in phase3_results}
    common = sorted(set(p1_by_id) & set(p3_by_id))
    if not common:
        print("No matched sessions to plot")
        return

    dates = [p1_by_id[sid]["date"] for sid in common]
    r2_p1 = np.array([p1_by_id[sid]["r2"] for sid in common])
    r2_p3 = np.array([p3_by_id[sid]["r2"] for sid in common])
    bps_p1 = np.array([p1_by_id[sid].get("bps", np.nan) for sid in common])
    bps_p3 = np.array([p3_by_id[sid].get("bps", np.nan) for sid in common])
    x = np.arange(len(common))

    # R² comparison + delta
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

    ax = axes[0]
    ax.plot(x, r2_p1, "o-", color="#1565C0", linewidth=2, markersize=5,
            label="Per-session (Phase 1)")
    ax.plot(x, r2_p3, "s--", color="#E53935", linewidth=2, markersize=5,
            label="Global core (Phase 3)")
    ax.set_ylabel("R² (test)", fontsize=11)
    ax.set_title("Global TCN: Per-session vs Shared Core R²",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    delta = r2_p3 - r2_p1
    bar_colors = ["#43A047" if d >= 0 else "#E53935" for d in delta]
    ax.bar(x, delta, color=bar_colors, alpha=0.8, edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_ylabel("ΔR² (global − per-session)", fontsize=11)
    ax.set_title("Benefit of Shared Core (positive = global helps)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "r2_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close()

    # BPS comparison
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(x, bps_p1, "o-", color="#1565C0", linewidth=2, markersize=5,
            label="Per-session (Phase 1)")
    ax.plot(x, bps_p3, "s--", color="#E53935", linewidth=2, markersize=5,
            label="Global core (Phase 3)")
    ax.set_xticks(x)
    ax.set_xticklabels(dates, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)
    ax.set_ylabel("BPS", fontsize=11)
    ax.set_title("Global TCN: BPS Comparison", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    bps_path = OUTPUT_DIR / "bps_comparison.png"
    fig.savefig(bps_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {bps_path}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════
# Checkpoint I/O
# ═══════════════════════════════════════════════════════════════════════════

def _save_checkpoint(data):
    ckpt = OUTPUT_DIR / "checkpoint.json"
    with open(ckpt, "w") as f:
        json.dump(_make_serializable(data), f, indent=2)


def _load_checkpoint(ckpt_path=None):
    if ckpt_path is None:
        ckpt_path = OUTPUT_DIR / "checkpoint.json"
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        print(f"No checkpoint at {ckpt_path}")
        return None
    with open(ckpt_path) as f:
        data = json.load(f)
    print(f"Loaded checkpoint from {ckpt_path}")
    return data


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fit TCN with shared global core across chronic sessions"
    )
    parser.add_argument("--bin_size", type=float, default=DEFAULT_BIN_SIZE)
    parser.add_argument("--min_label", type=float, default=DEFAULT_MIN_LABEL)
    parser.add_argument("--smooth_sigma", type=float, default=DEFAULT_SMOOTH_SIGMA)
    parser.add_argument("--align", type=str, default=DEFAULT_ALIGN)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--epochs_ft", type=int, default=20)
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
        MODELS_DIR = OUTPUT_DIR / "models"
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

    LOG_DIR = DATA_ROOT / "logs"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(LOG_DIR / f"tcn_global_{timestamp}.log"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger()

    log.info("=" * 60)
    log.info("TCN Global Core — Chronic Recording Analysis")
    log.info("=" * 60)
    log.info(f"  Device: {DEVICE}")
    log.info(f"  Epochs (phase1): {args.epochs}, Epochs (phase3 ft): {args.epochs_ft}")
    log.info(f"  Latents: {args.n_latents}, Filters: {args.n_filt}, "
             f"Kernel: {args.kernel_size}")
    log.info(f"  Output: {OUTPUT_DIR}")

    if args.plot_only:
        ckpt = _load_checkpoint(args.checkpoint)
        if ckpt is None:
            sys.exit(1)
        p1 = ckpt.get("phase1") or ckpt.get("results", [])
        p3 = ckpt.get("phase3", [])
        if not p1 or not p3:
            print("Checkpoint missing phase1/phase3 data")
            sys.exit(1)
        plot_results(p1, p3)
        sys.exit(0)

    sessions = _collect_sessions()
    log.info(f"Found {len(sessions)} sessions (after bad-session exclusion)")

    phase1_results = run_phase1(
        sessions, args.bin_size, args.min_label, args.smooth_sigma, args.align,
        args.lr, args.wd, args.epochs, args.n_latents, args.n_filt, args.kernel_size,
    )
    log.info(f"Phase 1 done: {len(phase1_results)} sessions fitted")

    global_core_sd = run_phase2(phase1_results)

    phase3_results = run_phase3(
        sessions, phase1_results, global_core_sd,
        args.bin_size, args.min_label, args.smooth_sigma, args.align,
        args.lr, args.wd, args.epochs_ft,
        args.n_latents, args.n_filt, args.kernel_size,
    )
    log.info(f"Phase 3 done: {len(phase3_results)} sessions fine-tuned")

    _save_checkpoint({
        "phase": "complete",
        "phase1": phase1_results,
        "phase3": phase3_results,
    })
    plot_results(phase1_results, phase3_results)
    log.info(f"All outputs saved to: {OUTPUT_DIR}")
    log.info("Done!")
