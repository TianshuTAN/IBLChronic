"""
Plot TCN vs RRR encoding quality (R² and BPS) on the same axes.

Usage:
    python plot_tcn_rrr_comparison.py
    python plot_tcn_rrr_comparison.py --output results/tcn_v2
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

_SCRIPT_DIR = Path(__file__).parent
DATA_ROOT   = _SCRIPT_DIR  # results/ lives alongside the scripts

_DEFAULT_TCN_CKPT = DATA_ROOT / "results" / "tcn_v1" / "tcn_checkpoint.json"
_DEFAULT_RRR_CKPT = DATA_ROOT / "results" / "rrr_chronic" / "rrr_checkpoint.json"
_DEFAULT_OUT      = DATA_ROOT / "results" / "analysis"


def load_tcn(path=None):
    p = Path(path) if path else _DEFAULT_TCN_CKPT
    if not p.exists():
        print(f"TCN checkpoint not found: {p}")
        return {}
    data = json.load(open(p))
    return {r["date"]: {"r2": r["best_r2"], "bps": r.get("best_bps", np.nan),
                        "n_neurons": r["n_neurons"]} for r in data}


def load_rrr(path=None, use_raw_metrics=True):
    """Load RRR checkpoint. If use_raw_metrics and raw keys exist, use them for fair comparison (both models on raw counts). Returns (dict, all_sessions_have_raw)."""
    p = Path(path) if path else _DEFAULT_RRR_CKPT
    if not p.exists():
        print(f"RRR checkpoint not found: {p}")
        return {}, False
    data = json.load(open(p))
    all_have_raw = data and all("best_r2_raw" in r and "best_bps_raw" in r for r in data)
    out = {}
    for r in data:
        date = r["date"]
        use_raw = use_raw_metrics and "best_r2_raw" in r and "best_bps_raw" in r
        r2 = r.get("best_r2_raw") if use_raw else r["best_r2"]
        bps = r.get("best_bps_raw") if use_raw else r.get("best_bps", np.nan)
        if r2 is None:
            r2 = r["best_r2"]
        if bps is None or (isinstance(bps, float) and np.isnan(bps)):
            bps = r.get("best_bps", np.nan)
        out[date] = {
            "r2": r2, "bps": bps, "n_neurons": r["n_neurons"],
            "r2_smoothed": r["best_r2"],  # for outlier filter (always use smoothed for that)
        }
    return out, all_have_raw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",   type=str, default=str(_DEFAULT_OUT))
    parser.add_argument("--rrr_ckpt", type=str, default=None,
                        help="Path to RRR checkpoint JSON (default: results/rrr_chronic/rrr_checkpoint.json)")
    parser.add_argument("--tcn_ckpt", type=str, default=None,
                        help="Path to TCN checkpoint JSON (default: results/tcn_v1/tcn_checkpoint.json)")
    parser.add_argument("--no_fair", action="store_true",
                        help="Use RRR smoothed metrics (unfair: RRR on smoothed, TCN on raw)")
    args = parser.parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    tcn = load_tcn(args.tcn_ckpt)
    rrr, rrr_all_have_raw = load_rrr(args.rrr_ckpt, use_raw_metrics=not args.no_fair)
    common_dates = sorted(set(tcn) & set(rrr))
    # Exclude RRR outlier sessions (very negative smoothed R²) so the scale shows subtle changes
    RRR_R2_OUTLIER_THRESHOLD = -0.5
    common_dates = [d for d in common_dates if rrr[d]["r2_smoothed"] >= RRR_R2_OUTLIER_THRESHOLD]
    if not common_dates:
        print("No overlapping sessions between TCN and RRR (after excluding outliers).")
        return
    x = range(len(common_dates))
    tcn_r2 = [tcn[d]["r2"] for d in common_dates]
    tcn_bps = [tcn[d]["bps"] for d in common_dates]
    rrr_r2 = [rrr[d]["r2"] for d in common_dates]
    rrr_bps = [rrr[d]["bps"] for d in common_dates]

    use_fair = not args.no_fair and rrr_all_have_raw
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

    ax = axes[0]
    ax.plot(x, tcn_r2, "o-", color="#1565C0", linewidth=2, markersize=5, label="TCN")
    ax.plot(x, rrr_r2, "s-", color="#E65100", linewidth=2, markersize=5, label="RRR")
    ax.set_ylabel("R² (cross-validated)", fontsize=11)
    title = "Encoding Quality: TCN vs RRR (Mouse MM008)"
    if use_fair:
        title += " — both evaluated on raw counts"
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(x, tcn_bps, "o-", color="#1565C0", linewidth=2, markersize=5, label="TCN")
    ax.plot(x, rrr_bps, "s-", color="#E65100", linewidth=2, markersize=5, label="RRR")
    ax.set_ylabel("BPS (cross-validated)", fontsize=11)
    ax.set_title("Bits Per Spike: TCN vs RRR", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    n_neurons = [tcn[d]["n_neurons"] for d in common_dates]  # same for TCN and RRR
    ax.bar(x, n_neurons, color="#43A047", alpha=0.7, edgecolor="white")
    ax.set_ylabel("# neurons", fontsize=11)
    ax.set_title("Number of Neurons Per Session", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")

    step = max(1, len(common_dates) // 15)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([common_dates[i] for i in range(0, len(common_dates), step)],
                       rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Session date", fontsize=11)

    plt.tight_layout()
    fig.savefig(out_dir / "tcn_rrr_encoding_comparison.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {out_dir / 'tcn_rrr_encoding_comparison.png'}")
    plt.close()


if __name__ == "__main__":
    main()
