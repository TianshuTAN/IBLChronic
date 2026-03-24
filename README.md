# IBLChronic: RRR and TCN Encoding Models for Chronic Neural Recordings

Encoding models that predict neural activity from behavioral features across chronic IBL recordings (mouse MM008, ~54 sessions over 3 months). Compares Reduced Rank Regression (RRR) and Temporal Convolutional Network (TCN) approaches.

## Environment

Runs on a SLURM cluster (Delta). Uses the `beast` conda environment:

```bash
conda activate beast
```

## Repository Structure

```
IBLChronic/
├── models/                         # Fitting scripts
│   ├── fit_rrr_chronic.py          # Standard RRR (base module — others import from here)
│   ├── fit_rrr_global.py           # Global RRR (shared U across sessions)
│   ├── fit_rrr_global_temporal.py  # Global Temporal RRR (shared temporal bases)
│   ├── fit_rrr_multialign.py       # Multi-Alignment RRR (stim + move + feedback)
│   ├── fit_rrr_temporal.py         # Temporal RRR (per-time-bin OLS)
│   ├── fit_tcn_chronic.py          # TCN (facemap KeypointsNetwork)
│   ├── fit_tcn_global.py           # Global TCN (averaged core weights)
│   ├── fit_tcn_temporal.py         # TCN with z-score preprocessing
│   └── bad_sessions.json           # 12 excluded sessions (noisy or failed fits)
└── analysis/
    ├── analyze_chronic.py          # V heatmaps, FR scatter, example cells, UMAP, RRR vs TCN
    ├── plot_helpers.py             # Shared plotting utilities
    └── plot_tcn_rrr_comparison.py  # RRR vs TCN comparison figures
```

## Data

- Raw data: `/projects/bezq/ttan5/IBL_Chronic_Data/churchlandlab_ucla/Subjects/MM008/`
- Session format: `<date>/<session_id>/alf/` (IBL ALF format: `.pqt`, `.npy`)
- **42 clean sessions** after bad-session filtering

## Models

| Script | Model | Mean R² | Notes |
|--------|-------|---------|-------|
| `fit_rrr_chronic.py` | Standard RRR | 0.130 (smoothed) | Feedback-aligned; base module |
| `fit_rrr_global.py` | Global RRR | 0.127 (smoothed) | Shared U across sessions; best rank=10 |
| `fit_rrr_temporal.py` | Temporal RRR | 0.086 (z-scored) | Per-time-bin OLS; measures trial-to-trial variability |
| `fit_rrr_global_temporal.py` | Global Temporal RRR | — | Shared temporal bases; not yet run |
| `fit_rrr_multialign.py` | Multi-Alignment RRR | 0.070 | Stim + movement + feedback aligned simultaneously |
| `fit_tcn_chronic.py` | TCN | 0.079 (raw) | facemap `KeypointsNetwork`; gabor-wavelet Conv1d |
| `fit_tcn_global.py` | Global TCN | — | Phase 3 fine-tune currently not working |
| `fit_tcn_temporal.py` | TCN (temporal) | — | Z-score preprocessing for fair RRR comparison; not yet run |

## Usage

All scripts support `--plot_only` to regenerate figures from an existing checkpoint without refitting.

**Standard RRR:**
```bash
cd models/
python fit_rrr_chronic.py [--min_label 0.5] [--bin_size 0.05] [--ranks 1,2,3,5,10,15,20]
```

**Global RRR:**
```bash
python fit_rrr_global.py [--ranks 1,2,3,5,7,10]
python fit_rrr_global.py --plot_only --checkpoint results/rrr_chronic/rrr_global_checkpoint.json
```

**Temporal RRR:**
```bash
python fit_rrr_temporal.py --ranks 1,2,3,5,7,10 --bin_size 0.05
python fit_rrr_temporal.py --plot_only --checkpoint results/rrr_temporal_clean/rrr_checkpoint.json
```

**TCN:**
```bash
python fit_tcn_chronic.py [--lr 1e-3] [--epochs 100] [--hidden 256]
python fit_tcn_chronic.py --plot_only --checkpoint results/tcn_v1/tcn_checkpoint.json
```

**Analysis and plots:**
```bash
cd analysis/
python analyze_chronic.py --task all
python analyze_chronic.py --task [rrr_tcn|vis_V|fr_scatter|example|umap]
```

## Design Notes

- `fit_rrr_chronic.py` is the **base module** — all other scripts import data loading, constants, and utilities from it
- All models use `KFold(n_splits=5, shuffle=True, random_state=42)` cross-validation
- Results checkpoint to JSON after each session — runs can be interrupted and resumed
- `bad_sessions.json` lists 12 sessions excluded from all fits; loaded automatically at import time
- **Standard/Global RRR** preprocessing: Gaussian-smoothed spike counts, z-scored features
- **Temporal RRR** preprocessing: z-score per `(neuron, time bin)` across trials — removes PSTH, measures trial-to-trial variability
