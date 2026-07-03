"""
diagnostic.py
=============
Run this BEFORE the full pipeline to understand your CLARE data.
It takes ~60 seconds and prints a complete picture of:
  - Label variance per participant (the #1 cause of r≈0)
  - Within-session vs between-session CL variance
  - Feature NaN rates (high NaN → imputation degrades signal)
  - Top feature-label raw Pearson correlations
  - EEG band power means (checks for artifact contamination)

Usage:
    python diagnostic.py --data_root ../data/CLARE
"""

import argparse, sys, os
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from data_loader import CLAREDataLoader
from pipeline import _impute_median
from features.eeg  import extract_eeg_features_all_windows
from features.ecg  import extract_ecg_features_all_windows
from features.eda  import extract_eda_features_all_windows
from features.gaze import extract_gaze_features_all_windows
from config import ECG_SR, EDA_SR, EEG_SR


def run(data_root):
    loader  = CLAREDataLoader(data_root)
    records = loader.load_all()
    print(f"\nLoaded {len(records)} records across {len(loader.participants)} participants.\n")

    # ── 1. LABEL STATISTICS ──────────────────────────────────────────
    print("=" * 70)
    print("LABEL STATISTICS PER PARTICIPANT")
    print("  std < 0.8  → flat responder → z-scoring amplifies noise")
    print("=" * 70)
    pid_labels = {}
    for rec in records:
        pid = rec['participant']
        pid_labels.setdefault(pid, []).extend(rec['labels'].tolist())

    all_stds = []
    for pid, lbls in pid_labels.items():
        arr = np.array(lbls)
        within_sess_stds = []
        for rec in records:
            if rec['participant'] == pid:
                within_sess_stds.append(np.std(rec['labels']))
        mean_within = np.mean(within_sess_stds)
        between_std = np.std([np.mean(rec['labels'])
                              for rec in records if rec['participant'] == pid])
        all_stds.append(arr.std())
        flag = ' *** FLAT ***' if arr.std() < 0.8 else ''
        print(f"  {pid}: overall_std={arr.std():.2f}  "
              f"mean_within_sess_std={mean_within:.2f}  "
              f"between_sess_std={between_std:.2f}  "
              f"range=[{arr.min():.0f},{arr.max():.0f}]{flag}")

    print(f"\n  Median overall std: {np.median(all_stds):.2f}")
    n_flat = sum(1 for s in all_stds if s < 0.8)
    print(f"  Flat responders (std<0.8): {n_flat}/{len(all_stds)}")

    # ── 2. FEATURE EXTRACTION ON FIRST 3 PARTICIPANTS ────────────────
    print("\n" + "=" * 70)
    print("FEATURE QUALITY CHECK (first 3 participants, session 0)")
    print("=" * 70)

    feat_records = [r for r in records if r['session'] == 0][:3]
    X_p_list, X_g_list, y_list = [], [], []
    physio_names = gaze_names = None

    for rec in feat_records:
        pid, t0, n_win = rec['participant'], rec.get('t0', 0.), rec['n_windows']
        em, en = extract_eeg_features_all_windows(
            rec['eeg_ts'], rec['eeg'], EEG_SR, rec['eeg_ch'], n_win, t0)
        ecm, ecn = extract_ecg_features_all_windows(
            rec['ecg_ts'], rec['ecg'], ECG_SR, n_win, t0)
        edm, edn = extract_eda_features_all_windows(
            rec['eda_ts'], rec['eda'], EDA_SR, n_win, t0)
        gm, gn = extract_gaze_features_all_windows(rec['gaze'], n_win, t0)

        if physio_names is None:
            physio_names = en + ecn + edn
            gaze_names   = gn

        X_p_list.append(np.hstack([em, ecm, edm]))
        X_g_list.append(gm)
        y_list.append(rec['labels'])

    X_p = np.vstack(X_p_list)
    X_g = np.vstack(X_g_list)
    y   = np.concatenate(y_list)

    # NaN rates
    print("\n  NaN rate per physio feature (only showing >10%):")
    high_nan = []
    for j, name in enumerate(physio_names):
        rate = np.isnan(X_p[:, j]).mean()
        if rate > 0.10:
            high_nan.append((name, rate))
            print(f"    {name:<55s} {rate:.0%}")
    if not high_nan:
        print("    None — all features have <10% NaN")

    print("\n  NaN rate per gaze feature (only showing >10%):")
    high_nan_g = []
    for j, name in enumerate(gaze_names):
        rate = np.isnan(X_g[:, j]).mean()
        if rate > 0.10:
            high_nan_g.append((name, rate))
            print(f"    {name:<55s} {rate:.0%}")
    if not high_nan_g:
        print("    None — all features have <10% NaN")

    # ── 3. RAW FEATURE-LABEL PEARSON R ───────────────────────────────
    print("\n" + "=" * 70)
    print("RAW FEATURE-LABEL CORRELATIONS (no normalisation, across 3 participants)")
    print("=" * 70)

    X_pi = _impute_median(X_p)
    X_gi = _impute_median(X_g)

    corrs_p = []
    for j, name in enumerate(physio_names):
        col = X_pi[:, j]
        if np.std(col) < 1e-9:
            continue
        r, _ = pearsonr(y, col)
        corrs_p.append((name, r))
    corrs_p.sort(key=lambda x: abs(x[1]), reverse=True)

    print("\n  Top 15 physio features by |r| with raw CL labels:")
    for name, r in corrs_p[:15]:
        bar = '█' * int(abs(r) * 50)
        sign = '+' if r >= 0 else '-'
        print(f"  {sign} {name:<55s} r={r:+.3f}  {bar}")

    corrs_g = []
    for j, name in enumerate(gaze_names):
        col = X_gi[:, j]
        if np.std(col) < 1e-9:
            continue
        r, _ = pearsonr(y, col)
        corrs_g.append((name, r))
    corrs_g.sort(key=lambda x: abs(x[1]), reverse=True)

    print("\n  Top 10 gaze features by |r| with raw CL labels:")
    for name, r in corrs_g[:10]:
        bar = '█' * int(abs(r) * 50)
        sign = '+' if r >= 0 else '-'
        print(f"  {sign} {name:<55s} r={r:+.3f}  {bar}")

    # ── 4. EEG BAND POWER SANITY CHECK ───────────────────────────────
    print("\n" + "=" * 70)
    print("EEG BAND POWER SANITY CHECK")
    print("  If delta > theta or gamma > alpha → artifact contamination")
    print("=" * 70)
    band_means = {}
    for band in ['delta', 'theta', 'alpha', 'beta', 'gamma']:
        cols = [j for j, n in enumerate(physio_names)
                if f'_{band}_abs' in n and 'frontal' not in n and 'global' not in n]
        if cols:
            vals = X_pi[:, cols]
            band_means[band] = float(np.nanmean(vals))

    for band, mean in band_means.items():
        bar = '█' * int(min(mean / max(band_means.values()), 1.0) * 40)
        print(f"  {band:<8s} mean_abs_power={mean:.2e}  {bar}")

    if band_means.get('delta', 0) > band_means.get('theta', 1):
        print("  *** WARNING: delta > theta — likely motion/EOG artifact ***")
    if band_means.get('gamma', 0) > band_means.get('alpha', 1):
        print("  *** WARNING: gamma > alpha — likely EMG artifact ***")

    # ── 5. QUICK RECOMMENDATION ──────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY AND NEXT STEPS")
    print("=" * 70)
    median_std = np.median(all_stds)
    if median_std < 0.8:
        print(f"\n  CRITICAL: Median label std={median_std:.2f} is very low.")
        print("  Per-participant z-scoring is amplifying noise into the target.")
        print("  Action: set STAGE1_NORMALISE_LABELS = False in config.py")
    elif n_flat > len(all_stds) // 3:
        print(f"\n  WARNING: {n_flat} flat responders (std<0.8).")
        print("  Consider excluding these participants or using raw labels.")

    max_r = max(abs(r) for _, r in corrs_p[:5]) if corrs_p else 0
    if max_r < 0.10:
        print(f"\n  CRITICAL: No physio feature has |r|>0.10 with raw labels.")
        print("  EEG band powers may be artifact-dominated (Muse headband).")
        print("  Action: set EEG_SKIP_ARTIFACT_BANDS = True in config.py")
        print("  This removes delta (EOG artifact) and gamma (EMG artifact).")

    print("\n  Recommended quick experiment:")
    print("    1. Set STAGE1_NORMALISE_LABELS = False in config.py")
    print("    2. Set EEG_SKIP_ARTIFACT_BANDS = True in config.py")
    print("    3. Rerun: python main.py --mode real --data_root ../data/CLARE")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', default='../data/CLARE')
    args = p.parse_args()
    run(args.data_root)
