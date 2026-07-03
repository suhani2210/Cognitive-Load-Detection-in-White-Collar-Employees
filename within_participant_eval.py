"""
within_participant_eval.py
==========================
Runs a Leave-One-Session-Out evaluation WITHIN each participant.
Train: 3 sessions of participant k   |   Test: 1 session of participant k.

This is NOT a generalisation test (it cannot predict new users).
It answers a different question: is the physiological signal informative
at all within a person?  If within-person r >> cross-participant LOSO r,
the features carry real CL signal but it is person-specific.

Usage:
    python within_participant_eval.py --data_root ../data/CLARE
"""
import argparse, sys, os
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
from collections import defaultdict
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from data_loader import CLAREDataLoader
from pipeline import _impute_median
from features.eeg  import extract_eeg_features_all_windows
from features.ecg  import extract_ecg_features_all_windows
from features.eda  import extract_eda_features_all_windows
from features.gaze import extract_gaze_features_all_windows
from config import ECG_SR, EDA_SR, EEG_SR


def _extract(rec):
    n, t0 = rec['n_windows'], rec.get('t0', 0.)
    em, en = extract_eeg_features_all_windows(
        rec['eeg_ts'], rec['eeg'], EEG_SR, rec['eeg_ch'], n, t0)
    ecm, _ = extract_ecg_features_all_windows(
        rec['ecg_ts'], rec['ecg'], ECG_SR, n, t0)
    edm, _ = extract_eda_features_all_windows(
        rec['eda_ts'], rec['eda'], EDA_SR, n, t0)
    gm, _  = extract_gaze_features_all_windows(rec['gaze'], n, t0)
    X_physio = np.hstack([em, ecm, edm])
    return X_physio, gm, rec['labels']


def run(data_root):
    loader  = CLAREDataLoader(data_root)
    records = loader.load_all()

    pid_records = defaultdict(list)
    for r in records:
        pid_records[r['participant']].append(r)

    physio_results, gaze_results = [], []

    print("\n=== WITHIN-PARTICIPANT LOOSO EVALUATION ===")
    print(f"{'PID':<8} {'Sessions':>8} {'Physio r':>12} {'Gaze r':>12}")
    print("-" * 50)

    for pid, recs in sorted(pid_records.items()):
        if len(recs) < 2:
            continue

        fold_r_p, fold_r_g = [], []

        for held_out in range(len(recs)):
            train_recs = [r for i, r in enumerate(recs) if i != held_out]
            test_rec   = recs[held_out]

            # Training
            Xp_tr = np.vstack([_extract(r)[0] for r in train_recs])
            Xg_tr = np.vstack([_extract(r)[1] for r in train_recs])
            y_tr  = np.concatenate([r['labels'] for r in train_recs])

            # Test
            Xp_te, Xg_te, y_te = _extract(test_rec)

            # Impute
            Xp_tr = _impute_median(Xp_tr); Xp_te = _impute_median(Xp_te)
            Xg_tr = _impute_median(Xg_tr); Xg_te = _impute_median(Xg_te)

            # Physio model (Ridge)
            sc_p = StandardScaler().fit(Xp_tr)
            m_p  = Ridge(alpha=1.0).fit(sc_p.transform(Xp_tr), y_tr)
            yp   = m_p.predict(sc_p.transform(Xp_te))
            r_p, _ = pearsonr(y_te, yp) if np.std(yp) > 0 else (0., 1.)
            fold_r_p.append(r_p)

            # Gaze model (Ridge)
            sc_g = StandardScaler().fit(Xg_tr)
            m_g  = Ridge(alpha=1.0).fit(sc_g.transform(Xg_tr), y_tr)
            yg   = m_g.predict(sc_g.transform(Xg_te))
            r_g, _ = pearsonr(y_te, yg) if np.std(yg) > 0 else (0., 1.)
            fold_r_g.append(r_g)

        mean_p = float(np.mean(fold_r_p))
        mean_g = float(np.mean(fold_r_g))
        physio_results.append(mean_p)
        gaze_results.append(mean_g)
        print(f"{pid:<8} {len(recs):>8} {mean_p:>12.3f} {mean_g:>12.3f}")

    print("-" * 50)
    print(f"{'MEAN':<8} {'':>8} {np.mean(physio_results):>12.3f} {np.mean(gaze_results):>12.3f}")
    print(f"{'MEDIAN':<8} {'':>8} {np.median(physio_results):>12.3f} {np.median(gaze_results):>12.3f}")

    print("""
=== INTERPRETATION ===
Within-participant r = upper bound of what the features can predict
for a person whose data the model has already seen.

Cross-participant LOSO r = what a deployed system gets for a brand new user
with NO calibration data.

If within_r >> loso_r:
  - Features contain real CL signal but it is person-specific.
  - The two-stage approach's CL_gaze is valid for supervised deployment
    (collect 2-3 sessions from a new user, retrain their gaze weights).
  - Cross-participant LOSO r ≈ 0.05-0.15 is normal and expected for
    consumer-grade EEG + self-report labels.

If within_r ≈ loso_r ≈ 0:
  - Features have no CL signal even within person.
  - Check timestamp alignment, label quality, feature computation.
""")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', default='../data/CLARE')
    args = p.parse_args()
    run(args.data_root)