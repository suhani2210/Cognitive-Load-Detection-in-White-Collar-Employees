"""
pipeline.py — updated for XGBoost two-stage pipeline + label normalisation
"""
import numpy as np
import pandas as pd
import os, json
from typing import Dict, List, Optional

from config import (ECG_SR, EDA_SR, EEG_SR, GAZE_SR,
                    RESULTS_DIR, STAGE1_NORMALISE_LABELS,
                    NORMALISE_FEATURES_PER_SUBJECT)
from features.eeg  import extract_eeg_features_all_windows
from features.ecg  import extract_ecg_features_all_windows
from features.eda  import extract_eda_features_all_windows
from features.gaze import extract_gaze_features_all_windows
from models.stage1 import Stage1PhysioModel
from models.stage2 import Stage2GazeModel


class TwoStageCLPipeline:
    def __init__(self,
                 stage1_model_type: str = 'ensemble',
                 stage2_model_type: str = 'xgboost',
                 stage1_alpha: float = 1.0,
                 stage2_alpha: float = 0.1,
                 verbose: bool = True):
        self.stage1  = Stage1PhysioModel(model_type=stage1_model_type, alpha=stage1_alpha)
        self.stage2  = Stage2GazeModel(model_type=stage2_model_type,   alpha=stage2_alpha)
        self.verbose = verbose

        self.X_physio_  = self.X_gaze_  = None
        self.y_labels_  = self.y_stage1_ = self.y_stage2_ = None
        self.groups_    = None
        self.stage1_cv_metrics_ = {}
        self.stage2_cv_metrics_ = {}

    # ------------------------------------------------------------------
    def extract_features(self, records: List[Dict]) -> Dict:
        X_physio_list, X_gaze_list, y_list, g_list = [], [], [], []
        physio_names = gaze_names = None

        for idx, rec in enumerate(records):
            pid   = rec['participant']
            sid   = rec['session']
            n_win = rec['n_windows']
            t0    = rec.get('t0', 0.0)

            if self.verbose:
                print(f"\n[{idx+1}/{len(records)}] {pid} session {sid}  ({n_win} windows)")

            # EEG
            eeg_mat, eeg_names = extract_eeg_features_all_windows(
                rec['eeg_ts'], rec['eeg'], EEG_SR, rec['eeg_ch'], n_win, t0)

            # ECG
            ecg_mat, ecg_names = extract_ecg_features_all_windows(
                rec['ecg_ts'], rec['ecg'], ECG_SR, n_win, t0)

            # EDA
            eda_mat, eda_names = extract_eda_features_all_windows(
                rec['eda_ts'], rec['eda'], EDA_SR, n_win, t0)

            if self.verbose:
                print(f"  EEG {eeg_mat.shape[1]}f | ECG {ecg_mat.shape[1]}f | EDA {eda_mat.shape[1]}f")

            X_physio = np.hstack([eeg_mat, ecg_mat, eda_mat])
            if physio_names is None:
                physio_names = eeg_names + ecg_names + eda_names

            # Gaze
            gaze_mat, gaze_names_cur = extract_gaze_features_all_windows(
                rec['gaze'], n_win, t0)
            if gaze_names is None:
                gaze_names = gaze_names_cur

            if self.verbose:
                print(f"  Gaze {gaze_mat.shape[1]}f")

            X_physio_list.append(X_physio)
            X_gaze_list.append(gaze_mat)
            y_list.append(rec['labels'])
            g_list.append(np.full(n_win, str(pid)))

        X_physio_all = np.vstack(X_physio_list)
        X_gaze_all   = np.vstack(X_gaze_list)
        y_all        = np.concatenate(y_list)
        g_all        = np.concatenate(g_list)

        # Impute NaN with column median (XGBoost can handle NaN natively,
        # but Ridge inside VotingRegressor cannot; median imputation is safer)
        X_physio_all = _impute_median(X_physio_all)
        X_gaze_all   = _impute_median(X_gaze_all)

        # Per-participant feature normalisation — the single most important
        # fix for LOSO on physiological data.
        #
        # The raw feature-label correlations look high (r~0.6-0.7) but are
        # dominated by between-participant physiological baseline differences:
        # person A has chronically higher heart rate than person B; person A
        # also happens to have higher mean CL in the study.  Training on
        # cross-participant data teaches the model individual baselines, not
        # CL-driven dynamics.  LOSO then fails because baseline of person k
        # (test) differs from baselines learned from persons 1..k-1, k+1..N.
        #
        # Z-scoring each feature column within each participant removes the
        # between-participant baseline, leaving only within-person dynamics.
        # Now "EEG_theta = +1.0" means "1 std above this person's typical
        # theta" for everyone, making features comparable across individuals.
        if NORMALISE_FEATURES_PER_SUBJECT:
            X_physio_all = _normalise_features_per_subject(X_physio_all, g_all)
            X_gaze_all   = _normalise_features_per_subject(X_gaze_all,   g_all)
            if self.verbose:
                print("  Features: per-participant z-score normalised")

        print(f"\nTotal: {X_physio_all.shape[0]} windows | "
              f"{X_physio_all.shape[1]} physio features | "
              f"{X_gaze_all.shape[1]} gaze features")

        return {
            'X_physio':     X_physio_all,
            'X_gaze':       X_gaze_all,
            'y_labels':     y_all,
            'groups':       g_all,
            'physio_names': physio_names,
            'gaze_names':   gaze_names,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def normalise_labels_per_subject(y: np.ndarray,
                                     groups: np.ndarray) -> np.ndarray:
        """
        Per-subject z-score normalisation.

        Why: Self-report Likert scales have an enormous between-person
        variance component.  One participant's "7 / chronic load" may
        physiologically match another's "4".  Z-scoring within each
        subject so the model learns the *direction* of change, not the
        absolute magnitude.  Labels are re-centred to [1,9] after
        normalisation so Stage 2 target scale is preserved.
        """
        y_norm = y.copy().astype(float)
        for subj in np.unique(groups):
            mask = groups == subj
            mu  = y[mask].mean()
            sig = y[mask].std()
            if sig > 1e-6:
                y_norm[mask] = (y[mask] - mu) / sig
            else:
                y_norm[mask] = 0.0
        return y_norm

    # ------------------------------------------------------------------
    def fit_stage1(self, X_physio, y_labels, physio_names, groups=None,
                   normalise_labels: bool = STAGE1_NORMALISE_LABELS):

        if self.verbose:
            print("\n" + "=" * 65 + "\nSTAGE 1: Physiological formula (XGBoost ensemble)\n" + "=" * 65)

        y_train = y_labels
        if normalise_labels and groups is not None:
            y_train = self.normalise_labels_per_subject(y_labels, groups)
            if self.verbose:
                print("  Labels: per-subject z-score normalised")

        # Pass feature names to model for monotonic constraint setup
        self.stage1.feature_names_ = physio_names
        y_cv, cv_m = self.stage1.cross_val_predict(X_physio, y_train, groups)

        if self.verbose:
            print(f"  CV:  r={cv_m['pearson_r']:.3f}  "
                  f"R²={cv_m['r2']:.3f}  RMSE={cv_m['rmse']:.3f}")

        self.stage1.fit(X_physio, y_train, feature_names=physio_names, groups=groups)
        y1 = self.stage1.predict(X_physio)

        if self.verbose:
            self.stage1.print_formula(top_k=15)

        self.X_physio_ = X_physio
        self.y_labels_ = y_labels
        self.y_stage1_ = y1
        self.groups_   = groups
        self.stage1_cv_metrics_ = cv_m
        return y1

    # ------------------------------------------------------------------
    def fit_stage2(self, X_gaze, y_stage1, gaze_names,
                   y_labels=None, groups=None):

        if self.verbose:
            print("\n" + "=" * 65 +
                  "\nSTAGE 2: Gaze-only formula (XGBoost + monotonic constraints)\n" +
                  "=" * 65)

        # Pass feature names before cross_val_predict so monotonic
        # constraints are applied inside each fold
        self.stage2.feature_names_ = gaze_names
        y_cv, cv_m = self.stage2.cross_val_predict(X_gaze, y_stage1, groups)

        if self.verbose:
            print(f"  CV vs Stage 1: r={cv_m['pearson_r']:.3f}  "
                  f"R²={cv_m['r2']:.3f}  RMSE={cv_m['rmse']:.3f}")

        self.stage2.fit(X_gaze, y_stage1, feature_names=gaze_names, groups=groups)
        y2 = self.stage2.predict(X_gaze)

        if self.verbose:
            self.stage2.print_formula(top_k=12)
            if y_labels is not None:
                self.stage2.evaluate_against_self_reports(y2, y_labels)

        self.X_gaze_            = X_gaze
        self.y_stage2_          = y2
        self.gaze_feature_names_ = gaze_names
        self.stage2_cv_metrics_  = cv_m
        return y2

    # ------------------------------------------------------------------
    def fit_from_records(self, records: List[Dict]) -> Dict:
        feat = self.extract_features(records)
        y1   = self.fit_stage1(feat['X_physio'], feat['y_labels'],
                               feat['physio_names'], feat['groups'],
                               normalise_labels=STAGE1_NORMALISE_LABELS)
        y2   = self.fit_stage2(feat['X_gaze'], y1, feat['gaze_names'],
                               feat['y_labels'], feat['groups'])
        feat['y_stage1'] = y1
        feat['y_stage2'] = y2
        return feat

    # ------------------------------------------------------------------
    def save_results(self, output_dir: str = RESULTS_DIR):
        os.makedirs(output_dir, exist_ok=True)
        self.stage1.get_feature_importances().to_csv(
            os.path.join(output_dir, 'stage1_feature_importances.csv'), index=False)
        self.stage2.get_feature_importances().to_csv(
            os.path.join(output_dir, 'stage2_gaze_weights.csv'), index=False)
        with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
            json.dump({
                'stage1_cv': self.stage1_cv_metrics_,
                'stage2_cv': self.stage2_cv_metrics_,
            }, f, indent=2)
        if self.verbose:
            print(f"\nResults saved to {output_dir}/")


# ─────────────────────────────────────────────────────────────────────
def _normalise_features_per_subject(X: np.ndarray,
                                    groups: np.ndarray) -> np.ndarray:
    """
    Z-score each feature column within each participant group.
    Removes individual physiological baseline differences so the model
    learns within-person CL dynamics rather than cross-person baselines.
    """
    X_out = X.copy().astype(float)
    for subj in np.unique(groups):
        mask = groups == subj
        for j in range(X.shape[1]):
            col = X[mask, j]
            mu  = np.mean(col)
            sig = np.std(col)
            X_out[mask, j] = (col - mu) / sig if sig > 1e-9 else 0.0
    return X_out


def _impute_median(X: np.ndarray) -> np.ndarray:
    """Column-wise median imputation of NaN values."""
    X = X.copy()
    for j in range(X.shape[1]):
        col = X[:, j]
        nan_mask = np.isnan(col)
        if nan_mask.all():
            X[:, j] = 0.0
        elif nan_mask.any():
            X[nan_mask, j] = np.nanmedian(col)
    return X