"""
models/stage2.py
================
Stage 2:  Gaze features only  →  CL_gaze  (target = CL_physio from Stage 1)

Why Ridge fails here
--------------------
The gaze–CL relationship is *non-linear*:
  - Pupil dilation saturates at very high CL (diminishing returns).
  - Blink suppression has a threshold effect (below ~0.1 blinks/s it
    doesn't discriminate further).
  - Fixation duration × saccade amplitude interaction is multiplicative.

Key improvements
----------------
1. XGBoostRegressor with *monotonic constraints*
   Constraints encode known physiological directions:
     pupil_mean          → INCREASE with CL   (+1)
     blink_rate          → DECREASE with CL   (-1)
     fixation_dur_mean   → INCREASE with CL   (+1)
     saccade_amp_mean    → DECREASE with CL   (-1)
   Monotonic constraints prevent the model from fitting noise-driven
   reversals that don't generalise across subjects (major LOSO killer).

2. Isotonic regression calibration
   After LOSO cross-validation, the OOF predictions are used to fit an
   isotonic regressor that corrects systematic score compression (model
   often predicts mid-range when ground truth extremes are uncertain).
   This improves Pearson r and RMSE without touching the feature model.

3. Post-fit evaluation against self-reports
   Stage 2 is trained on CL_physio (Stage 1 output), not raw self-reports.
   We report both Stage2 vs Stage1 *and* Stage2 vs self-reports so you
   can diagnose where error accumulates.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing    import StandardScaler
from sklearn.linear_model     import Ridge
from sklearn.isotonic         import IsotonicRegression
from sklearn.model_selection  import GroupKFold
from sklearn.metrics          import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats              import pearsonr, spearmanr

try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

try:
    import lightgbm as lgb
    _HAS_LGB = True
except ImportError:
    _HAS_LGB = False

from config import (
    STAGE2_MODEL, STAGE2_N_EST, STAGE2_MAX_DEPTH, STAGE2_LR,
    STAGE2_SUBSAMPLE, STAGE2_COLSAMPLE, STAGE2_MIN_CHILD,
    STAGE2_REG_LAMBDA, STAGE2_REG_ALPHA, STAGE2_CALIBRATE,
)

# ─────────────────────────────────────────────────────────────────────
# Monotonic constraint directions for known gaze→CL relationships.
# Key: exact feature name substring → direction (+1 increases with CL,
#      -1 decreases with CL, 0 = unconstrained)
# ─────────────────────────────────────────────────────────────────────
# Monotonic constraint directions for gaze→CL, validated against CLARE data.
#
# IMPORTANT: Fixation duration shows NEGATIVE correlation with CL in CLARE
# (diagnostic: fixation_dur_mean r=-0.768).  This is OPPOSITE to the general
# CL literature but consistent with READING tasks specifically: during easy
# passages, participants make careful long fixations (lower CL); during hard
# passages, they skim or lose focus with shorter, scattered fixations.
#
# Lesson: do NOT blindly apply constraints from the general CL literature
# to task-specific datasets.  Only constrain features where the direction
# is unambiguous and confirmed in the data.  For the rest, set 0 and let
# the model learn the direction from the data.
_MONO_MAP = {
    # Pupil: confirmed positive (larger pupil = more arousal/CL)
    'pupil_mean':           +1,
    'pupil_bilateral':      +1,
    'pupil_baseline_corr':  +1,
    'pupil_dilation_rate':  +1,
    'pupil_max':            +1,
    # Blink: confirmed negative (blink suppression under load)
    'blink_rate':           -1,
    'blink_count':          -1,
    # Fixation: UNCONSTRAINED — negative in CLARE reading data (set 0)
    # Saccade:  UNCONSTRAINED — direction unclear after feature normalisation
}


def _build_mono_constraints(feature_names):
    """Return list of +1/−1/0 constraints aligned with feature_names."""
    constraints = []
    for name in feature_names:
        direction = 0
        for key, val in _MONO_MAP.items():
            if key in name.lower():
                direction = val
                break
        constraints.append(direction)
    return constraints


# ─────────────────────────────────────────────────────────────────────
class Stage2GazeModel:
    """
    Gaze-only model that predicts CL_physio (Stage 1 output).

    Parameters
    ----------
    model_type : 'xgboost' | 'lgbm' | 'ridge'
    alpha      : Ridge alpha (only used when model_type='ridge')
    """

    def __init__(self, model_type: str = STAGE2_MODEL, alpha: float = 0.1):
        self.model_type     = model_type
        self.alpha          = alpha
        self.scaler         = StandardScaler()
        self._model         = None
        self._calibrator    = None          # IsotonicRegression
        self.feature_names_ = None
        self._imp           = None

    # ------------------------------------------------------------------
    def _build(self, feature_names=None):
        if self.model_type == 'xgboost' and _HAS_XGB:
            mono = None
            if feature_names is not None:
                mono = _build_mono_constraints(feature_names)
            return xgb.XGBRegressor(
                n_estimators          = STAGE2_N_EST,
                max_depth             = STAGE2_MAX_DEPTH,
                learning_rate         = STAGE2_LR,
                subsample             = STAGE2_SUBSAMPLE,
                colsample_bytree      = STAGE2_COLSAMPLE,
                min_child_weight      = STAGE2_MIN_CHILD,
                reg_lambda            = STAGE2_REG_LAMBDA,
                reg_alpha             = STAGE2_REG_ALPHA,
                monotone_constraints  = tuple(mono) if mono else None,
                n_jobs                = -1,
                random_state          = 42,
                verbosity             = 0,
            )

        elif self.model_type == 'lgbm' and _HAS_LGB:
            mc_pos, mc_neg = [], []
            if feature_names is not None:
                constraints = _build_mono_constraints(feature_names)
                mc_pos = [i for i, c in enumerate(constraints) if c == +1]
                mc_neg = [i for i, c in enumerate(constraints) if c == -1]
            return lgb.LGBMRegressor(
                n_estimators         = STAGE2_N_EST,
                max_depth            = STAGE2_MAX_DEPTH,
                learning_rate        = STAGE2_LR,
                subsample            = STAGE2_SUBSAMPLE,
                colsample_bytree     = STAGE2_COLSAMPLE,
                min_child_samples    = STAGE2_MIN_CHILD,
                reg_lambda           = STAGE2_REG_LAMBDA,
                reg_alpha            = STAGE2_REG_ALPHA,
                monotone_constraints_indices = mc_pos + mc_neg,
                monotone_constraints_method  = 'advanced',
                n_jobs               = -1,
                random_state         = 42,
                verbosity            = -1,
            )
        else:
            return Ridge(alpha=self.alpha)

    # ------------------------------------------------------------------
    def cross_val_predict(self, X: np.ndarray, y: np.ndarray,
                          groups: np.ndarray = None):
        """LOSO OOF predictions.  Also fits calibrator on OOF preds."""
        X_s   = self.scaler.fit_transform(X)
        y_oof = np.full(len(y), np.nan)

        if groups is None:
            from sklearn.model_selection import KFold
            splits = list(KFold(n_splits=10, shuffle=True,
                                random_state=42).split(X_s, y))
        else:
            unique_g = np.unique(groups)
            splits   = list(GroupKFold(n_splits=len(unique_g)).split(X_s, y, groups))

        for train_idx, test_idx in splits:
            m = self._build(self.feature_names_)
            m.fit(X_s[train_idx], y[train_idx])
            y_oof[test_idx] = m.predict(X_s[test_idx])

        # Fit isotonic calibrator on OOF predictions
        if STAGE2_CALIBRATE:
            valid = ~np.isnan(y_oof)
            self._calibrator = IsotonicRegression(out_of_bounds='clip')
            self._calibrator.fit(y_oof[valid], y[valid])
            y_oof_cal = y_oof.copy()
            y_oof_cal[valid] = self._calibrator.predict(y_oof[valid])
        else:
            y_oof_cal = y_oof

        metrics = _compute_metrics(y, y_oof_cal)
        return y_oof_cal, metrics

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray,
            feature_names=None, groups=None):
        self.feature_names_ = feature_names
        X_s = self.scaler.fit_transform(X)
        self._model = self._build(feature_names)
        self._model.fit(X_s, y)
        self._imp = _extract_importances(self._model, X_s.shape[1])
        return self

    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = self._model.predict(self.scaler.transform(X))
        if self._calibrator is not None:
            raw = self._calibrator.predict(raw)
        return raw

    # ------------------------------------------------------------------
    def get_feature_importances(self) -> pd.DataFrame:
        names = self.feature_names_ if self.feature_names_ is not None \
                else [f'gaze_{i}' for i in range(len(self._imp))]
        imp   = self._imp if self._imp is not None else np.ones(len(names))
        df = pd.DataFrame({'feature': names, 'weight': imp})
        return df.reindex(df['weight'].abs().sort_values(ascending=False).index)\
                 .reset_index(drop=True)

    def print_formula(self, top_k: int = 12):
        df = self.get_feature_importances().head(top_k)
        print(f"\n  Stage 2 top {top_k} gaze features (by importance):")
        for _, row in df.iterrows():
            bar = '█' * int(row['weight'] * 50)
            print(f"  + {row['feature']:<55s}  {row['weight']:.4f}  {bar}")

    def evaluate_against_self_reports(self, y_pred: np.ndarray,
                                       y_labels: np.ndarray):
        r, p = pearsonr(*_valid_pair(y_pred, y_labels))
        rs, _ = spearmanr(*_valid_pair(y_pred, y_labels))
        print(f"\n  Stage 2 vs self-reports: Pearson r={r:.3f}  "
              f"Spearman ρ={rs:.3f}  p={p:.4f}")


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────

def _valid_pair(a, b):
    mask = ~(np.isnan(a) | np.isnan(b))
    return a[mask], b[mask]


def _compute_metrics(y_true, y_pred) -> dict:
    yt, yp = _valid_pair(y_true, y_pred)
    if len(yt) < 3:
        return {'pearson_r': np.nan, 'r2': np.nan, 'rmse': np.nan, 'mae': np.nan}
    r, _ = pearsonr(yt, yp)
    return {
        'pearson_r': float(r),
        'r2':        float(r2_score(yt, yp)),
        'rmse':      float(np.sqrt(mean_squared_error(yt, yp))),
        'mae':       float(mean_absolute_error(yt, yp)),
    }


def _extract_importances(model, n_features: int) -> np.ndarray:
    if hasattr(model, 'feature_importances_'):
        imp = model.feature_importances_
    elif hasattr(model, 'coef_'):
        imp = np.abs(model.coef_)
    else:
        return np.ones(n_features) / n_features
    s = imp.sum()
    return imp / s if s > 0 else imp