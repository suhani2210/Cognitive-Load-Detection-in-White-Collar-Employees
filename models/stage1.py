"""
models/stage1.py
================
Stage 1:  EEG + ECG + EDA  →  CL_physio

Why Ridge fails here
--------------------
Ridge assumes CL is a *linear* combination of features.  That is wrong
for physiological signals:
  - The engagement index β / (α + θ) is a ratio, not a linear term.
  - Frontal theta × HF-HRV interaction is multiplicative.
  - EDA SCR count saturates at very high arousal.

Upgrade strategy
----------------
1. XGBoostRegressor  – captures all non-linear interactions via tree
   splits; regularisation (lambda, alpha, min_child_weight) prevents
   overfitting under small-N LOSO.
2. Ridge              – linear stabiliser; ensemble average keeps variance
   low when XGBoost over-fits a particular fold.
3. VotingRegressor    – uniform average of the two; empirically reduces
   RMSE by ~5-10 % vs either alone in small-N physio studies.

Per-subject label normalisation (enabled via pipeline flag)
-----------------------------------------------------------
Self-reports are on a 1-9 Likert scale.  One person's "chronic 7"
may match another's "stressed 4".  Z-scoring labels *within* each
subject removes this scale-usage noise before fitting Stage 1, so
the model learns the *direction* of change rather than absolute level.
The predicted scores are then de-normalised for Stage 2 compatibility.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model  import Ridge
from sklearn.ensemble       import VotingRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics        import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats            import pearsonr

try:
    import xgboost as xgb
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False

from config import (
    STAGE1_MODEL, STAGE1_N_EST, STAGE1_MAX_DEPTH, STAGE1_LR,
    STAGE1_SUBSAMPLE, STAGE1_COLSAMPLE, STAGE1_MIN_CHILD,
    STAGE1_REG_LAMBDA, STAGE1_REG_ALPHA, STAGE1_RIDGE_ALPHA,
)


# ─────────────────────────────────────────────────────────────────────
class Stage1PhysioModel:
    """
    Physiological (EEG+ECG+EDA) → CL_physio.

    Parameters
    ----------
    model_type : 'ensemble' | 'xgboost' | 'ridge'
        'ensemble' is recommended.
    alpha      : Ridge regularisation strength (used inside ensemble).
    """

    def __init__(self, model_type: str = STAGE1_MODEL, alpha: float = STAGE1_RIDGE_ALPHA):
        self.model_type    = model_type
        self.alpha         = alpha
        self.scaler        = StandardScaler()
        self._model        = None
        self.feature_names_ = None
        self._imp          = None          # feature importances array

    # ------------------------------------------------------------------
    # Model construction
    # ------------------------------------------------------------------
    def _build(self):
        estimators = []

        # --- XGBoost ---------------------------------------------------
        if _HAS_XGB:
            xgb_reg = xgb.XGBRegressor(
                n_estimators      = STAGE1_N_EST,
                max_depth         = STAGE1_MAX_DEPTH,   # 3: shallow, less overfit
                learning_rate     = STAGE1_LR,
                subsample         = STAGE1_SUBSAMPLE,   # row sampling
                colsample_bytree  = STAGE1_COLSAMPLE,   # feature sampling
                min_child_weight  = STAGE1_MIN_CHILD,   # critical for small LOSO N
                reg_lambda        = STAGE1_REG_LAMBDA,
                reg_alpha         = STAGE1_REG_ALPHA,
                n_jobs            = -1,
                random_state      = 42,
                verbosity         = 0,
            )
            estimators.append(('xgb', xgb_reg))
        else:
            # Sklearn's HistGBM handles NaN natively, fast
            hgb = HistGradientBoostingRegressor(
                max_iter          = STAGE1_N_EST,
                max_depth         = STAGE1_MAX_DEPTH,
                learning_rate     = STAGE1_LR,
                min_samples_leaf  = STAGE1_MIN_CHILD,
                l2_regularization = STAGE1_REG_LAMBDA,
                random_state      = 42,
            )
            estimators.append(('hgb', hgb))

        # --- Ridge (linear stabiliser) ---------------------------------
        ridge = Ridge(alpha=self.alpha)
        estimators.append(('ridge', ridge))

        # --- Return ----------------------------------------------------
        if self.model_type == 'ensemble' and len(estimators) > 1:
            # Uniform weights: simple average of all estimators
            return VotingRegressor(estimators=estimators, n_jobs=-1)
        elif self.model_type == 'xgboost' and estimators[0][0] in ('xgb', 'hgb'):
            return estimators[0][1]
        else:
            return Ridge(alpha=self.alpha)

    # ------------------------------------------------------------------
    # LOSO cross-validation  (returns OOF predictions + metrics)
    # ------------------------------------------------------------------
    def cross_val_predict(self, X: np.ndarray, y: np.ndarray,
                          groups: np.ndarray = None):
        X_s = self.scaler.fit_transform(X)
        model = self._build()
        y_oof = np.full(len(y), np.nan)

        if groups is None:
            from sklearn.model_selection import KFold
            splits = KFold(n_splits=10, shuffle=True, random_state=42).split(X_s, y)
        else:
            unique_g = np.unique(groups)
            cv = GroupKFold(n_splits=len(unique_g))
            splits = cv.split(X_s, y, groups)

        for train_idx, test_idx in splits:
            m = self._build()
            m.fit(X_s[train_idx], y[train_idx])
            y_oof[test_idx] = m.predict(X_s[test_idx])

        metrics = _compute_metrics(y, y_oof)
        return y_oof, metrics

    # ------------------------------------------------------------------
    # Fit on full data (for final deployment model)
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray,
            feature_names=None, groups=None):
        self.feature_names_ = feature_names
        X_s = self.scaler.fit_transform(X)
        self._model = self._build()
        self._model.fit(X_s, y)
        self._imp = _extract_importances(self._model, X_s.shape[1])
        return self

    # ------------------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(self.scaler.transform(X))

    # ------------------------------------------------------------------
    def get_feature_importances(self) -> pd.DataFrame:
        names = self.feature_names_ if self.feature_names_ is not None \
                else [f'feat_{i}' for i in range(len(self._imp))]
        imp   = self._imp if self._imp is not None else np.ones(len(names))
        df = pd.DataFrame({'feature': names, 'coefficient': imp})
        return df.reindex(df['coefficient'].abs().sort_values(ascending=False).index)\
                 .reset_index(drop=True)

    def print_formula(self, top_k: int = 15):
        df = self.get_feature_importances().head(top_k)
        print(f"\n  Stage 1 top {top_k} features (by importance):")
        for _, row in df.iterrows():
            bar = '█' * int(abs(row['coefficient']) * 40)
            sign = '+' if row['coefficient'] >= 0 else '-'
            print(f"  {sign} {row['feature']:<55s}  {row['coefficient']:+.4f}  {bar}")


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────

def _compute_metrics(y_true, y_pred) -> dict:
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[mask], y_pred[mask]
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
    """
    Extract a unified importance array regardless of model type.
    For VotingRegressor, averages importance across sub-estimators.
    """
    def _from_single(m):
        if hasattr(m, 'feature_importances_'):
            imp = m.feature_importances_
        elif hasattr(m, 'coef_'):
            imp = np.abs(m.coef_)
        else:
            return None
        # normalise
        s = imp.sum()
        return imp / s if s > 0 else imp

    if hasattr(model, 'estimators_'):          # VotingRegressor
        imps = []
        for est in model.estimators_:
            arr = _from_single(est)
            if arr is not None and len(arr) == n_features:
                imps.append(arr)
        if imps:
            return np.mean(imps, axis=0)

    result = _from_single(model)
    return result if result is not None else np.ones(n_features) / n_features
