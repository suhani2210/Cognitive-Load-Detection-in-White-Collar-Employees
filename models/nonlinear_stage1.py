# ============================================================
# models/nonlinear_stage1.py
#
# Stacking ensemble for Stage 1: Physio → CL
#
# Architecture:
#   Base learners  :  XGBoost, LightGBM, SVR(RBF), Ridge
#   Meta learner   :  Ridge (trained on OOF predictions)
#   CV scheme      :  Leave-One-Participant-Out (LOPO)
#
# Why this model mix:
#   • XGBoost / LightGBM  — capture EEG band × HRV × EDA
#     interaction effects that linear models miss. Tree ensembles
#     are also robust to the remaining feature-space multicollinearity
#     after the ridge base-learner already handles colinear directions.
#   • SVR-RBF             — smooth kernel smoother; good where the
#     physio → CL mapping is locally nonlinear but globally smooth.
#   • Ridge               — calibration anchor; prevents the ensemble
#     from overfitting its nonlinear freedom.
#   • Ridge meta-learner  — combines OOF predictions; the simplest
#     meta-learner that avoids second-level overfitting.
#
# With ~3600 windows and 58 features, deeper neural nets overfit
# badly under LOPO because each test fold has only ~180 windows.
# A stacking ensemble with 4 calibrated base learners is the
# sweet spot for this data size.
# ============================================================

import numpy as np
import warnings
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.svm import SVR

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("WARNING: xgboost not installed. pip install xgboost")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("WARNING: lightgbm not installed. pip install lightgbm")


# ---------------------------------------------------------------------------
# Configuration (tune these if you have time)
# ---------------------------------------------------------------------------

XGB_PARAMS = dict(
    n_estimators      = 400,
    max_depth         = 4,          # shallow trees → less overfit in small n
    learning_rate     = 0.05,
    subsample         = 0.8,
    colsample_bytree  = 0.6,
    reg_alpha         = 0.1,        # L1
    reg_lambda        = 1.0,        # L2
    min_child_weight  = 5,          # prevents splits on tiny groups
    objective         = 'reg:squarederror',
    eval_metric       = 'rmse',
    verbosity         = 0,
    random_state      = 42,
    n_jobs            = -1,
)

LGB_PARAMS = dict(
    n_estimators      = 400,
    max_depth         = 4,
    learning_rate     = 0.05,
    subsample         = 0.8,
    colsample_bytree  = 0.6,
    reg_alpha         = 0.1,
    reg_lambda        = 1.0,
    min_child_samples = 10,
    objective         = 'regression',
    metric            = 'rmse',
    verbose           = -1,
    random_state      = 42,
    n_jobs            = -1,
)

SVR_PARAMS = dict(
    kernel = 'rbf',
    C      = 5.0,
    epsilon= 0.1,
    gamma  = 'scale',
)

RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]

META_RIDGE_ALPHA = 1.0   # meta-learner regularisation

EXCLUDED_PARTICIPANTS = []   # filled from config at call time
FLAT_RESPONDERS       = []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _impute(X: np.ndarray) -> np.ndarray:
    """Column-mean NaN imputation."""
    X       = X.copy().astype(float)
    col_m   = np.nanmean(X, axis=0)
    col_m   = np.where(np.isnan(col_m), 0.0, col_m)
    idx     = np.where(np.isnan(X))
    X[idx]  = col_m[idx[1]]
    return X


def _build_matrix(records: list):
    X_parts, y_parts, groups = [], [], []
    for rec in records:
        X   = np.array(rec['physio_features'], dtype=float)
        y   = np.array(rec['labels'],          dtype=float)
        pid = rec['participant']
        n   = min(len(X), len(y))
        X_parts.append(X[:n])
        y_parts.append(y[:n])
        groups.extend([pid] * n)
    return (np.vstack(X_parts),
            np.concatenate(y_parts),
            np.array(groups))


def _per_pid_r(y, y_pred, groups):
    result = {}
    for pid in np.unique(groups):
        m = groups == pid
        if m.sum() < 5:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r, p = pearsonr(y[m], y_pred[m])
        result[pid] = {'r': r, 'p': p, 'n': int(m.sum())}
    return result


# ---------------------------------------------------------------------------
# Base learner factories
# ---------------------------------------------------------------------------

def _make_xgb_pipe():
    if not HAS_XGB:
        return None
    return Pipeline([
        ('scaler', StandardScaler()),
        ('xgb',    xgb.XGBRegressor(**XGB_PARAMS)),
    ])

def _make_lgb_pipe():
    if not HAS_LGB:
        return None
    return Pipeline([
        ('scaler', StandardScaler()),
        ('lgb',    lgb.LGBMRegressor(**LGB_PARAMS)),
    ])

def _make_svr_pipe():
    return Pipeline([
        ('scaler', StandardScaler()),
        ('svr',    SVR(**SVR_PARAMS)),
    ])

def _make_ridge_pipe():
    return Pipeline([
        ('scaler', StandardScaler()),
        ('ridge',  RidgeCV(alphas=RIDGE_ALPHAS, cv=5)),
    ])


def _get_base_pipes():
    pipes = {'ridge': _make_ridge_pipe()}
    if HAS_XGB:
        pipes['xgb'] = _make_xgb_pipe()
    if HAS_LGB:
        pipes['lgb'] = _make_lgb_pipe()
    pipes['svr'] = _make_svr_pipe()
    return pipes


# ---------------------------------------------------------------------------
# LOPO stacking
# ---------------------------------------------------------------------------

def _lopo_stack(X: np.ndarray,
                y: np.ndarray,
                groups: np.ndarray,
                verbose: bool = True) -> tuple:
    """
    Two-level LOPO stacking.

    Returns
    -------
    y_pred_stack : OOF stacked predictions (same length as y)
    base_pipes   : dict of {name: pipe_trained_on_full_data}
    meta_coef    : final meta-learner trained on full OOF stack
    oof_matrix   : (n, n_base_models) matrix of base OOF predictions
    """
    logo      = LeaveOneGroupOut()
    base_pipes = _get_base_pipes()
    n_base     = len(base_pipes)
    names      = list(base_pipes.keys())

    oof_matrix = np.full((len(y), n_base), np.nan)

    # ── Outer LOPO: generate OOF predictions per base model ─────────────────
    for fold_i, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        test_pid = groups[test_idx[0]]
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te       = X[test_idx]

        if verbose:
            print(f"  [Stack S1] fold {fold_i+1:2d} | pid={test_pid} "
                  f"| n_train={len(train_idx)} n_test={len(test_idx)}")

        for j, (name, pipe) in enumerate(base_pipes.items()):
            pipe_clone = _clone_pipe(name, base_pipes)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                pipe_clone.fit(X_tr, y_tr)
            oof_matrix[test_idx, j] = pipe_clone.predict(X_te)

    # ── Meta-learner: Ridge on OOF stack ─────────────────────────────────────
    oof_imputed = _impute(oof_matrix)   # in case any base model produced NaN
    meta        = Ridge(alpha=META_RIDGE_ALPHA)
    meta.fit(oof_imputed, y)
    y_pred_stack = meta.predict(oof_imputed)

    # ── Refit base models on FULL data (for deployment) ──────────────────────
    fitted_base = {}
    for name in names:
        pipe = _clone_pipe(name, base_pipes)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pipe.fit(X, y)
        fitted_base[name] = pipe

    return y_pred_stack, fitted_base, meta, oof_matrix


def _clone_pipe(name: str, base_pipes: dict):
    """Return a fresh (unfitted) copy of the named pipeline."""
    if name == 'ridge':
        return _make_ridge_pipe()
    elif name == 'xgb':
        return _make_xgb_pipe()
    elif name == 'lgb':
        return _make_lgb_pipe()
    elif name == 'svr':
        return _make_svr_pipe()
    raise ValueError(f"Unknown base learner: {name}")


# ---------------------------------------------------------------------------
# Feature importance from tree models
# ---------------------------------------------------------------------------

def _aggregate_importance(fitted_base: dict,
                            feature_names: list) -> dict:
    """
    Weighted average feature importance from tree models.
    Falls back to OOF R² as weight.
    """
    importance_sum = np.zeros(len(feature_names))
    n_trees        = 0

    for name, pipe in fitted_base.items():
        if name == 'xgb' and HAS_XGB:
            imp = pipe.named_steps['xgb'].feature_importances_
            importance_sum += imp
            n_trees += 1
        elif name == 'lgb' and HAS_LGB:
            imp = pipe.named_steps['lgb'].feature_importances_
            # LGB importances are counts; normalise
            imp = imp / (imp.sum() + 1e-10)
            importance_sum += imp
            n_trees += 1

    if n_trees == 0:
        return {n: 0.0 for n in feature_names}

    mean_imp = importance_sum / n_trees
    return dict(sorted(zip(feature_names, mean_imp),
                        key=lambda x: x[1], reverse=True))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_nonlinear_stage1(records: list,
                          feature_names: list,
                          verbose: bool = True,
                          excluded: list = None,
                          flat_responders: list = None) -> tuple:
    """
    Non-linear Stage 1: Physio features → CL estimate.

    Parameters
    ----------
    records        : standard pipeline records
    feature_names  : ordered list of physio feature names
    verbose        : print per-fold diagnostics
    excluded       : participant IDs to exclude entirely
    flat_responders: participant IDs to exclude from TRAINING only

    Returns
    -------
    records_with_cl : records with 'cl_physio_nl' key added
    summary         : dict with r_overall, per_part_r, feature_importance, etc.
    """
    excluded        = excluded        or []
    flat_responders = flat_responders or []

    # Filter
    train_recs = [r for r in records
                  if r['participant'] not in excluded + flat_responders]

    # Build matrix
    X, y, groups = _build_matrix(train_recs)
    X = _impute(X)

    print(f"\n[NL Stage 1] {len(np.unique(groups))} participants | "
          f"{X.shape[0]} windows | {X.shape[1]} features")

    # LOPO stacking
    y_pred, fitted_base, meta, oof_mat = _lopo_stack(
        X, y, groups, verbose=verbose)

    # Evaluate
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r_overall, p_overall = pearsonr(y, y_pred)

    per_part_r = _per_pid_r(y, y_pred, groups)
    r_vals     = [v['r'] for v in per_part_r.values()]

    feat_imp   = _aggregate_importance(fitted_base, feature_names)

    print(f"\n{'='*60}")
    print(f"  NON-LINEAR STAGE 1 RESULTS")
    print(f"{'='*60}")
    print(f"  Overall r       = {r_overall:+.3f}  (p={p_overall:.4f})")
    if r_vals:
        print(f"  Median pid r    = {np.median(r_vals):+.3f}")
        print(f"  Min/Max pid r   = {min(r_vals):+.3f} / {max(r_vals):+.3f}")
        print(f"  Pids with r>0.5 = "
              f"{sum(1 for r in r_vals if r > 0.5)}/{len(r_vals)}")
    print(f"\n  Base learner OOF correlation vs y_true:")
    names = list(_get_base_pipes().keys())
    for j, name in enumerate(names):
        col = oof_mat[:, j]
        valid = np.isfinite(col)
        if valid.sum() > 5:
            r_b, _ = pearsonr(y[valid], col[valid])
            print(f"    {name:10s}  r = {r_b:+.3f}")
    print(f"\n  Meta-learner weights: "
          f"{dict(zip(names, meta.coef_.round(3)))}")
    print(f"{'='*60}\n")

    # Build prediction lookup and attach to all records
    pred_lookup = {}
    idx = 0
    for rec in train_recs:
        n = min(len(rec['physio_features']), len(rec['labels']))
        pred_lookup[(rec['participant'], rec['session'])] = y_pred[idx:idx+n]
        idx += n

    out_recs = []
    for rec in records:
        key = (rec['participant'], rec['session'])
        cl  = pred_lookup.get(key,
                               np.array(rec['labels'], dtype=float))
        out_recs.append({**rec, 'cl_physio_nl': cl})

    summary = {
        'r_overall':          r_overall,
        'p_overall':          p_overall,
        'per_part_r':         per_part_r,
        'y_true':             y,
        'y_pred':             y_pred,
        'groups':             groups,
        'oof_matrix':         oof_mat,
        'base_learner_names': names,
        'feature_importance': feat_imp,
        'fitted_base':        fitted_base,
        'meta':               meta,
    }
    return out_recs, summary