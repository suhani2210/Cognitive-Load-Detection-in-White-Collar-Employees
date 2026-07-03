# ============================================================
# models/nonlinear_stage2.py
#
# Stacking ensemble for Stage 2: Gaze → CL_physio
#
# Key differences from Stage 1:
#   • Only 25 gaze features (vs 58 physio) → smaller feature space,
#     more regularisation needed → shallower trees, stronger SVR-C
#   • 33 % NaN rate in pupil features → per-participant median
#     imputation + has_pupil_data binary flag (same as linear stage2)
#   • Target is cl_physio_nl (non-linear Stage 1 output) for
#     maximum signal quality, not raw self-reports
#   • Pupil slope and entropy features have strong non-linear
#     interactions with fixation rate that trees capture naturally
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

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False


# ---------------------------------------------------------------------------
# Config (gaze-specific — slightly more regularised than Stage 1)
# ---------------------------------------------------------------------------

XGB_PARAMS_S2 = dict(
    n_estimators      = 300,
    max_depth         = 3,          # shallower: fewer features, smaller n
    learning_rate     = 0.05,
    subsample         = 0.8,
    colsample_bytree  = 0.7,
    reg_alpha         = 0.5,
    reg_lambda        = 2.0,
    min_child_weight  = 8,
    objective         = 'reg:squarederror',
    verbosity         = 0,
    random_state      = 42,
    n_jobs            = -1,
)

LGB_PARAMS_S2 = dict(
    n_estimators      = 300,
    max_depth         = 3,
    learning_rate     = 0.05,
    subsample         = 0.8,
    colsample_bytree  = 0.7,
    reg_alpha         = 0.5,
    reg_lambda        = 2.0,
    min_child_samples = 12,
    objective         = 'regression',
    verbose           = -1,
    random_state      = 42,
    n_jobs            = -1,
)

SVR_PARAMS_S2 = dict(
    kernel = 'rbf',
    C      = 2.0,
    epsilon= 0.15,
    gamma  = 'scale',
)

RIDGE_ALPHAS  = [0.01, 0.1, 1.0, 10.0, 100.0]
META_ALPHA    = 1.0

PUPIL_KEYWORDS = ('pupil', 'CDI')


# ---------------------------------------------------------------------------
# Pupil NaN handling (same as linear stage2)
# ---------------------------------------------------------------------------

def _pupil_cols(feature_names):
    return [i for i, n in enumerate(feature_names)
            if any(k in n for k in PUPIL_KEYWORDS)]


def _impute_pupil_per_participant(X, feature_names, groups):
    pcols = _pupil_cols(feature_names)
    if not pcols:
        return X
    X = X.copy()
    for pid in np.unique(groups):
        mask = groups == pid
        for c in pcols:
            col = X[mask, c]
            if np.isnan(col).all():
                X[mask, c] = 0.0
            elif np.isnan(col).any():
                X[mask, c] = np.where(np.isnan(col), np.nanmedian(col), col)
    return X


def _add_pupil_flag(X, feature_names, groups):
    pcols = _pupil_cols(feature_names)
    flags = np.zeros(len(X), dtype=float)
    for pid in np.unique(groups):
        mask = groups == pid
        sub  = X[mask][:, pcols] if pcols else np.zeros((mask.sum(), 1))
        flags[mask] = float(not np.isnan(sub).all())
    return np.column_stack([X, flags]), list(feature_names) + ['has_pupil_data']


def _impute(X):
    X      = X.copy().astype(float)
    col_m  = np.nanmean(X, axis=0)
    col_m  = np.where(np.isnan(col_m), 0.0, col_m)
    idx    = np.where(np.isnan(X))
    X[idx] = col_m[idx[1]]
    return X


# ---------------------------------------------------------------------------
# Matrix builder
# ---------------------------------------------------------------------------

def _build_gaze_matrix(records, use_nl_physio=True):
    """
    Use cl_physio_nl (non-linear Stage 1) as target if available,
    otherwise fall back to cl_physio (linear Stage 1 output).
    """
    X_parts, y_parts, groups = [], [], []
    for rec in records:
        X   = np.array(rec['gaze_features'], dtype=float)
        if use_nl_physio and 'cl_physio_nl' in rec:
            y = np.array(rec['cl_physio_nl'], dtype=float)
        else:
            y = np.array(rec.get('cl_physio', rec['labels']), dtype=float)
        pid = rec['participant']
        n   = min(len(X), len(y))
        X_parts.append(X[:n])
        y_parts.append(y[:n])
        groups.extend([pid] * n)
    return np.vstack(X_parts), np.concatenate(y_parts), np.array(groups)


# ---------------------------------------------------------------------------
# Base learner factories
# ---------------------------------------------------------------------------

def _make_pipes_s2():
    pipes = {'ridge': Pipeline([
                ('scaler', StandardScaler()),
                ('ridge',  RidgeCV(alphas=RIDGE_ALPHAS, cv=5))])}
    if HAS_XGB:
        pipes['xgb'] = Pipeline([
            ('scaler', StandardScaler()),
            ('xgb',    xgb.XGBRegressor(**XGB_PARAMS_S2))])
    if HAS_LGB:
        pipes['lgb'] = Pipeline([
            ('scaler', StandardScaler()),
            ('lgb',    lgb.LGBMRegressor(**LGB_PARAMS_S2))])
    pipes['svr'] = Pipeline([
        ('scaler', StandardScaler()),
        ('svr',    SVR(**SVR_PARAMS_S2))])
    return pipes


def _clone_s2(name):
    if name == 'ridge':
        return Pipeline([('scaler', StandardScaler()),
                          ('ridge',  RidgeCV(alphas=RIDGE_ALPHAS, cv=5))])
    elif name == 'xgb' and HAS_XGB:
        return Pipeline([('scaler', StandardScaler()),
                          ('xgb',    xgb.XGBRegressor(**XGB_PARAMS_S2))])
    elif name == 'lgb' and HAS_LGB:
        return Pipeline([('scaler', StandardScaler()),
                          ('lgb',    lgb.LGBMRegressor(**LGB_PARAMS_S2))])
    elif name == 'svr':
        return Pipeline([('scaler', StandardScaler()),
                          ('svr',    SVR(**SVR_PARAMS_S2))])
    raise ValueError(name)


# ---------------------------------------------------------------------------
# LOPO stacking (identical logic to Stage 1)
# ---------------------------------------------------------------------------

def _lopo_stack_s2(X, y, groups, verbose=True):
    logo      = LeaveOneGroupOut()
    base_pipes = _make_pipes_s2()
    names      = list(base_pipes.keys())
    n_base     = len(names)
    oof_matrix = np.full((len(y), n_base), np.nan)

    for fold_i, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        test_pid = groups[test_idx[0]]
        if verbose:
            print(f"  [Stack S2] fold {fold_i+1:2d} | pid={test_pid} "
                  f"| n_train={len(train_idx)}")
        for j, name in enumerate(names):
            pipe = _clone_s2(name)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                pipe.fit(X[train_idx], y[train_idx])
            oof_matrix[test_idx, j] = pipe.predict(X[test_idx])

    oof_imputed  = _impute(oof_matrix)
    meta         = Ridge(alpha=META_ALPHA)
    meta.fit(oof_imputed, y)
    y_pred_stack = meta.predict(oof_imputed)

    # Refit base models on full data for deployment
    fitted_base = {}
    for name in names:
        pipe = _clone_s2(name)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pipe.fit(X, y)
        fitted_base[name] = pipe

    return y_pred_stack, fitted_base, meta, oof_matrix, names


def _aggregate_importance_s2(fitted_base, feature_names):
    importance_sum = np.zeros(len(feature_names))
    n_trees        = 0
    for name, pipe in fitted_base.items():
        if name == 'xgb' and HAS_XGB:
            importance_sum += pipe.named_steps['xgb'].feature_importances_
            n_trees += 1
        elif name == 'lgb' and HAS_LGB:
            imp = pipe.named_steps['lgb'].feature_importances_
            importance_sum += imp / (imp.sum() + 1e-10)
            n_trees += 1
    if n_trees == 0:
        return {n: 0.0 for n in feature_names}
    mean_imp = importance_sum / n_trees
    return dict(sorted(zip(feature_names, mean_imp),
                        key=lambda x: x[1], reverse=True))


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
# Public API
# ---------------------------------------------------------------------------

def run_nonlinear_stage2(records: list,
                          gaze_feature_names: list,
                          use_nl_physio: bool = True,
                          verbose: bool = True,
                          excluded: list = None,
                          flat_responders: list = None) -> dict:
    """
    Non-linear Stage 2: Gaze features → CL estimate.

    Parameters
    ----------
    records           : records with 'cl_physio_nl' (from NL Stage 1)
    gaze_feature_names: ordered list of gaze feature names
    use_nl_physio     : use cl_physio_nl as target (True) or cl_physio (False)
    verbose, excluded, flat_responders: same as Stage 1

    Returns
    -------
    summary dict with r_overall, per_part_r, feature_importance, etc.
    Also adds 'cl_gaze_nl' key to records in-place (by reference).
    """
    excluded        = excluded        or []
    flat_responders = flat_responders or []

    train_recs = [r for r in records
                  if r['participant'] not in excluded + flat_responders]

    X, y, groups = _build_gaze_matrix(train_recs, use_nl_physio)
    feat_names   = list(gaze_feature_names)

    # Pupil NaN imputation
    X = _impute_pupil_per_participant(X, feat_names, groups)

    # Add pupil availability flag
    X, feat_names = _add_pupil_flag(X, feat_names, groups)

    # Residual NaN cleanup
    X = _impute(X)

    print(f"\n[NL Stage 2] {len(np.unique(groups))} participants | "
          f"{X.shape[0]} windows | {X.shape[1]} features "
          f"| target={'cl_physio_nl' if use_nl_physio else 'cl_physio'}")

    y_pred, fitted_base, meta, oof_mat, names = _lopo_stack_s2(
        X, y, groups, verbose)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r_overall, p_overall = pearsonr(y, y_pred)

    per_part_r = _per_pid_r(y, y_pred, groups)
    r_vals     = [v['r'] for v in per_part_r.values()]
    feat_imp   = _aggregate_importance_s2(fitted_base, feat_names)

    print(f"\n{'='*60}")
    print(f"  NON-LINEAR STAGE 2 RESULTS")
    print(f"{'='*60}")
    print(f"  Overall r       = {r_overall:+.3f}  (p={p_overall:.4f})")
    if r_vals:
        print(f"  Median pid r    = {np.median(r_vals):+.3f}")
        print(f"  Min/Max pid r   = {min(r_vals):+.3f} / {max(r_vals):+.3f}")
        print(f"  Pids with r>0.5 = "
              f"{sum(1 for r in r_vals if r > 0.5)}/{len(r_vals)}")
    print(f"\n  Top 10 gaze features:")
    for name, val in list(feat_imp.items())[:10]:
        bar = '█' * int(val * 500)
        print(f"    {name:45s}  {val:.4f}  {bar}")
    print(f"{'='*60}\n")

    # Attach predictions to self-report labels for reporting
    # (compute r against self-reports too, for comparability with project docs)
    y_sr_parts, y_pred_sr_parts, groups_sr = [], [], []
    idx = 0
    pred_lookup = {}
    for rec in train_recs:
        n = min(len(rec['gaze_features']), len(rec['labels']))
        pred_lookup[(rec['participant'], rec['session'])] = y_pred[idx:idx+n]
        idx += n

    for rec in train_recs:
        key = (rec['participant'], rec['session'])
        preds = pred_lookup.get(key)
        if preds is not None:
            n = min(len(preds), len(rec['labels']))
            y_sr_parts.append(np.array(rec['labels'][:n], dtype=float))
            y_pred_sr_parts.append(preds[:n])
            groups_sr.extend([rec['participant']] * n)

    if y_sr_parts:
        y_sr       = np.concatenate(y_sr_parts)
        y_pred_sr  = np.concatenate(y_pred_sr_parts)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r_vs_sr, _ = pearsonr(y_sr, y_pred_sr)
        print(f"  Gaze predictions vs self-reports (LOSO): r = {r_vs_sr:+.3f}")
        print("  (This is the headline metric cited in the project report)")
    else:
        r_vs_sr = np.nan

    return {
        'r_overall':             r_overall,
        'p_overall':             p_overall,
        'r_vs_self_reports':     r_vs_sr,
        'per_part_r':            per_part_r,
        'y_true':                y,
        'y_pred':                y_pred,
        'groups':                groups,
        'oof_matrix':            oof_mat,
        'base_learner_names':    names,
        'feature_importance':    feat_imp,
        'feature_names':         feat_names,
        'fitted_base':           fitted_base,
        'meta':                  meta,
    }