# ============================================================
# tune_hyperparams.py  (v2 — uses CLAREDataLoader correctly)
#
# Bayesian hyperparameter search for Stage 1 XGBoost / LightGBM
# using Optuna with LOPO-CV on the actual feature pipeline.
#
# Run:
#   python tune_hyperparams.py --model xgb --n_trials 60 --data_root ../data/CLARE
#   python tune_hyperparams.py --model lgb --n_trials 60 --data_root ../data/CLARE
#
# After each run, paste the printed best_params into the
# XGB_P / LGB_P dict in run_nonlinear_pipeline.py and rerun.
# ============================================================

import os, sys, warnings, argparse
import numpy as np
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import LeaveOneGroupOut

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from data_loader import CLAREDataLoader
from pipeline    import TwoStageCLPipeline, _impute_median

try:
    from config import RESULTS_DIR, EXCLUDED_PARTICIPANTS, FLAT_RESPONDERS
except ImportError:
    EXCLUDED_PARTICIPANTS = ['1936']
    FLAT_RESPONDERS       = ['1818']

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    print("Install optuna first:  pip install optuna")
    sys.exit(1)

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


# ── Replicate feature engineering from run_nonlinear_pipeline.py ──

def _add_session_position(X, records):
    pos = np.concatenate([np.linspace(0, 1, r['n_windows'])
                           for r in records]).reshape(-1, 1)
    return np.hstack([X, pos])


def _add_temporal_context(X, records, K_list=[3, 5], top_cols=20):
    n_total = X.shape[0]
    n_feats = X.shape[1]
    top_c   = min(top_cols, n_feats)
    n_ctx   = len(K_list) * top_c * 3
    X_out   = np.zeros((n_total, n_feats + n_ctx), dtype=float)
    X_out[:, :n_feats] = X
    row = 0
    for rec in records:
        n   = rec['n_windows']
        seg = X[row:row+n, :top_c]
        col = n_feats
        for K in K_list:
            means = np.zeros((n, top_c))
            stds  = np.zeros((n, top_c))
            deltas= np.zeros((n, top_c))
            for i in range(n):
                start = max(0, i - K)
                past  = seg[start:i]
                if len(past) == 0:
                    means[i] = seg[i]; stds[i] = 0.0; deltas[i] = 0.0
                else:
                    means[i]  = np.nanmean(past, axis=0)
                    stds[i]   = np.nanstd(past,  axis=0)
                    deltas[i] = seg[i] - past[0]
            X_out[row:row+n, col:col+top_c]           = means
            X_out[row:row+n, col+top_c:col+2*top_c]   = stds
            X_out[row:row+n, col+2*top_c:col+3*top_c] = deltas
            col += 3 * top_c
        row += n
    return X_out


def _normalise_labels(y, groups):
    y_out = y.copy().astype(float)
    for pid in np.unique(groups):
        mask = groups == pid
        mu, sig = y[mask].mean(), y[mask].std()
        y_out[mask] = (y[mask] - mu) / sig if sig > 1e-6 else 0.0
    return y_out


def _load_features(data_root):
    """Load and engineer features exactly as run_nonlinear_pipeline.py does."""
    print(f"Loading data from {data_root} ...")
    loader = CLAREDataLoader(data_root)
    loader.participants = [p for p in loader.participants
                           if p not in EXCLUDED_PARTICIPANTS]
    records = loader.load_all()

    print("Extracting features ...")
    pipe_obj     = TwoStageCLPipeline(verbose=False)
    feat         = pipe_obj.extract_features(records)
    X_physio     = feat['X_physio']
    y_labels     = feat['y_labels']
    groups       = feat['groups']

    # Session position + temporal context (physio only, same as main pipeline)
    X_physio = _add_session_position(X_physio, records)
    X_physio = _add_temporal_context(X_physio, records, [3, 5], 20)
    X_physio = _impute_median(X_physio)

    # Training subset only
    train_mask = np.array([g not in FLAT_RESPONDERS for g in groups])
    X  = X_physio[train_mask]
    y  = _normalise_labels(y_labels[train_mask], groups[train_mask])
    g  = groups[train_mask]

    print(f"Feature matrix: {X.shape} | "
          f"{len(np.unique(g))} participants | {X.shape[0]} windows\n")
    return X, y, g


# ── LOPO-CV r evaluation ──────────────────────────────────────

def _lopo_r(X, y, groups, pipe):
    logo   = LeaveOneGroupOut()
    y_pred = np.zeros_like(y, dtype=float)
    for tr, te in logo.split(X, y, groups):
        p = pipe.__class__(**pipe.get_params())
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            p.fit(X[tr], y[tr])
        y_pred[te] = p.predict(X[te])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r, _ = pearsonr(y, y_pred)
    return float(r)


def _lopo_r_pipeline(X, y, groups, sklearn_pipe):
    """LOPO-CV for sklearn Pipeline objects."""
    from sklearn.base import clone
    logo   = LeaveOneGroupOut()
    y_pred = np.zeros_like(y, dtype=float)
    for tr, te in logo.split(X, y, groups):
        p = clone(sklearn_pipe)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            p.fit(X[tr], y[tr])
        y_pred[te] = p.predict(X[te])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r, _ = pearsonr(y, y_pred)
    return float(r)


# ── Optuna objectives ─────────────────────────────────────────

def xgb_objective(trial, X, y, groups):
    params = dict(
        n_estimators     = trial.suggest_int('n_estimators', 100, 700),
        max_depth        = trial.suggest_int('max_depth', 2, 6),
        learning_rate    = trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        subsample        = trial.suggest_float('subsample', 0.5, 1.0),
        colsample_bytree = trial.suggest_float('colsample_bytree', 0.3, 1.0),
        reg_alpha        = trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
        reg_lambda       = trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
        min_child_weight = trial.suggest_int('min_child_weight', 1, 25),
        objective        = 'reg:squarederror',
        verbosity        = 0,
        random_state     = 42,
        n_jobs           = -1,
    )
    pipe = Pipeline([
        ('sc', StandardScaler()),
        ('m',  xgb.XGBRegressor(**params)),
    ])
    return _lopo_r_pipeline(X, y, groups, pipe)


def lgb_objective(trial, X, y, groups):
    params = dict(
        n_estimators     = trial.suggest_int('n_estimators', 100, 700),
        max_depth        = trial.suggest_int('max_depth', 2, 6),
        learning_rate    = trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        subsample        = trial.suggest_float('subsample', 0.5, 1.0),
        colsample_bytree = trial.suggest_float('colsample_bytree', 0.3, 1.0),
        reg_alpha        = trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
        reg_lambda       = trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
        min_child_samples= trial.suggest_int('min_child_samples', 5, 60),
        objective        = 'regression',
        verbose          = -1,
        random_state     = 42,
        n_jobs           = -1,
    )
    pipe = Pipeline([
        ('sc', StandardScaler()),
        ('m',  lgb.LGBMRegressor(**params)),
    ])
    return _lopo_r_pipeline(X, y, groups, pipe)


# ── Main ──────────────────────────────────────────────────────

def tune(model='xgb', n_trials=60, data_root='../data/CLARE'):
    if model == 'xgb' and not HAS_XGB:
        print("xgboost not installed: pip install xgboost"); return
    if model == 'lgb' and not HAS_LGB:
        print("lightgbm not installed: pip install lightgbm"); return

    X, y, groups = _load_features(data_root)

    obj_fn = xgb_objective if model == 'xgb' else lgb_objective

    print(f"Running Optuna ({model.upper()}, {n_trials} trials, LOPO-CV) ...")
    print("This will take ~15-30 minutes. Each trial = one full LOSO run.\n")

    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(
        lambda trial: obj_fn(trial, X, y, groups),
        n_trials=n_trials,
        show_progress_bar=True)

    print(f"\n{'='*55}")
    print(f"  TUNING COMPLETE  ({model.upper()})")
    print(f"{'='*55}")
    print(f"  Best LOPO r = {study.best_value:.4f}")
    print(f"\n  Best hyperparameters:")
    for k, v in study.best_params.items():
        print(f"    {k:25s} = {v}")

    print(f"\n  Paste into run_nonlinear_pipeline.py as "
          f"{'XGB_P' if model == 'xgb' else 'LGB_P'}:")
    print(f"\n  {'XGB_P' if model == 'xgb' else 'LGB_P'} = dict(")
    for k, v in study.best_params.items():
        val_str = f"'{v}'" if isinstance(v, str) else str(v)
        print(f"      {k:<25} = {val_str},")
    extra = ("objective='reg:squarederror', verbosity=0,"
             if model == 'xgb'
             else "objective='regression', verbose=-1,")
    print(f"      {extra}")
    print(f"      random_state=42, n_jobs=-1)")
    print(f"{'='*55}\n")

    return study


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',     default='xgb', choices=['xgb', 'lgb'])
    parser.add_argument('--n_trials',  type=int, default=60)
    parser.add_argument('--data_root', default='../data/CLARE')
    args = parser.parse_args()
    tune(args.model, args.n_trials, args.data_root)