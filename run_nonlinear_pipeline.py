# ============================================================
# run_nonlinear_pipeline.py  (v5 — baseline-comparable Stage 2)
#
# Key change: Stage 2 now trains on in-sample Stage 1 predictions
# (Stage 1 fitted on ALL training data), matching the baseline
# pipeline's methodology exactly for a fair raw-r comparison.
# Stage 1 OOF predictions are still computed for Stage 1's own
# LOSO metrics. Both are reported.
# ============================================================

import os, sys, warnings, argparse
import numpy as np
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.svm import SVR

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from data_loader import CLAREDataLoader
from pipeline    import TwoStageCLPipeline, _impute_median

try:
    from config import RESULTS_DIR, EXCLUDED_PARTICIPANTS, FLAT_RESPONDERS
except ImportError:
    RESULTS_DIR           = 'results'
    EXCLUDED_PARTICIPANTS = ['1936']
    FLAT_RESPONDERS       = ['1818']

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


# ============================================================
# Tuned hyperparameters (from Optuna)
# ============================================================

XGB_P = dict(
    n_estimators=132, max_depth=2, learning_rate=0.011211080521285152,
    subsample=0.6790954584536129, colsample_bytree=0.867125715642798,
    reg_alpha=0.003466822561847278, reg_lambda=3.96480310809144,
    min_child_weight=1, objective='reg:squarederror',
    verbosity=0, random_state=42, n_jobs=-1)

XGB_P_S2 = {**XGB_P, 'reg_alpha': 0.5, 'reg_lambda': 5.0, 'min_child_weight': 5}

LGB_P = dict(
    n_estimators=100, max_depth=2, learning_rate=0.021233071569432223,
    subsample=0.5469048898088064, colsample_bytree=0.9772629714866105,
    reg_alpha=0.5450050642868065, reg_lambda=0.04806370574723337,
    min_child_samples=41, objective='regression',
    verbose=-1, random_state=42, n_jobs=-1)

LGB_P_S2 = {**LGB_P, 'reg_alpha': 1.0, 'min_child_samples': 50}

RA = [0.01, 0.1, 1.0, 10.0, 100.0]


# ============================================================
# Label normalisation
# ============================================================

def normalise_labels_per_participant(y, groups):
    y_out = y.copy().astype(float)
    for pid in np.unique(groups):
        mask = groups == pid
        mu, sig = y[mask].mean(), y[mask].std()
        y_out[mask] = (y[mask] - mu) / sig if sig > 1e-6 else 0.0
    return y_out


# ============================================================
# Feature engineering
# ============================================================

def add_session_position(X, records):
    pos = np.concatenate([np.linspace(0, 1, r['n_windows'])
                           for r in records]).reshape(-1, 1)
    return np.hstack([X, pos])


def add_temporal_context(X, records, K_list=[3, 5], top_cols=20):
    n_total = X.shape[0]; n_feats = X.shape[1]
    top_c = min(top_cols, n_feats); n_ctx = len(K_list) * top_c * 3
    X_out = np.zeros((n_total, n_feats + n_ctx), dtype=float)
    X_out[:, :n_feats] = X
    row = 0
    for rec in records:
        n = rec['n_windows']; seg = X[row:row+n, :top_c]; col = n_feats
        for K in K_list:
            means = np.zeros((n, top_c)); stds = np.zeros((n, top_c))
            deltas = np.zeros((n, top_c))
            for i in range(n):
                past = seg[max(0, i-K):i]
                if len(past) == 0:
                    means[i] = seg[i]; stds[i] = 0.0; deltas[i] = 0.0
                else:
                    means[i] = np.nanmean(past, axis=0)
                    stds[i]  = np.nanstd(past,  axis=0)
                    deltas[i]= seg[i] - past[0]
            X_out[row:row+n, col:col+top_c]           = means
            X_out[row:row+n, col+top_c:col+2*top_c]   = stds
            X_out[row:row+n, col+2*top_c:col+3*top_c] = deltas
            col += 3 * top_c
        row += n
    return X_out


def make_ctx_names(base, K_list, top_c):
    sel = base[:min(top_c, len(base))]; names = list(base)
    for K in K_list:
        for stat in ['mean', 'std', 'delta']:
            names += [f'{n}_ctx{K}_{stat}' for n in sel]
    return names


# ============================================================
# Stacking ensemble
# ============================================================

def _build_pipes(stage=1):
    xp = XGB_P    if stage == 1 else XGB_P_S2
    lp = LGB_P    if stage == 1 else LGB_P_S2
    sp = dict(kernel='rbf', C=5.0 if stage == 1 else 2.0,
              epsilon=0.1, gamma='scale')
    p  = {'ridge': Pipeline([('sc', StandardScaler()),
                              ('m',  RidgeCV(alphas=RA, cv=5))])}
    if HAS_XGB:
        p['xgb'] = Pipeline([('sc', StandardScaler()),
                               ('m',  xgb.XGBRegressor(**xp))])
    if HAS_LGB:
        p['lgb'] = Pipeline([('sc', StandardScaler()),
                               ('m',  lgb.LGBMRegressor(**lp))])
    p['svr'] = Pipeline([('sc', StandardScaler()), ('m', SVR(**sp))])
    return p


def _fresh(name, stage=1):
    from sklearn.base import clone
    return clone(_build_pipes(stage)[name])


def lopo_stack(X, y, groups, stage=1, verbose=True, label=''):
    """LOPO stacking — returns OOF predictions."""
    pipes = _build_pipes(stage); names = list(pipes.keys())
    logo  = LeaveOneGroupOut()
    oof_mat = np.full((len(y), len(names)), np.nan)
    print(f"  Base learners: {names}")
    for fi, (tr, te) in enumerate(logo.split(X, y, groups)):
        pid = groups[te[0]]
        if verbose:
            print(f"  fold {fi+1:2d}  pid={pid}  n_train={len(tr)}  n_test={len(te)}")
        for j, name in enumerate(names):
            p = _fresh(name, stage)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                p.fit(X[tr], y[tr])
            oof_mat[te, j] = p.predict(X[te])
    oof_clean = _impute_median(oof_mat)
    meta = Ridge(alpha=1.0); meta.fit(oof_clean, y)
    y_oof = meta.predict(oof_clean)
    print(f"\n  {label} base learner OOF r:")
    for j, name in enumerate(names):
        col = oof_mat[:, j]; ok = np.isfinite(col)
        if ok.sum() > 5:
            r, _ = pearsonr(y[ok], col[ok])
            print(f"    {name:8s}  r = {r:+.3f}")
    print(f"  Meta weights: {dict(zip(names, np.round(meta.coef_, 3)))}")
    return y_oof, oof_mat, names, meta


def fit_full_stack_insample(X, y, groups, stage=1):
    """
    Fit stacking ensemble on ALL training data, return in-sample predictions.

    WHY: The baseline pipeline (pipeline.py) passes Stage 1's IN-SAMPLE
    predictions to Stage 2 as training target:
        y1 = fit_stage1(...)  →  self.stage1.predict(X_physio)  [in-sample]
        fit_stage2(X_gaze, y1, ...)

    Using OOF Stage 1 preds for Stage 2 gives lower-quality targets because
    OOF predictions are noisier than in-sample predictions. This causes the
    raw-r gap (our 0.307 vs baseline 0.349).

    To match the baseline methodology: fit Stage 1 on all data, get in-sample
    preds, use those as Stage 2's training target. Meta-learner weights are
    still derived from OOF to avoid leakage in the meta-learner itself.
    """
    pipes = _build_pipes(stage); names = list(pipes.keys())
    logo  = LeaveOneGroupOut()
    oof_mat = np.full((len(y), len(names)), np.nan)

    # OOF pass — to train meta-learner without leakage
    for fi, (tr, te) in enumerate(logo.split(X, y, groups)):
        for j, name in enumerate(names):
            p = _fresh(name, stage)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                p.fit(X[tr], y[tr])
            oof_mat[te, j] = p.predict(X[te])

    oof_clean = _impute_median(oof_mat)
    meta = Ridge(alpha=1.0); meta.fit(oof_clean, y)

    # Refit ALL base models on full training data
    fitted_base = {}
    for name in names:
        p = _fresh(name, stage)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            p.fit(X, y)
        fitted_base[name] = p

    # In-sample predictions through meta-learner
    base_preds = _impute_median(np.column_stack([
        fitted_base[name].predict(X) for name in names]))
    y_insample = meta.predict(base_preds)
    print(f"  Full-data Stage 1 fitted | "
          f"in-sample r vs y_norm = "
          f"{pearsonr(y, y_insample)[0]:+.3f}")
    return y_insample


def _per_pid_r(y, yp, groups):
    out = {}
    for pid in np.unique(groups):
        m = groups == pid
        if m.sum() < 5:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r, p = pearsonr(y[m], yp[m])
        out[pid] = {'r': float(r), 'p': float(p), 'n': int(m.sum())}
    return out


# ============================================================
# Main
# ============================================================

def run(data_root='../data/CLARE', use_temporal=True,
        use_session_pos=True, temporal_k=[3, 5],
        top_ctx_cols=20, verbose=True):

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("\n" + "="*65)
    print("  1 / 6  Loading data")
    print("="*65)
    loader = CLAREDataLoader(data_root)
    loader.participants = [p for p in loader.participants
                           if p not in EXCLUDED_PARTICIPANTS]
    records = loader.load_all()
    if not records:
        print("ERROR: No records loaded."); return

    print("\n" + "="*65)
    print("  2 / 6  Extracting features")
    print("="*65)
    pipe_obj     = TwoStageCLPipeline(verbose=verbose)
    feat         = pipe_obj.extract_features(records)
    X_physio     = feat['X_physio']
    X_gaze       = feat['X_gaze']
    y_labels     = feat['y_labels']
    groups       = feat['groups']
    physio_names = feat['physio_names']
    gaze_names   = feat['gaze_names']
    print(f"\n  X_physio: {X_physio.shape} | X_gaze: {X_gaze.shape}")

    print("\n" + "="*65)
    print("  3 / 6  Feature engineering")
    print("="*65)
    if use_session_pos:
        X_physio = add_session_position(X_physio, records)
        X_gaze   = add_session_position(X_gaze,   records)
        physio_names = list(physio_names) + ['session_position']
        gaze_names   = list(gaze_names)   + ['session_position']
    if use_temporal:
        X_physio = add_temporal_context(X_physio, records, temporal_k, top_ctx_cols)
        physio_names = make_ctx_names(physio_names, temporal_k, top_ctx_cols)
        print(f"  Temporal context (physio only): {X_physio.shape[1]}f | "
              f"gaze: {X_gaze.shape[1]}f (unchanged)")
    X_physio = _impute_median(X_physio)
    X_gaze   = _impute_median(X_gaze)

    train_mask = np.array([g not in FLAT_RESPONDERS for g in groups])
    X_p_tr = X_physio[train_mask]; X_g_tr = X_gaze[train_mask]
    y_raw  = y_labels[train_mask]; g_tr   = groups[train_mask]
    y_norm = normalise_labels_per_participant(y_raw, g_tr)
    print(f"  Training: {X_p_tr.shape[0]} windows | {len(np.unique(g_tr))} participants")

    # ── Stage 1 LOSO (OOF — for Stage 1 metrics) ─────────────
    print("\n" + "="*65)
    print(f"  4 / 6  Stage 1 LOSO: {X_p_tr.shape[1]} physio feats → CL")
    print("="*65)
    y_s1_oof, _, _, _ = lopo_stack(
        X_p_tr, y_norm, g_tr, stage=1, verbose=verbose, label='S1')

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r_s1_norm, _ = pearsonr(y_norm, y_s1_oof)
        r_s1_raw,  _ = pearsonr(y_raw,  y_s1_oof)
    per_s1 = _per_pid_r(y_norm, y_s1_oof, g_tr)
    r_s1_vals = [v['r'] for v in per_s1.values()]
    print(f"\n  Stage 1  r vs normalised labels : {r_s1_norm:+.3f}")
    print(f"  Stage 1  r vs raw self-reports  : {r_s1_raw:+.3f}")
    print(f"  Median per-pid r : {np.median(r_s1_vals):+.3f}  | "
          f"Pids r>0.5: {sum(1 for r in r_s1_vals if r>0.5)}/{len(r_s1_vals)}")

    # ── Stage 1 full-data fit (in-sample — for Stage 2 target) ──
    print("\n" + "="*65)
    print("  5 / 6  Stage 1 full-data fit (in-sample predictions → Stage 2 target)")
    print("  NOTE: matches baseline methodology where Stage 2 trains on")
    print("        Stage 1's in-sample predictions, not OOF predictions")
    print("="*65)
    y_s1_full = fit_full_stack_insample(X_p_tr, y_norm, g_tr, stage=1)

    # ── Stage 2 LOSO (trains on in-sample Stage 1 preds) ────────
    print("\n" + "="*65)
    print(f"  6 / 6  Stage 2 LOSO: {X_g_tr.shape[1]} gaze feats → CL_physio")
    print("="*65)
    y_s2_oof, _, _, _ = lopo_stack(
        X_g_tr, y_s1_full, g_tr, stage=2, verbose=verbose, label='S2')

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r_s2_vs_oof,  _ = pearsonr(y_s1_oof,  y_s2_oof)
        r_s2_vs_full, _ = pearsonr(y_s1_full, y_s2_oof)
        r_s2_vs_norm, _ = pearsonr(y_norm,    y_s2_oof)
        r_s2_vs_raw,  _ = pearsonr(y_raw,     y_s2_oof)

    per_s2 = _per_pid_r(y_s1_full, y_s2_oof, g_tr)
    r_s2_vals = [v['r'] for v in per_s2.values()]
    print(f"\n  Stage 2  r vs in-sample Stage 1 : {r_s2_vs_full:+.3f}")
    print(f"  Stage 2  r vs OOF Stage 1       : {r_s2_vs_oof:+.3f}")
    print(f"  Stage 2  r vs normalised labels  : {r_s2_vs_norm:+.3f}")
    print(f"  Stage 2  r vs raw self-reports   : {r_s2_vs_raw:+.3f}  ← headline")
    print(f"  Median per-pid r : {np.median(r_s2_vals):+.3f}  | "
          f"Pids r>0.5: {sum(1 for r in r_s2_vals if r>0.5)}/{len(r_s2_vals)}")

    baseline = 0.349
    print("\n" + "="*70)
    print("  FINAL RESULTS  (Pearson r, LOSO-CV)")
    print("="*70)
    print(f"  {'Metric':<55}  {'r':>6}  {'vs baseline':>12}")
    print("  " + "-"*72)
    rows = [
        ("Stage 1  NL stack   physio → normalised CL", r_s1_norm, 0.266),
        ("Stage 1  NL stack   physio → raw self-reports", r_s1_raw, None),
        ("Stage 2  NL stack   gaze   → normalised labels", r_s2_vs_norm, 0.349),
        ("Stage 2  NL stack   gaze   → raw self-reports  ← REPORT", r_s2_vs_raw, 0.349),
    ]
    for label, r, bl in rows:
        bl_str = f"{r - bl:+.3f}" if bl else "   —"
        print(f"  {label:<55}  {r:>+6.3f}  {bl_str:>12}")
    print("="*70)

    import pandas as pd
    pids = sorted(set(per_s1.keys()) | set(per_s2.keys()))
    df   = pd.DataFrame([{
               'participant':  pid,
               'stage1_nl_r': per_s1.get(pid, {}).get('r', np.nan),
               'stage2_nl_r': per_s2.get(pid, {}).get('r', np.nan)}
               for pid in pids])
    path = os.path.join(RESULTS_DIR, 'nonlinear_results.csv')
    df.to_csv(path, index=False, float_format='%.4f')
    print(f"\n  Per-participant results: {path}")

    return {'r_s1_norm': r_s1_norm, 'r_s1_raw': r_s1_raw,
            'r_s2_norm': r_s2_vs_norm, 'r_s2_raw': r_s2_vs_raw}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root',     default='../data/CLARE')
    parser.add_argument('--skip_temporal', action='store_true')
    parser.add_argument('--quiet',         action='store_true')
    args = parser.parse_args()
    run(data_root    = args.data_root,
        use_temporal = not args.skip_temporal,
        use_session_pos=True, verbose=not args.quiet)