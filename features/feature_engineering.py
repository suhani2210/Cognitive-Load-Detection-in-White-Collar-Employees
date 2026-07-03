# ============================================================
# features/feature_engineering.py
#
# Two classes of additional features:
#
# 1. TEMPORAL CONTEXT — for each window, append the rolling
#    mean / std / delta of the previous K windows within the
#    same session.  Cognitive load has strong autocorrelation
#    (~0.6 at lag-1 for 10-second windows); a purely window-
#    level model throws this away entirely.
#
# 2. INTERACTION TERMS — pairwise products of the top
#    physiological features.  XGBoost handles these implicitly
#    via tree splits, but adding explicit interactions lets
#    linear-family models exploit them too.
#
# Both operate on the record list used throughout the pipeline
# (participant, session, physio_features, gaze_features, labels).
# ============================================================

import numpy as np
from typing import List, Optional


# ---------------------------------------------------------------------------
# 1. Temporal context
# ---------------------------------------------------------------------------

def add_temporal_context(records: list,
                         modality: str = 'physio',
                         window_sizes: list = [3, 5],
                         features_to_contextualise: Optional[list] = None
                         ) -> list:
    """
    For each window i in a session, compute rolling statistics
    over the previous K windows (K in window_sizes) and append
    them as additional features.

    Parameters
    ----------
    records : list of dicts
        Standard pipeline records.  Must be ordered chronologically
        within each (participant, session) group.
    modality : 'physio' | 'gaze'
        Which feature array to extend.
    window_sizes : list of int
        Lag sizes K.  For each K we append:
            mean over [i-K .. i-1]
            std  over [i-K .. i-1]
            last-minus-first (trend) over [i-K .. i-1]
    features_to_contextualise : list of int, optional
        Column indices to include in context.  None = all columns.
        Pass a short list (e.g. top 10 features by importance) to
        keep the feature expansion manageable.

    Returns
    -------
    list of dicts with updated feature arrays and
    (modality)_feature_names extended accordingly.
    """
    feat_key = 'physio_features' if modality == 'physio' else 'gaze_features'

    out = []
    for rec in records:
        X = np.array(rec[feat_key], dtype=float)   # (n_windows, n_feats)
        n, d = X.shape

        if features_to_contextualise is None:
            col_idx = list(range(d))
        else:
            col_idx = [c for c in features_to_contextualise if c < d]

        ctx_parts = [X]   # start with original features

        for K in window_sizes:
            means  = np.zeros((n, len(col_idx)), dtype=float)
            stds   = np.zeros((n, len(col_idx)), dtype=float)
            deltas = np.zeros((n, len(col_idx)), dtype=float)

            for i in range(n):
                # only look at past windows (causal) within the same session
                start = max(0, i - K)
                past  = X[start:i, col_idx]   # shape ≤ (K, len(col_idx))

                if len(past) == 0:
                    # first window: no past; fill with current window values
                    means[i]  = X[i, col_idx]
                    stds[i]   = 0.0
                    deltas[i] = 0.0
                else:
                    means[i]  = np.nanmean(past, axis=0)
                    stds[i]   = np.nanstd(past, axis=0)
                    deltas[i] = (X[i, col_idx] - past[0])   # current minus oldest

            ctx_parts += [means, stds, deltas]

        X_new = np.hstack(ctx_parts)
        out.append({**rec, feat_key: X_new})

    return out


def make_temporal_feature_names(original_names: list,
                                 window_sizes: list = [3, 5],
                                 col_idx: Optional[list] = None) -> list:
    """Return the extended list of feature names produced by add_temporal_context."""
    if col_idx is None:
        col_idx = list(range(len(original_names)))
    selected = [original_names[i] for i in col_idx if i < len(original_names)]

    names = list(original_names)
    for K in window_sizes:
        for stat in ['mean', 'std', 'delta']:
            names += [f'{n}_ctx{K}_{stat}' for n in selected]
    return names


# ---------------------------------------------------------------------------
# 2. Participant-relative normalisation
# ---------------------------------------------------------------------------

def normalise_per_participant(records: list,
                               modality: str = 'physio') -> tuple:
    """
    Z-score features per participant (NOT per session).

    This removes between-person differences in absolute signal levels
    (e.g. absolute pupil diameter, EEG amplitude) without destroying
    between-session information the way per-session normalisation does.

    Returns updated records and (mean, std) dicts for inference-time use.
    """
    feat_key = 'physio_features' if modality == 'physio' else 'gaze_features'

    # Compute per-participant statistics across ALL their sessions
    pid_stats = {}
    from itertools import groupby
    pid_to_recs = {}
    for rec in records:
        pid_to_recs.setdefault(rec['participant'], []).append(rec)

    for pid, recs in pid_to_recs.items():
        X_all = np.vstack([np.array(r[feat_key], dtype=float) for r in recs])
        m     = np.nanmean(X_all, axis=0)
        s     = np.nanstd(X_all,  axis=0)
        s     = np.where(s < 1e-8, 1.0, s)   # avoid divide-by-zero for flat features
        pid_stats[pid] = (m, s)

    # Apply
    out = []
    for rec in records:
        m, s  = pid_stats[rec['participant']]
        X     = np.array(rec[feat_key], dtype=float)
        X_z   = (X - m) / s
        out.append({**rec, feat_key: X_z})

    return out, pid_stats


# ---------------------------------------------------------------------------
# 3. Interaction / polynomial features (light version)
# ---------------------------------------------------------------------------

def add_top_interactions(X: np.ndarray,
                          feature_names: list,
                          top_k: int = 10,
                          importances: Optional[np.ndarray] = None
                          ) -> tuple:
    """
    Add pairwise products of the top_k most important features.
    This gives linear models the ability to exploit feature interactions
    that tree-based models handle automatically via splits.

    Parameters
    ----------
    X            : (n_windows, n_feats)
    feature_names: ordered list of feature names
    top_k        : number of features to form pairs from → top_k*(top_k-1)/2 terms
    importances  : optional array of feature importances (length n_feats).
                   If None, we use feature variance as a proxy.

    Returns
    -------
    X_new        : (n_windows, n_feats + n_pairs)
    new_names    : extended feature name list
    """
    if importances is None:
        importances = np.nanvar(X, axis=0)

    top_idx = np.argsort(importances)[::-1][:top_k]

    pairs       = []
    pair_names  = []
    for i_pos, i in enumerate(top_idx):
        for j in top_idx[i_pos+1:]:
            prod = X[:, i] * X[:, j]
            pairs.append(prod.reshape(-1, 1))
            pair_names.append(f'{feature_names[i]}_x_{feature_names[j]}')

    if pairs:
        X_new  = np.hstack([X] + pairs)
        names  = list(feature_names) + pair_names
    else:
        X_new  = X
        names  = list(feature_names)

    return X_new, names


# ---------------------------------------------------------------------------
# 4. Session-position feature
# ---------------------------------------------------------------------------

def add_session_position(records: list) -> list:
    """
    Append a single feature to both physio and gaze arrays:
    the fractional position within the session [0, 1].

    This is a strong confound: later windows tend to show higher
    sympathetic arousal (fatigue + accumulated stress) independent
    of task difficulty. Making this explicit lets the model correct
    for it rather than attributing it to CL.
    """
    out = []
    for rec in records:
        n = len(rec['labels'])
        pos = np.linspace(0, 1, n).reshape(-1, 1)

        p_feats = np.array(rec['physio_features'], dtype=float)
        g_feats = np.array(rec['gaze_features'],   dtype=float)

        out.append({
            **rec,
            'physio_features': np.hstack([p_feats, pos]),
            'gaze_features':   np.hstack([g_feats, pos]),
        })
    return out