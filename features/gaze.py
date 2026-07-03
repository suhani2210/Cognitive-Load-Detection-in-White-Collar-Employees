"""
features/gaze.py
================
Gaze feature extraction for Stage 2 (gaze-only → CL_gaze).

This is the most critical module: the quality and expressiveness of
gaze features is the primary determinant of Stage 2 accuracy.

Feature groups
--------------
1.  PUPIL features                 (strongest CL predictor)
    - Mean, std, max, range of bilateral pupil diameter
    - Task-Evoked Pupillary Response (TEPR): window mean - session baseline
    - Pupil dilation rate: mean |derivative| of pupil signal
    - Blink-excluded pupil stats (blinks cause artefact drops)

2.  FIXATION features              (reflects depth of processing)
    - Count, rate, mean/max/std duration
    - Total fixation time fraction
    - Fixation-to-window-time ratio

3.  SACCADE features               (reflects scanning behaviour)
    - Count, rate, mean/std amplitude, mean peak velocity, mean duration
    - Micro-saccade proportion (saccades < 1°, proxy for cognitive control)

4.  BLINK features                 (suppressed under high load)
    - Count, rate, mean duration
    - Blink-free fraction

5.  SPATIAL features               (gaze distribution on screen)
    - Gaze entropy X and Y: high entropy = scattered gaze = lower CL
    - Mean fixation dispersion
    - Gaze standard deviation X and Y

6.  COMPOSITE features             (non-linear interactions)
    - Fixation / saccade count ratio: rises with CL
    - Pupil × fixation_duration index: strong combined predictor
    - TEPR / saccade_amplitude: normalised arousal
    - Cognitive Demand Index (CDI): pupil_norm × fix_dur / saccade_amp

Physiological basis for each direction
---------------------------------------
pupil          ↑ with CL  (LC-NE arousal system, Kahneman 1973)
TEPR           ↑ with CL  (task-evoked autonomic response)
fixation_dur   ↑ with CL  (deeper processing, longer dwell)
saccade_amp    ↓ with CL  (more constrained scanning)
blink_rate     ↓ with CL  (blink suppression under visual demand)
gaze_entropy   ↓ with CL  (more focused spatial distribution)
"""

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy
from typing import Tuple, List

from config import (
    GAZE_COL_TIMESTAMP, GAZE_COL_PUPIL_LEFT, GAZE_COL_PUPIL_RIGHT,
    GAZE_COL_GAZE_X, GAZE_COL_GAZE_Y, GAZE_COL_BLINK,
    GAZE_COL_GAZE_VEL, GAZE_COL_FIX_INDEX, GAZE_COL_FIX_DUR,
    GAZE_COL_FIX_DISP, GAZE_COL_SAC_INDEX, GAZE_COL_SAC_AMP,
    GAZE_COL_SAC_PEAK_VEL, GAZE_COL_SAC_DUR,
    WINDOW_SEC, FEATURE_WINDOW_SEC, GAZE_SR,
)

_MICRO_SACC_DEG = 1.0    # saccades below this amplitude = micro-saccade


# ─────────────────────────────────────────────────────────────────────
def extract_gaze_features_all_windows(
    gaze_df: pd.DataFrame,
    n_win:   int,
    t0:      float,
) -> Tuple[np.ndarray, List[str]]:
    """
    Parameters
    ----------
    gaze_df : DataFrame with gaze columns (Timestamp-indexed at GAZE_SR)
    n_win   : number of windows (= number of labels per session)
    t0      : session start time (seconds)

    Returns
    -------
    feature_matrix : (n_win, n_features)
    feature_names  : list of str
    """
    if GAZE_COL_TIMESTAMP not in gaze_df.columns:
        raise ValueError(f"Gaze DataFrame must contain '{GAZE_COL_TIMESTAMP}' column.")

    ts = gaze_df[GAZE_COL_TIMESTAMP].values.astype(float)

    # Compute session-level pupil baseline for TEPR
    # Use the first 30 seconds as baseline (assumes low initial CL)
    baseline_mask = (ts >= t0) & (ts < t0 + 30)
    pupil_baseline = _session_pupil_baseline(gaze_df, baseline_mask)

    # Dummy extraction to get feature names
    dummy_rows = gaze_df.iloc[:max(1, GAZE_SR * FEATURE_WINDOW_SEC)]
    dummy = _extract_window(dummy_rows, pupil_baseline)
    names = list(dummy.keys())

    matrix = np.full((n_win, len(names)), np.nan)

    for k in range(n_win):
        t_start = t0 + k * WINDOW_SEC
        t_end   = t_start + FEATURE_WINDOW_SEC
        mask    = (ts >= t_start) & (ts < t_end)
        rows    = gaze_df[mask]

        if len(rows) < GAZE_SR * 2:    # need at least 2 seconds
            continue

        feats = _extract_window(rows, pupil_baseline)
        matrix[k] = [feats[n] for n in names]

    return matrix, names


# ─────────────────────────────────────────────────────────────────────
def _session_pupil_baseline(df: pd.DataFrame,
                             mask: np.ndarray) -> float:
    """Mean bilateral pupil during the first 30 s of the session."""
    sub = df[mask] if mask.any() else df.iloc[:100]
    pl = sub.get(GAZE_COL_PUPIL_LEFT,  pd.Series(dtype=float))
    pr = sub.get(GAZE_COL_PUPIL_RIGHT, pd.Series(dtype=float))
    both = pd.concat([pl, pr]).dropna()
    both = both[both > 0]
    return float(both.mean()) if len(both) > 0 else 3.5    # 3.5 mm default


# ─────────────────────────────────────────────────────────────────────
def _extract_window(rows: pd.DataFrame, pupil_baseline: float) -> dict:
    feats = {}

    # ── 1. PUPIL ───────────────────────────────────────────────────────
    is_blink = rows.get(GAZE_COL_BLINK, pd.Series(0, index=rows.index))
    not_blink = (is_blink < 0.5)

    pl = rows.get(GAZE_COL_PUPIL_LEFT,  pd.Series(dtype=float))
    pr = rows.get(GAZE_COL_PUPIL_RIGHT, pd.Series(dtype=float))

    # Bilateral pupil: mean of left and right, exclude blinks + zeros
    pl_clean = pl[not_blink & (pl > 0.1)].dropna()
    pr_clean = pr[not_blink & (pr > 0.1)].dropna()

    bilateral = pd.concat([pl_clean, pr_clean])
    if len(bilateral) >= 3:
        feats['pupil_mean']         = float(bilateral.mean())
        feats['pupil_std']          = float(bilateral.std())
        feats['pupil_max']          = float(bilateral.max())
        feats['pupil_range']        = float(bilateral.max() - bilateral.min())
        feats['pupil_bilateral']    = feats['pupil_mean']
        # TEPR: deviation from session baseline
        feats['pupil_baseline_corr'] = feats['pupil_mean'] - pupil_baseline
        # Dilation rate: mean absolute first difference
        if len(pl_clean) >= 2:
            diff_pl = pl_clean.diff().abs().dropna()
            feats['pupil_dilation_rate'] = float(diff_pl.mean())
        else:
            feats['pupil_dilation_rate'] = np.nan
    else:
        for k in ['pupil_mean', 'pupil_std', 'pupil_max', 'pupil_range',
                  'pupil_bilateral', 'pupil_baseline_corr', 'pupil_dilation_rate']:
            feats[k] = np.nan

    # ── 2. BLINK ───────────────────────────────────────────────────────
    n_total = len(rows)
    blink_vals = is_blink.values
    n_blink_frames = float(np.sum(blink_vals > 0.5))
    feats['blink_rate_frac']  = float(n_blink_frames / max(n_total, 1))

    # Count blink events (rising edges)
    blink_edges = np.diff(np.concatenate([[0], (blink_vals > 0.5).astype(int)]))
    blink_count = int(np.sum(blink_edges == 1))
    dur_sec     = n_total / max(GAZE_SR, 1)
    feats['blink_count']    = float(blink_count)
    feats['blink_rate']     = float(blink_count / max(dur_sec, 1))
    feats['blink_free_frac'] = float(1.0 - feats['blink_rate_frac'])

    # ── 3. FIXATIONS ───────────────────────────────────────────────────
    fix_dur_col  = GAZE_COL_FIX_DUR  if GAZE_COL_FIX_DUR  in rows.columns else None
    fix_disp_col = GAZE_COL_FIX_DISP if GAZE_COL_FIX_DISP in rows.columns else None
    fix_idx_col  = GAZE_COL_FIX_INDEX if GAZE_COL_FIX_INDEX in rows.columns else None

    if fix_dur_col:
        fix_durs = rows[fix_dur_col].dropna()
        fix_durs = fix_durs[fix_durs > 0]
        if len(fix_durs) >= 2:
            feats['fixation_dur_mean'] = float(fix_durs.mean())
            feats['fixation_dur_std']  = float(fix_durs.std())
            feats['fixation_dur_max']  = float(fix_durs.max())
        else:
            feats['fixation_dur_mean'] = np.nan
            feats['fixation_dur_std']  = np.nan
            feats['fixation_dur_max']  = np.nan
    else:
        feats['fixation_dur_mean'] = feats['fixation_dur_std'] = feats['fixation_dur_max'] = np.nan

    if fix_idx_col:
        unique_fix = rows[fix_idx_col].dropna().nunique()
        feats['fixation_count']  = float(unique_fix)
        feats['fixation_rate']   = float(unique_fix / max(dur_sec, 1))
    else:
        feats['fixation_count'] = np.nan
        feats['fixation_rate']  = np.nan

    if fix_disp_col:
        disp_vals = rows[fix_disp_col].dropna()
        feats['fixation_disp_mean'] = float(disp_vals.mean()) if len(disp_vals) > 0 else np.nan
    else:
        feats['fixation_disp_mean'] = np.nan

    # Total fixation time as fraction of window
    fix_total_frames = float(np.sum(rows.get(fix_dur_col, pd.Series(dtype=float)).notna() &
                                     (rows.get(fix_dur_col, pd.Series(0)) > 0))) \
                       if fix_dur_col else np.nan
    feats['fixation_time_frac'] = float(fix_total_frames / max(n_total, 1)) \
                                   if not np.isnan(fix_total_frames) else np.nan

    # ── 4. SACCADES ────────────────────────────────────────────────────
    sac_amp_col  = GAZE_COL_SAC_AMP      if GAZE_COL_SAC_AMP      in rows.columns else None
    sac_vel_col  = GAZE_COL_SAC_PEAK_VEL if GAZE_COL_SAC_PEAK_VEL in rows.columns else None
    sac_dur_col  = GAZE_COL_SAC_DUR      if GAZE_COL_SAC_DUR      in rows.columns else None
    sac_idx_col  = GAZE_COL_SAC_INDEX    if GAZE_COL_SAC_INDEX     in rows.columns else None

    if sac_amp_col:
        sac_amps = rows[sac_amp_col].dropna()
        sac_amps = sac_amps[sac_amps > 0]
        if len(sac_amps) >= 2:
            feats['saccade_amp_mean'] = float(sac_amps.mean())
            feats['saccade_amp_std']  = float(sac_amps.std())
            feats['saccade_amp_max']  = float(sac_amps.max())
            # Micro-saccade proportion
            feats['microsac_frac']    = float((sac_amps < _MICRO_SACC_DEG).mean())
        else:
            feats['saccade_amp_mean'] = feats['saccade_amp_std'] = \
            feats['saccade_amp_max'] = feats['microsac_frac'] = np.nan
    else:
        feats['saccade_amp_mean'] = feats['saccade_amp_std'] = \
        feats['saccade_amp_max'] = feats['microsac_frac'] = np.nan

    if sac_vel_col:
        vel_vals = rows[sac_vel_col].dropna()
        feats['saccade_vel_mean'] = float(vel_vals.mean()) if len(vel_vals) > 0 else np.nan
    else:
        feats['saccade_vel_mean'] = np.nan

    if sac_idx_col:
        unique_sac = rows[sac_idx_col].dropna().nunique()
        feats['saccade_count'] = float(unique_sac)
        feats['saccade_rate']  = float(unique_sac / max(dur_sec, 1))
    else:
        feats['saccade_count'] = np.nan
        feats['saccade_rate']  = np.nan

    # ── 5. SPATIAL (gaze distribution entropy) ─────────────────────────
    gaze_x = rows.get(GAZE_COL_GAZE_X, pd.Series(dtype=float)).dropna()
    gaze_y = rows.get(GAZE_COL_GAZE_Y, pd.Series(dtype=float)).dropna()

    if len(gaze_x) >= 10:
        feats['gaze_std_x'] = float(gaze_x.std())
        feats['gaze_std_y'] = float(gaze_y.std()) if len(gaze_y) >= 10 else np.nan
        # Discretise into 20×15 grid and compute 2D entropy
        feats['gaze_entropy_x'] = _hist_entropy(gaze_x.values, n_bins=20)
        feats['gaze_entropy_y'] = _hist_entropy(gaze_y.values, n_bins=15) \
                                    if len(gaze_y) >= 10 else np.nan
    else:
        feats['gaze_std_x'] = feats['gaze_std_y'] = np.nan
        feats['gaze_entropy_x'] = feats['gaze_entropy_y'] = np.nan

    vel_col = GAZE_COL_GAZE_VEL if GAZE_COL_GAZE_VEL in rows.columns else None
    if vel_col:
        vel = rows[vel_col].dropna()
        feats['gaze_vel_mean'] = float(vel.mean()) if len(vel) > 0 else np.nan
    else:
        feats['gaze_vel_mean'] = np.nan

    # ── 6. COMPOSITE features ──────────────────────────────────────────
    # Fixation/saccade ratio: high = more fixating = deeper processing = more CL
    fix_c = feats.get('fixation_count', np.nan)
    sac_c = feats.get('saccade_count', np.nan)
    if not (np.isnan(fix_c) or np.isnan(sac_c)):
        feats['fixation_saccade_ratio'] = float(fix_c / max(sac_c, 0.1))
    else:
        feats['fixation_saccade_ratio'] = np.nan

    # Pupil × fixation duration index
    pu = feats.get('pupil_mean', np.nan)
    fd = feats.get('fixation_dur_mean', np.nan)
    sa = feats.get('saccade_amp_mean', np.nan)
    feats['pupil_x_fixdur'] = float(pu * fd) if not (np.isnan(pu) or np.isnan(fd)) else np.nan

    # Cognitive Demand Index: (pupil_norm * fix_dur) / saccade_amp
    # Higher = more cognitively demanding
    tepr = feats.get('pupil_baseline_corr', np.nan)
    if not any(np.isnan([tepr, fd, sa])) and sa > 0.01:
        feats['CDI'] = float((tepr + 1.0) * fd / (sa + 0.01))
    else:
        feats['CDI'] = np.nan

    return feats


def _hist_entropy(values: np.ndarray, n_bins: int = 20) -> float:
    """Compute Shannon entropy of the value distribution."""
    counts, _ = np.histogram(values, bins=n_bins)
    counts = counts[counts > 0].astype(float)
    probs  = counts / counts.sum()
    return float(scipy_entropy(probs))
