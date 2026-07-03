"""
features/eda.py
===============
Electrodermal Activity (EDA) feature extraction.

EDA decomposes into two components:
  - Tonic (SCL: Skin Conductance Level): slow baseline, reflects sustained arousal.
  - Phasic (SCR: Skin Conductance Response): fast transients, reflect discrete
    sympathetic nervous system activations.

Decomposition method used here: simple low-pass filter splits tonic from
phasic, then peak-finding on the phasic component detects SCRs.

Features extracted
------------------
Tonic (SCL):
  scl_mean    : mean conductance level (µS)
  scl_std     : within-window variability
  scl_slope   : linear trend (rising = sustained activation)
  scl_max     : max conductance (sensitive to task difficulty peaks)
  scl_norm    : (mean - session_baseline) / session_baseline

Phasic (SCR):
  scr_count       : number of SCRs per window          (increases with CL)
  scr_amp_mean    : mean SCR peak amplitude (µS)
  scr_amp_total   : sum of amplitudes (overall arousal magnitude)
  scr_rate        : SCRs per second

Why EDA matters for CL
-----------------------
- EDA is driven by eccrine sweat glands innervated solely by the sympathetic
  nervous system (no parasympathetic component), making it a direct arousal
  index.
- SCR count and amplitude robustly increase with cognitive load in controlled
  laboratory tasks.
- SCL slope captures sustained, escalating arousal over a task segment.
"""

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from typing import Tuple, List

from config import (EDA_LOWPASS_HZ, EDA_SCR_MIN_AMP,
                    WINDOW_SEC, FEATURE_WINDOW_SEC)


# ─────────────────────────────────────────────────────────────────────
def extract_eda_features_all_windows(
    ts:    np.ndarray,
    eda:   np.ndarray,
    sr:    int,
    n_win: int,
    t0:    float,
) -> Tuple[np.ndarray, List[str]]:

    dummy = _extract_window(np.ones(sr * 5) * 2.0, sr)
    names = list(dummy.keys())
    matrix = np.full((n_win, len(names)), np.nan)

    for k in range(n_win):
        t_start = t0 + k * WINDOW_SEC
        t_end   = t_start + FEATURE_WINDOW_SEC
        mask    = (ts >= t_start) & (ts < t_end)
        seg     = eda[mask]

        if len(seg) < sr * 5:
            continue

        feats = _extract_window(seg, sr)
        matrix[k] = [feats[n] for n in names]

    return matrix, names


# ─────────────────────────────────────────────────────────────────────
def _extract_window(seg: np.ndarray, sr: int) -> dict:
    feats = {}

    # Replace NaNs
    if np.isnan(seg).any():
        seg = np.where(np.isnan(seg), np.nanmedian(seg), seg)

    # ---- Tonic component: low-pass at 0.05 Hz -----------------------
    # Cutoff = 0.05 Hz separates tonic from phasic (standard in literature)
    cutoff_tonic = min(0.05, sr / 3.0 - 0.001)
    try:
        b, a = butter(2, cutoff_tonic / (sr / 2), btype='low')
        scl  = filtfilt(b, a, seg)
    except Exception:
        scl = seg.copy()

    feats['eda_scl_mean']  = float(np.mean(scl))
    feats['eda_scl_std']   = float(np.std(scl))
    feats['eda_scl_max']   = float(np.max(scl))

    # SCL slope (µS per second)
    t_axis = np.arange(len(scl)) / sr
    if np.std(scl) > 1e-9:
        slope = float(np.polyfit(t_axis, scl, 1)[0])
    else:
        slope = 0.0
    feats['eda_scl_slope'] = slope

    # ---- Phasic component: residual after tonic removal  -----------
    # Then low-pass at EDA_LOWPASS_HZ to suppress high-freq noise
    try:
        b2, a2 = butter(2, EDA_LOWPASS_HZ / (sr / 2), btype='low')
        phasic = filtfilt(b2, a2, seg - scl)
    except Exception:
        phasic = seg - scl

    phasic = np.clip(phasic, 0, None)    # SCRs are positive deflections

    # ---- SCR detection  -----------------------------------------------
    # Min distance = 1 second (SCRs typically separated by ≥1 s)
    min_dist = max(1, sr)
    threshold = max(EDA_SCR_MIN_AMP, np.std(phasic) * 0.5)
    peaks, props = find_peaks(phasic, distance=min_dist, height=threshold)

    n_sec = len(seg) / sr
    scr_count = len(peaks)
    feats['eda_scr_count']    = float(scr_count)
    feats['eda_scr_rate']     = float(scr_count / max(n_sec, 1))
    if scr_count > 0:
        amps = props['peak_heights']
        feats['eda_scr_amp_mean']  = float(np.mean(amps))
        feats['eda_scr_amp_total'] = float(np.sum(amps))
        feats['eda_scr_amp_max']   = float(np.max(amps))
    else:
        feats['eda_scr_amp_mean']  = 0.0
        feats['eda_scr_amp_total'] = 0.0
        feats['eda_scr_amp_max']   = 0.0

    return feats
