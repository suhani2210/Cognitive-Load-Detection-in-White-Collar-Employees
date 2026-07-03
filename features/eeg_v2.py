"""
features/eeg.py
===============
EEG feature extraction for the CLARE dataset (Muse 4-channel headband).

Channels: TP9 (temporal-L), AF7 (frontal-L), AF8 (frontal-R), TP10 (temporal-R)

Features extracted per 60-second window
-----------------------------------------
Layer 1 — Band powers (per channel × 5 bands = 20 features)
    Using Welch's method (4-second segments, 50 % overlap).

Layer 2 — Relative band powers (20 features)
    Power in band / total power in 1-45 Hz.
    Removes between-session amplitude drift.

Layer 3 — Cognitive Load indices (per channel and cross-channel, ~20 features)
    - Engagement index: β / (α + θ)          increases with CL
    - Theta/alpha ratio: θ / α                increases with CL
    - Frontal midline theta: AF7+AF8 θ mean   increases with CL
    - Frontal alpha asymmetry: AF8α - AF7α    right > left = engagement
    - Frontal theta asymmetry: AF8θ - AF7θ
    - Temporal suppression: TP9α + TP10α      decreases with CL

Why these matter
----------------
- Frontal theta (AF7/AF8, 4-8 Hz) is the most replicated EEG marker of
  working memory load.  The Muse headband has frontal coverage (AF7/AF8)
  so this is the strongest signal available.
- Alpha (8-13 Hz) reflects cortical inhibition; it *decreases* with CL.
  Frontal alpha suppression is a reliable CL marker.
- The engagement index β/(α+θ) is a composite that rises monotonically
  with CL across multiple studies (Pope et al., 1995; Freeman et al., 1999).
"""

import numpy as np
from scipy.signal import welch, butter, filtfilt
from typing import List, Tuple

from config import EEG_BANDS, WINDOW_SEC, FEATURE_WINDOW_SEC, EEG_SKIP_ARTIFACT_BANDS


# ─────────────────────────────────────────────────────────────────────
def extract_eeg_features_all_windows(
    ts:       np.ndarray,     # EEG timestamps (seconds)
    eeg:      np.ndarray,     # (n_samples, n_channels)
    sr:       int,            # sampling rate (Hz)
    channels: List[str],
    n_win:    int,
    t0:       float,
) -> Tuple[np.ndarray, List[str]]:
    """
    Returns
    -------
    feature_matrix : (n_win, n_features)
    feature_names  : list of str, length n_features
    """
    # Pre-build feature names from a dummy extraction
    dummy = _extract_window_features(
        eeg[:min(sr * FEATURE_WINDOW_SEC, len(eeg))], sr, channels)
    feature_names = list(dummy.keys())
    n_feat = len(feature_names)

    matrix = np.zeros((n_win, n_feat))

    for k in range(n_win):
        t_start = t0 + k * WINDOW_SEC
        t_end   = t_start + FEATURE_WINDOW_SEC
        mask    = (ts >= t_start) & (ts < t_end)
        seg     = eeg[mask]

        if len(seg) < sr * 2:          # need at least 2 seconds
            matrix[k] = np.nan
            continue

        feats = _extract_window_features(seg, sr, channels)
        matrix[k] = [feats[n] for n in feature_names]

    return matrix, feature_names


# ─────────────────────────────────────────────────────────────────────
def _extract_window_features(seg: np.ndarray, sr: int,
                              channels: List[str]) -> dict:
    """
    Extract all features from one EEG window segment.
    seg: (n_samples, n_channels)
    """
    if seg.ndim == 1:
        seg = seg[:, np.newaxis]

    n_ch = seg.shape[1]
    feats = {}

    # Welch parameters: 4-second segments, 50 % overlap
    nperseg = min(4 * sr, seg.shape[0] // 2)
    nperseg = max(nperseg, 2)

    band_powers = {}   # {ch_name: {band_name: power}}

    for c, ch in enumerate(channels[:n_ch]):
        sig = seg[:, c]
        # Remove NaN
        if np.isnan(sig).any():
            sig = np.where(np.isnan(sig), 0, sig)

        freqs, psd = welch(sig, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        total_pow  = np.trapezoid(psd[(freqs >= 1) & (freqs <= 45)],
                              freqs[(freqs >= 1) & (freqs <= 45)]) + 1e-12

        bp = {}
        # Delta (1-4 Hz) and gamma (30-45 Hz) are dominated by EOG and EMG
        # artifacts in the Muse consumer headband.  Skip them when configured.
        _active_bands = {k: v for k, v in EEG_BANDS.items()
                         if not (EEG_SKIP_ARTIFACT_BANDS and k in ('delta', 'gamma'))}

        for band, (lo, hi) in _active_bands.items():
            idx = (freqs >= lo) & (freqs <= hi)
            pw  = np.trapezoid(psd[idx], freqs[idx])
            bp[band] = float(max(pw, 1e-12))
            feats[f'eeg_{ch}_{band}_abs'] = bp[band]
            feats[f'eeg_{ch}_{band}_rel'] = bp[band] / total_pow

        band_powers[ch] = bp

    # ---- Cross-channel and composite features -------------------------

    for ch in channels[:n_ch]:
        bp = band_powers[ch]
        theta = bp['theta']
        alpha = bp['alpha']
        beta  = bp['beta']

        eng_idx = beta / (alpha + theta + 1e-12)
        feats[f'eeg_{ch}_engagement']  = eng_idx
        feats[f'eeg_{ch}_theta_alpha'] = theta / (alpha + 1e-12)

    # Frontal electrodes
    frontal = [ch for ch in ['AF7', 'AF8'] if ch in channels[:n_ch]]
    if len(frontal) == 2:
        af7 = band_powers['AF7']
        af8 = band_powers['AF8']
        feats['eeg_frontal_theta_mean']   = (af7['theta'] + af8['theta']) / 2
        feats['eeg_frontal_alpha_mean']   = (af7['alpha'] + af8['alpha']) / 2
        feats['eeg_frontal_alpha_asym']   = af8['alpha'] - af7['alpha']   # right - left
        feats['eeg_frontal_theta_asym']   = af8['theta'] - af7['theta']
        feats['eeg_frontal_engagement']   = \
            ((af7['beta'] + af8['beta']) /
             (af7['alpha'] + af8['alpha'] + af7['theta'] + af8['theta'] + 1e-12))

    # Temporal electrodes (less CL-relevant but useful for control)
    temporal = [ch for ch in ['TP9', 'TP10'] if ch in channels[:n_ch]]
    if len(temporal) == 2:
        tp9  = band_powers['TP9']
        tp10 = band_powers['TP10']
        feats['eeg_temporal_alpha_sum'] = tp9['alpha'] + tp10['alpha']
        feats['eeg_temporal_theta_sum'] = tp9['theta'] + tp10['theta']

    # Global band ratios
    if n_ch > 0:
        all_ch = channels[:n_ch]
        for band in ['theta', 'alpha', 'beta']:
            feats[f'eeg_global_{band}_mean'] = float(np.mean(
                [band_powers[c][band] for c in all_ch if c in band_powers]))

    return feats
