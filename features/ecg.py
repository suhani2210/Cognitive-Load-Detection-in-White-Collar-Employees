"""
features/ecg.py
===============
ECG / HRV feature extraction.

R-peak detection uses a simple derivative + threshold approach
(approximating Pan-Tompkins without needing the full QRS filter chain,
which is adequate for 60-second HRV feature extraction).

Features extracted
------------------
Time-domain HRV:
  mean_hr      : mean heart rate (beats/min)
  rmssd        : root mean square of successive RR differences  (parasympathetic)
  sdnn         : std of all RR intervals                        (overall HRV)
  nn50         : count of consecutive RR diffs > 50 ms
  pnn50        : nn50 / total RR count                         (parasympathetic)
  pnn20        : as above with 20 ms threshold

Frequency-domain HRV (Lomb-Scargle for non-uniform RR series):
  lf_power     : 0.04-0.15 Hz (sympathetic + baroreflex)
  hf_power     : 0.15-0.40 Hz (parasympathetic / respiratory)
  lf_hf_ratio  : sympatho-vagal balance; INCREASES with cognitive stress
  total_power  : total HRV power

Poincaré plot (geometric HRV):
  sd1          : short-term variability (beat-to-beat)
  sd2          : long-term variability
  sd1_sd2      : ratio; decreases with stress

Why these matter for CL
-----------------------
- HF-HRV (high-frequency power) reflects parasympathetic modulation and
  *decreases* with both mental and physical stress.
- LF/HF ratio increases with cognitive load (autonomic withdrawal).
- RMSSD is the most reliable single HRV marker of parasympathetic tone.
"""

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from scipy.interpolate import interp1d
from typing import Tuple, List

from config import (ECG_SR, ECG_MIN_RR_MS, ECG_MAX_RR_MS,
                    HRV_LF_BAND, HRV_HF_BAND,
                    WINDOW_SEC, FEATURE_WINDOW_SEC)


# ─────────────────────────────────────────────────────────────────────
def extract_ecg_features_all_windows(
    ts:    np.ndarray,   # ECG timestamps (seconds)
    ecg:   np.ndarray,   # ECG signal (µV)
    sr:    int,
    n_win: int,
    t0:    float,
) -> Tuple[np.ndarray, List[str]]:

    dummy = _extract_window(np.zeros(sr * FEATURE_WINDOW_SEC), sr)
    names = list(dummy.keys())
    matrix = np.full((n_win, len(names)), np.nan)

    for k in range(n_win):
        t_start = t0 + k * WINDOW_SEC
        t_end   = t_start + FEATURE_WINDOW_SEC
        mask    = (ts >= t_start) & (ts < t_end)
        seg     = ecg[mask]

        if len(seg) < sr * 5:     # need ≥5 s for reliable HRV
            continue

        feats = _extract_window(seg, sr)
        matrix[k] = [feats[n] for n in names]

    return matrix, names


# ─────────────────────────────────────────────────────────────────────
def _extract_window(seg: np.ndarray, sr: int) -> dict:
    feats = {}

    # ---- R-peak detection -------------------------------------------
    rr_ms = _detect_rr(seg, sr)
    if len(rr_ms) < 4:
        return _nan_feats()

    # ---- Time domain ------------------------------------------------
    hr_vals = 60000.0 / rr_ms
    feats['ecg_mean_hr']   = float(np.mean(hr_vals))
    feats['ecg_std_hr']    = float(np.std(hr_vals))
    feats['ecg_sdnn']      = float(np.std(rr_ms))
    diff = np.diff(rr_ms)
    feats['ecg_rmssd']     = float(np.sqrt(np.mean(diff ** 2)))
    feats['ecg_nn50']      = int(np.sum(np.abs(diff) > 50))
    n = len(rr_ms)
    feats['ecg_pnn50']     = float(feats['ecg_nn50'] / max(n - 1, 1))
    feats['ecg_pnn20']     = float(np.sum(np.abs(diff) > 20) / max(n - 1, 1))
    feats['ecg_rr_mean']   = float(np.mean(rr_ms))
    feats['ecg_rr_cv']     = float(feats['ecg_sdnn'] / (feats['ecg_rr_mean'] + 1e-6))

    # ---- Poincaré ---------------------------------------------------
    sd1 = np.std(diff) / np.sqrt(2)
    sd2 = np.sqrt(2 * np.std(rr_ms) ** 2 - sd1 ** 2 + 1e-12)
    feats['ecg_sd1']       = float(sd1)
    feats['ecg_sd2']       = float(max(sd2, 1e-6))
    feats['ecg_sd1_sd2']   = float(sd1 / (feats['ecg_sd2'] + 1e-6))

    # ---- Frequency domain (Lomb-Scargle on unevenly spaced RR) -----
    # Compute cumulative RR timestamps
    rr_times = np.cumsum(rr_ms / 1000.0)   # seconds
    rr_times -= rr_times[0]

    # Resample to uniform 4 Hz grid for FFT
    if rr_times[-1] > 5.0:
        fs_interp = 4.0
        t_uni     = np.arange(0, rr_times[-1], 1.0 / fs_interp)
        rr_uni    = interp1d(rr_times, rr_ms, kind='cubic',
                              bounds_error=False,
                              fill_value=(rr_ms[0], rr_ms[-1]))(t_uni)
        rr_uni   -= np.mean(rr_uni)
        freqs     = np.fft.rfftfreq(len(rr_uni), d=1.0 / fs_interp)
        psd       = (np.abs(np.fft.rfft(rr_uni)) ** 2) / len(rr_uni)

        lf  = _band_power(freqs, psd, *HRV_LF_BAND)
        hf  = _band_power(freqs, psd, *HRV_HF_BAND)
        feats['ecg_lf_power']  = float(lf)
        feats['ecg_hf_power']  = float(hf)
        feats['ecg_lf_hf']     = float(lf / (hf + 1e-12))
        feats['ecg_tot_power'] = float(_band_power(freqs, psd, 0.003, 0.40))
    else:
        feats['ecg_lf_power']  = np.nan
        feats['ecg_hf_power']  = np.nan
        feats['ecg_lf_hf']     = np.nan
        feats['ecg_tot_power'] = np.nan

    return feats


def _detect_rr(sig: np.ndarray, sr: int) -> np.ndarray:
    """Simplified R-peak detection: bandpass 5-20 Hz, then find peaks."""
    # Bandpass filter to isolate QRS complex
    b, a = butter(3, [5.0, 20.0], btype='bandpass', fs=sr)
    try:
        filt = filtfilt(b, a, sig)
    except Exception:
        return np.array([])
    # Square for peak sharpening
    squared = filt ** 2
    # Min distance = 300 ms (200 bpm max)
    min_dist = int(ECG_MIN_RR_MS / 1000.0 * sr)
    # Dynamic threshold: 30 % of max in window
    threshold = 0.3 * np.max(squared)
    peaks, _ = find_peaks(squared, distance=min_dist, height=threshold)
    if len(peaks) < 2:
        return np.array([])
    rr_ms = np.diff(peaks) / sr * 1000.0
    # Artefact removal
    rr_ms = rr_ms[(rr_ms >= ECG_MIN_RR_MS) & (rr_ms <= ECG_MAX_RR_MS)]
    return rr_ms


def _band_power(freqs, psd, lo, hi):
    idx = (freqs >= lo) & (freqs <= hi)
    if idx.sum() == 0:
        return 1e-12
    return float(np.trapezoid(psd[idx], freqs[idx]))


def _nan_feats():
    keys = ['ecg_mean_hr', 'ecg_std_hr', 'ecg_sdnn', 'ecg_rmssd',
            'ecg_nn50', 'ecg_pnn50', 'ecg_pnn20', 'ecg_rr_mean',
            'ecg_rr_cv', 'ecg_sd1', 'ecg_sd2', 'ecg_sd1_sd2',
            'ecg_lf_power', 'ecg_hf_power', 'ecg_lf_hf', 'ecg_tot_power']
    return {k: np.nan for k in keys}
