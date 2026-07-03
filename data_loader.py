"""
data_loader.py — rewritten for actual CLARE dataset layout

Real layout discovered:
    CLARE/
        ECG/   {pid}/  ecg_data_experiment_{0-3}.csv
        EDA/   {pid}/  eda_data_experiment_{0-3}.csv
        EEG/   {pid}/  eeg_experiment_{0-3}.csv
        Gaze/  {pid}/  gaze_data_experiment_{0-3}.csv
        Labels/{pid}.csv          columns: level_0, level_1, level_2, level_3

Column facts (from actual headers):
  ECG  : Timestamp, ECG LL-RA CAL  (seconds, µV)
  EDA  : Timestamp, GSR Conductance CAL  (seconds, µS)
  EEG  : Timestamp, TP9, AF7, AF8, TP10  (seconds, µV) — Muse headband
  Gaze : Timestamp, ET_PupilLeft, ET_PupilRight, Gaze X, Gaze Y,
         Blink detected (binary), Gaze Velocity, Fixation Index,
         Fixation Duration, Fixation Dispersion,
         Saccade Index, Saccade Amplitude, Saccade Peak Velocity, ...
  Labels: level_0..level_3 = CL scores (1-9) for sessions 0..3;
          each row = one 10-second label; shape ≈ (54, 4)
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

from config import (ECG_SR, EDA_SR, EEG_SR, GAZE_SR,
                    ECG_CHANNEL, EDA_CHANNEL, EEG_ALL_CH,
                    WINDOW_SEC)


class CLAREDataLoader:
    def __init__(self, data_root: str):
        self.data_root = data_root
        self.participants = self._discover_participants()

    def _discover_participants(self) -> List[str]:
        ecg_dir = os.path.join(self.data_root, 'ECG')
        pids = sorted([
            d for d in os.listdir(ecg_dir)
            if os.path.isdir(os.path.join(ecg_dir, d))
        ])
        print(f"Found {len(pids)} participants: {pids}")
        return pids

    def load_participant_session(self, pid: str, session_idx: int) -> Dict:
        """
        Load one participant x session.  session_idx in {0,1,2,3}.
        Returns dict ready for feature extraction.
        """
        s = session_idx

        # --- ECG ---  (only load Timestamp + the one lead we need)
        ecg_path = os.path.join(self.data_root, 'ECG', pid,
                                 f'ecg_data_experiment_{s}.csv')
        ecg_df  = self._read_csv(ecg_path, usecols=['Timestamp', ECG_CHANNEL])
        ecg_ts  = ecg_df['Timestamp'].values.astype(float)
        ecg_sig = self._clean(ecg_df[ECG_CHANNEL].values.astype(float), ecg_ts)

        # --- EDA ---  (only load Timestamp + conductance column)
        eda_path = os.path.join(self.data_root, 'EDA', pid,
                                 f'eda_data_experiment_{s}.csv')
        eda_df  = self._read_csv(eda_path, usecols=['Timestamp', EDA_CHANNEL])
        eda_ts  = eda_df['Timestamp'].values.astype(float)
        eda_sig = self._clean(eda_df[EDA_CHANNEL].values.astype(float), eda_ts)

        # --- EEG ---  (actual filename: eeg_data_exp_{s}.csv)
        eeg_path = os.path.join(self.data_root, 'EEG', pid,
                                 f'eeg_data_exp_{s}.csv')
        eeg_df  = self._read_csv(eeg_path)
        eeg_ts  = eeg_df['Timestamp'].values.astype(float)
        ch_cols = [c for c in EEG_ALL_CH if c in eeg_df.columns]
        eeg_arr = eeg_df[ch_cols].values.astype(float)
        for c in range(eeg_arr.shape[1]):
            eeg_arr[:, c] = self._clean(eeg_arr[:, c], eeg_ts)

        # --- Gaze ---
        gaze_path = os.path.join(self.data_root, 'Gaze', pid,
                                  f'gaze_data_experiment_{s}.csv')
        # Only read the columns we actually use — gaze CSV has 33 cols at 50 Hz
        # and loading all of them is what causes the hang.
        GAZE_NEEDED = [
            'Timestamp', 'ET_PupilLeft', 'ET_PupilRight',
            'Gaze X', 'Gaze Y', 'Blink detected (binary)', 'Gaze Velocity',
            'Fixation Index', 'Fixation Duration', 'Fixation Dispersion',
            'Saccade Index', 'Saccade Amplitude', 'Saccade Peak Velocity',
            'Saccade Duration',
        ]
        gaze_df = self._read_csv(gaze_path, usecols=GAZE_NEEDED)

        # --- Labels ---
        label_path = os.path.join(self.data_root, 'Labels', f'{pid}.csv')
        labels_all = pd.read_csv(label_path)
        col = f'level_{s}'
        labels = labels_all[col].dropna().values.astype(float)
        n_windows = len(labels)

        # Reference start time (all modalities share the same timeline)
        t0 = ecg_ts[0]

        return {
            'participant': pid,
            'session':     s,
            'ecg':         ecg_sig,
            'ecg_ts':      ecg_ts,
            'eda':         eda_sig,
            'eda_ts':      eda_ts,
            'eeg':         eeg_arr,
            'eeg_ts':      eeg_ts,
            'eeg_ch':      ch_cols,
            'gaze':        gaze_df,
            'labels':      labels,
            'n_windows':   n_windows,
            't0':          t0,
        }

    def load_all(self, sessions: List[int] = None) -> List[Dict]:
        if sessions is None:
            sessions = [0, 1, 2, 3]
        records = []
        for pid in self.participants:
            for s in sessions:
                try:
                    rec = self.load_participant_session(pid, s)
                    records.append(rec)
                    print(f"  Loaded {pid} session {s}: {rec['n_windows']} windows")
                except Exception as e:
                    print(f"  WARN {pid} session {s}: {e}")
        return records

    @staticmethod
    def _read_csv(path: str, usecols=None) -> pd.DataFrame:
        """
        Read a CSV trying UTF-8 first, then Latin-1.
        Shimmer sensors sometimes write Latin-1/Windows-1252 encoded files.
        Only loads usecols if specified (much faster for wide signal files).
        """
        kwargs = dict(on_bad_lines='skip')
        if usecols is not None:
            # Peek at header to confirm columns exist before specifying usecols
            try:
                header = pd.read_csv(path, nrows=0, encoding='utf-8',
                                     on_bad_lines='skip').columns.tolist()
            except UnicodeDecodeError:
                header = pd.read_csv(path, nrows=0, encoding='latin-1',
                                     on_bad_lines='skip').columns.tolist()
            actual_cols = [c for c in usecols if c in header]
            kwargs['usecols'] = actual_cols

        for enc in ('utf-8', 'latin-1', 'windows-1252'):
            try:
                df = pd.read_csv(path, encoding=enc, **kwargs)
                df = df.apply(pd.to_numeric, errors='coerce')
                return df
            except UnicodeDecodeError:
                continue
        raise ValueError(f"Could not decode {path} with any known encoding")

    @staticmethod
    def _clean(sig: np.ndarray, ts: np.ndarray) -> np.ndarray:
        """Linear-interpolate NaNs; clip negatives for EDA-like signals."""
        nans = np.isnan(sig)
        if nans.all():
            return np.zeros_like(sig)
        if nans.any():
            ok = ~nans
            sig = sig.copy()
            sig[nans] = np.interp(ts[nans], ts[ok], sig[ok])
        return sig


# -------------------------------------------------------------------
# Synthetic data generator — updated to match real structure
# -------------------------------------------------------------------
def generate_synthetic_data(
    n_participants: int = 5,
    n_sessions:     int = 4,
    n_windows:      int = 54,
    seed:           int = 42,
) -> List[Dict]:
    from scipy.ndimage import uniform_filter1d

    rng = np.random.default_rng(seed)
    records = []

    for pid in range(n_participants):
        for sid in range(n_sessions):
            raw_cl = rng.uniform(1, 9, n_windows)
            cl_labels = np.clip(uniform_filter1d(raw_cl, size=5), 1, 9)
            cl_norm   = (cl_labels - 1) / 8.0

            n_eeg_ch = 4   # Muse: TP9, AF7, AF8, TP10

            ecg_wins, eda_wins, eeg_wins = [], [], []
            gaze_rows = []

            for w, cl in enumerate(cl_norm):
                # ECG
                n_ecg = ECG_SR * WINDOW_SEC
                base_rr = 800 - 200 * cl
                ecg_wins.append(_syn_ecg(rng, n_ecg, ECG_SR, base_rr))

                # EDA
                n_eda = EDA_SR * WINDOW_SEC
                scl = 1.0 + 4.0 * cl
                eda_wins.append(np.clip(scl + 0.5 * rng.standard_normal(n_eda), 0, None))

                # EEG (4-ch Muse)
                n_eeg = EEG_SR * WINDOW_SEC
                eeg_wins.append(_syn_eeg(rng, n_eeg, EEG_SR, cl, n_eeg_ch))

                # Gaze
                t_start = w * WINDOW_SEC
                n_gaze  = GAZE_SR * WINDOW_SEC
                pupil_base = 3.0 + 1.5 * cl
                fix_dur_base = 200 + 150 * cl   # ms
                sac_amp_base = 5.0 - 3.0 * cl   # degrees
                blink_rate   = max(0, 0.3 - 0.2 * cl)  # blinks per second

                for i in range(n_gaze):
                    t = t_start + i / GAZE_SR
                    is_blink = (rng.random() < blink_rate / GAZE_SR)
                    pl = (np.nan if is_blink else pupil_base + 0.2 * rng.standard_normal())
                    pr = (np.nan if is_blink else pupil_base + 0.2 * rng.standard_normal())
                    gx = 960 + 200 * rng.standard_normal()
                    gy = 540 + 150 * rng.standard_normal()
                    vel = rng.uniform(0, 50)
                    is_fix = vel < 30
                    gaze_rows.append({
                        'Timestamp':               t,
                        'ET_PupilLeft':            pl,
                        'ET_PupilRight':           pr,
                        'Gaze X':                  gx,
                        'Gaze Y':                  gy,
                        'Blink detected (binary)': float(is_blink),
                        'Gaze Velocity':           vel,
                        'Fixation Duration':       (fix_dur_base + 50 * rng.standard_normal() if is_fix else np.nan),
                        'Fixation Dispersion':     (rng.uniform(0, 20) if is_fix else np.nan),
                        'Fixation Index':          (float(w * 5 + i // 10) if is_fix else np.nan),
                        'Saccade Amplitude':       (np.nan if is_fix else sac_amp_base + rng.standard_normal()),
                        'Saccade Peak Velocity':   (np.nan if is_fix else rng.uniform(50, 400)),
                        'Saccade Duration':        (np.nan if is_fix else rng.uniform(20, 80)),
                        'Saccade Index':           (np.nan if is_fix else float(w * 3 + i // 15)),
                    })

            ecg_arr = np.concatenate(ecg_wins)
            eda_arr = np.concatenate(eda_wins)
            eeg_arr = np.vstack(eeg_wins)
            gaze_df = pd.DataFrame(gaze_rows)

            ts_ecg = np.arange(len(ecg_arr)) / ECG_SR
            ts_eda = np.arange(len(eda_arr)) / EDA_SR
            ts_eeg = np.arange(eeg_arr.shape[0]) / EEG_SR

            records.append({
                'participant': f'P{pid+1:02d}',
                'session':     sid,
                'ecg':         ecg_arr,
                'ecg_ts':      ts_ecg,
                'eda':         eda_arr,
                'eda_ts':      ts_eda,
                'eeg':         eeg_arr,
                'eeg_ts':      ts_eeg,
                'eeg_ch':      ['TP9', 'AF7', 'AF8', 'TP10'],
                'gaze':        gaze_df,
                'labels':      cl_labels,
                'n_windows':   n_windows,
                't0':          0.0,
            })
    return records


def _syn_ecg(rng, n, sr, base_rr_ms):
    sig = rng.standard_normal(n) * 0.05
    rr  = int(base_rr_ms / 1000.0 * sr)
    t   = rr // 2
    while t < n:
        w = int(0.02 * sr)
        for k in range(-w, w + 1):
            idx = t + k
            if 0 <= idx < n:
                sig[idx] += np.exp(-0.5 * (k / (0.008 * sr)) ** 2)
        t += rr + int(rng.standard_normal() * 0.02 * sr)
    return sig


def _syn_eeg(rng, n, sr, cl, n_ch):
    t   = np.arange(n) / sr
    out = np.zeros((n, n_ch))
    for c in range(n_ch):
        theta_amp = 1.0 + 2.0 * cl
        alpha_amp = 2.0 - 1.5 * cl
        beta_amp  = 0.5 + 0.5 * cl
        out[:, c] = (
            theta_amp * np.sin(2*np.pi*rng.uniform(4, 8)*t  + rng.uniform(0, 6.28))
          + alpha_amp * np.sin(2*np.pi*rng.uniform(8, 13)*t + rng.uniform(0, 6.28))
          + beta_amp  * np.sin(2*np.pi*rng.uniform(13,30)*t + rng.uniform(0, 6.28))
          + rng.standard_normal(n) * 0.3
        )
    return out