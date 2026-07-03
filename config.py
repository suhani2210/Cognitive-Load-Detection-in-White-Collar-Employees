"""
config.py — updated for actual CLARE dataset structure + XGBoost pipeline
"""
from typing import Dict, List, Tuple

# -------------------------------------------------------------------
# Sampling rates (from CLARE paper)
# -------------------------------------------------------------------
ECG_SR  = 512
EDA_SR  = 128
EEG_SR  = 256   # Muse headband
GAZE_SR = 50

# -------------------------------------------------------------------
# Windowing
# -------------------------------------------------------------------
WINDOW_SEC         = 10    # label step: one label every 10 seconds
FEATURE_WINDOW_SEC = 60    # sliding window size; stride = WINDOW_SEC
                           # window k: [k*10, k*10+60) seconds
                           # consecutive windows overlap by 50 seconds
N_SESSIONS         = 4     # experiment_0 ... experiment_3
LABELS_PER_SESSION = 54    # 9 min / 10 s

# -------------------------------------------------------------------
# EEG — Muse headband (4 channels only)
# TP9=temporal-left, AF7=frontal-left, AF8=frontal-right, TP10=temporal-right
# -------------------------------------------------------------------
EEG_BANDS: Dict[str, Tuple[float, float]] = {
    'delta': (1.0,  4.0),
    'theta': (4.0,  8.0),
    'alpha': (8.0,  13.0),
    'beta':  (13.0, 30.0),
    'gamma': (30.0, 45.0),
}
EEG_ALL_CH:       List[str] = ['TP9', 'AF7', 'AF8', 'TP10']
FRONTAL_LEFT_CH:  List[str] = ['AF7']
FRONTAL_RIGHT_CH: List[str] = ['AF8']
TEMPORAL_CH:      List[str] = ['TP9', 'TP10']

# -------------------------------------------------------------------
# ECG / HRV
# -------------------------------------------------------------------
ECG_CHANNEL    = 'ECG LL-RA CAL'
ECG_MIN_RR_MS  = 300
ECG_MAX_RR_MS  = 1500
HRV_LF_BAND    = (0.04, 0.15)
HRV_HF_BAND    = (0.15, 0.40)

# -------------------------------------------------------------------
# EDA
# -------------------------------------------------------------------
EDA_CHANNEL      = 'GSR Conductance CAL'   # µS
EDA_LOWPASS_HZ   = 5.0
EDA_SCR_MIN_AMP  = 0.01                    # µS

# -------------------------------------------------------------------
# Gaze column names
# -------------------------------------------------------------------
GAZE_COL_TIMESTAMP     = 'Timestamp'
GAZE_COL_PUPIL_LEFT    = 'ET_PupilLeft'
GAZE_COL_PUPIL_RIGHT   = 'ET_PupilRight'
GAZE_COL_GAZE_X        = 'Gaze X'
GAZE_COL_GAZE_Y        = 'Gaze Y'
GAZE_COL_BLINK         = 'Blink detected (binary)'
GAZE_COL_GAZE_VEL      = 'Gaze Velocity'
GAZE_COL_FIX_INDEX     = 'Fixation Index'
GAZE_COL_FIX_DUR       = 'Fixation Duration'
GAZE_COL_FIX_DISP      = 'Fixation Dispersion'
GAZE_COL_SAC_INDEX     = 'Saccade Index'
GAZE_COL_SAC_AMP       = 'Saccade Amplitude'
GAZE_COL_SAC_PEAK_VEL  = 'Saccade Peak Velocity'
GAZE_COL_SAC_DUR       = 'Saccade Duration'

# -------------------------------------------------------------------
# Stage 1 model  (XGBoost ensemble + Ridge voter)
# -------------------------------------------------------------------
STAGE1_MODEL      = 'ensemble'   # 'ensemble' | 'xgboost' | 'ridge'
STAGE1_N_EST      = 300
STAGE1_MAX_DEPTH  = 3            # shallow: critical for LOSO small-N
STAGE1_LR         = 0.05
STAGE1_SUBSAMPLE  = 0.75
STAGE1_COLSAMPLE  = 0.70
STAGE1_MIN_CHILD  = 5            # prevent tiny leaf splits
STAGE1_REG_LAMBDA = 2.0
STAGE1_REG_ALPHA  = 0.1
STAGE1_RIDGE_ALPHA = 1.0

# -------------------------------------------------------------------
# Stage 2 model  (XGBoost + isotonic calibration)
# -------------------------------------------------------------------
STAGE2_MODEL      = 'xgboost'   # 'xgboost' | 'lgbm' | 'ridge'
STAGE2_N_EST      = 300
STAGE2_MAX_DEPTH  = 3
STAGE2_LR         = 0.05
STAGE2_SUBSAMPLE  = 0.75
STAGE2_COLSAMPLE  = 0.70
STAGE2_MIN_CHILD  = 5
STAGE2_REG_LAMBDA = 2.0
STAGE2_REG_ALPHA  = 0.1
STAGE2_CALIBRATE  = True        # isotonic regression calibration on OOF preds

# -------------------------------------------------------------------
# Cross-validation
# -------------------------------------------------------------------
CV_STRATEGY = 'loso'            # Leave-One-Subject-Out
CV_K        = 10                # fallback k-fold if no groups

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
DATA_ROOT   = './data/CLARE'
RESULTS_DIR = './results'

# -------------------------------------------------------------------
# EEG artifact band exclusion
# -------------------------------------------------------------------
# Delta (1-4 Hz):  dominated by slow eye movements (EOG) in frontal
#                  Muse electrodes.
# Gamma (30-45 Hz): dominated by facial muscle EMG in all channels.
# Set True to exclude both from the feature set.
EEG_SKIP_ARTIFACT_BANDS = True   # RECOMMENDED for Muse headband data

# -------------------------------------------------------------------
# Per-participant feature normalisation
# -------------------------------------------------------------------
# Z-scores each physiological feature column within each participant.
# This is the most important fix for LOSO on physiological data.
#
# Raw r=0.6-0.7 from the diagnostic is mostly between-participant
# baseline differences.  Feature normalisation removes these baselines
# so the model learns within-participant CL dynamics instead.
NORMALISE_FEATURES_PER_SUBJECT = True

# Re-enable label normalisation (label std median=1.49, only 1 flat
# responder, so normalisation helps balance high/low variance participants)
STAGE1_NORMALISE_LABELS = True