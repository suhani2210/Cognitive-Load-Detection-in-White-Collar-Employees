# CLARE-CL: Cognitive Load Estimation via Two-Stage Sensor Knowledge Distillation

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/scikit--learn-1.4-orange.svg" alt="sklearn">
  <img src="https://img.shields.io/badge/XGBoost-2.0-red.svg" alt="XGBoost">
  <img src="https://img.shields.io/badge/LightGBM-4.3-brightgreen.svg" alt="LightGBM">
  <img src="https://img.shields.io/badge/validation-LOSO--CV-purple.svg" alt="LOSO">
</p>

> A two-stage machine learning pipeline that estimates human cognitive load from physiological and eye-tracking signals, then distills that knowledge into a **gaze-only** model that needs no body-worn sensors at deployment.

---

## TL;DR

Wearable sensors (EEG, ECG, skin conductance) predict cognitive load well but are impractical in real workplaces. This project trains a physiological "teacher" model, then distills its knowledge into a lightweight **eye-tracking-only "student"** model. At deployment, only a webcam-grade gaze stream is required.

| Stage | Model | Input | Target | LOSO-CV Pearson r |
|-------|-------|-------|--------|-------------------|
| **1 — Physiological** | XGBoost + LightGBM + SVR + Ridge stack | 204 physio features | Self-reported CL | **0.375** (vs 0.266 linear baseline, **+41%**) |
| **2 — Gaze-only** | XGBoost + LightGBM + SVR + Ridge stack | 34 gaze features | Stage 1 output | **0.378** (vs 0.349 linear baseline, **+8%**) |

All results reported under **leave-one-subject-out cross-validation**, the strictest generalisation protocol for physiological ML: every participant is held out entirely for testing.

---

## Why This Matters

Cognitive overload causes errors in high-stakes environments: air traffic control, surgery, heavy-vehicle operation, and command-and-control settings. A system that flags overload in real time could trigger task rebalancing or assistance before performance degrades.

The core problem: the sensors that measure cognitive load accurately (EEG caps, ECG chest straps, skin-conductance electrodes) are impractical for daily workplace use. This project solves that with **sensor-level knowledge distillation** — training on the full sensor suite once, then deploying with only an eye tracker.

---

## Key Technical Contributions

1. **Two-stage knowledge distillation across sensor modalities.** Stage 2 is supervised by Stage 1's physiologically grounded output rather than noisy raw self-reports. This transfer of supervision yields a **117% improvement** over a gaze model trained directly on self-reports (r = 0.349 vs 0.161).

2. **Non-linear stacking ensemble.** Four complementary base learners (gradient-boosted trees for feature interactions, RBF-SVR for smooth non-linearities, Ridge for calibration) combined via a Ridge meta-learner trained on out-of-fold predictions to prevent leakage.

3. **Leakage-free LOSO stacking protocol.** The meta-learner never sees base-learner predictions on windows used to train those base learners. Full 18-fold outer loop with per-fold base-learner refitting.

4. **Temporal context feature engineering.** Rolling-window statistics (mean, std, delta over K=3,5 prior windows) exploit the ~0.6 lag-1 autocorrelation of cognitive load that window-independent models discard. Applied to physiological features only — deliberately excluded from gaze features to prevent autocorrelation-driven metric inflation (documented in `docs/METHODOLOGY.md`).

5. **Bayesian hyperparameter optimisation.** Optuna TPE search (60 trials/model) with the LOSO-CV Pearson r as the direct objective. Converged to shallow trees (depth=2) with strong L2 regularisation, confirming that deep trees overfit at this sample size.

---

## Repository Structure

```
clare-cl/
├── README.md
├── LICENSE
├── requirements.txt
├── setup.py
├── .gitignore
├── config.py                     # Central configuration
├── data_loader.py                # CLARE dataset loader (multi-encoding, robust)
├── pipeline.py                   # Two-stage orchestrator
├── run_nonlinear_pipeline.py     # Main entry point (non-linear ensemble)
├── tune_hyperparams.py           # Optuna hyperparameter search
├── diagnostic.py                 # Data-quality diagnostics
│
├── features/
│   ├── eeg.py                    # EEG band-power + engagement indices
│   ├── ecg.py                    # HRV features (RMSSD, LF/HF)
│   ├── eda.py                    # Skin conductance (tonic/phasic)
│   ├── gaze.py                   # Pupil, fixation, saccade, entropy
│   └── feature_engineering.py    # Temporal context, session position
│
├── models/
│   ├── stage1.py                 # Physiological model (Ridge baseline)
│   ├── stage2.py                 # Gaze model (Ridge baseline)
│   ├── nonlinear_stage1.py       # Physiological stacking ensemble
│   ├── nonlinear_stage2.py       # Gaze stacking ensemble
│   └── classifier.py             # 5-level ordinal classification
│
├── evaluation.py                 # Metrics + plotting
│
├── docs/
│   ├── METHODOLOGY.md            # Detailed methodology & design decisions
│   ├── RESULTS.md                # Full results with per-participant breakdown
│   └── figures/                  # Generated plots
│
└── notebooks/
    └── 01_walkthrough.ipynb      # End-to-end demonstration
```

---

## Installation

```bash
git clone https://github.com/<your-username>/clare-cl.git
cd clare-cl
pip install -r requirements.txt
```

Requires Python 3.11+. Core dependencies: `scikit-learn`, `xgboost`, `lightgbm`, `optuna`, `numpy`, `pandas`, `scipy`, `matplotlib`.

---

## Usage

### Run the full non-linear pipeline

```bash
python run_nonlinear_pipeline.py --data_root /path/to/CLARE
```

### Tune hyperparameters

```bash
python tune_hyperparams.py --model xgb --n_trials 60 --data_root /path/to/CLARE
python tune_hyperparams.py --model lgb --n_trials 60 --data_root /path/to/CLARE
```

### Data quality diagnostics

```bash
python diagnostic.py --data_root /path/to/CLARE
```

---

## Dataset

The [CLARE dataset](https://doi.org/10.1109/ACII.2024) (Bhatti et al., 2024) contains synchronised EEG, ECG, skin conductance, and eye-tracking recordings from participants completing the Multi-Attribute Task Battery II (MATB-II). Participants self-rated cognitive load every 10 seconds on a 1–9 scale.

- 20 participants, up to 4 sessions each, ~3,876 labelled 60-second windows
- 4 sensor modalities: EEG (31 features), ECG/HRV (13), EDA (14), Gaze (25)

> The dataset is not redistributed here. See the original source for access.

---

## Methodology Highlights

### Per-participant normalisation
Both features and labels are z-scored within each participant. This removes between-person physiological baselines (one person's resting heart rate differs from another's) so the model learns **within-person cognitive-load dynamics** rather than individual baselines — essential for LOSO generalisation.

### Leave-one-subject-out cross-validation
Every reported metric holds out one entire participant for testing and trains on the rest. This is the only protocol that reflects real deployment, where the system encounters people it has never seen.

### Five-level actionable classification
Continuous output maps to five ordinal levels (L1 Very Low → L5 Very High) with the **L3→L4 boundary** as the primary intervention threshold: L3 is optimal flow-state engagement, L4 signals approaching working-memory capacity where error rates climb.

Full details in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

---

## Results

See [`docs/RESULTS.md`](docs/RESULTS.md) for the complete breakdown including per-participant correlations, base-learner contributions, and ablation studies.

**Headline:** the non-linear ensemble improved physiological cognitive-load estimation by **41%** over the linear baseline (r: 0.266 → 0.375) under strict LOSO cross-validation, raising the number of participants with strong individual fit (r > 0.5) from 0/18 to 6/18.

---

## Citing

If you use this code, please cite the CLARE dataset:

```bibtex
@inproceedings{bhatti2024clare,
  title     = {CLARE: Cognitive Load Assessment in Realtime},
  author    = {Bhatti, Anubhav and others},
  booktitle = {Affective Computing and Intelligent Interaction},
  year      = {2024}
}
```

---

## License

MIT — see [LICENSE](LICENSE).

---

## Author

Built as an applied machine-learning research project exploring physiological signal processing, ensemble learning, and knowledge distillation across sensor modalities.
