# Methodology

This document details the design decisions, feature engineering, model architecture, and evaluation protocol behind the CLARE-CL pipeline. Every non-obvious choice is justified against the alternatives.

---

## 1. Problem Framing

The task is continuous regression: predict a cognitive-load (CL) score from sensor features, evaluated by Pearson correlation against ground truth. Correlation (rather than absolute error) is the primary metric because it is robust to between-person differences in how individuals use a 1–9 rating scale — one person's "7" may physiologically match another's "4".

Cognitive load is treated as a two-stage estimation problem:

- **Stage 1 (teacher):** learn CL from the full physiological sensor suite (EEG + ECG + EDA).
- **Stage 2 (student):** learn to reproduce the Stage 1 score using only eye-tracking features, so deployment needs no body-worn sensors.

This is **sensor-level knowledge distillation**: the student is supervised by the teacher's output, not by the noisy raw labels.

---

## 2. Feature Extraction

Features are computed over 60-second windows sliding forward in 10-second steps.

| Modality | Count | Representative features |
|----------|-------|-------------------------|
| EEG | 31 | Band powers (δ, θ, α, β, γ); θ/α ratio; frontal engagement index (β / (α+θ)); temporal-site engagement |
| ECG/HRV | 13 | Mean HR; RMSSD; LF power; HF power; LF/HF ratio (autonomic balance) |
| EDA | 14 | Tonic SCL; phasic SCR count and amplitude; rising slope; signal entropy |
| Gaze | 25 | Pupil mean/std/slope; fixation duration and count; saccade amplitude and peak velocity; blink rate; spatial gaze entropy |

### EEG artifact note
The data diagnostic revealed inverted band-power ordering (δ > θ and γ > α), which indicates motion/EOG contamination in delta and EMG contamination in gamma. The methodology flags these bands as unreliable; relying on θ, α, β is more robust. The engagement index (β / (α+θ)) at temporal sites was the single strongest raw physiological predictor (|r| ≈ 0.69).

---

## 3. Normalisation Strategy

### Per-participant feature z-scoring
Every feature column is z-scored **within each participant** (pooling all their sessions). Rationale: raw feature–label correlations look high (|r| ≈ 0.6–0.7) but are dominated by between-participant physiological baselines. Person A may have chronically higher heart rate *and* higher mean CL; a cross-participant model would learn baselines, not dynamics, and fail under LOSO because the test participant's baseline is unseen.

Z-scoring maps every feature to "standard deviations above this person's typical value", making features comparable across individuals and forcing the model to learn CL-driven **change**.

### Per-participant label z-scoring
Labels are also z-scored per participant. This is **required for consistency**: after feature z-scoring the feature space is participant-relative, so the target must be too. Otherwise Person A's chronic "6/9" and Person B's chronic "3/9" produce identical z-scored features but different labels, making the mapping unlearnable.

### A subtle consequence: raw r ≠ normalised r
Pearson r is invariant to a single global linear transform, but per-participant z-scoring applies a *different* transform to each participant, which is non-linear globally. Therefore `pearsonr(pred, normalised_labels)` differs from `pearsonr(pred, raw_labels)`. The comparable metric across both linear and non-linear pipelines is **normalised r**, since both z-score identically. A stronger Stage 1 produces predictions more firmly in normalised space (less residual between-person absolute-scale leakage), which can slightly *lower* raw-label r even as normalised r improves. This is a measurement property, not a model regression.

---

## 4. Feature Engineering

### Session position
A scalar in [0, 1] marking fractional progress through the session, appended to both stages. Later windows show elevated sympathetic arousal from fatigue independent of task difficulty; making this explicit lets the model correct for drift instead of attributing it to CL.

### Temporal context (physiological only)
For each window i, rolling mean, std, and delta (current minus oldest) over the previous K windows (K = 3, 5) for the top 20 features. This adds 20 × 3 × 2 = 120 features (physio total: 204).

Cognitive load has lag-1 autocorrelation ≈ 0.6 at 10-second windows; window-independent models discard this. Temporal context makes it learnable and is the single largest source of Stage 1 improvement.

**Deliberately excluded from gaze features.** When applied to gaze, temporal context inflated Stage 2's correlation with the Stage 1 target to r ≈ 0.92 by fitting within-session gaze autocorrelation rather than CL signal — when evaluated against independent self-reports, that inflated figure collapsed. Excluding it keeps Stage 2 honest.

---

## 5. Model Architecture: Stacking Ensemble

### Base learners and rationale

| Learner | Role |
|---------|------|
| **XGBoost** | Captures multiplicative interactions (EDA slope × frontal θ × HRV) that linear models cannot represent. |
| **LightGBM** | Leaf-wise growth gives finer splits on correlated physiological features; complements XGBoost's level-wise strategy. |
| **SVR (RBF)** | Smooth kernel estimator; strong where the mapping is locally non-linear but globally smooth. |
| **Ridge** | Linear calibration anchor; prevents the ensemble from over-extrapolating in sparse feature regions given heavy multicollinearity. |

### Why not a neural network?
With ~3,660 training windows across 18 participants, each LOSO fold has ~180 test windows. Deep nets overfit badly here; gradient-boosted trees are far more sample-efficient. This was confirmed empirically — Optuna drove tree depth down to 2.

### Meta-learner
A Ridge regressor trained on the **out-of-fold (OOF)** base-learner predictions. Ridge is the simplest meta-learner that avoids second-level overfitting.

---

## 6. Leakage-Free LOSO Stacking Protocol

1. **Outer LOSO (18 folds):** hold out participant P; train all four base learners on the other 17; predict on P.
2. **Assemble OOF matrix:** stack per-fold predictions into an (n_windows × 4) matrix — every row is a prediction made by models that never saw that window.
3. **Fit meta-learner** on the OOF matrix against z-scored labels.
4. **Refit base learners** on all training data for deployment inference.

This guarantees no test-participant data ever influences any component producing that participant's prediction.

### Stage 2 target choice
Stage 2 trains on Stage 1's **in-sample** predictions (Stage 1 fit on all training windows), matching the baseline pipeline and providing a cleaner target than noisier OOF Stage 1 predictions.

---

## 7. Hyperparameter Optimisation

Optuna with TPE sampling, 60 trials per model, objective = LOSO-CV Pearson r (no inner CV; the LOSO r is optimised directly).

**Best configurations converged to:** depth = 2, ~100–130 estimators, learning rate ≈ 0.01–0.02, strong L2 (λ up to ~4). The default depth = 4, 400-estimator setting overfit individual participants' idiosyncrasies. Shallow, strongly regularised trees generalise best at this sample size.

---

## 8. Five-Level Classification

The continuous output maps to five ordinal levels for actionable deployment:

| Level | Label | Interpretation | Action |
|-------|-------|----------------|--------|
| L1 | Very Low | Minimal engagement | None |
| L2 | Low | Comfortable, sustained | None |
| L3 | Moderate | Optimal flow state | Maintain conditions |
| L4 | High | Approaching capacity; error risk rises | Consider assistance |
| L5 | Very High | Overload; efficiency declines | Immediate intervention |

The **L3→L4 boundary** is the primary intervention threshold.

**Known limitation:** the current classifier applies static quantile thresholds to z-scored predictions, yielding low balanced accuracy with L3 rarely predicted. Participant-adaptive thresholds or ordinal regression (e.g. a cumulative-link model) are the correct fix and are the main open engineering task.

---

## 9. Evaluation Protocol

- **Leave-one-subject-out CV** for every headline metric.
- **Pearson r** primary (scale-robust to between-person rating differences); **Spearman ρ** reported alongside.
- **Per-participant r** reported to expose heterogeneity that a pooled metric hides.
- **Excluded participants:** one with corrupted files across sessions; one "flat responder" (label std < 0.8) excluded from training since z-scoring amplifies noise for near-constant labels.
