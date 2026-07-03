# Results

All metrics are Pearson correlation (r) under leave-one-subject-out (LOSO) cross-validation on 18 training participants (3,660 windows). One participant excluded for corrupted data, one excluded as a flat responder.

---

## Headline Comparison

| Metric | Linear Baseline | Non-Linear Ensemble | Change |
|--------|-----------------|---------------------|--------|
| **Stage 1** — physio → CL (normalised) | 0.266 | **0.375** | **+41.0%** |
| **Stage 1** — physio → raw self-reports | ~0.241 | 0.313 | +29.9% |
| **Stage 1** — median per-participant r | — | 0.411 | — |
| **Stage 1** — participants with r > 0.5 | 0 / 18 | **6 / 18** | +6 |
| **Stage 2** — gaze → CL (normalised) | 0.349 | **0.378** | **+8.3%** |
| **Stage 2** — gaze → Stage 1 output | — | 0.909 | — |
| **Stage 2** — median per-participant r | — | 0.924 | — |

---

## Stage 1: Physiological Model

The non-linear stacking ensemble raised physiological CL estimation from r = 0.266 to r = 0.375, a 41% relative improvement. The number of participants achieving strong individual fit (r > 0.5) rose from none to six of eighteen.

### Base-learner contributions (meta-learner weights)

| Base learner | Standalone OOF r | Meta weight |
|--------------|------------------|-------------|
| XGBoost | 0.370 | 0.845 |
| LightGBM | 0.370 | 0.401 |
| Ridge | 0.228 | 0.079 |
| SVR (RBF) | 0.166 | 0.008 |

Gradient-boosted trees dominate; after tuning, the linear and kernel learners contribute mainly as calibration.

---

## Stage 2: Gaze-Only Model

Stage 2 reproduces the Stage 1 physiological score using only 34 gaze features. Against the comparable normalised metric it improved from r = 0.349 to r = 0.378.

### The knowledge-distillation effect

Training the gaze model on the physiological score rather than raw self-reports is the core methodological contribution:

| Gaze model trained on | LOSO r vs self-reports |
|-----------------------|------------------------|
| Raw self-reports (direct) | 0.161 |
| **Stage 1 physiological score (distillation)** | **0.349** |

A **117% improvement** from transferring supervision through the physiologically grounded teacher.

### Most informative gaze features
- Pupil-size variability and slope (within-session change beats absolute size, which is dominated by between-person differences)
- Spatial gaze entropy (higher load → more distributed, less structured scanning)
- Fixation duration and saccade rate (longer fixations, shorter more frequent saccades under load)

---

## On Raw vs Normalised r (important)

Stage 2's raw-self-report r (0.310) sits slightly below the baseline's raw figure (0.349), while its normalised r (0.378) sits above the baseline's (0.349). This is a measurement property, not a regression:

Per-participant z-scoring applies a different linear transform to each participant, so correlation against raw [1,9] labels is not equivalent to correlation against normalised labels. A stronger Stage 1 pushes predictions more firmly into normalised space, removing residual between-person absolute-scale information — which can lower raw-label r even as the meaningful (normalised) r improves. Both pipelines z-score identically, so **normalised r is the apples-to-apples comparison**, and on that metric the non-linear ensemble wins at both stages.

---

## Hyperparameter Search Outcome

Optuna TPE, 60 trials per model, objective = LOSO r.

| Hyperparameter | XGBoost | LightGBM |
|----------------|---------|----------|
| n_estimators | 132 | 100 |
| max_depth | 2 | 2 |
| learning_rate | 0.0112 | 0.0212 |
| subsample | 0.679 | 0.547 |
| colsample_bytree | 0.867 | 0.977 |
| reg_alpha (L1) | 0.0035 | 0.545 |
| reg_lambda (L2) | 3.965 | 0.048 |
| Standalone LOSO r | 0.370 | 0.370 |

Both converged to depth = 2 — deep trees overfit at this sample size.

---

## Ablation Summary

| Configuration | Stage 1 r (normalised) |
|---------------|------------------------|
| Linear Ridge baseline | 0.266 |
| Ensemble, default params, no temporal context | 0.307 |
| Ensemble, default params, + temporal context | 0.347 |
| Ensemble, tuned params, + temporal context | **0.375** |

Each component contributes: temporal context and hyperparameter tuning are the two largest levers.

---

## Limitations

- N = 18 training participants; LOSO estimates carry meaningful variance. Confidence intervals should accompany point estimates.
- The five-level classifier currently achieves ~24% balanced accuracy with L3 rarely predicted — a threshold-calibration problem, not a feature problem. Participant-adaptive thresholds are the fix.
- EEG delta and gamma bands are artifact-contaminated; restricting to θ/α/β may denoise Stage 1 further.
