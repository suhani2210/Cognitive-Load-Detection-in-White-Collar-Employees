"""
models/classifier.py
====================
Five-level cognitive load classification.

Maps continuous CL scores (either self-reports or CL_gaze) to five
discrete levels using adaptive thresholds derived from the data
distribution (quintile or k-means).

Level labels (1-5 → Very Low … Very High):
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (classification_report, confusion_matrix,
                              balanced_accuracy_score)

CL_LEVEL_NAMES = {
    1: 'Very Low',
    2: 'Low',
    3: 'Moderate',
    4: 'High',
    5: 'Very High',
}


class CognitiveLoadClassifier:
    """
    Converts continuous CL scores to 5-level categorical labels.

    Two threshold strategies:
    - 'quintile'  : independent 20th/40th/60th/80th percentiles for
                    true and predicted separately (avoids scale mismatch).
    - 'shared'    : percentiles from true labels applied to both.
    """

    def __init__(self, strategy: str = 'quintile'):
        self.strategy  = strategy
        self._true_thr = None   # thresholds for true labels
        self._pred_thr = None   # thresholds for predicted scores

    def fit(self, y_true: np.ndarray, y_pred: np.ndarray):
        """Compute thresholds from training data."""
        if self.strategy == 'quintile':
            self._true_thr = np.percentile(y_true, [20, 40, 60, 80])
            self._pred_thr = np.percentile(y_pred, [20, 40, 60, 80])
        else:  # shared thresholds
            thr = np.percentile(y_true, [20, 40, 60, 80])
            self._true_thr = thr
            self._pred_thr = thr
        return self

    def _discretise(self, scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
        classes = np.ones(len(scores), dtype=int)
        for i, thr in enumerate(thresholds):
            classes[scores > thr] = i + 2
        return classes

    def predict(self, y_pred: np.ndarray) -> np.ndarray:
        return self._discretise(y_pred, self._pred_thr)

    def print_report(self, y_pred: np.ndarray,
                     y_true: np.ndarray) -> dict:
        """Compute and print classification metrics, return dict."""
        pred_cls = self._discretise(y_pred, self._pred_thr)
        true_cls = self._discretise(y_true, self._true_thr)

        names = [f"L{i}" for i in range(1, 6)]
        cm    = confusion_matrix(true_cls, pred_cls, labels=list(range(1, 6)))
        ba    = balanced_accuracy_score(true_cls, pred_cls)

        print("\n  === 5-Level CL Classification ===")
        print(f"  Balanced Accuracy: {ba:.3f}")
        print(classification_report(true_cls, pred_cls,
                                    labels=list(range(1, 6)),
                                    target_names=names,
                                    zero_division=0))
        return {
            'confusion_matrix': cm,
            'pred_classes':     pred_cls,
            'true_classes':     true_cls,
            'balanced_accuracy': ba,
        }
