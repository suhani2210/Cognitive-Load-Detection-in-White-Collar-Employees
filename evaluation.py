"""
evaluation.py
=============
Visualisation and evaluation utilities for the two-stage pipeline.

Plots:
  1. Stage 1: Scatter of CL_physio vs self-reported labels (per subject)
  2. Stage 2: Scatter of CL_gaze vs CL_physio (ground truth comparison)
  3. Feature importance bar plots for both stages
  4. Time-series overlay: self-reports vs Stage 1 vs Stage 2 predictions
  5. Correlation heatmap: top gaze features vs physiological features
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # Non-interactive backend for server / headless use
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.stats import pearsonr
from typing import Dict, List, Optional
import os


# -------------------------------------------------------------------
# Colour palette consistent with academic figures
# -------------------------------------------------------------------
PALETTE = {
    'self_report': '#444444',
    'stage1':      '#2196F3',   # Blue
    'stage2':      '#4CAF50',   # Green
    'error':       '#F44336',
}


def plot_predictions_vs_labels(
    y_true:   np.ndarray,
    y_pred:   np.ndarray,
    title:    str,
    xlabel:   str = 'True CL Score',
    ylabel:   str = 'Predicted CL Score',
    color:    str = '#2196F3',
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Scatter plot with regression line and metrics annotation."""
    fig, ax = plt.subplots(figsize=(6, 5))

    valid = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[valid], y_pred[valid]

    ax.scatter(yt, yp, alpha=0.3, s=15, color=color, label='Window')
    # Regression line
    m, b   = np.polyfit(yt, yp, 1)
    x_line = np.linspace(yt.min(), yt.max(), 200)
    ax.plot(x_line, m * x_line + b, color=color, linewidth=2, label='Fit')
    # Diagonal (perfect)
    lim = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
    ax.plot(lim, lim, 'k--', linewidth=1, alpha=0.5, label='Perfect')

    r, p = pearsonr(yt, yp)
    ax.set_title(f'{title}\nr={r:.3f}, p={p:.4f}', fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_feature_importances(
    importances_df: pd.DataFrame,
    title:          str,
    coef_col:       str   = 'coefficient',
    top_k:          int   = 20,
    save_path:      Optional[str] = None,
) -> plt.Figure:
    """
    Horizontal bar plot of signed coefficients.
    Positive bars are blue (feature rises with CL),
    Negative bars are red (feature falls with CL).
    """
    df = importances_df.head(top_k).copy()
    colors = [PALETTE['stage1'] if v >= 0 else PALETTE['error']
              for v in df[coef_col]]

    fig, ax = plt.subplots(figsize=(8, max(4, top_k * 0.35)))
    bars = ax.barh(range(len(df)), df[coef_col].values, color=colors)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df['feature'].values, fontsize=8)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Coefficient (standardised input scale)')
    ax.set_title(title, fontsize=11)
    ax.invert_yaxis()

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_time_series_comparison(
    y_self_report: np.ndarray,
    y_stage1:      np.ndarray,
    y_stage2:      np.ndarray,
    window_sec:    int   = 10,
    n_show:        int   = 100,
    save_path:     Optional[str] = None,
) -> plt.Figure:
    """
    Overlay time-series of self-reports, Stage 1, and Stage 2 predictions
    for the first n_show windows.
    """
    n = min(n_show, len(y_self_report))
    t = np.arange(n) * window_sec   # seconds

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.step(t, y_self_report[:n], color=PALETTE['self_report'],
            linewidth=1.5, label='Self-report', where='post')
    ax.plot(t, y_stage1[:n], color=PALETTE['stage1'],
            linewidth=1.5, label='CL_physio (Stage 1)', linestyle='-')
    ax.plot(t, y_stage2[:n], color=PALETTE['stage2'],
            linewidth=1.5, label='CL_gaze (Stage 2)', linestyle='--')

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Cognitive Load Score')
    ax.set_title('Cognitive Load Estimates Over Time', fontsize=12)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_summary_dashboard(
    y_labels:  np.ndarray,
    y_stage1:  np.ndarray,
    y_stage2:  np.ndarray,
    stage1_imp: pd.DataFrame,
    stage2_imp: pd.DataFrame,
    save_path:  Optional[str] = None,
) -> plt.Figure:
    """
    4-panel summary dashboard:
    Top-left:  Stage 1 scatter (physio vs self-reports)
    Top-right: Stage 2 scatter (gaze vs Stage 1)
    Bottom-left: Stage 1 top-10 features
    Bottom-right: Stage 2 top-10 features
    """
    fig = plt.figure(figsize=(14, 10))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.4)

    # Stage 1 scatter
    ax1 = fig.add_subplot(gs[0, 0])
    _scatter_on_ax(ax1, y_labels, y_stage1,
                   'Stage 1: Physio Formula vs Self-reports',
                   'Self-reported CL', 'CL_physio', PALETTE['stage1'])

    # Stage 2 scatter
    ax2 = fig.add_subplot(gs[0, 1])
    _scatter_on_ax(ax2, y_stage1, y_stage2,
                   'Stage 2: Gaze Formula vs Stage 1 (Ground Truth)',
                   'CL_physio (Stage 1)', 'CL_gaze (Stage 2)', PALETTE['stage2'])

    # Stage 1 feature importance
    ax3 = fig.add_subplot(gs[1, 0])
    _importance_on_ax(ax3, stage1_imp.head(10), 'coefficient',
                      'Stage 1: Top 10 Physiological Features')

    # Stage 2 feature importance (weights)
    ax4 = fig.add_subplot(gs[1, 1])
    _importance_on_ax(ax4, stage2_imp.head(10), 'weight',
                      'Stage 2: Top 10 Gaze Feature Weights')

    fig.suptitle('Two-Stage Cognitive Load Pipeline: Summary', fontsize=14, y=1.01)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


# -------------------------------------------------------------------
# Internal helpers
# -------------------------------------------------------------------

def _scatter_on_ax(ax, y_true, y_pred, title, xlabel, ylabel, color):
    valid = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[valid], y_pred[valid]
    ax.scatter(yt, yp, alpha=0.25, s=8, color=color)
    m, b = np.polyfit(yt, yp, 1)
    xs = np.linspace(yt.min(), yt.max(), 100)
    ax.plot(xs, m * xs + b, color=color, linewidth=2)
    lim = [min(yt.min(), yp.min()), max(yt.max(), yp.max())]
    ax.plot(lim, lim, 'k--', linewidth=0.8, alpha=0.5)
    r, p = pearsonr(yt, yp)
    ax.set_title(f'{title}\nr={r:.3f}', fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)


def _importance_on_ax(ax, df, val_col, title):
    colors = [PALETTE['stage1'] if v >= 0 else PALETTE['error']
              for v in df[val_col]]
    ax.barh(range(len(df)), df[val_col].values, color=colors)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df['feature'].values, fontsize=7)
    ax.axvline(0, color='black', linewidth=0.6)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('Coefficient', fontsize=8)


def print_metrics_table(
    stage1_metrics: Dict,
    stage2_metrics: Dict,
):
    print("\n" + "=" * 55)
    print(f"{'Metric':<20} {'Stage 1 (LOSO)':>15} {'Stage 2 (LOSO)':>15}")
    print("-" * 55)
    for key in ['pearson_r', 'r2', 'rmse', 'mae']:
        s1 = stage1_metrics.get(key, float('nan'))
        s2 = stage2_metrics.get(key, float('nan'))
        print(f"  {key:<18} {s1:>15.3f} {s2:>15.3f}")
    print("=" * 55)


def plot_confusion_matrix(
    cm:        np.ndarray,
    strategy:  str,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Heatmap of the 5x5 confusion matrix with class names on axes.
    Cells are normalised row-wise (recall per class) with raw counts annotated.
    """
    from models.classifier import CL_LEVEL_NAMES
    names = [f"L{i}\n{CL_LEVEL_NAMES[i]}" for i in range(1, 6)]

    # Row-normalise for colour (preserves raw counts as annotation)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm  = np.where(row_sums > 0, cm / row_sums, 0.0)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)

    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel('Predicted CL Level', fontsize=10)
    ax.set_ylabel('True CL Level (self-reports)', fontsize=10)
    ax.set_title(
        f'Confusion Matrix — 5-Level CL Classification\n'
        f'(thresholds: {strategy}, colour = row-normalised recall)',
        fontsize=10
    )

    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm[i, j]),
                    ha='center', va='center', fontsize=10,
                    color='white' if cm_norm[i, j] > 0.5 else 'black')

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Recall')
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_cl_level_distribution(
    pred_classes: np.ndarray,
    true_classes: np.ndarray,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Side-by-side bar chart of true vs predicted class counts.
    """
    from models.classifier import CL_LEVEL_NAMES
    levels = range(1, 6)
    names  = [CL_LEVEL_NAMES[i] for i in levels]
    true_counts = [int(np.sum(true_classes == i)) for i in levels]
    pred_counts = [int(np.sum(pred_classes == i)) for i in levels]

    x   = np.arange(5)
    w   = 0.35
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w/2, true_counts, w, label='True (self-reports)',
           color=PALETTE['self_report'], alpha=0.85)
    ax.bar(x + w/2, pred_counts, w, label='Predicted (CL_gaze)',
           color=PALETTE['stage2'],     alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i}\n{n}" for i, n in zip(levels, names)],
                       fontsize=9)
    ax.set_ylabel('Window count')
    ax.set_title('Cognitive Load Level Distribution: True vs Predicted', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig