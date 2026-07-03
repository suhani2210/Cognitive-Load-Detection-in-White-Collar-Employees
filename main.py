"""
main.py — entry point for Two-Stage CL Pipeline

Synthetic test:
    python main.py --mode synthetic

Real CLARE dataset:
    python main.py --mode real --data_root /path/to/data/CLARE

LASSO for sparser formulas:
    python main.py --mode real --data_root ./data/CLARE --stage1_model lasso --stage2_model lasso
"""

import argparse, os, numpy as np
from config import RESULTS_DIR
from pipeline import TwoStageCLPipeline
from evaluation import (plot_predictions_vs_labels, plot_feature_importances,
                         plot_time_series_comparison, plot_summary_dashboard,
                         print_metrics_table, plot_confusion_matrix,
                         plot_cl_level_distribution)
from models.classifier import CognitiveLoadClassifier


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode',           default='synthetic', choices=['synthetic','real'])
    p.add_argument('--data_root',      default='./data/CLARE')
    p.add_argument('--stage1_model',   default='ridge', choices=['ridge','lasso','elasticnet'])
    p.add_argument('--stage2_model',   default='ridge', choices=['ridge','lasso','elasticnet'])
    p.add_argument('--stage1_alpha',   type=float, default=1.0)
    p.add_argument('--stage2_alpha',   type=float, default=0.1)
    p.add_argument('--n_participants', type=int,   default=5)
    p.add_argument('--output_dir',     default=RESULTS_DIR)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print("\n### Two-Stage Cognitive Load Pipeline ###")
    print("Stage 1: EEG + ECG + EDA  ->  CL_physio  (physiological ground truth)")
    print("Stage 2: Gaze only         ->  CL_gaze   (deployment formula)")

    if args.mode == 'synthetic':
        from data_loader import generate_synthetic_data
        records = generate_synthetic_data(n_participants=args.n_participants,
                                          n_sessions=4, n_windows=54, seed=42)
    else:
        from data_loader import CLAREDataLoader
        records = CLAREDataLoader(args.data_root).load_all()
        if not records:
            raise RuntimeError("No records loaded. Check --data_root path.")

    pipe = TwoStageCLPipeline(
        stage1_model_type=args.stage1_model, stage2_model_type=args.stage2_model,
        stage1_alpha=args.stage1_alpha,      stage2_alpha=args.stage2_alpha,
        verbose=True,
    )
    feat = pipe.fit_from_records(records)

    print("\n### PERFORMANCE SUMMARY (LOSO CV) ###")
    print_metrics_table(pipe.stage1_cv_metrics_, pipe.stage2_cv_metrics_)

    pipe.save_results(args.output_dir)

    plot_predictions_vs_labels(feat['y_labels'], feat['y_stage1'],
        'Stage 1: Physiological Formula vs Self-Reports',
        'Self-reported CL (1-9)', 'CL_physio', '#2196F3',
        os.path.join(args.output_dir, 'stage1_scatter.png'))

    plot_predictions_vs_labels(feat['y_stage1'], feat['y_stage2'],
        'Stage 2: Gaze Formula vs Stage 1 Ground Truth',
        'CL_physio (Stage 1)', 'CL_gaze (Stage 2)', '#4CAF50',
        os.path.join(args.output_dir, 'stage2_scatter.png'))

    plot_feature_importances(pipe.stage1.get_feature_importances(),
        'Stage 1: Physiological Feature Coefficients (top 20)',
        'coefficient', 20, os.path.join(args.output_dir, 'stage1_importance.png'))

    plot_feature_importances(pipe.stage2.get_feature_importances(),
        'Stage 2: Gaze Feature Weights', 'weight', 25,
        os.path.join(args.output_dir, 'stage2_weights.png'))

    plot_time_series_comparison(feat['y_labels'], feat['y_stage1'], feat['y_stage2'],
        save_path=os.path.join(args.output_dir, 'time_series.png'))

    plot_summary_dashboard(feat['y_labels'], feat['y_stage1'], feat['y_stage2'],
        pipe.stage1.get_feature_importances(), pipe.stage2.get_feature_importances(),
        save_path=os.path.join(args.output_dir, 'dashboard.png'))

    # ------------------------------------------------------------------
    # Five-level cognitive load classification
    # ------------------------------------------------------------------
    print("\n### FIVE-LEVEL CLASSIFICATION ###")

    clf = CognitiveLoadClassifier()
    clf.fit(feat['y_labels'], feat['y_stage2'])   # independent quintiles for true and pred
    clf_metrics = clf.print_report(feat['y_stage2'], feat['y_labels'])

    plot_confusion_matrix(
        clf_metrics['confusion_matrix'],
        strategy='quintile (independent true/pred)',
        save_path=os.path.join(args.output_dir, 'confusion_matrix.png'),
    )
    plot_cl_level_distribution(
        clf_metrics['pred_classes'],
        clf_metrics['true_classes'],
        save_path=os.path.join(args.output_dir, 'cl_level_distribution.png'),
    )

    print(f"\nOutputs in {args.output_dir}/")

if __name__ == '__main__':
    main()