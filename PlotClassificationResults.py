#Figures for MSPredClassification.py's results in one RadPathPredictions run folder: per-metric
#summaries across techniques (fold median + IQR + pooled, as PlotPredictionSummary.py does for
#regression), and per-stage ROC curves (every task) and precision-recall curves (rare tasks)
#from the saved held-out probabilities, so nothing is refitted.
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from MSPredClassification import TASK_CLASSES
from PlotPredictionSummary import CLASS_STYLES, MODEL_LABELS, fold_spread, plot_technique_summary, stage_order
from RabbitPathFinder import prediction_run_dir

# Each task drawn in its positive class's colour and marker (PlotPredictionSummary's class styles).
TASK_STYLES = {'necrosis_vs_muscle': CLASS_STYLES['necrotic_tissue'], 'immune_present': CLASS_STYLES['immune_cells']}
TASK_LABELS = {'necrosis_vs_muscle': 'Necrosis vs muscle', 'immune_present': 'Immune present'}
METRIC_LABELS = {'roc_auc': 'ROC AUC', 'balanced_accuracy': 'balanced accuracy', 'macro_f1': 'macro F1',
                 'sensitivity': 'sensitivity', 'specificity': 'specificity'}
# Metrics whose chance level is 0.5 for a binary task (a dashed line on their figure).
CHANCE_AT_HALF = {'roc_auc', 'balanced_accuracy'}
# Pooled ROC AUC ranks every fold's probabilities together, so it mixes each fold's calibration
# (the majority baseline's is ~0.3, not 0.5); its hollow marker is left off. Pooled metrics at a
# fixed threshold just add up confusion counts, so they are kept.
NO_POOLED = {'roc_auc'}
PER_RABBIT_COLOR, AVERAGE_COLOR_DEFAULT = '#b4b2ad', '#52514e'


def load_classification_metrics(classification_dir):
    """Every <stage>_<cv>/metrics.csv under a classification_margin<m> folder in one frame, with a
    'cv' column and 'sensitivity'/'specificity' = recall of the task's positive/negative class."""
    frames = []
    for path in sorted(glob.glob(os.path.join(classification_dir, '*', 'metrics.csv'))):
        cv = os.path.basename(os.path.dirname(path)).rsplit('_', 1)[1]
        frames.append(pd.read_csv(path).assign(cv=cv))
    if not frames:
        raise FileNotFoundError(f"No <stage>_<cv>/metrics.csv under {classification_dir}")
    metrics = pd.concat(frames, ignore_index=True)
    for task, (negative, positive) in TASK_CLASSES.items():
        rows = metrics['target'] == task
        metrics.loc[rows, 'sensitivity'] = metrics.loc[rows, f'recall_{positive}']
        metrics.loc[rows, 'specificity'] = metrics.loc[rows, f'recall_{negative}']
    return metrics


def rabbit_curves(predictions, model):
    """[(rabbit, labels, held-out P(positive))] for every held-out rabbit with both classes, plus
    the rabbits skipped for having only one."""
    kept, skipped = [], []
    for rabbit, rows in predictions.groupby('rabbit', sort=True):
        if rows['label'].nunique() < 2:
            skipped.append(rabbit)
        else:
            kept.append((rabbit, rows['label'].to_numpy(), rows[f'p_{model}'].to_numpy()))
    return kept, skipped


def plot_roc(ax, curves, color, fpr_grid=np.linspace(0, 1, 201)):
    """One thin grey ROC curve per held-out rabbit, their vertical average (mean TPR at each FPR)
    in the task colour, the chance diagonal, and the median [IQR] of the per-rabbit AUCs."""
    tprs, aucs = [], []
    for _, labels, probs in curves:
        fpr, tpr, _ = roc_curve(labels, probs)
        ax.plot(fpr, tpr, color=PER_RABBIT_COLOR, linewidth=0.9, zorder=2)
        tprs.append(np.interp(fpr_grid, fpr, tpr))
        aucs.append(roc_auc_score(labels, probs))
    ax.plot(fpr_grid, np.mean(tprs, axis=0), color=color, linewidth=2.2, zorder=3, label='Mean over rabbits')
    ax.plot([0, 1], [0, 1], color=AVERAGE_COLOR_DEFAULT, linewidth=0.8, linestyle='--', zorder=1)
    q1, med, q3 = np.percentile(aucs, [25, 50, 75])
    ax.text(0.97, 0.04, f'AUC median {med:.2f}\nIQR {q1:.2f}–{q3:.2f}\n{len(aucs)} rabbits', ha='right',
            va='bottom', fontsize=8, transform=ax.transAxes)
    ax.set_xlabel('False positive rate (1 − specificity)', fontsize=8)
    ax.set_ylabel('True positive rate (sensitivity)', fontsize=8)


def plot_pr(ax, curves, color):
    """One precision-recall curve per held-out rabbit (no average: each rabbit's chance level is
    its own prevalence, so curves don't share a baseline), with the median [IQR] average
    precision and the range of prevalences (each rabbit's chance level)."""
    aps, prevalences = [], []
    for _, labels, probs in curves:
        precision, recall, _ = precision_recall_curve(labels, probs)
        ax.plot(recall, precision, color=color, alpha=0.55, linewidth=1.1, zorder=2)
        aps.append(average_precision_score(labels, probs))
        prevalences.append(labels.mean())
    q1, med, q3 = np.percentile(aps, [25, 50, 75])
    ax.text(0.97, 0.96, f'Average precision median {med:.2f}\nIQR {q1:.2f}–{q3:.2f}\n'
            f'chance (prevalence) {min(prevalences):.0%}–{max(prevalences):.0%}', ha='right', va='top',
            fontsize=8, transform=ax.transAxes)
    ax.set_xlabel('Recall (sensitivity)', fontsize=8)
    ax.set_ylabel('Precision', fontsize=8)


def plot_stage_curves(stage_dir, model, tasks, pr_tasks, title):
    """One row: a ROC panel per task, then a precision-recall panel per pr_task, from the stage
    folder's predictions/<task>.csv."""
    panels = [('roc', t) for t in tasks] + [('pr', t) for t in pr_tasks]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.7), squeeze=False, layout='constrained')
    for ax, (kind, task) in zip(axes[0], panels):
        path = os.path.join(stage_dir, 'predictions', f'{task}.csv')
        if not os.path.exists(path):
            ax.set_visible(False)
            print(f"No {path}, skipping its panel")
            continue
        curves, skipped = rabbit_curves(pd.read_csv(path, dtype={'rabbit': str}), model)
        color = TASK_STYLES[task][0]
        (plot_roc if kind == 'roc' else plot_pr)(ax, curves, color)
        note = f"\n(no positives or negatives: R{', R'.join(skipped)})" if skipped else ''
        ax.set_title(f"{TASK_LABELS[task]}: {'ROC' if kind == 'roc' else 'precision-recall'}{note}",
                     fontsize=9, loc='left')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_aspect('equal')
        ax.tick_params(labelsize=7, length=0)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11)
    return fig


if __name__ == '__main__':
    # The run folder's H&E target source, one of: 'R3_softmax', 'R4_softmax', 'R4_4class_softmax'.
    LABEL_SOURCE = 'R4_softmax'
    MR_NORM_DIR = 'Normalized_method2'
    N_BLOCKS = 16  # the run folder's _<N>blocks suffix
    MARGIN = 0.2  # MSPredClassification.py's MARGIN: picks the classification_margin<m> folder
    MODEL = 'logistic'  # 'xgboost', 'logistic' or 'majority'
    SUMMARY_METRICS = ['roc_auc', 'balanced_accuracy', 'macro_f1', 'sensitivity', 'specificity']
    TASKS = ['necrosis_vs_muscle', 'immune_present']
    PR_TASKS = ['immune_present']  # rare-positive tasks that also get a precision-recall panel
    SHOW_FIGURES = False
    # Outputs go to <run folder>/classification_margin<m>/summary_figs/: <model>_fold-median_<metric>.png
    # (+ .csv table) and <stage>_<cv>_<model>_curves.png.

    classification_dir = os.path.join(prediction_run_dir(LABEL_SOURCE, MR_NORM_DIR) + f'_{N_BLOCKS}blocks',
                                      f'classification_margin{MARGIN:g}')
    out_dir = os.path.join(classification_dir, 'summary_figs')
    os.makedirs(out_dir, exist_ok=True)

    metrics = load_classification_metrics(classification_dir)
    model_rows = metrics[metrics['model'] == MODEL]
    for metric in SUMMARY_METRICS:
        summary = fold_spread(model_rows, metric, 'iqr', series_col='target')
        if metric in NO_POOLED:
            summary = summary.drop(columns='pooled')
        name = f'{MODEL}_fold-median_{metric}'
        table = summary.pivot_table(index='stage', columns=['cv', 'target'],
                                    values=[c for c in (metric, 'lo', 'hi', 'pooled') if c in summary])
        table = table.reindex([s for s, _, _ in stage_order(summary['stage'].unique())])
        table.to_csv(os.path.join(out_dir, f'{name}.csv'), float_format='%.3f')
        print(table.round(3).to_string())
        spread_label = ('filled: median of held-out rabbits, whiskers: their middle 50% (IQR)'
                        + ('' if metric in NO_POOLED else ', hollow: pooled')
                        + ('; dashed: chance' if metric in CHANCE_AT_HALF else ''))
        fig = plot_technique_summary(summary, metric, MODEL, 'fold-median', spread_label, series_col='target',
                                     styles=TASK_STYLES, labels=TASK_LABELS, metric_labels=METRIC_LABELS,
                                     chance=0.5 if metric in CHANCE_AT_HALF else None)
        fig.savefig(os.path.join(out_dir, f'{name}.png'), dpi=200, bbox_inches='tight')
        plt.show() if SHOW_FIGURES else plt.close(fig)

    for stage_dir in sorted(glob.glob(os.path.join(classification_dir, '*_*'))):
        if not os.path.exists(os.path.join(stage_dir, 'metrics.csv')):
            continue  # e.g. summary_figs/
        stage_folder = os.path.basename(stage_dir)
        fig = plot_stage_curves(stage_dir, MODEL, TASKS, PR_TASKS,
                                f'{MODEL_LABELS.get(MODEL, MODEL)}, {stage_folder}, margin {MARGIN:g}: '
                                f'thin lines = one held-out rabbit each')
        fig.savefig(os.path.join(out_dir, f'{stage_folder}_{MODEL}_curves.png'), dpi=200, bbox_inches='tight')
        plt.show() if SHOW_FIGURES else plt.close(fig)
    print(f"Saved classification figures to {out_dir}")
