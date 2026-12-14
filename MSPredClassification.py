#MR -> H&E classification: binary tissue tasks built from the H&E class fractions (necrosis vs
#muscle, immune cells present or not), predicted from one stage's MR features with
#leave-one-rabbit-out (LORO) cross-validation on the same folds as MSPredAndAnalysis.py's regression.
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from MSPredAndAnalysis import (STAGE_TABLES, cv_tables, holdout_folds, load_feature_tables, results_to_frame,
                               save_figure, select_stage_predictors, split_predictions_by_table, table_label,
                               target_class_names, valid_row_mask)
from RabbitPathFinder import (class_fraction_col, he_targets_csv_name, load_ready_rabbit_blocks,
                              mr_features_csv_name, prediction_run_dir, rabbit_data_dir)

# Each task's two classes, in label order (0, 1); 1 is the positive class for ROC AUC.
TASK_CLASSES = {
    'necrosis_vs_muscle': ('muscle', 'necrosis'),
    'immune_present': ('no immune', 'immune'),
}


def necrosis_vs_muscle_labels(fractions, margin):
    """1 = necrosis, 0 = muscle, NaN = left out. A unit is left out when its dominant (largest
    fraction) class is neither muscle nor necrotic tissue (e.g. immune cells), or when it is too
    mixed: q = necrosis / (necrosis + muscle) must be <= 0.5 - margin (muscle) or >= 0.5 + margin
    (necrosis). margin 0 keeps every muscle- or necrosis-dominant unit, split at q = 0.5."""
    classes = list(fractions)
    stacked = np.column_stack([fractions[c] for c in classes])
    dominant = np.array(classes)[stacked.argmax(axis=1)]
    muscle, necrosis = fractions['muscle'], fractions['necrotic_tissue']
    with np.errstate(invalid='ignore', divide='ignore'):
        q = necrosis / (necrosis + muscle)
    labels = np.where(q >= 0.5, 1.0, 0.0)
    keep = np.isin(dominant, ['muscle', 'necrotic_tissue']) & ((q <= 0.5 - margin) | (q >= 0.5 + margin))
    return np.where(keep, labels, np.nan)


def immune_present_labels(fractions, min_fraction):
    """1 = immune-cell fraction >= min_fraction, 0 = below it. Every unit is kept."""
    return np.where(fractions['immune_cells'] >= min_fraction, 1.0, 0.0)


def task_tables(tables, task, margin, immune_min_fraction):
    """tables with each row's target replaced by task's 0/1 label (NaN = left out of training
    AND scoring: holdout_folds' rows go through valid_row_mask)."""
    out = []
    for t in tables:
        fractions = {col.removesuffix('_fraction'): values for col, values in t.targets.items()}
        if task == 'necrosis_vs_muscle':
            labels = necrosis_vs_muscle_labels(fractions, margin)
        elif task == 'immune_present':
            labels = immune_present_labels(fractions, immune_min_fraction)
        else:
            raise ValueError(f"Unknown task {task!r}, expected one of {sorted(TASK_CLASSES)}")
        out.append(t._replace(target=labels))
    return out


def print_label_counts(tables, task):
    """Per held-out rabbit: units per class after labelling, and how many were left out."""
    negative, positive = TASK_CLASSES[task]
    rows = {}
    for t in tables:
        counts = rows.setdefault(f'R{t.rabbit_id}', {negative: 0, positive: 0, 'left out': 0})
        counts[negative] += int((t.target == 0).sum())
        counts[positive] += int((t.target == 1).sum())
        counts['left out'] += int(np.isnan(t.target).sum())
    frame = pd.DataFrame(rows).T
    frame.loc['total'] = frame.sum()
    print(f"\n--- {task} labels per rabbit ---")
    print(frame.to_string())


def build_classifier(model_type):
    """Fresh, unfit classifier. 'majority' predicts the training folds' majority class (its
    probability is the training class prior, so ROC AUC is 0.5 and balanced accuracy 0.5).
    Class imbalance is handled with 'balanced' weights from the training folds only:
    LogisticRegression's class_weight, and sample weights for XGBoost (see fit_classifier)."""
    if model_type == 'majority':
        return DummyClassifier(strategy='prior')
    if model_type == 'xgboost':
        return XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    if model_type == 'logistic':
        # Standardized so the L2 penalty treats every predictor alike.
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=5000))
    raise ValueError(f"Unknown model type {model_type!r}, expected 'majority', 'xgboost' or 'logistic'")


def fit_classifier(model, model_type, X, y):
    y = y.astype(int)  # 0/1 labels arrive as float (NaN marks left-out rows upstream)
    if model_type == 'xgboost':
        model.fit(X, y, sample_weight=compute_sample_weight('balanced', y))
    else:
        model.fit(X, y)
    return model


def classification_metrics(y_true, p_positive, class_names):
    """Binary metrics at a 0.5 probability threshold, plus the threshold-free ROC AUC and the
    confusion counts. If y_true holds only one class (e.g. a rabbit with no necrosis), the metrics
    that need both are NaN and only the counts are kept."""
    y_pred = (p_positive >= 0.5).astype(float)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {'n': len(y_true), f'n_{class_names[1]}': int(y_true.sum()), 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}
    if len(np.unique(y_true)) < 2:
        return {**metrics, 'roc_auc': np.nan, 'balanced_accuracy': np.nan, 'macro_f1': np.nan,
                f'recall_{class_names[0]}': np.nan, f'recall_{class_names[1]}': np.nan}
    recalls = recall_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
    return {**metrics,
            'roc_auc': roc_auc_score(y_true, p_positive),
            'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
            'macro_f1': f1_score(y_true, y_pred, labels=[0, 1], average='macro', zero_division=0),
            f'recall_{class_names[0]}': recalls[0], f'recall_{class_names[1]}': recalls[1]}


def run_classifier_comparison(folds, model_types, class_names):
    """Like MSPredAndAnalysis.run_model_comparison, for classifiers: {model: {'per_fold':
    [(held-out name, metrics)], 'pooled': metrics, 'predictions': {(rabbit_id, block_num): (test
    row mask, held-out P(positive))}}}. 'pooled' scores every fold's held-out units together."""
    results = {m: {'per_fold': [], 'predictions': {}} for m in model_types}
    all_true = {m: [] for m in model_types}
    all_prob = {m: [] for m in model_types}
    for held_out_name, held_out_tables, train_mr, train_target, test_mr, test_target in folds:
        train_mask = valid_row_mask(train_mr, train_target)
        test_mask = valid_row_mask(test_mr, test_target)
        X_train, y_train = train_mr[train_mask], train_target[train_mask]
        X_test, y_test = test_mr[test_mask], test_target[test_mask]
        for model_type in model_types:
            model = fit_classifier(build_classifier(model_type), model_type, X_train, y_train)
            p_positive = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
            metrics = classification_metrics(y_test, p_positive, class_names)
            results[model_type]['per_fold'].append((held_out_name, metrics))
            for t, prediction in zip(held_out_tables, split_predictions_by_table(held_out_tables, test_mask, p_positive)):
                results[model_type]['predictions'][(t.rabbit_id, t.block_num)] = prediction
            all_true[model_type].append(y_test)
            all_prob[model_type].append(p_positive)
            note = '  (one class only: AUC/balanced acc/F1 undefined)' if np.isnan(metrics['roc_auc']) else ''
            print(f"[{model_type}] held out {held_out_name}: n={metrics['n']:,} ({class_names[1]} "
                  f"{metrics[f'n_{class_names[1]}']:,})  AUC={metrics['roc_auc']:.3f}  "
                  f"bal acc={metrics['balanced_accuracy']:.3f}  macro F1={metrics['macro_f1']:.3f}{note}")
    for model_type in model_types:
        pooled = classification_metrics(np.concatenate(all_true[model_type]), np.concatenate(all_prob[model_type]),
                                        class_names)
        results[model_type]['pooled'] = pooled
        print(f"[{model_type}] pooled: n={pooled['n']:,}  AUC={pooled['roc_auc']:.3f}  "
              f"bal acc={pooled['balanced_accuracy']:.3f}  macro F1={pooled['macro_f1']:.3f}  "
              f"recall {class_names[0]}={pooled[f'recall_{class_names[0]}']:.3f}  "
              f"{class_names[1]}={pooled[f'recall_{class_names[1]}']:.3f}")
    return results


def held_out_probabilities(tables, results):
    """One row per held-out unit kept for scoring: rabbit, block, vx/vy/vz, label and each
    model's held-out P(positive)."""
    frames = []
    for t in tables:
        mask = results[next(iter(results))]['predictions'][(t.rabbit_id, t.block_num)][0]
        frame = pd.DataFrame({'rabbit': t.rabbit_id, 'block': t.block_num,
                              'vx': t.vx[mask], 'vy': t.vy[mask], 'vz': t.vz[mask], 'label': t.target[mask]})
        for model_type, r in results.items():
            frame[f'p_{model_type}'] = r['predictions'][(t.rabbit_id, t.block_num)][1]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def plot_pooled_confusion(results, class_names, title):
    """One pooled confusion matrix per model: cells coloured by the share of each true class
    (row = recall), annotated with that share and the unit count."""
    fig, axes = plt.subplots(1, len(results), figsize=(3.2 * len(results), 3.2), layout='constrained')
    for ax, (model_type, r) in zip(np.atleast_1d(axes), results.items()):
        m = r['pooled']
        counts = np.array([[m['tn'], m['fp']], [m['fn'], m['tp']]])
        shares = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(shares, cmap='Blues', vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{shares[i, j]:.0%}\n{counts[i, j]:,}', ha='center', va='center', fontsize=9,
                        color='white' if shares[i, j] > 0.6 else '#0b0b0b')
        ax.set_xticks([0, 1], [f'pred {c}' for c in class_names], fontsize=8)
        ax.set_yticks([0, 1], [f'true {c}' for c in class_names], fontsize=8)
        ax.set_title(f"{model_type}  (AUC {m['roc_auc']:.2f}, bal acc {m['balanced_accuracy']:.2f})", fontsize=9)
        ax.tick_params(length=0)
    fig.suptitle(title, x=0.01, ha='left', fontsize=10)
    return fig


if __name__ == '__main__':
    BASE_DIR = rabbit_data_dir()  # this machine's ceph mount (Mac or mara)
    RABBIT_BLOCKS = load_ready_rabbit_blocks()
    # One of ExtractMRFeatures.py's LABEL_SOURCES: 'R3_softmax', 'R4_softmax', 'R4_4class_softmax'.
    LABEL_SOURCE = 'R4_softmax'
    MR_NORM_DIR = 'Normalized_method2'  # must match ExtractMRFeatures.py's MR_NORM_DIR
    # Stages to classify from, as in MSPredAndAnalysis.py: 'stage0' (raw MR per voxel), 'stage1b'
    # (tile-mean MR + radiomics per TILE1B_SIZE tile), 'stage1b_mean' (tile-mean MR only).
    STAGES = ['stage0', 'stage1b']
    TILE1B_SIZE = 7  # one of ExtractMRFeatures.py's TILE1B_SIZES (3, 7, 11, 16)
    # 'necrosis_vs_muscle': units whose dominant class is muscle or necrosis, minus the mixed ones
    #   (see MARGIN); 'immune_present': immune-cell fraction >= IMMUNE_MIN_FRACTION vs below, every unit.
    TASKS = ['necrosis_vs_muscle', 'immune_present']
    # necrosis_vs_muscle only: drop units whose necrosis share q = necrosis / (necrosis + muscle) lies
    # strictly between 0.5 - MARGIN and 0.5 + MARGIN, from training AND scoring (0 = keep all).
    MARGIN = 0.2
    IMMUNE_MIN_FRACTION = 0.3
    # 'majority' = the baseline (predicts the training folds' majority class).
    MODEL_TYPES = ['majority', 'xgboost', 'logistic']
    CV_MODE = 'loro'  # 'loro' = hold out a whole rabbit; 'lobo' = one block, trained on its rabbit's others
    SAVE_PREDICTIONS = True  # held-out P(positive) per unit, for maps or threshold checks later
    # Outputs: RadPathPredictions/<LABEL_SOURCE>_<MR_NORM_DIR>_<N>blocks/classification_margin<MARGIN>/
    # <stage>_<CV_MODE>/ (N = ready blocks, matching MSPredAndAnalysis.py's run folder): metrics.csv
    # (every task, see its 'target' column), figures/<task>_confusion.png, predictions/<task>.csv.
    # Reruns at the same MARGIN replace them. immune_present doesn't use MARGIN, so its results are
    # the same in every margin folder.

    if any(STAGE_TABLES.get(s) not in ('voxel', 'tile') for s in STAGES):
        raise ValueError(f"STAGES must be voxel or tile stages, got {STAGES}")
    table_names = {'voxel': 'voxel', 'tile': f'tile_size{TILE1B_SIZE}'}
    csv_names = {kind: (mr_features_csv_name(table, MR_NORM_DIR), he_targets_csv_name(table, MR_NORM_DIR, LABEL_SOURCE))
                 for kind, table in table_names.items()}
    class_names = target_class_names(BASE_DIR, RABBIT_BLOCKS, csv_names['voxel'][1])
    fraction_cols = [class_fraction_col(c) for c in class_names]
    print(f"{LABEL_SOURCE} classes: {class_names}")

    # The margin names the folder so runs at different margins sit side by side.
    run_dir = (Path(prediction_run_dir(LABEL_SOURCE, MR_NORM_DIR) + f'_{len(RABBIT_BLOCKS)}blocks')
               / f'classification_margin{MARGIN:g}')
    tables_by_kind = {kind: load_feature_tables(RABBIT_BLOCKS, BASE_DIR, *csv_names[kind], fraction_cols)
                      for kind in sorted({STAGE_TABLES[s] for s in STAGES})}

    for stage in STAGES:
        stage_label = f'{stage}_tile{TILE1B_SIZE}' if STAGE_TABLES[stage] == 'tile' else stage
        stage_dir = run_dir / f'{stage_label}_{CV_MODE}'
        os.makedirs(stage_dir / 'figures', exist_ok=True)
        os.makedirs(stage_dir / 'predictions', exist_ok=True)
        stage_tables = select_stage_predictors(tables_by_kind[STAGE_TABLES[stage]], stage)
        frames = []
        for task in TASKS:
            tables = cv_tables(task_tables(stage_tables, task, MARGIN, IMMUNE_MIN_FRACTION), CV_MODE)
            print(f"\n=== {task}: {stage_label} ({len(tables[0].predictor_names)} predictor(s)) ===")
            print_label_counts(tables, task)
            results = run_classifier_comparison(holdout_folds(tables, CV_MODE), MODEL_TYPES, TASK_CLASSES[task])
            frames.append(results_to_frame(results, stage_label).assign(
                target=task, margin=MARGIN if task == 'necrosis_vs_muscle' else np.nan,
                immune_min_fraction=IMMUNE_MIN_FRACTION if task == 'immune_present' else np.nan))
            pd.concat(frames, ignore_index=True).to_csv(stage_dir / 'metrics.csv', index=False)
            save_figure(plot_pooled_confusion(results, TASK_CLASSES[task],
                                              f'{task}, {stage_label}, {CV_MODE.upper()} pooled held-out units'),
                        str(stage_dir / 'figures'), f'{task}_confusion')
            plt.close('all')
            if SAVE_PREDICTIONS:
                held_out_probabilities(tables, results).to_csv(stage_dir / 'predictions' / f'{task}.csv',
                                                               index=False, float_format='%.4g')
            print(f"Saved {task} metrics, confusion figure and predictions to {stage_dir}")
