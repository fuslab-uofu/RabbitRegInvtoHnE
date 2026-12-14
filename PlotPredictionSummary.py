#Summary figure across every MR -> H&E technique in one RadPathPredictions run folder: one
#metric for one model (e.g. XGBoost pooled Spearman rho), per class, for each CV mode. Reads
#each <stage>_<cv>/metrics.csv the prediction scripts wrote, so it picks up whatever has run.
import glob
import os
import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from MSPredAndAnalysis import R2_AXIS_FLOOR
from RabbitPathFinder import prediction_run_dir

CV_TITLES = {'loro': 'LORO: held-out rabbit, trained on the other rabbits',
             'lobo': 'LOBO: held-out block, trained on the same rabbit\'s other blocks'}
MODEL_LABELS = {'rf': 'Random forest', 'xgboost': 'XGBoost', 'linear': 'Linear', 'logistic': 'Logistic regression',
                'majority': 'Majority class'}
METRIC_LABELS = {'r2': 'R²', 'rmse': 'RMSE', 'mae': 'MAE', 'pearson_r': 'Pearson r', 'spearman_rho': 'Spearman ρ'}
# Stage families in plot order: (family label, stage-name pattern, tick label from the match).
STAGE_FAMILIES = [
    ('Stage 0', r'stage0$', lambda m: 'raw MR'),
    # Mean-alone baseline and radiomics in one pattern so each tile size's pair sits together.
    ('Stage 1b', r'stage1b_(?:(mean)_)?tile(\d+)$', lambda m: f'tile {m[2]} mean MR' if m[1] else f'tile {m[2]}'),
    ('Stage 2', r'stage2_patchmean$', lambda m: 'patch mean MR'),
    ('Stage 2', r'stage2_pca(\d+)$', lambda m: f'{m[1]} PCs'),
    ('Stage 2 one grid', r'stage2_unstaggered_patchmean$', lambda m: 'patch mean MR'),
    ('Stage 2 one grid', r'stage2_unstaggered_pca(\d+)$', lambda m: f'{m[1]} PCs'),
]
# Stages dropped from the analysis (Stage 1a performed poorly): skipped if a run folder has them.
SKIPPED_STAGES = r'stage1a'
# Validated categorical slots 1-3 (dataviz reference palette, all-pairs CVD-safe) plus slot 4 for
# tumor (R4 4-class only; CVD-safe vs the other three, but sits on the normal-vision floor next to
# necrosis orange), and a marker per class so class never depends on colour alone.
CLASS_STYLES = {'muscle': ('#2a78d6', 'o'), 'necrotic_tissue': ('#eb6834', 's'), 'immune_cells': ('#1baf7a', '^'),
                'tumor': ('#f2a600', 'D')}
CLASS_LABELS = {'muscle': 'Muscle', 'necrotic_tissue': 'Necrosis', 'immune_cells': 'Immune cells', 'tumor': 'Tumor'}
SPREAD_LABELS = {'iqr': 'filled: median of held-out folds, whiskers: their middle 50% (IQR), '
                        'hollow: pooled (all held-out folds scored together)',
                 'sd': 'fold mean ± SD'}


def load_metrics(run_dir):
    """Every <stage>_<cv>/metrics.csv under run_dir in one frame, with 'cv' and 'class' columns
    ('class' from the target name, which MSPred and PatchEmbedding spell differently)."""
    frames = []
    for path in sorted(glob.glob(os.path.join(run_dir, '*', 'metrics.csv'))):
        cv = os.path.basename(os.path.dirname(path)).rsplit('_', 1)[1]
        frames.append(pd.read_csv(path).assign(cv=cv))
    metrics = pd.concat(frames, ignore_index=True)
    metrics['class'] = metrics['target'].str.extract(r'^(\w+?)[ _]fraction')[0]
    return metrics


def stage_sort_key(match):
    """Numbers ascending first, so runs of the same size sit together, then text groups, with a
    matched optional group (e.g. 'mean') before an unmatched one."""
    groups = match.groups()
    numbers = [int(g) for g in groups if g is not None and g.isdigit()]
    texts = [(g is None, g or '') for g in groups if g is None or not g.isdigit()]
    return numbers, texts


def stage_order(stages):
    """[(stage, family label, tick label)] for the stages present, in STAGE_FAMILIES order
    (sorted by stage_sort_key within a family)."""
    ordered = []
    for family, pattern, tick in STAGE_FAMILIES:
        matches = [(s, re.match(pattern, s)) for s in stages]
        matches = [(s, m) for s, m in matches if m]
        matches.sort(key=lambda sm: stage_sort_key(sm[1]))
        ordered += [(s, family, tick(m)) for s, m in matches]
    unplaced = set(stages) - {s for s, _, _ in ordered}
    if unplaced:
        raise ValueError(f"No STAGE_FAMILIES entry for stage(s) {sorted(unplaced)}")
    return ordered


def fold_spread(model_rows, metric, spread, series_col='class'):
    """Per (cv, stage, series): the marker value and its whisker ends ('lo', 'hi') from the
    held-out-fold scores. 'iqr' = fold median with the folds' 25th-75th percentiles, plus the
    pooled score in a 'pooled' column (it need not sit inside the whisker: pooling weights folds
    by size and credits between-rabbit level differences); 'sd' = fold mean ± SD. Folds whose
    score is NaN (e.g. a rabbit with only one class) are left out of the median and IQR."""
    keys = ['cv', 'stage', series_col]
    folds = model_rows[model_rows['held_out'] != 'pooled'].groupby(keys)[metric]
    if spread == 'iqr':
        pooled = model_rows[model_rows['held_out'] == 'pooled'].set_index(keys)[metric]
        summary = pd.DataFrame({metric: folds.median(), 'lo': folds.quantile(0.25), 'hi': folds.quantile(0.75),
                                'pooled': pooled})
    elif spread == 'sd':
        mean, sd = folds.mean(), folds.std()
        summary = pd.DataFrame({metric: mean, 'lo': mean - sd, 'hi': mean + sd})
    else:
        raise ValueError(f"Unknown spread {spread!r}, expected 'iqr', 'sd' or None")
    return summary.reset_index()


def plot_technique_summary(summary, metric, model, held_out, spread_label=None, series_col='class',
                           styles=CLASS_STYLES, labels=CLASS_LABELS, metric_labels=METRIC_LABELS, chance=None):
    """One panel per CV mode: x = technique (grouped by stage family), y = metric, a dodged
    marker per series (summary's series_col: H&E class by default; styles/labels give each
    series' (colour, marker) and legend name), with a whisker from 'lo' to 'hi' and a hollow
    marker at 'pooled' when summary has them, and a dashed line at chance if given. R² below
    R2_AXIS_FLOOR is drawn at the floor as ▼ so one bad technique can't flatten the rest."""
    order = stage_order(summary['stage'].unique())
    x_of = {s: i for i, (s, _, _) in enumerate(order)}
    cvs = [cv for cv in CV_TITLES if cv in summary['cv'].unique()]
    classes = [c for c in styles if c in summary[series_col].unique()]

    fig, axes = plt.subplots(len(cvs), 1, figsize=(max(8, 0.75 * len(order) + 2), 3.6 * len(cvs) + 0.8),
                             sharex=True, sharey=True, squeeze=False, layout='constrained')
    for ax, cv in zip(axes[:, 0], cvs):
        # Shaded bands mark every other stage family.
        families = [f for f in dict.fromkeys(f for _, f, _ in order)]
        for k, family in enumerate(families):
            xs = [x_of[s] for s, f, _ in order if f == family]
            if k % 2:
                ax.axvspan(min(xs) - 0.5, max(xs) + 0.5, color='#f0efec', zorder=0, linewidth=0)
        ax.axhline(0, color='#52514e', linewidth=0.8, zorder=1)
        if chance is not None:
            ax.axhline(chance, color='#52514e', linewidth=0.8, linestyle='--', zorder=1)
        for j, cls in enumerate(classes):
            color, marker = styles[cls]
            rows = summary[(summary['cv'] == cv) & (summary[series_col] == cls)]
            x = np.array([x_of[s] for s in rows['stage']]) + (j - (len(classes) - 1) / 2) * 0.22
            floor = R2_AXIS_FLOOR if metric == 'r2' else -np.inf
            if 'lo' in rows:
                ax.vlines(x, rows['lo'].clip(lower=floor), rows['hi'].clip(lower=floor), color=color,
                          linewidth=1.2, zorder=2)
                clipped = (rows['lo'] < floor).to_numpy()
                ax.scatter(x[clipped], np.full(clipped.sum(), floor), color=color, marker='v', s=20, zorder=2)
            values = rows[metric].to_numpy()
            below = values < floor
            ax.scatter(x[~below], values[~below], color=color, marker=marker, s=64, edgecolor='white',
                       linewidth=1.2, zorder=3, label=labels[cls])
            ax.scatter(x[below], np.full(below.sum(), floor), color=color, marker='v', s=64,
                       edgecolor='white', linewidth=1.2, zorder=3)
            if 'pooled' in rows:
                # Larger and unfilled, on top, so it rings the filled marker when the two coincide.
                pooled = rows['pooled'].to_numpy()
                pooled_below = pooled < floor
                ax.scatter(x[~pooled_below], pooled[~pooled_below], marker=marker, s=110, facecolor='none',
                           edgecolor=color, linewidth=1.2, zorder=4)
                ax.scatter(x[pooled_below], np.full(pooled_below.sum(), floor), marker='v', s=110,
                           facecolor='none', edgecolor=color, linewidth=1.2, zorder=4)
        ax.set_title(CV_TITLES[cv], loc='left', fontsize=11)
        ax.set_ylabel(f'{held_out.capitalize()} {metric_labels.get(metric, metric)}')
        ax.grid(axis='y', color='#e4e3df', linewidth=0.8, zorder=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(length=0)

    bottom = axes[-1, 0]
    bottom.set_xticks(range(len(order)))
    bottom.set_xticklabels([tick for _, _, tick in order], rotation=45, ha='right')
    bottom.set_xlim(-0.6, len(order) - 0.4)
    # Family names under the tick labels, centred on each family.
    for family in dict.fromkeys(f for _, f, _ in order):
        xs = [x_of[s] for s, f, _ in order if f == family]
        bottom.annotate(family, xy=(np.mean(xs), 0), xycoords=('data', 'axes fraction'), xytext=(0, -62),
                        textcoords='offset points', ha='center', va='top', fontsize=9, color='#52514e')
    handles, _ = axes[0, 0].get_legend_handles_labels()
    if 'pooled' in summary:
        handles += [Line2D([], [], linestyle='none', marker='o', markersize=7, markerfacecolor='#52514e',
                           markeredgecolor='white', label='Fold median'),
                    Line2D([], [], linestyle='none', marker='o', markersize=9, markerfacecolor='none',
                           markeredgecolor='#52514e', label='Pooled')]
    axes[0, 0].legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False)
    title = f'{MODEL_LABELS.get(model, model)} {held_out} {metric_labels.get(metric, metric)} across MR → H&E techniques'
    if spread_label:
        title += f'\n{spread_label}' + ('; ▼ = below the axis floor' if metric == 'r2' else '')
    fig.suptitle(title, x=0.01, ha='left', fontsize=13)
    return fig


if __name__ == '__main__':
    # The run folder's H&E target source, one of: 'R3_softmax', 'R4_softmax', 'R4_4class_softmax'.
    LABEL_SOURCE = 'R3_softmax'
    MR_NORM_DIR = 'Normalized_method2'  # and its MR normalization
    # Blocks the run loaded (its folder's _<N>blocks suffix); None = the untagged November folder.
    N_BLOCKS = None
    MODEL = 'xgboost'  # 'rf', 'xgboost' or 'linear'
    METRICS = ['r2', 'spearman_rho']  # any metrics.csv columns: r2, rmse, mae, pearson_r, spearman_rho; one figure each
    # Whiskers from the per-fold scores (one per held-out rabbit or block):
    #   'iqr' = fold median with the folds' 25th-75th percentiles (robust to one bad rabbit), plus
    #           a hollow marker at the pooled score (all held-out voxels/tiles/patches scored together);
    #   'sd'  = fold mean ± SD (one outlying fold, e.g. R24-104's R², drags both);
    #   None  = pooled score alone.
    SPREAD = 'iqr'
    # CV modes to plot, one panel each: 'loro' and/or 'lobo'. Figure names end in _<mode> when
    # only one is plotted, so they don't replace the two-panel figures.
    CV_MODES = ['loro']
    SHOW_FIGURE = False

    run_dir = prediction_run_dir(LABEL_SOURCE, MR_NORM_DIR) + (f'_{N_BLOCKS}blocks' if N_BLOCKS else '')
    out_dir = os.path.join(run_dir, 'summary_figs')
    os.makedirs(out_dir, exist_ok=True)

    metrics = load_metrics(run_dir)
    skipped = metrics['stage'].str.match(SKIPPED_STAGES)
    if skipped.any():
        print(f"Skipping dropped stage(s): {sorted(metrics.loc[skipped, 'stage'].unique())}")
    model_rows = metrics[(metrics['model'] == MODEL) & ~skipped & metrics['cv'].isin(CV_MODES)]
    if model_rows.empty:
        raise ValueError(f"No {MODEL} rows for CV mode(s) {CV_MODES} in {run_dir}")
    for metric in METRICS:
        if SPREAD is None:
            summary = model_rows[model_rows['held_out'] == 'pooled'][['cv', 'stage', 'class', metric]]
        else:
            summary = fold_spread(model_rows, metric, SPREAD)
        held_out = {'sd': 'fold-mean', 'iqr': 'fold-median', None: 'pooled'}[SPREAD]
        name = (f'{MODEL}_{held_out}_{metric}' + (f'_{SPREAD}' if SPREAD else '')
                + (f'_{CV_MODES[0]}' if len(CV_MODES) == 1 else ''))
        table = summary.pivot_table(index='stage', columns=['cv', 'class'],
                                    values=[c for c in (metric, 'lo', 'hi', 'pooled') if c in summary])
        table = table.reindex([s for s, _, _ in stage_order(summary['stage'].unique())])
        table.to_csv(os.path.join(out_dir, f'{name}.csv'), float_format='%.3f')
        print(table.round(3).to_string())

        fig = plot_technique_summary(summary, metric, MODEL, held_out, SPREAD_LABELS.get(SPREAD))
        fig_path = os.path.join(out_dir, f'{name}.png')
        fig.savefig(fig_path, dpi=200, bbox_inches='tight')
        print(f"Saved {fig_path} and its table {name}.csv")
        plt.show() if SHOW_FIGURE else plt.close(fig)
