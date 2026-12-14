#MR feature space: pooled PCA and UMAP of one stage's MR features (Stage 0 voxels, Stage 1b tile
#radiomics or Stage 2 patch embeddings) over every ready block, coloured by rabbit, H&E class and
#(Stage 2) patch position inside the embedded tile. Shows whether points group by animal, by
#tissue, or by where a patch sat in the 224 tile (RadioDino's position encoding).
import os

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import umap

from ExtractMRFeatures import load_block_he
from MSPredAndAnalysis import (load_rabbit_table, predictor_standardization, restrict_tables_to_common_predictors,
                               select_stage_predictors, table_label, target_class_names)
from PlotPredictionSummary import CLASS_LABELS, CLASS_STYLES
from PullMRFeaturesByVoxel import mr_grid_reference
from RabbitPathFinder import (block_label, class_fraction_col, day3end_mr_dir, he_targets_csv_name,
                              load_ready_rabbit_blocks, mr_features_csv_name, prediction_run_dir, rabbit_data_dir)

# Highlighted rabbit vs everything else in the per-rabbit panels (dataviz slot 1 over a recessive grey).
HIGHLIGHT_COLOR, BACKGROUND_COLOR = '#2a78d6', '#d9d8d4'
# Class colours for the point clouds: the summary plots' colours, except tumor in near-black, since
# their yellow is hard to see as small scatter points.
POINT_STYLES = {**CLASS_STYLES, 'tumor': ('#1a1a1a', CLASS_STYLES['tumor'][1])}


def feature_table_name(feature_set, tile_size, patch_stride):
    """ExtractMRFeatures.py table a feature set reads: voxel, tile_size<N> or patch_stride<N>."""
    return {'stage0': 'voxel', 'stage1b': f'tile_size{tile_size}', 'stage2': f'patch_stride{patch_stride}'}[feature_set]


def load_feature_space(feature_set, table, label_source, mr_norm_dir, base_dir, rabbit_blocks,
                       min_he_coverage=None, min_mr_coverage=None):
    """Every ready block's rows of one table, restricted to feature_set's predictors (shared by all
    blocks). Returns (features float32 array, predictor names, frame of rabbit/block/vx/vy/vz +
    each class's fraction + dominant_class per row). Rows with any non-finite feature or fraction
    are dropped."""
    targets_csv = he_targets_csv_name(table, mr_norm_dir, label_source)
    classes = target_class_names(base_dir, rabbit_blocks, targets_csv)
    fraction_cols = [class_fraction_col(c) for c in classes]
    tables = []
    for rabbit_id, block_num in rabbit_blocks:
        t = load_rabbit_table(rabbit_id, block_num, base_dir, mr_features_csv_name(table, mr_norm_dir),
                              fraction_cols, min_he_coverage=min_he_coverage, min_mr_coverage=min_mr_coverage,
                              targets_csv_name=targets_csv)
        if t is not None:
            tables.append(t)
    missing = sorted(set(map(lambda b: block_label(*b), rabbit_blocks)) - {table_label(t) for t in tables})
    print(f"--- {len(tables)}/{len(rabbit_blocks)} block(s) loaded from {table}"
          + (f"; MISSING: {', '.join(missing)}" if missing else '') + ' ---')
    tables = restrict_tables_to_common_predictors(tables, predictor_standardization(tables))
    tables = select_stage_predictors(tables, feature_set)

    features = np.vstack([t.mr_features for t in tables]).astype(np.float32)
    meta = pd.DataFrame({
        'rabbit': np.concatenate([np.full(len(t.vx), t.rabbit_id) for t in tables]),
        'block': np.concatenate([np.full(len(t.vx), t.block_num) for t in tables]),
        'vx': np.concatenate([t.vx for t in tables]),
        'vy': np.concatenate([t.vy for t in tables]),
        'vz': np.concatenate([t.vz for t in tables]),
        **{c: np.concatenate([t.targets[c] for t in tables]) for c in fraction_cols},
    })
    keep = np.isfinite(features).all(axis=1) & np.isfinite(meta[fraction_cols].to_numpy()).all(axis=1)
    if not keep.all():
        print(f"Dropping {(~keep).sum():,} row(s) with a non-finite feature or class fraction")
    features, meta = features[keep], meta[keep].reset_index(drop=True)
    meta['dominant_class'] = np.array(classes)[meta[fraction_cols].to_numpy().argmax(axis=1)]
    print(f"{len(meta):,} row(s) x {features.shape[1]} {feature_set} feature(s); classes {classes}")
    return features, tables[0].predictor_names, meta, classes


def add_token_positions(meta, base_dir, label_source, mr_norm_dir, patch_stride, tile_size=224, patch=16):
    """Each Stage 2 patch's token slot in its embedded tile ('token_row' along vx = L-R, 'token_col'
    along vy = A-P, 0 .. tile_size/patch - 1) and its tile shift ('shift_x', 'shift_y'). Every slice
    of a block is tiled around the block's H&E centroid (cx, cy) plus the shift, and a patch's row
    voxel is tile corner + slot*patch + (patch-1)//2 (extract_mri_embedding.patch_pixel_center), so
    vx - cx + tile_size//2 - (patch-1)//2 = slot*patch + shift. Stops if any slot or shift falls
    outside its range (e.g. a block tiled with more than one tile per slice)."""
    n_slots = tile_size // patch
    lead = tile_size // 2 - (patch - 1) // 2
    out = []
    for (rabbit_id, block_num), rows in meta.groupby(['rabbit', 'block'], sort=False):
        mr_ref = mr_grid_reference(day3end_mr_dir(base_dir, rabbit_id, mr_norm_dir))
        metadata = load_block_he(rabbit_id, block_num, [label_source], mr_ref)[2]
        rows = rows.copy()
        for axis, centre, slot_col, shift_col in (('vx', 'cx', 'token_row', 'shift_x'),
                                                  ('vy', 'cy', 'token_col', 'shift_y')):
            rel = rows[axis].to_numpy() - metadata[centre] + lead
            rows[slot_col], rows[shift_col] = rel // patch, rel % patch
            if not (rows[slot_col].between(0, n_slots - 1).all() and rows[shift_col].isin(range(0, patch, patch_stride)).all()):
                raise ValueError(f"{block_label(rabbit_id, block_num)}: {axis} doesn't map onto one "
                                 f"{tile_size} tile's {patch}px token grid (slots {sorted(rows[slot_col].unique())}, "
                                 f"shifts {sorted(rows[shift_col].unique())})")
        out.append(rows)
    return pd.concat(out).loc[meta.index]


def standardize(features, rabbits, mode):
    """z-score every feature: 'pooled' = one mean/SD over all rows; 'per_rabbit' = each rabbit's
    rows by that rabbit's own mean/SD (removes each animal's overall offset and scale)."""
    if mode == 'pooled':
        return StandardScaler().fit_transform(features)
    if mode == 'per_rabbit':
        out = np.empty_like(features)
        for rabbit in np.unique(rabbits):
            rows = rabbits == rabbit
            out[rows] = StandardScaler().fit_transform(features[rows])
        return out
    raise ValueError(f"Unknown STANDARDIZE {mode!r}, expected 'pooled' or 'per_rabbit'")


def block_subsample(meta, max_points, seed):
    """Row indices of a random subsample of at most max_points rows, the same fraction from every
    block (so block proportions are kept); every row if there are fewer."""
    if len(meta) <= max_points:
        return np.arange(len(meta))
    rng = np.random.default_rng(seed)
    fraction = max_points / len(meta)
    picks = [rng.choice(idx, size=max(1, round(len(idx) * fraction)), replace=False)
             for idx in meta.groupby(['rabbit', 'block']).indices.values()]
    return np.sort(np.concatenate(picks))


def pca_scores(z, predictor_names, n_components):
    """(scores, explained variance ratio) of a PCA on standardized features. PC signs are arbitrary,
    so PC1 is oriented to increase with T1w CE intensity when that column is among the predictors."""
    n_components = min(n_components, z.shape[1])
    pca = PCA(n_components=n_components, random_state=0)
    scores = pca.fit_transform(z)
    names = list(predictor_names)
    if 'T1w CE Day 3' in names and pca.components_[0, names.index('T1w CE Day 3')] < 0:
        scores[:, 0] *= -1
    return scores, pca.explained_variance_ratio_


def _scatter(ax, xy, order, **kwargs):
    ax.scatter(xy[order, 0], xy[order, 1], s=3, linewidths=0, rasterized=True, **kwargs)


def _style(ax, axis_labels):
    ax.set_xlabel(axis_labels[0], fontsize=8)
    ax.set_ylabel(axis_labels[1], fontsize=8)
    ax.tick_params(labelsize=7, length=0)
    ax.spines[['top', 'right']].set_visible(False)


def plot_by_rabbit(xy, meta, axis_labels, title):
    """One panel per rabbit: that rabbit's points in colour over everyone else's in grey."""
    rabbits = sorted(meta['rabbit'].unique())
    n_cols = 4
    n_rows = int(np.ceil(len(rabbits) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.0 * n_rows), sharex=True, sharey=True,
                             squeeze=False, layout='constrained')
    for ax, rabbit in zip(axes.flat, rabbits):
        mine = (meta['rabbit'] == rabbit).to_numpy()
        _scatter(ax, xy, np.flatnonzero(~mine), color=BACKGROUND_COLOR)
        _scatter(ax, xy, np.flatnonzero(mine), color=HIGHLIGHT_COLOR, alpha=0.6)
        blocks = sorted(meta.loc[mine, 'block'].unique())
        ax.set_title(f"R{rabbit} (B{', B'.join(map(str, blocks))}, n={mine.sum():,})", fontsize=9, loc='left')
        _style(ax, axis_labels)
    for ax in list(axes.flat)[len(rabbits):]:
        ax.set_visible(False)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11)
    return fig


def class_colormap(cls):
    """Single-hue sequential ramp for one class's fraction: recessive light grey -> class colour."""
    return LinearSegmentedColormap.from_list(cls, ['#ecebe8', POINT_STYLES[cls][0]])


def plot_by_class(xy, meta, classes, axis_labels, title, seed):
    """Dominant class (categorical) and each class's fraction (0-1, sequential), one panel each.
    Points are drawn in a random order so no block or class is systematically on top."""
    order = np.random.default_rng(seed).permutation(len(meta))
    fig, axes = plt.subplots(1, len(classes) + 1, figsize=(3.4 * (len(classes) + 1), 3.4), sharex=True,
                             sharey=True, squeeze=False, layout='constrained')
    ax = axes[0, 0]
    for cls in classes:
        rows = order[(meta['dominant_class'].to_numpy()[order] == cls)]
        _scatter(ax, xy, rows, color=POINT_STYLES[cls][0], alpha=0.6,
                 label=f"{CLASS_LABELS.get(cls, cls)} ({len(rows):,})")
    ax.set_title('Dominant class', fontsize=9, loc='left')
    ax.legend(fontsize=7, markerscale=4, frameon=False, loc='best')
    _style(ax, axis_labels)
    for ax, cls in zip(axes[0, 1:], classes):
        sc = ax.scatter(xy[order, 0], xy[order, 1], c=meta[class_fraction_col(cls)].to_numpy()[order],
                        cmap=class_colormap(cls), vmin=0, vmax=1, s=3, linewidths=0, rasterized=True)
        fig.colorbar(sc, ax=ax, shrink=0.8).ax.tick_params(labelsize=7)
        ax.set_title(f'{CLASS_LABELS.get(cls, cls)} fraction', fontsize=9, loc='left')
        _style(ax, axis_labels)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11)
    return fig


def plot_by_position(xy, meta, axis_labels, title, seed, n_slots=14):
    """Stage 2: token row (L-R) and token column (A-P) of each patch inside its 224 tile."""
    order = np.random.default_rng(seed).permutation(len(meta))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharex=True, sharey=True, layout='constrained')
    for ax, col, label in zip(axes, ('token_row', 'token_col'), ('Token row in tile (L-R)', 'Token column in tile (A-P)')):
        sc = ax.scatter(xy[order, 0], xy[order, 1], c=meta[col].to_numpy()[order], cmap='Blues', vmin=-2,
                        vmax=n_slots - 1, s=3, linewidths=0, rasterized=True)
        fig.colorbar(sc, ax=ax, shrink=0.8, ticks=range(0, n_slots, 2)).ax.tick_params(labelsize=7)
        ax.set_title(label, fontsize=9, loc='left')
        _style(ax, axis_labels)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11)
    return fig


if __name__ == '__main__':
    BASE_DIR = rabbit_data_dir()  # this machine's ceph mount (Mac or mara)
    RABBIT_BLOCKS = load_ready_rabbit_blocks()
    # Which MR features to embed:
    #   'stage0'  = raw MR per voxel (5 contrasts; PCA is the useful view, UMAP adds little);
    #   'stage1b' = tile-mean MR + radiomics per TILE1B_SIZE tile;
    #   'stage2'  = RadioDino patch embeddings (also coloured by patch position in the 224 tile).
    FEATURE_SET = 'stage0'
    TILE1B_SIZE = 7  # stage1b only: one of ExtractMRFeatures.py's TILE1B_SIZES (3, 7, 11, 16)
    PATCH_STRIDE = 4  # stage2 only: must match ExtractMRFeatures.py's PATCH_STRIDE
    # Stage 2 patch coverage filters, as in PatchEmbeddingPredAndAnalysis.py.
    STAGE2_MIN_HE_COVERAGE = 0.5
    STAGE2_MIN_MR_COVERAGE = 0.5
    # H&E labels the points are coloured by, one of: 'R3_softmax', 'R4_softmax', 'R4_4class_softmax'.
    LABEL_SOURCE = 'R4_4class_softmax'
    MR_NORM_DIR = 'Normalized_method2'  # must match ExtractMRFeatures.py's MR_NORM_DIR
    # 'pooled' = z-score each feature over all rabbits together; 'per_rabbit' = by each rabbit's
    # own mean/SD. Compare the two: if rabbit groupings vanish with 'per_rabbit' while class
    # structure stays, the animals differ mainly by an overall offset/scale (a normalization issue).
    STANDARDIZE = 'pooled'
    # Run folder the outputs go in: RadPathPredictions/<LABEL_SOURCE>_<MR_NORM_DIR>_<N_BLOCKS>blocks/
    # feature_space/<feature set>_<STANDARDIZE>/ (figures + a scores CSV for re-plotting).
    N_BLOCKS = 16
    MAX_POINTS = 50000  # random subsample (same fraction per block) for PCA/UMAP and the plots
    N_PCS = 10  # PCs saved to the scores CSV
    UMAP_INPUT_PCS = 50  # UMAP runs on this many PCs when there are more features than that (Stage 2)
    RUN_UMAP = True
    UMAP_N_NEIGHBORS = 30
    UMAP_MIN_DIST = 0.1
    SEED = 0
    SHOW_FIGURES = False  # False = save figures only

    table = feature_table_name(FEATURE_SET, TILE1B_SIZE, PATCH_STRIDE)
    coverage = (STAGE2_MIN_HE_COVERAGE, STAGE2_MIN_MR_COVERAGE) if FEATURE_SET == 'stage2' else (None, None)
    features, predictor_names, meta, classes = load_feature_space(FEATURE_SET, table, LABEL_SOURCE, MR_NORM_DIR,
                                                                  BASE_DIR, RABBIT_BLOCKS, *coverage)
    if FEATURE_SET == 'stage2':
        meta = add_token_positions(meta, BASE_DIR, LABEL_SOURCE, MR_NORM_DIR, PATCH_STRIDE)

    z = standardize(features, meta['rabbit'].to_numpy(), STANDARDIZE)
    picked = block_subsample(meta, MAX_POINTS, SEED)
    z, meta = z[picked], meta.iloc[picked].reset_index(drop=True)
    print(f"{len(meta):,} row(s) after subsampling to at most {MAX_POINTS:,}")

    scores, explained = pca_scores(z, predictor_names, max(N_PCS, UMAP_INPUT_PCS))
    pc_labels = [f'PC{k + 1} ({100 * e:.1f}%)' for k, e in enumerate(explained)]
    print('Explained variance, first 10 PCs: ' + ', '.join(f'{100 * e:.1f}%' for e in explained[:10]))
    views = {'pc1_pc2': (scores[:, [0, 1]], (pc_labels[0], pc_labels[1])),
             'pc1_pc3': (scores[:, [0, 2]], (pc_labels[0], pc_labels[2]))}
    if RUN_UMAP:
        umap_input = scores[:, :UMAP_INPUT_PCS] if z.shape[1] > UMAP_INPUT_PCS else z
        print(f"UMAP on {umap_input.shape[1]} dimension(s) x {len(umap_input):,} row(s) ...")
        coords = umap.UMAP(n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST,
                           random_state=SEED).fit_transform(umap_input)
        views['umap'] = (coords, ('UMAP 1', 'UMAP 2'))

    set_label = FEATURE_SET + (f'_tile{TILE1B_SIZE}' if FEATURE_SET == 'stage1b' else '')
    out_dir = os.path.join(prediction_run_dir(LABEL_SOURCE, MR_NORM_DIR) + f'_{N_BLOCKS}blocks',
                           'feature_space', f'{set_label}_{STANDARDIZE}')
    os.makedirs(out_dir, exist_ok=True)
    saved = meta.copy()
    for k in range(min(N_PCS, scores.shape[1])):
        saved[f'PC{k + 1}'] = scores[:, k]
    if RUN_UMAP:
        saved['umap1'], saved['umap2'] = views['umap'][0].T
    saved.to_csv(os.path.join(out_dir, 'scores.csv'), index=False, float_format='%.5g')
    pd.Series(explained, index=[f'PC{k + 1}' for k in range(len(explained))],
              name='explained_variance_ratio').to_csv(os.path.join(out_dir, 'pca_explained_variance.csv'),
                                                      index_label='component')

    subtitle = (f'{set_label} MR features, {STANDARDIZE} z-score, {len(meta):,} points, '
                f'{meta["block"].groupby(meta["rabbit"]).nunique().sum()} blocks, labels {LABEL_SOURCE}')
    for view, (xy, axis_labels) in views.items():
        name = view.upper().replace('_', ' vs ') if view != 'umap' else 'UMAP'
        figs = {'by_rabbit': plot_by_rabbit(xy, meta, axis_labels, f'{name} by rabbit\n{subtitle}'),
                'by_class': plot_by_class(xy, meta, classes, axis_labels, f'{name} by H&E class\n{subtitle}', SEED)}
        if FEATURE_SET == 'stage2':
            figs['by_position'] = plot_by_position(xy, meta, axis_labels,
                                                   f'{name} by patch position in the 224 tile\n{subtitle}', SEED)
        for kind, fig in figs.items():
            fig.savefig(os.path.join(out_dir, f'{view}_{kind}.png'), dpi=200, bbox_inches='tight')
            plt.show() if SHOW_FIGURES else plt.close(fig)
    print(f"Saved figures, scores.csv and pca_explained_variance.csv to {out_dir}")
