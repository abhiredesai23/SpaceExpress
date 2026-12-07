"""Plot complete section-specific TF-TG maps across four source_d versions (CPU only).

Default: ten shared candidates ranked by minimum Moran I across the four groups.
--all plots every shared candidate; add --modeled for every evaluated pair and --by-tg for target folders. All cells are shown without interpolation.
Each edge uses one un-clipped color scale across its four panels.
"""
import argparse
import zipfile
import zlib
import hashlib
import itertools
import json
from pathlib import Path
import re
from types import SimpleNamespace

import anndata as ad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

GROUPS = ('02', '022', '038', '043')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def result_groups(root, section='f2'):
    manifest = Path(root)/'partitions/manifest.json'
    if manifest.exists():
        records = json.loads(manifest.read_text())
        labels = tuple(sorted({str(r['source_d']) for r in records if r.get('source') == section}))
        if len(labels) != 4:
            raise ValueError(f'Expected four {section} source_d groups in the partition manifest')
        return labels
    if section != 'f2':
        raise ValueError('A partition manifest is required for non-f2 plots')
    return GROUPS


def selected_edges(root, modeled=False, groups=GROUPS):
    filename = 'all_edges_by_source_d.csv' if modeled else 'spatial_candidates_shared_all_four.csv'
    path = root/'spatial_comparison'/filename
    edges = pd.read_csv(path, dtype={'TF': str, 'TG': str})
    required = ['TF', 'TG'] + [f'moran_I_{g}' for g in groups]
    if edges.empty or not set(required).issubset(edges):
        raise ValueError(f'Need nonempty edge table with four Moran scores: {path}')
    if edges[['TF', 'TG']].isna().any().any() or edges.duplicated(['TF', 'TG']).any():
        raise ValueError('Missing or duplicate TF-TG identities')
    scores = edges[[f'moran_I_{g}' for g in groups]].to_numpy(float)
    if np.isinf(scores).any() or (not modeled and not np.isfinite(scores).all()):
        raise ValueError('Invalid candidate Moran scores')
    edges['minimum_moran_I'] = scores.min(axis=1)
    return edges.sort_values(['minimum_moran_I', 'TF', 'TG'], ascending=[False, True, True]).reset_index(drop=True)


def boolean_column(frame, name):
    values = frame[name].astype(str).str.lower()
    if not values.isin(['true', 'false']).all():
        raise ValueError(f'Expected explicit true/false values in {name}')
    return values.eq('true')


def target_tf_counts(root, groups):
    frame = pd.read_csv(root/'spatial_comparison/all_edges_by_source_d.csv', dtype={'TF': str, 'TG': str})
    if frame.duplicated(['TF', 'TG']).any():
        raise ValueError('Duplicate modeled TF-TG pairs')
    records = []
    for tg, rows in frame.groupby('TG', sort=True):
        shared = rows.loc[boolean_column(rows, 'candidate_in_all_four'), 'TF'].drop_duplicates().sort_values()
        record = {'TG': tg, 'modeled_TFs': rows.TF.nunique(),
                  'shared_spatial_candidate_TFs': len(shared),
                  'modeled_TF_list': ';'.join(sorted(rows.TF.unique())),
                  'shared_spatial_candidate_TF_list': ';'.join(shared)}
        for group in groups:
            record[f'spatial_candidate_TFs_{group}'] = rows.loc[boolean_column(rows, f'candidate_{group}'), 'TF'].nunique()
        records.append(record)
    return pd.DataFrame(records)


def safe_name(value):
    clean = re.sub(r'[^A-Za-z0-9._-]+', '_', str(value)).strip(' .') or 'gene'
    if clean != str(value) or len(clean) > 80:
        clean = clean[:65] + '_' + hashlib.sha256(str(value).encode()).hexdigest()[:10]
    if clean.upper() in {'CON', 'PRN', 'AUX', 'NUL', 'COM1', 'LPT1'}:
        clean = 'gene_' + clean
    return clean


def render_tf_counts(counts, destination, dpi):
    counts = counts.sort_values(['shared_spatial_candidate_TFs', 'TG'], ascending=[False, True])
    fig, axes = plt.subplots(1, 2, figsize=(12, max(5, len(counts)*0.28)), sharey=True, layout='constrained')
    try:
        y = np.arange(len(counts))
        axes[0].barh(y, counts.modeled_TFs, color='#527aab')
        axes[1].barh(y, counts.shared_spatial_candidate_TFs, color='#40a480')
        for ax, title in zip(axes, ['TFs evaluated per target', 'TFs shared as spatial candidates in all four groups']):
            ax.set_title(title, fontsize=11)
            ax.set_xlabel('Number of unique TFs')
            ax.set_yticks(y, counts.TG)
            ax.set_xlim(0, max(1, int(counts.modeled_TFs.max()))*1.05)
        axes[0].invert_yaxis()
        fig.savefig(destination, dpi=dpi)
    finally:
        plt.close(fig)


def load_group(root, group, edges, cache, section="f2"):
    partition = root/'partitions'/f'{section}_source_d_{group}.h5ad'
    data = ad.read_h5ad(partition, backed='r')
    try:
        if (not len(data.obs) or not data.obs['source'].astype(str).eq(section).all()
                or not data.obs['source_d'].astype(str).eq(group).all()):
            raise ValueError(f'Wrong source labels in {partition}')
        ids = data.obs_names.astype(str).tolist()
        coords = data.obs[['x', 'y']].to_numpy(float)
    finally:
        data.file.close()
    if not np.isfinite(coords).all() or len(np.unique(coords, axis=0)) != len(coords):
        raise ValueError(f'Invalid or repeated spatial coordinates in {group}')
    print(f'source_d={group}: checking {len(ids):,} result files...', flush=True)
    folder = root/f'source_d_{group}'/f'stage2/epochs_150/{section}'
    files = [folder/f'cell_{i:06d}.npz' for i in range(len(ids))]
    digest = hashlib.sha256(json.dumps({'ids': ids, 'coords': coords.tolist(),
        'edges': edges[['TF', 'TG']].values.tolist()}).encode())
    for path in files:
        if not path.is_file():
            raise ValueError(f'Missing result; plotting requires complete groups: {path}')
        stat = path.stat()
        digest.update(f'{path.name}:{stat.st_size}:{stat.st_mtime_ns}\n'.encode())
    signature = digest.hexdigest()
    matrix_path, meta_path = cache/f'{group}.npy', cache/f'{group}.json'
    try:
        metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    except json.JSONDecodeError:
        metadata = {}
    if (matrix_path.exists() and metadata.get('signature') == signature
            and metadata.get('matrix_sha256') == file_sha256(matrix_path)):
        matrix = np.load(matrix_path, mmap_mode='r', allow_pickle=False)
        if matrix.shape == (len(ids), len(edges)) and np.isfinite(matrix).all():
            print(f'source_d={group}: using cached weights for all {len(ids):,} cells', flush=True)
            return {'xy': coords, 'weights': matrix}
        matrix._mmap.close()
    temporary = cache/f'{group}.partial.npy'
    matrix = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32, shape=(len(ids), len(edges)))
    try:
        schema = None
        for i, path in enumerate(files):
            try:
                # Explicit ownership also closes the raw handle on malformed ZIP construction.
                with path.open('rb') as handle, np.load(handle, allow_pickle=False) as saved:
                    tfs, tgs = saved['TF'].astype(str).tolist(), saved['TG'].astype(str).tolist()
                    if schema is None:
                        schema = (tfs, tgs)
                        tf_index, tg_index = {name: j for j, name in enumerate(tfs)}, {name: j for j, name in enumerate(tgs)}
                        try:
                            columns = np.asarray([tf_index[g] for g in edges.TF])
                            rows = np.asarray([tg_index[g] for g in edges.TG])
                        except KeyError as exc:
                            raise ValueError(f'Candidate gene absent from fitted model: {exc}') from exc
                    weights = saved['weights']
                    if (schema != (tfs, tgs) or str(saved['cell_id']) != ids[i]
                            or weights.shape != (len(tgs), len(tfs)) or int(saved['epochs']) != 150
                            or not np.isfinite(weights).all()
                            or not np.array_equal(np.asarray([float(saved['x']), float(saved['y'])]), coords[i])):
                        raise ValueError(f'Mismatched/invalid saved result: {path}')
                    matrix[i] = weights[rows, columns]
            except (OSError, ValueError, KeyError, EOFError, TypeError, zipfile.BadZipFile, zlib.error) as exc:
                raise ValueError(
                    f'Cannot plot source_d={group}, cell index {i}: {path}\n'
                    f'{type(exc).__name__}: {exc}\n'
                    'No cells were skipped. Run: '
                    f'python repair_section_results.py --section {section} --run-root "{root}" --repair'
                ) from exc
            if (i+1) % 1000 == 0 or i+1 == len(ids):
                print(f'source_d={group}: loaded {i+1:,}/{len(ids):,} cell files', flush=True)
        matrix.flush()
    finally:
        matrix._mmap.close()
    temporary.replace(matrix_path)
    meta_path.write_text(json.dumps({'signature': signature, 'matrix_sha256': file_sha256(matrix_path), 'cells': len(ids), 'edges': len(edges)}, indent=2)+'\n')
    return {'xy': coords, 'weights': np.load(matrix_path, mmap_mode='r', allow_pickle=False)}


def coordinate_orders(groups):
    reference = pd.MultiIndex.from_arrays(groups[next(iter(groups))]['xy'].T)
    orders = {}
    for group in groups:
        keys = pd.MultiIndex.from_arrays(groups[group]['xy'].T)
        order = keys.get_indexer(reference)
        if len(keys) != len(reference) or (order < 0).any():
            raise ValueError('source_d versions do not have exactly matching spatial locations')
        orders[group] = order
    return orders


def agreement_table(groups, edges, orders):
    table = edges[['TF', 'TG']].copy()
    for left, right in itertools.combinations(groups, 2):
        corr = np.full(len(edges), np.nan)
        for first in range(0, len(edges), 64):
            last = min(first+64, len(edges))
            a = np.array(groups[left]['weights'][orders[left], first:last], dtype=float, copy=True)
            b = np.array(groups[right]['weights'][orders[right], first:last], dtype=float, copy=True)
            a -= a.mean(axis=0)
            b -= b.mean(axis=0)
            denominator = np.sqrt(np.einsum('ij,ij->j', a, a)*np.einsum('ij,ij->j', b, b))
            np.divide(np.einsum('ij,ij->j', a, b), denominator, out=corr[first:last], where=denominator > 0)
        table[f'pearson_{left}_vs_{right}'] = corr
    table['minimum_pairwise_pearson'] = table.iloc[:, 2:].min(axis=1, skipna=False)
    return table


def render_edge(edge, column, groups, destination, pdf=False, dpi=180, section="f2", modeled=False, display_group=None):
    low = min(float(groups[g]['weights'][:, column].min()) for g in groups)
    high = max(float(groups[g]['weights'][:, column].max()) for g in groups)
    if low == high:
        delta = max(abs(low)*1e-6, 1e-6)
        low, high = low-delta, high+delta
    norm = Normalize(vmin=low, vmax=high)
    all_xy = np.concatenate([groups[g]['xy'] for g in groups])
    lower, upper = all_xy.min(axis=0), all_xy.max(axis=0)
    padding = np.maximum((upper-lower)*0.03, 1.)
    shown = groups if display_group is None else {display_group: groups[display_group]}
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), layout='constrained') if display_group is None else plt.subplots(1, 1, figsize=(6, 7), layout='constrained', squeeze=False)
    try:
        for ax, group in zip(axes.flat, shown):
            xy = groups[group]['xy']
            points = ax.scatter(xy[:, 0], xy[:, 1], c=groups[group]['weights'][:, column],
                                cmap='viridis', norm=norm, s=3, linewidths=0, rasterized=True)
            ax.set_title(f'{section} | source_d={group} | {len(xy):,} cells\nMoran I = {getattr(edge, "moran_I_"+group):.3f}', fontsize=10)
            ax.set_xlim(lower[0]-padding[0], upper[0]+padding[0])
            ax.set_ylim(lower[1]-padding[1], upper[1]+padding[1])
            ax.set_aspect('equal', adjustable='box')
            ax.set_xlabel('Spatial x (source coordinates)')
            ax.set_ylabel('Spatial y (source coordinates)')
        fig.colorbar(points, ax=list(axes.flat), label='Inferred TF-TG edge weight (scale shared across source_d groups)', shrink=0.8)
        label = 'Modeled TF-TG edge; exploratory, no significance test' if modeled else 'Shared spatial candidate; exploratory, no significance test'
        fig.suptitle(f'{edge.TF} → {edge.TG}\n{label}', fontsize=13)
        temporary = destination.with_name(destination.stem + '.partial.png')
        fig.savefig(temporary, dpi=dpi)
        temporary.replace(destination)
        if pdf:
            pdf_path = destination.with_suffix('.pdf')
            temporary_pdf = destination.with_name(destination.stem + '.partial.pdf')
            fig.savefig(temporary_pdf, dpi=dpi)
            temporary_pdf.replace(pdf_path)
    finally:
        plt.close(fig)
    return low, high


def render_or_reuse(edge, column, groups, destination, signature, pdf, dpi, section, modeled, display_group=None):
    marker = destination.with_suffix('.plot.json')
    try:
        previous = json.loads(marker.read_text()) if marker.exists() else {}
    except json.JSONDecodeError:
        previous = {}
    if (previous.get('signature') == signature and destination.is_file()
            and previous.get('png_sha256') == file_sha256(destination)
            and (not pdf or (destination.with_suffix('.pdf').is_file()
                 and previous.get('pdf_sha256') == file_sha256(destination.with_suffix('.pdf'))))):
        return previous['color_min'], previous['color_max'], True
    low, high = render_edge(edge, column, groups, destination, pdf, dpi, section, modeled, display_group)
    metadata = {'signature': signature, 'TF': edge.TF, 'TG': edge.TG,
                'color_min': low, 'color_max': high, 'png_sha256': file_sha256(destination)}
    if pdf:
        metadata['pdf_sha256'] = file_sha256(destination.with_suffix('.pdf'))
    temporary = marker.with_suffix('.partial.json')
    temporary.write_text(json.dumps(metadata, indent=2)+'\n')
    temporary.replace(marker)
    return low, high, False


def plot(root, top=10, all_edges=False, pdf=False, output=None, dpi=180, section="f2", modeled=False, by_tg=False, source_d_output=None):
    root = Path(root).resolve()
    labels = result_groups(root, section)
    edges = selected_edges(root, modeled=modeled, groups=labels)
    edge_hash = hashlib.sha256(json.dumps(edges[['TF', 'TG']].values.tolist()).encode()).hexdigest()[:16]
    cache = root/'spatial_plot_cache'/edge_hash
    cache.mkdir(parents=True, exist_ok=True)
    name = ('all_modeled' if modeled else 'all_shared') if all_edges else f'preview_{top}'
    if by_tg:
        name += '_by_TG'
    out = Path(output).resolve() if output else root/'spatial_plots'/name
    out.mkdir(parents=True, exist_ok=True)
    selected = edges if all_edges else edges.head(top)
    selected.to_csv(out/'plotted_edges.csv', index=False)
    if (root/'spatial_comparison/all_edges_by_source_d.csv').exists():
        counts = target_tf_counts(root, labels)
        counts['plotted_TFs'] = counts.TG.map(selected.groupby('TG').TF.nunique()).fillna(0).astype(int)
        counts.to_csv(out/'tf_counts_per_TG.csv', index=False)
        render_tf_counts(counts, out/'TF_counts_per_TG.png', dpi)
        if source_d_output:
            for group in labels:
                group_out = Path(source_d_output).resolve()/f'source_d_{group}'
                group_out.mkdir(parents=True, exist_ok=True)
                table = counts[['TG', 'modeled_TFs', f'spatial_candidate_TFs_{group}']].rename(
                    columns={f'spatial_candidate_TFs_{group}': 'spatial_candidate_TFs'})
                table.to_csv(group_out/'tf_counts_per_TG.csv', index=False)
                fig, ax = plt.subplots(figsize=(10, max(5, len(table)*.28)), layout='constrained')
                y = np.arange(len(table))
                ax.barh(y-.18, table.modeled_TFs, height=.36, label='Modeled TFs')
                ax.barh(y+.18, table.spatial_candidate_TFs, height=.36, label='Exploratory spatial candidates')
                ax.set_yticks(y, table.TG)
                ax.invert_yaxis()
                ax.set_xlabel('Number of unique TFs')
                ax.set_title(f'{section} source_d={group}: TFs per TG')
                ax.legend()
                fig.savefig(group_out/'TF_counts_per_TG.png', dpi=dpi)
                plt.close(fig)
                for tg in table.TG:
                    folder = group_out/safe_name(tg)
                    folder.mkdir(exist_ok=True)
                    table[table.TG.eq(tg)].to_csv(folder/'TF_counts.csv', index=False)
        if by_tg:
            for tg in counts.TG:
                folder = out/safe_name(tg)
                folder.mkdir(exist_ok=True)
                counts[counts.TG.eq(tg)].to_csv(folder/'TF_counts.csv', index=False)
                selected[selected.TG.eq(tg)].to_csv(folder/'TF_TG_edges.csv', index=False)

    groups = {}
    try:
        for group in labels:
            groups[group] = load_group(root, group, edges, cache, section)
        orders = coordinate_orders(groups)
        agreement_table(groups, edges, orders).to_csv(out/'matched_location_agreement.csv', index=False)
        input_signatures = {g: json.loads((cache/f'{g}.json').read_text()) for g in labels}
        records = []
        for number, values in enumerate(selected.to_dict("records"), 1):
            edge = SimpleNamespace(**values)
            safe = re.sub(r'[^A-Za-z0-9._-]+', '_', f'{edge.TF}__{edge.TG}')[:160]
            folder = out/safe_name(edge.TG) if by_tg else out
            folder.mkdir(exist_ok=True)
            destination = folder/f'{number:05d}_{safe}.png'
            signature = hashlib.sha256(json.dumps({'inputs': input_signatures, 'edge': values,
                'section': section, 'modeled': modeled, 'pdf': pdf, 'dpi': dpi, 'renderer': 1}, sort_keys=True).encode()).hexdigest()
            low, high, reused = render_or_reuse(edge, number-1, groups, destination, signature, pdf, dpi, section, modeled)
            if source_d_output:
                for group in labels:
                    single_folder = Path(source_d_output).resolve()/f'source_d_{group}'/safe_name(edge.TG)
                    single_folder.mkdir(parents=True, exist_ok=True)
                    single_signature = hashlib.sha256((signature+'|single|'+group).encode()).hexdigest()
                    render_or_reuse(edge, number-1, groups, single_folder/destination.name,
                                    single_signature, pdf, dpi, section, modeled, display_group=group)
            records.append({'TF': edge.TF, 'TG': edge.TG, 'figure': str(destination.relative_to(out)),
                            'color_min': low, 'color_max': high})
            print(f'{"Reused" if reused else "Plotted"} {number}/{len(selected)}: {destination.name}', flush=True)
        summary = {'figures': len(records), 'section': section, 'groups': labels,
                   'cells_per_group': {g: len(groups[g]['xy']) for g in groups},
                   'selection': ('all modeled edges' if modeled else 'shared exploratory spatial candidates') + '; ordered by minimum Moran I across groups',
                   'color_scale': 'full raw-weight range shared across four panels per edge; no clipping; scales differ between edges',
                   'coordinates': 'source x/y, equal axes, y increasing upward; no interpolation',
                   'agreement': 'Pearson correlation of raw edge weights at exactly matched spatial coordinates; descriptive, not a significance test',
                   'maps': records}
        (out/'plot_manifest.json').write_text(json.dumps(summary, indent=2)+'\n')
        print(f'Figures saved in {out}', flush=True)
        return out
    finally:
        for item in groups.values():
            item['weights']._mmap.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--section', default='f2')
    parser.add_argument('--run-root', help='Default: results/SECTION_by_source_d')
    parser.add_argument('--modeled', action='store_true', help='Plot all evaluated TF-TG pairs rather than only shared spatial candidates')
    parser.add_argument('--by-tg', action='store_true', help='Give each target gene its own folder and TF-count summary')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--top', type=int, default=10)
    selection.add_argument('--all', action='store_true')
    parser.add_argument('--pdf', action='store_true', help='Also save PDF versions')
    parser.add_argument('--output-dir')
    parser.add_argument('--dpi', type=int, default=180)
    args = parser.parse_args()
    if args.top < 1 or args.dpi < 50:
        parser.error('top must be positive and dpi at least 50')
    plot(args.run_root or f'results/{args.section}_by_source_d', args.top, args.all, args.pdf, args.output_dir, args.dpi, args.section, args.modeled, args.by_tg)
