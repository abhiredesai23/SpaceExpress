"""SpaceExpress Figure 4-style B/D/E pilot using raw SVGRN edge weights.
Visualization adapted from MIT SpaceExpress utils.plot_DSE/gam; no DSE testing,
expression rescaling, anatomical labels, or SVGRN retraining is performed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_f2_source_d import load_group, selected_edges, file_sha256

TARGETS = ['5-HT2alpha', 'Oa1', 'mGlutR1', 'Dop3', 'nAChRa7', '5-ht7', '5-HT2beta']
ALIASES = {'5-HT2alpha': ['LOC411323'], 'Dop3': ['LOC408995'],
           'nAChRa7': ['nAChRalpha7', 'nAChRα7']}
GROUPS = ['02', '022', '038', '043']

def norm(s):
    return re.sub('[^a-z0-9]', '', str(s).lower().replace('α', 'alpha').replace('β', 'beta'))

def resolve(target, modeled):
    keys = {norm(x) for x in [target] + ALIASES.get(target, [])}
    matches = sorted(x for x in modeled if norm(x) in keys)
    if len(matches) > 1:
        raise ValueError(f'Ambiguous target {target}: {matches}; resolve explicitly')
    return matches[0] if matches else None

def safe(s):
    return re.sub(r'[^A-Za-z0-9._-]', '_', str(s))

def save(fig, stem, pdf):
    fig.savefig(str(stem) + '.png', dpi=160, bbox_inches='tight')
    if pdf:
        fig.savefig(str(stem) + '.pdf', dpi=160, bbox_inches='tight')
    plt.close(fig)

def smooth(x, y, grid):
    # Same univariate 15-spline LinearGAM used by upstream SpaceExpress gam().
    from pygam import LinearGAM, s
    if np.ptp(x) == 0:
        raise ValueError('Constant intrinsic coordinate cannot support a curve')
    return LinearGAM(s(0, n_splines=15)).fit(x[:, None], y).predict(grid[:, None])

def main(args):
    root = Path(args.results).resolve()
    graphs = root / 'spaceexpress_f2_s18'
    aligned = graphs / 'shared_alignment'
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'completion.json').unlink(missing_ok=True)
    status = json.loads((aligned / 'alignment_status.json').read_text())
    for name, digest in status['output_hashes'].items():
        if file_sha256(aligned / name) != digest:
            raise ValueError(f'Changed alignment file: {name}')
    manifest = json.loads((aligned / 'run_manifest.json').read_text())
    for section in ['f2', 's18']:
        for name, key in [('nodes.csv', 'nodes_sha256'), ('cell_mapping.csv', 'mapping_sha256')]:
            if file_sha256(graphs / section / name) != manifest['inputs'][section][key]:
                raise ValueError(f'Graph identity changed: {section}/{name}')
    coords = {s: pd.read_csv(aligned / f'{s}_coordinates.csv', float_precision='round_trip').sort_values('node_id') for s in ['f2', 's18']}
    mappings = {s: pd.read_csv(graphs / s / 'cell_mapping.csv', dtype={'source_d': str}) for s in coords}
    with np.load(aligned / 'support.npz', allow_pickle=False) as z:
        masks = {'f2': z['supported_f2'].astype(bool), 's18': z['supported'].astype(bool)}
    for section, c in coords.items():
        if c.node_id.tolist() != list(range(len(c))) or masks[section].shape != (len(c),) or not masks[section].any():
            raise ValueError(f'Invalid coordinate ordering or support: {section}')
        if not np.isfinite(c[['x', 'y'] + [f'intrinsic_{d}' for d in range(1, 5)]].to_numpy()).all():
            raise ValueError(f'Nonfinite coordinates: {section}')
    full = {s: selected_edges(root / f'{s}_by_source_d', modeled=True, groups=GROUPS) for s in coords}
    common = set(full['f2'].TG) & set(full['s18'].TG)
    report = []
    for target in args.targets:
        tg = resolve(target, common)
        report.append(dict(requested_TG=target, modeled_TG=tg or '', status='available' if tg else 'not modeled in both sections; alias may need verification'))
    pd.DataFrame(report).to_csv(out / 'target_availability.csv', index=False)
    available = [r for r in report if r['modeled_TG']]
    print(pd.DataFrame(report).to_string(index=False), flush=True)
    if not available:
        raise ValueError('No requested TGs resolved. Inspect target_availability.csv; missing targets require verified aliases or new fits.')
    # B is shared by every edge: actual intrinsic dimensions, not the PCA display.
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), layout='constrained')
    for d in range(1, 5):
        col = f'intrinsic_{d}'
        lo = min(c[col].min() for c in coords.values())
        hi = max(c[col].max() for c in coords.values())
        for row, (section, c) in enumerate(coords.items()):
            ax = axes[row, d-1]
            p = ax.scatter(c.x, c.y, c=c[col], s=2, cmap='viridis', vmin=lo, vmax=hi, rasterized=True)
            ax.set_aspect('equal'); ax.set_title(f'{section}: intrinsic dimension {d}')
            fig.colorbar(p, ax=ax, shrink=.7)
    fig.suptitle('B: shared intrinsic coordinates; exploratory alignment')
    save(fig, out / 'B_shared_embedding_dimensions', args.pdf)
    total = 0
    for record in available:
        tg = record['modeled_TG']; folder = out / safe(record['requested_TG']); folder.mkdir(exist_ok=True)
        shared_tfs = sorted(set(full['f2'].loc[full['f2'].TG.eq(tg), 'TF']) & set(full['s18'].loc[full['s18'].TG.eq(tg), 'TF']))
        edges = pd.DataFrame({'TF': shared_tfs, 'TG': tg})
        if edges.empty:
            raise ValueError(f'No shared TFs for {tg}')
        arrays = {}; ranking = edges.copy()
        for section in coords:
            arrays[section] = {}
            for group in GROUPS:
                table = full[section]
                tag = hashlib.sha256(json.dumps(table[['TF','TG']].values.tolist()).encode()).hexdigest()[:16]
                cache = root / f'{section}_by_source_d/spatial_plot_cache' / tag
                use = table
                lookup = {(r.TF, r.TG): i for i, r in enumerate(table.itertuples())}
                columns = [lookup[(tf, tg)] for tf in shared_tfs]
                if not (cache / f'{group}.npy').exists():
                    use = edges; columns = list(range(len(edges)))
                    tag = hashlib.sha256(json.dumps(edges.values.tolist()).encode()).hexdigest()[:16]
                    cache = root / f'{section}_by_source_d/top_tf_weight_cache' / tag
                cache.mkdir(parents=True, exist_ok=True)
                item = load_group(root / f'{section}_by_source_d', group, use, cache, section)
                mapping = mappings[section].loc[mappings[section].source_d.eq(group)].sort_values('node_id')
                if mapping.node_id.tolist() != list(range(len(coords[section]))):
                    raise ValueError('Incomplete embedding-to-cell mapping')
                order = mapping.cell_index.to_numpy(int)
                np.testing.assert_allclose(item['xy'][order], coords[section][['x','y']], rtol=2e-15, atol=2e-15)
                a = np.asarray(item['weights'][np.ix_(order, columns)], dtype=float)
                if not np.isfinite(a).all(): raise ValueError('Nonfinite edge weights')
                if hasattr(item['weights'], '_mmap'):
                    item['weights']._mmap.close()
                arrays[section][group] = a
                ranking[f'mean_{section}_{group}'] = a[masks[section]].mean(axis=0)
        for section in coords:
            ranking[f'mean_{section}'] = ranking[[f'mean_{section}_{g}' for g in GROUPS]].mean(axis=1)
        ranking['balanced_mean_weight'] = ranking[['mean_f2', 'mean_s18']].mean(axis=1)
        ranking = ranking.sort_values(['balanced_mean_weight','TF'], ascending=[False,True])
        ranking.insert(0, 'rank', np.arange(1,len(ranking)+1))
        ranking['selected'] = ranking['rank'].le(args.top)
        ranking.to_csv(folder / 'TF_rankings.csv', index=False)
        for tf in ranking.head(args.top).TF:
            j = shared_tfs.index(tf); edgefolder = folder / safe(tf); edgefolder.mkdir(exist_ok=True)
            values = [a[:,j] for groups in arrays.values() for a in groups.values()]
            lo = min(v.min() for v in values); hi = max(v.max() for v in values)
            if lo == hi: hi = lo + 1e-9
            for group in GROUPS:
                dest = edgefolder / f'source_d_{group}'; dest.mkdir(exist_ok=True)
                fig, axes = plt.subplots(1,2,figsize=(10,6),layout='constrained')
                for ax, section in zip(axes, coords):
                    c = coords[section]; y = arrays[section][group][:,j]
                    p = ax.scatter(c.x,c.y,c=y,s=2,cmap='viridis',vmin=lo,vmax=hi,rasterized=True)
                    ax.set_aspect('equal'); ax.set_title(f'{section}: {len(c):,} locations')
                    ax.set_xlabel('Original x'); ax.set_ylabel('Original y')
                fig.colorbar(p,ax=list(axes),label='Raw TF→TG weight; full range across all eight maps')
                fig.suptitle(f'D: {tf} → {tg}; source_d={group}')
                save(fig,dest/'D_spatial_weights',args.pdf)
                fig, axes = plt.subplots(2,2,figsize=(11,8),layout='constrained'); curves=[]
                for d, ax in enumerate(axes.flat,1):
                    col=f'intrinsic_{d}'
                    low=max(coords[s].loc[masks[s],col].min() for s in coords)
                    high=min(coords[s].loc[masks[s],col].max() for s in coords)
                    if high<=low: raise ValueError('No common supported dimension range')
                    grid=np.linspace(low,high,300)
                    for section,color,label in [('f2','forestgreen','Forager (f2)'),('s18','darkorange','Soldier (s18)')]:
                        x=coords[section][col].to_numpy(); y=arrays[section][group][:,j]
                        keep=masks[section] & (x>=low) & (x<=high)
                        pred=smooth(x[keep],y[keep],grid)
                        ax.plot(grid,pred,color=color,label=label)
                        curves.extend(dict(section=section,source_d=group,dimension=d,coordinate=float(xx),fitted_weight=float(yy)) for xx,yy in zip(grid,pred))
                    ax.set_xlabel(f'Shared intrinsic dimension {d}'); ax.set_ylabel('TF→TG edge weight'); ax.legend()
                fig.suptitle(f'E: {tf} → {tg}; source_d={group}\n15-spline descriptive trends; supported locations; no significance test')
                save(fig,dest/'E_weight_vs_coordinates',args.pdf)
                pd.DataFrame(curves).to_csv(dest/'E_curve_values.csv',index=False)
            total+=1; print(f'Finished {total}: {tf} → {tg}',flush=True)
    method=dict(top=args.top,ranking='Equal-weight mean over two sections and four source_d versions, using locally supported cells',weight_transform='none',curve='SpaceExpress-style LinearGAM, 15 splines; raw weights, not DSE predictions',anatomical_validation=False,statistical_significance=False,independent_replicates=False,alignment_hashes=status['output_hashes'])
    (out/'method.json').write_text(json.dumps(method,indent=2))
    (out/'README.txt').write_text('B_shared_embedding_dimensions is common to every edge.\nEach TG contains TF_rankings.csv and selected TF folders.\nEach TF/source_d folder contains D spatial maps and E coordinate curves.\nD includes all cells, with one full-range scale across eight maps. E uses locally supported cells and the intersecting coordinate range.\nCurves are descriptive fits, not significance tests or validated anatomical matches. Local support does not establish anatomical correspondence.\nMissing TGs are reported in target_availability.csv, never substituted silently.\nSeparate model offsets can affect raw differences. source_d versions are not biological replicates.\n')
    (out/'completion.json').write_text(json.dumps(dict(plotted_edges=total,available_targets=len(available),requested_targets=len(report))))
    print(f'Saved figures: {out}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',default='results'); p.add_argument('--output-dir',default=r'D:\AHSVGRN\figures\top_TF_weight_pilot')
    p.add_argument('--targets',nargs='+',default=TARGETS); p.add_argument('--top',type=int,default=1); p.add_argument('--pdf',action='store_true')
    args=p.parse_args()
    if args.top<1:p.error('--top must be positive')
    main(args)
