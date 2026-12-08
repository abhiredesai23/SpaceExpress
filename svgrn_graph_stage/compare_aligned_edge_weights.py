"""Compare saved s18-minus-f2 edge weights after reviewing the shared embedding.

No SVGRN rerun. No p-values. Reads original validated result/cache loader. Four
source_d versions remain separate and are not biological replicates.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from spaceexpress_alignment.graph import sha256
from spaceexpress_alignment.shared import atomic_json


def region_filter(path, support, nf, ns):
    table=pd.read_csv(path,dtype={'section':str,'region':str})
    if table.duplicated(['section','node_id']).any():raise ValueError('Duplicate region node IDs')
    labels=[]
    for section,n in [('f2',nf),('s18',ns)]:
        rows=table[table.section.eq(section)].set_index('node_id').reindex(range(n))
        labels.append(rows.region.fillna('').astype(str).str.strip().to_numpy())
    a,b=labels
    weights=support['weights'].copy()
    weights *= (a[support['indices']]==b[:,None]) & (b[:,None]!='') & (a[support['indices']]!='')
    sums=weights.sum(axis=1,keepdims=True)
    weights=np.divide(weights,sums,out=np.zeros_like(weights),where=sums>0)
    return weights,b


def run(args):
    from plot_f2_source_d import load_group,safe_name,selected_edges
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize,TwoSlopeNorm
    root,alignment,graphs,out=map(lambda x:Path(x).resolve(),[args.run_parent,args.alignment_dir,args.graph_root,args.output_dir])
    status=json.loads((alignment/'alignment_status.json').read_text())
    if status['stage']!='embedding_complete_needs_anatomical_review':raise ValueError('Embedding is not complete')
    if not args.reviewed_alignment:
        raise ValueError('Review alignment_QC.png, embedding_overlay.png and anatomical correspondence first; then use --reviewed-alignment. This does not constitute a statistical test.')
    for name,digest in status['output_hashes'].items():
        if sha256(alignment/name)!=digest:raise ValueError(f'Alignment output changed: {name}')
    manifest=json.loads((alignment/'run_manifest.json').read_text())
    for section in ['f2','s18']:
        for name,key in [('nodes.csv','nodes_sha256'),('cell_mapping.csv','mapping_sha256')]:
            if sha256(graphs/section/name)!=manifest['inputs'][section][key]:raise ValueError('Graph identity changed since alignment')
    with np.load(alignment/'support.npz',allow_pickle=False) as z:
        support={k:z[k].copy() for k in z.files}
    coords={s:pd.read_csv(alignment/f'{s}_coordinates.csv',float_precision='round_trip').sort_values('node_id') for s in ['f2','s18']}
    nf,ns=len(coords['f2']),len(coords['s18'])
    weights=support['weights'];regions=np.full(ns,'',dtype=object)
    if args.regions:weights,regions=region_filter(args.regions,support,nf,ns)
    keep=weights.sum(axis=1)>0
    if not keep.any():raise ValueError('No locally supported matching locations remain; inspect alignment rather than extrapolating')
    if args.edges:
        edges=pd.read_csv(args.edges,dtype=str)[['TF','TG']]
    else:edges=pd.DataFrame([dict(TF=args.tf,TG=args.tg)])
    if edges.empty or edges.isna().any().any() or edges.duplicated(['TF','TG']).any():raise ValueError('Need unique nonempty TF,TG edge identities')
    out.mkdir(parents=True,exist_ok=True)
    (out/'completion.json').unlink(missing_ok=True)
    correspondence=pd.DataFrame(dict(s18_node_id=np.repeat(np.arange(ns),weights.shape[1]),
        f2_node_id=support['indices'].ravel(),embedding_distance=support['distances'].ravel(),
        final_interpolation_weight=weights.ravel()))
    correspondence['used']=correspondence.final_interpolation_weight.gt(0)
    tmp=out/'comparison_correspondence.partial.csv';correspondence.to_csv(tmp,index=False)
    tmp.replace(out/'comparison_correspondence.csv')
    groups=manifest['inputs'].keys()
    mappings={s:pd.read_csv(graphs/s/'cell_mapping.csv',dtype={'source_d':str,'cell_id':str}) for s in ['f2','s18']}
    labels=sorted(set(mappings['f2'].source_d)&set(mappings['s18'].source_d))
    if len(labels)!=4:raise ValueError('Expected matching four source_d groups')
    cache_tag=hashlib.sha256(json.dumps(edges.values.tolist()).encode()).hexdigest()[:16]
    settings=dict(alignment_signature=manifest['signature'],alignment_outputs=status['output_hashes'],
        reviewed_alignment=True,region_labels_sha256=sha256(args.regions) if args.regions else None,
        edges=edges.values.tolist(),direction='s18 - interpolated f2',method='Inverse-distance-squared local support; no extrapolation',
        statistical_significance=False,independent_biological_replicates=False)
    atomic_json(out/'comparison_method.json',settings)
    loaded={};input_signatures={}
    try:
        for section in ['f2','s18']:
            loaded[section]={}
            for group in labels:
                cache=root/f'{section}_by_source_d/aligned_weight_cache'/cache_tag;cache.mkdir(parents=True,exist_ok=True)
                use=edges
                columns=np.arange(len(edges))
                section_root=root/f'{section}_by_source_d'
                if (section_root/'spatial_comparison/all_edges_by_source_d.csv').exists():
                    full=selected_edges(section_root,modeled=True,groups=labels)
                    tag=hashlib.sha256(json.dumps(full[['TF','TG']].values.tolist()).encode()).hexdigest()[:16]
                    existing=section_root/'spatial_plot_cache'/tag
                    if (existing/f'{group}.npy').exists():
                        lookup={(r.TF,r.TG):i for i,r in enumerate(full.itertuples(index=False))}
                        columns=np.array([lookup[tuple(v)] for v in edges.values])
                        use=full;cache=existing
                        print(f'Reusing validated full plotting cache: {section} {group}',flush=True)
                item=load_group(section_root,group,use,cache,section)
                mapping=mappings[section][mappings[section].source_d.eq(group)].sort_values('node_id')
                if mapping.node_id.tolist()!=list(range(len(coords[section]))):raise ValueError('Incomplete node mapping')
                order=mapping.cell_index.to_numpy(int)
                if not np.allclose(item['xy'][order],coords[section][['x','y']].to_numpy(float),
                    rtol=8*np.finfo(np.float64).eps,atol=8*np.finfo(np.float64).eps,equal_nan=False):
                    raise ValueError('Saved weight coordinates do not match embedding nodes')
                loaded[section][group]=(item,order,columns)
                input_signatures[f'{section}_{group}']=json.loads((cache/f'{group}.json').read_text())['signature']
        summary=[]
        for column,edge in enumerate(edges.itertuples(index=False),1):
            folder=out/safe_name(edge.TG);folder.mkdir(exist_ok=True)
            stem=f'{safe_name(edge.TF)}__{safe_name(edge.TG)}'
            identity=dict(**settings,TF=edge.TF,TG=edge.TG,input_signatures=input_signatures,renderer=1,pdf=args.pdf)
            signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
            marker=folder/f'{stem}.json'
            previous=json.loads(marker.read_text()) if marker.exists() else {}
            if previous.get('signature')==signature and all((folder/name).is_file() and sha256(folder/name)==digest for name,digest in previous.get('files',{}).items()) and previous.get('files'):
                summary.extend(previous['summary']);print(f'Reused {column}/{len(edges)}: {stem}',flush=True);continue
            rows=[];panel=[];stats=[]
            for group in labels:
                f,fi,fc=loaded['f2'][group];s,si,sc=loaded['s18'][group]
                fv=np.asarray(f['weights'][fi,fc[column-1]],dtype=float)
                sv=np.asarray(s['weights'][si,sc[column-1]],dtype=float)
                interpolated=(fv[support['indices']]*weights).sum(axis=1)
                delta=sv-interpolated
                ids=mappings['s18'][mappings['s18'].source_d.eq(group)].sort_values('node_id').cell_id.to_numpy()
                table=coords['s18'].loc[keep,['node_id','x','y']].copy()
                table.insert(0,'source_d',group);table.insert(0,'section','s18')
                table['cell_id']=ids[keep];table['TF']=edge.TF;table['TG']=edge.TG
                table['region']=regions[keep];table['f2_interpolated_weight']=interpolated[keep]
                table['s18_weight']=sv[keep];table['s18_minus_f2']=delta[keep]
                table['f2_support_neighbors']=(weights[keep]>0).sum(axis=1)
                rows.append(table);panel.append((interpolated[keep],sv[keep],delta[keep]))
                stats.append(dict(TF=edge.TF,TG=edge.TG,source_d=group,supported_locations=int(keep.sum()),
                    mean_difference=float(delta[keep].mean()),min_difference=float(delta[keep].min()),max_difference=float(delta[keep].max()),
                    fraction_s18_higher=float((delta[keep]>0).mean())))
            detail=folder/f'{stem}_matched_weights.csv'
            tmp=detail.with_suffix('.partial.csv');pd.concat(rows).to_csv(tmp,index=False);tmp.replace(detail)
            low=min(min(p[0].min(),p[1].min()) for p in panel);high=max(max(p[0].max(),p[1].max()) for p in panel)
            if low==high:low-=1e-6;high+=1e-6
            limit=max(max(abs(p[2])) for p in panel);limit=max(limit,1e-12)
            fig,axes=plt.subplots(4,3,figsize=(14,15),layout='constrained')
            xy=coords['s18'].loc[keep,['x','y']].to_numpy()
            for row,(group,values) in enumerate(zip(labels,panel)):
                for col,v in enumerate(values):
                    ax=axes[row,col]
                    plot=ax.scatter(xy[:,0],xy[:,1],c=v,s=2,linewidths=0,rasterized=True,
                        cmap='coolwarm' if col==2 else 'viridis',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit) if col==2 else Normalize(low,high))
                    ax.set_aspect('equal');ax.set_title(f'source_d={group}: '+['f2 interpolated','s18','s18 − f2'][col])
                    ax.set_xlabel('s18 original x');ax.set_ylabel('s18 original y')
                    if row==0:fig.colorbar(plot,ax=list(axes[:,col]),shrink=.5,label='Difference' if col==2 else 'Raw edge weight')
            fig.suptitle(f'{edge.TF} → {edge.TG}\nLocally supported locations only; reviewed exploratory alignment; no significance test')
            png=folder/f'{stem}.png';tmp=folder/f'{stem}.partial.png';fig.savefig(tmp,dpi=180);tmp.replace(png)
            names=[detail.name,png.name]
            if args.pdf:
                pdf=folder/f'{stem}.pdf';tmp=folder/f'{stem}.partial.pdf';fig.savefig(tmp,dpi=180);tmp.replace(pdf);names.append(pdf.name)
            plt.close(fig)
            atomic_json(marker,dict(signature=signature,files={name:sha256(folder/name) for name in names},summary=stats))
            summary.extend(stats);print(f'Compared {column}/{len(edges)}: {stem}',flush=True)
        pd.DataFrame(summary).to_csv(out/'difference_summary.csv',index=False)
        atomic_json(out/'completion.json',dict(edges=len(edges),groups=labels,supported_s18_locations=int(keep.sum()),
                    note='Positive means higher s18 inferred weight; raw scores may have model offsets; descriptive only'))
    finally:
        for section in loaded.values():
            for item,order,columns in section.values():item['weights']._mmap.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-parent',default='results');p.add_argument('--graph-root',default='results/spaceexpress_f2_s18')
    p.add_argument('--alignment-dir',default='results/spaceexpress_f2_s18/shared_alignment')
    p.add_argument('--output-dir',default='results/spaceexpress_f2_s18/aligned_weight_comparison')
    p.add_argument('--tf',default='LOC410326');p.add_argument('--tg',default='LOC100577138')
    p.add_argument('--edges',help='Optional CSV with TF,TG columns; run any number of edges after the initial example')
    p.add_argument('--regions',help='Optional filled anatomical_regions_template.csv; restrict neighbors to matching nonblank region labels')
    p.add_argument('--reviewed-alignment',action='store_true');p.add_argument('--pdf',action='store_true')
    run(p.parse_args())
