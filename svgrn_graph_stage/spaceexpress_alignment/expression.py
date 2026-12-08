"""Blockwise expression preparation; no dense all-gene pooled matrix.

HVG math follows Scanpy Seurat dispersion (20 mean bins, cutoff ties retained).
Pooled 4-SD outlier zeroing/HVG union and clipping/scaling follow pinned upstream.
HVG input scale is explicit: log uses expm1; linear uses supplied values directly.
Neither mode changes expression values through an additional log/normalization.
"""
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd


def hvg_from_moments(mean,variance,number):
    mean=np.asarray(mean,float).copy();mean[mean==0]=1e-12
    dispersion=np.asarray(variance,float)/mean;dispersion[dispersion==0]=np.nan
    with np.errstate(divide='ignore',invalid='ignore'):dispersion=np.log(dispersion)
    frame=pd.DataFrame(dict(means=np.log1p(mean),dispersions=dispersion))
    frame['bin']=pd.cut(frame.means,bins=20)
    stats=frame.groupby('bin',observed=True).dispersions.agg(avg='mean',dev='std')
    single=stats.dev.isna();stats.loc[single,'dev']=stats.loc[single,'avg'];stats.loc[single,'avg']=0
    mapped=stats.loc[frame['bin']].set_index(frame.index)
    norm=((frame.dispersions-mapped.avg)/mapped.dev).to_numpy()
    available=norm[~np.isnan(norm)]
    if not len(available):raise ValueError('No variable genes; check expression representation')
    cutoff=np.sort(available)[-min(number,len(available))]
    return np.nan_to_num(norm,nan=-np.inf)>=cutoff


def read_columns(data,genes,layer=None):
    positions=data.var_names.get_indexer(genes)
    if (positions<0).any():raise ValueError('Missing expression genes')
    sort=np.argsort(positions)
    x=(data.X if layer is None else data.layers[layer])[:,positions[sort]]
    x=x.toarray() if hasattr(x,'toarray') else np.asarray(x)
    x=np.asarray(x,dtype=np.float64)[:,np.argsort(sort)]
    if not np.isfinite(x).all() or (x<0).any():raise ValueError('Expected finite nonnegative expression; check --layer')
    return x


def load_expression(parent, graph_root, output, num_hvg=1000, layer=None, hvg_input='log'):
    import json
    if hvg_input not in {'log','linear'}:raise ValueError('hvg_input must be log or linear')
    samples=[];orders=[]
    try:
        for section in ['f2','s18']:
            status=json.loads((Path(graph_root)/section/'graph_status.json').read_text())
            reference=status['reference_source_d']
            path=Path(parent)/f'{section}_by_source_d/partitions/{section}_source_d_{reference}.h5ad'
            data=ad.read_h5ad(path,backed='r');samples.append(data)
            if not data.var_names.is_unique:raise ValueError('Duplicate expression gene IDs')
            mapping=pd.read_csv(Path(graph_root)/section/'cell_mapping.csv',dtype={'source_d':str,'cell_id':str})
            rows=mapping[mapping.source_d.eq(reference)].sort_values('node_id')
            if rows.node_id.tolist()!=list(range(data.n_obs)):raise ValueError('Incomplete graph node mapping')
            order=data.obs_names.get_indexer(rows.cell_id);orders.append(order)
            if (order<0).any() or len(set(order))!=len(order):raise ValueError('Graph cell IDs differ from expression')
            nodes=pd.read_csv(Path(graph_root)/section/'nodes.csv',float_precision='round_trip').sort_values('node_id')
            # CSV decimal parsing may differ by a few float64 ULPs. IDs and node order
            # are checked above; allow roundoff only, not geometric displacement.
            np.testing.assert_allclose(data.obs.iloc[order][['x','y']].to_numpy(float),
                nodes[['x','y']].to_numpy(float),rtol=8*np.finfo(np.float64).eps,
                atol=8*np.finfo(np.float64).eps,equal_nan=False)
            if not data.obs.source.astype(str).eq(section).all() or not data.obs.source_d.astype(str).eq(reference).all():
                raise ValueError('Wrong partition labels')
        common=sorted(set(samples[0].var_names)&set(samples[1].var_names))
        if not common:raise ValueError('No shared expression genes')
        thresholds=np.empty(len(common));means=[np.empty(len(common)) for a in samples];variances=[np.empty(len(common)) for a in samples]
        removed=[0,0];n=sum(a.n_obs for a in samples)
        observed_max=[0.,0.];observed_min=[float('inf'),float('inf')]
        print(f'HVG input scale: {hvg_input}; supplied expression is not log-transformed or renormalized',flush=True)
        for start in range(0,len(common),64):
            end=min(start+64,len(common));genes=common[start:end]
            blocks=[read_columns(a,genes,layer) for a in samples]
            mean=sum(x.sum(axis=0) for x in blocks)/n
            ss=sum(np.square(x-mean).sum(axis=0) for x in blocks)
            cutoff=mean+4*np.sqrt(ss/(n-1));thresholds[start:end]=cutoff
            for i,x in enumerate(blocks):
                observed_max[i]=max(observed_max[i],float(x.max()));observed_min[i]=min(observed_min[i],float(x.min()))
                bad=x>=cutoff;removed[i]+=int(np.count_nonzero(bad & (x!=0)));x[bad]=0
                # No inverse-log is needed when keeping every shared gene.
                if hvg_input=='log' and len(common)>num_hvg:
                    with np.errstate(over='ignore'):linear=np.expm1(x)
                else:linear=x
                if not np.isfinite(linear).all():
                    raise ValueError('Inverse-log HVG calculation overflowed. For non-log imputed values use --hvg-input linear; no values have been clipped to hide the overflow.')
                means[i][start:end]=linear.mean(axis=0);variances[i][start:end]=linear.var(axis=0,ddof=1)
                if not np.isfinite(means[i][start:end]).all() or not np.isfinite(variances[i][start:end]).all():
                    raise ValueError('Nonfinite HVG moments; inspect expression scale')
            if end%512==0 or end==len(common):print(f'Expression genes inspected: {end:,}/{len(common):,}',flush=True)
        selected=np.ones(len(common),bool) if len(common)<=num_hvg else np.logical_or.reduce([hvg_from_moments(m,v,num_hvg) for m,v in zip(means,variances)])
        positions=np.flatnonzero(selected);genes=[common[j] for j in positions]
        matrices=[np.empty((a.n_obs,len(genes)),dtype=np.float32) for a in samples]
        for first in range(0,len(genes),64):
            last=min(first+64,len(genes));cutoff=thresholds[positions[first:last]]
            for a,order,result in zip(samples,orders,matrices):
                x=read_columns(a,genes[first:last],layer);x[x>=cutoff]=0
                x=np.minimum(x,np.percentile(x,95,axis=0))
                sd=x.std(axis=0,ddof=1);sd[sd==0]=1;x=(x-x.mean(axis=0))/sd
                result[:,first:last]=x[order]
        report=dict(common_genes=len(common),genes=genes,selected_union=len(genes),removed_entries=removed,
            expression_source_d='02',hvg='per-section Seurat dispersion HVG union (20 bins; cutoff ties retained)',
            hvg_input=hvg_input,input='Existing nonnegative expression; no additional normalization/log transform',
            expression_min=observed_min,expression_max=observed_max,
            hvg_moments='expm1(input)' if hvg_input=='log' and len(common)>num_hvg else 'supplied input directly',
            outliers='Pooled mean + 4 sample SD set to zero',scaling='Per-section 95th percentile clipping and sample-SD z-score',layer=layer,
            implementation='64-gene blocks; Scanpy Seurat moment formula validated against pinned Scanpy 1.11.1')
        return matrices,report
    finally:
        for data in samples:data.file.close()
