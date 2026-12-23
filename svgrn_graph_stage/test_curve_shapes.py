"""Exploratory offset-and-positive-scale-invariant tests of f2/s18 weight curves.

Uses 15 fixed cubic regression-spline basis functions (unpenalized least squares),
not the pyGAM display smoother. Null: positive affine copies of a common shape.
Restricted wild spatial-block bootstrap; its p-values assume independent blocks.
No cell-label permutations, no use of fitted curve points as observations, no retraining.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SECTIONS=('f2','s18')
TARGETS=('5-HT2alpha','Dop3')
VERSION='CURVE_SHAPE_PILOT_V2_AFFINE'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def safe(s):return re.sub(r'[^A-Za-z0-9._-]','_',str(s))


def bh(p):
    p=np.asarray(p,float);out=np.full(len(p),np.nan);idx=np.flatnonzero(np.isfinite(p))
    ordered=idx[np.argsort(p[idx])];m=len(ordered)
    if m:out[ordered]=np.minimum(1,np.minimum.accumulate((p[ordered]*m/np.arange(1,m+1))[::-1])[::-1])
    return out


def basis(x, lo, hi, n=15):
    z=(np.asarray(x)-lo)/(hi-lo)
    knots=np.r_[np.zeros(4),np.linspace(0,1,n-2)[1:-1],np.ones(4)]
    return BSpline.design_matrix(z,knots,3,extrapolate=False).toarray()


def fit_map(b):
    if np.linalg.matrix_rank(b)<b.shape[1]:raise ValueError('Spline basis rank deficient; insufficient coordinate coverage')
    return np.linalg.solve(b.T@b,b.T)


def make_blocks(xy, multiplier):
    xy=np.asarray(xy,float)
    nearest=cKDTree(xy).query(xy,k=2)[0][:,1]
    spacing=float(np.median(nearest))
    if spacing<=0:raise ValueError('Repeated spatial coordinates or invalid nearest-neighbor spacing')
    width=spacing*multiplier
    labels,counts=np.unique(np.floor((xy-xy.min(axis=0))/width).astype(int),axis=0,return_counts=True)
    _,inverse=np.unique(np.floor((xy-xy.min(axis=0))/width).astype(int),axis=0,return_inverse=True)
    return inverse,dict(block_width=width,median_neighbor_spacing=spacing,blocks=len(labels),largest_block_fraction=float(counts.max()/len(xy)))


def supported_grid(xf,xs,points=241,min_per_bin=10):
    lo=max(np.min(xf),np.min(xs));hi=min(np.max(xf),np.max(xs))
    if not hi>lo:raise ValueError('No overlapping coordinate range')
    bounds=np.linspace(lo,hi,31)
    ok=(np.histogram(xf,bounds)[0]>=min_per_bin)&(np.histogram(xs,bounds)[0]>=min_per_bin)
    grid=np.linspace(lo,hi,points)
    bins=np.minimum(np.searchsorted(bounds,grid,side='right')-1,len(ok)-1)
    supported=ok[np.maximum(bins,0)]
    if supported.sum()<points//2:raise ValueError('Too little common coordinate support for the pilot')
    return lo,hi,grid,supported


def score_shapes(xf,yf,xyf,xs,ys,xys,*,bootstraps=499,seed=42,block_multiplier=20,n_basis=15,min_blocks=20):
    xf,yf,xs,ys=map(lambda a:np.asarray(a,float),(xf,yf,xs,ys))
    if any(not np.isfinite(a).all() for a in [xf,yf,xyf,xs,ys,xys]):raise ValueError('Nonfinite test input')
    lo,hi,grid,use=supported_grid(xf,xs)
    kf=(xf>=lo)&(xf<=hi);ks=(xs>=lo)&(xs<=hi)
    xf,yf,xyf=xf[kf],yf[kf],np.asarray(xyf)[kf]
    xs,ys,xys=xs[ks],ys[ks],np.asarray(xys)[ks]
    if min(len(yf),len(ys))<4*n_basis:raise ValueError('Too few cells for the spline test')
    # Removing each section's sample mean here is numerically stabilizing only:
    # the null also includes a separate intercept, so vertical shifts are nuisance.
    means=(float(yf.mean()),float(ys.mean()));yf=yf-means[0];ys=ys-means[1]
    bf,bs=basis(xf,lo,hi,n_basis),basis(xs,lo,hi,n_basis)
    cf,cs=fit_map(bf),fit_map(bs)
    design=np.c_[np.r_[bf,bs],np.r_[np.zeros(len(yf)),np.ones(len(ys))]]
    nullmap=fit_map(design); y=np.r_[yf,ys];nullfit=design@(nullmap@y)
    leverage=np.einsum('ij,ji->i',design,nullmap)
    residual=(y-nullfit)/np.sqrt(np.maximum(1-leverage,1e-8))
    g=basis(grid,lo,hi,n_basis);cg=g-g[use].mean(axis=0)
    pf,ps=g@(cf@yf),g@(cs@ys)
    centered_f,centered_s=cg@(cf@yf),cg@(cs@ys)
    difference=centered_s-centered_f
    observed=float(np.mean(difference[use]**2))
    clusters=[];infos=[]
    for xy in [xyf,xys]:
        labels,info=make_blocks(xy,block_multiplier);clusters.append(labels);infos.append(info)
    enough=all(i['blocks']>=min_blocks and i['largest_block_fraction']<=.25 for i in infos)
    null_scores=np.full(bootstraps,np.nan)
    if enough:
        rng=np.random.default_rng(seed)
        # Linearity permits aggregation into block score vectors before resampling.
        # Every cell in a spatial block receives the same bootstrap sign.
        sums=[];bases=[]
        for c,labels,r,fit in [(cf,clusters[0],residual[:len(yf)],nullfit[:len(yf)]),
                                (cs,clusters[1],residual[len(yf):],nullfit[len(yf):])]:
            agg=np.zeros((int(labels.max())+1,n_basis))
            np.add.at(agg,labels,(c*r).T)
            sums.append(agg.T);bases.append(c@fit)
        for start in range(0,bootstraps,128):
            size=min(128,bootstraps-start)
            fs=bases[0][:,None]+sums[0]@rng.choice([-1.,1.],size=(sums[0].shape[1],size))
            ss=bases[1][:,None]+sums[1]@rng.choice([-1.,1.],size=(sums[1].shape[1],size))
            delta=cg[use]@(ss-fs)
            null_scores[start:start+size]=np.mean(delta**2,axis=0)
        tol=np.finfo(float).eps*max(1,observed)*64
        p=float((1+np.count_nonzero(null_scores>=observed-tol))/(bootstraps+1))
    else:p=float('nan')
    norm_f=float(np.sqrt(np.mean(centered_f[use]**2)));norm_s=float(np.sqrt(np.mean(centered_s[use]**2)))
    scaled=np.nan
    flat=bool(min(norm_f,norm_s)<=max(1e-10,1e-6*max(abs(means[0]),abs(means[1]),norm_f,norm_s)))
    if not flat:scaled=float(np.sqrt(np.mean((centered_f[use]/norm_f-centered_s[use]/norm_s)**2)))
    out=dict(cells_f2=len(yf),cells_s18=len(ys),dimension_min=float(lo),dimension_max=float(hi),
        evaluated_grid_fraction=float(use.mean()),baseline_f2=means[0],baseline_s18=means[1],
        rms_shape_difference=float(np.sqrt(observed)),mean_squared_shape_difference=observed,
        p_spatial_bootstrap=p,block_multiplier=block_multiplier,bootstraps=bootstraps,
        bootstrap_mc_se=float(np.sqrt(p*(1-p)/(bootstraps+1))) if np.isfinite(p) else None,
        flat_or_nearly_flat_curve=flat,normalized_shape_rms_descriptive=scaled,
        status='exploratory_conditional_pvalue' if enough else 'insufficient_independent_blocks_assumed',
        blocks_f2=infos[0]['blocks'],blocks_s18=infos[1]['blocks'],
        block_width_f2=infos[0]['block_width'],block_width_s18=infos[1]['block_width'],
        max_block_fraction_f2=infos[0]['largest_block_fraction'],max_block_fraction_s18=infos[1]['largest_block_fraction'])
    display=pd.DataFrame(dict(coordinate=grid,evaluated=use,
        fitted_raw_f2=pf+means[0],fitted_raw_s18=ps+means[1],
        centered_f2=centered_f,centered_s18=centered_s,
        normalized_f2=centered_f/norm_f if not flat else np.nan,
        normalized_s18=centered_s/norm_s if not flat else np.nan))
    return out,display,null_scores


def affine_null(bf,yf,bs,ys):
    """Profile a positive scale in the common-shape nonlinear null.

    Inputs are section-centered and standardized. Dropping one centered basis
    column removes the intercept redundancy. Separate intercepts are nuisance.
    """
    af=(bf-bf.mean(axis=0))[:,:-1];as_=(bs-bs.mean(axis=0))[:,:-1]
    ff,ss=af.T@af,as_.T@as_;fy,sy=af.T@yf,as_.T@ys
    def solution(log_scale):
        a=np.exp(log_scale)
        theta=np.linalg.solve(ff+a*a*ss,fy+a*sy)
        # An additive constant in SSE is unnecessary for profiling.
        return -float((fy+a*sy)@theta),theta,a
    mesh=np.linspace(-6,6,49)
    values=np.array([solution(t)[0] for t in mesh]);i=int(values.argmin())
    if i in (0,len(mesh)-1):raise ValueError('Affine null scale reached search boundary; no shape p-value is justified')
    fit=minimize_scalar(lambda t:solution(t)[0],bounds=(mesh[i-1],mesh[i+1]),method='bounded',options={'xatol':1e-10})
    if not fit.success:raise ValueError('Affine null scale fitting failed')
    _,theta,a=solution(fit.x)
    f,s=af@theta,a*(as_@theta)
    # Tangent-design leverage for nonlinear least-squares HC2 adjustment.
    tangent=np.c_[np.r_[af,a*as_],np.r_[np.ones(len(yf)),np.zeros(len(ys))],
                   np.r_[np.zeros(len(yf)),np.ones(len(ys))],np.r_[np.zeros(len(yf)),s]]
    if np.linalg.matrix_rank(tangent)<tangent.shape[1]:raise ValueError('Affine common shape is flat or unidentified')
    leverage=np.einsum('ij,ji->i',tangent,np.linalg.pinv(tangent))
    return (f,s),leverage,a


def score_affine_shapes(xf,yf,xyf,xs,ys,xys,*,bootstraps=499,seed=42,block_multiplier=20,n_basis=15,min_blocks=20):
    """Test equality up to offset AND positive amplitude, conditional on blocks.

    Generate bootstrap samples from a fitted shared-shape positive-affine null.
    Refit each separate spline and reestimate its centering and RMS in every
    bootstrap draw. Do not reuse the offset-only bootstrap distribution.
    """
    xf,yf,xs,ys=map(lambda a:np.asarray(a,float),(xf,yf,xs,ys))
    if any(not np.isfinite(a).all() for a in [xf,yf,xyf,xs,ys,xys]):raise ValueError('Nonfinite test input')
    lo,hi,grid,use=supported_grid(xf,xs)
    kf=(xf>=lo)&(xf<=hi);ks=(xs>=lo)&(xs<=hi)
    xf,yf,xyf=xf[kf],yf[kf],np.asarray(xyf)[kf]
    xs,ys,xys=xs[ks],ys[ks],np.asarray(xys)[ks]
    if min(len(yf),len(ys))<4*n_basis:raise ValueError('Too few cells for the spline test')
    means=[float(yf.mean()),float(ys.mean())]
    scales=[float(yf.std()),float(ys.std())]
    bf,bs=basis(xf,lo,hi,n_basis),basis(xs,lo,hi,n_basis)
    cf,cs=fit_map(bf),fit_map(bs)
    g=basis(grid,lo,hi,n_basis);cg=g-g[use].mean(axis=0)
    raw=[cf@(yf-means[0]),cs@(ys-means[1])]
    centered=[cg@b for b in raw];norms=[float(np.sqrt(np.mean(c[use]**2))) for c in centered]
    # Relative to each section's observed spread; invariant to positive affine
    # transforms. This is an identification guard, not a power guarantee.
    flat=any(s<=0 or r<=max(np.finfo(float).tiny,1e-6*s) for r,s in zip(norms,scales))
    normalized=[np.full(len(grid),np.nan) if flat else c/r for c,r in zip(centered,norms)]
    observed=float('nan') if flat else float(np.mean((normalized[1][use]-normalized[0][use])**2))
    labels=[];infos=[]
    for xy in [xyf,xys]:
        lab,info=make_blocks(xy,block_multiplier);labels.append(lab);infos.append(info)
    enough=all(i['blocks']>=min_blocks and i['largest_block_fraction']<=.25 for i in infos)
    null_scores=np.full(bootstraps,np.nan);p=float('nan');null_scale=float('nan');unstable=0
    state='flat_or_unidentified_shape' if flat else 'insufficient_independent_blocks_assumed'
    if not flat and enough:
        yf0=(yf-means[0])/scales[0];ys0=(ys-means[1])/scales[1]
        try:
            fits,h,null_scale=affine_null(bf,yf0,bs,ys0)
        except ValueError as error:
            state=str(error)
        else:
            residual=(np.r_[yf0,ys0]-np.r_[fits[0],fits[1]])/np.sqrt(np.maximum(1-h,1e-8))
            sums=[];bases=[]
            for c,lab,r,fit in [(cf,labels[0],residual[:len(yf)],fits[0]),(cs,labels[1],residual[len(yf):],fits[1])]:
                agg=np.zeros((int(lab.max())+1,n_basis));np.add.at(agg,lab,(c*r).T)
                sums.append(agg.T);bases.append(c@fit)
            rng=np.random.default_rng(seed)
            for start in range(0,bootstraps,128):
                size=min(128,bootstraps-start);draws=[]
                for base,agg in zip(bases,sums):
                    coef=base[:,None]+agg@rng.choice([-1.,1.],size=(agg.shape[1],size))
                    curves=cg[use]@coef
                    rms=np.sqrt(np.mean(curves**2,axis=0))
                    rms[rms<=1e-10]=np.nan
                    draws.append(curves/rms)
                null_scores[start:start+size]=np.mean((draws[1]-draws[0])**2,axis=0)
            unstable=int((~np.isfinite(null_scores)).sum())
            if unstable:state='unstable_bootstrap_normalization_pvalue_withheld'
            else:
                tol=np.finfo(float).eps*max(1,observed)*64
                p=float((1+np.count_nonzero(null_scores>=observed-tol))/(bootstraps+1));state='exploratory_conditional_pvalue'
    result=dict(cells_f2=len(yf),cells_s18=len(ys),dimension_min=float(lo),dimension_max=float(hi),
        evaluated_grid_fraction=float(use.mean()),baseline_f2=means[0],baseline_s18=means[1],
        normalized_shape_rms=float(np.sqrt(observed)),normalized_shape_mse=observed,p_spatial_bootstrap=p,
        block_multiplier=block_multiplier,bootstraps=bootstraps,bootstrap_mc_se=float(np.sqrt(p*(1-p)/(bootstraps+1))) if np.isfinite(p) else None,
        flat_or_nearly_flat_curve=flat,null_positive_scale_standardized=null_scale,
        null_positive_scale_original=null_scale*scales[1]/scales[0] if scales[0]>0 else np.nan,
        unstable_bootstrap_draws=unstable,status=state,
        blocks_f2=infos[0]['blocks'],blocks_s18=infos[1]['blocks'],
        block_width_f2=infos[0]['block_width'],block_width_s18=infos[1]['block_width'],
        max_block_fraction_f2=infos[0]['largest_block_fraction'],max_block_fraction_s18=infos[1]['largest_block_fraction'])
    display=pd.DataFrame(dict(coordinate=grid,evaluated=use,normalized_f2=normalized[0],normalized_s18=normalized[1],
        centered_f2=centered[0],centered_s18=centered[1]))
    return result,display,null_scores


def read_edge(path,coords):
    data=pd.read_csv(path,dtype={'section':str},float_precision='round_trip');result={}
    for section in SECTIONS:
        c=coords[section];a=data.loc[data.section.eq(section)].copy()
        if a.node_id.duplicated().any() or set(a.node_id)!=set(c.node_id):raise ValueError(f'Incomplete/duplicate node IDs: {path} {section}')
        a=a.set_index('node_id').loc[c.node_id].reset_index()
        np.testing.assert_allclose(a[['x','y']],c[['x','y']],rtol=2e-15,atol=2e-15)
        if not np.isfinite(a.mean_source_d_weight).all():raise ValueError('Invalid per-cell weights')
        result[section]=a.mean_source_d_weight.to_numpy(float)
    if len(data)!=sum(len(c) for c in coords.values()):raise ValueError('Unexpected sections or rows in edge CSV')
    return result


def choose_edges(figures,top,targets):
    edges=[]
    for tg in targets:
        ranking=figures/safe(tg)/'TF_rankings.csv'
        table=pd.read_csv(ranking,dtype={'TF':str,'TG':str}).sort_values(['rank','TF'])
        if not table.TG.eq(tg).all() or table.TF.duplicated().any():raise ValueError('Invalid TF rankings')
        for row in table.head(top).itertuples():
            path=figures/safe(tg)/safe(row.TF)/'combined_source_d/combined_cell_weights.csv'
            if not path.is_file():raise ValueError(f'Missing combined per-cell export: {path}. Use completed THREE_FIGURES_COMBINED_V4 outputs.')
            edges.append((row.TF,tg,path))
    return edges


def run(args):
    figures=Path(args.figures_root).resolve();alignment=Path(args.alignment_dir).resolve();out=Path(args.output_dir).resolve()
    status=json.loads((alignment/'alignment_status.json').read_text())
    for name,digest in status['output_hashes'].items():
        if sha(alignment/name)!=digest:raise ValueError(f'Changed alignment output: {name}')
    method=json.loads((figures/'method.json').read_text())
    if method.get('alignment_hashes')!=status['output_hashes']:raise ValueError('Figures and alignment do not match')
    if 'Arithmetic mean' not in method.get('source_d_combination',''):raise ValueError('Expected combined source_d weight exports')
    coords={s:pd.read_csv(alignment/f'{s}_coordinates.csv',float_precision='round_trip').sort_values('node_id') for s in SECTIONS}
    with np.load(alignment/'support.npz',allow_pickle=False) as z:
        masks={'f2':z['supported_f2'].astype(bool),'s18':z['supported'].astype(bool)}
    for section,c in coords.items():
        if c.node_id.tolist()!=list(range(len(c))) or masks[section].shape!=(len(c),):raise ValueError('Invalid coordinate/support order')
    edges=choose_edges(figures,args.top,args.targets)
    out.mkdir(parents=True,exist_ok=True);(out/'completion.json').unlink(missing_ok=True)
    records=[];input_hashes={};figure_manifest=[]
    settings=dict(version=VERSION,figures_root=str(figures),alignment_hashes=status['output_hashes'],
        selected_edges=[[tf,tg] for tf,tg,path in edges],top_per_TG=args.top,
        null='common fixed 15-basis cubic spline, separate condition intercepts and a fitted positive amplitude ratio',
        alternative='separate 15-basis cubic splines; normalized shapes may differ',
        statistic='Mean squared difference of centered, unit-RMS fitted curves on common well-populated bins',
        bootstrap='Restricted nonlinear-null wild spatial-block residual bootstrap; tangent-design HC2; reestimate centering and RMS every draw',
        block_multipliers=args.block_multipliers,primary_block_multiplier=args.block_multipliers[0],
        bootstraps=args.bootstraps,seed=args.seed,minimum_blocks_per_section=20,
        normalized_curve_metric='Primary test ignores offsets and positive rescaling; an inverted curve remains different',
        interpretation='Exploratory model-conditional inference for these two sections, assuming blocks sufficiently independent',
        limitations=['No independent biological replication; source_d versions averaged, not replicates',
                    'Does not propagate SVGRN fitting or embedding uncertainty',
                    'Spatial block independence is an approximation; block-size sensitivity is not proof of calibration',
                    'Positive scale only; normalized near-flat curves may be unstable and have p-values withheld',
                    'Unpenalized nonlinear spline null; this is an exploratory adaptation, not a validated SpaceExpress significance test',
                    'One-dimensional marginal curves can reflect cell-composition differences',
                    'Top TFs were selected from these weights; pilot BH correction does not account for that selection',
                    'GAM basis diagnostics and alignment validation remain necessary before biological claims'],
        references=['https://stat.ethz.ch/R-manual/R-devel/library/mgcv/html/factor.smooth.html',
                    'https://journals.sagepub.com/doi/full/10.1177/1536867X19830877',
                    'https://russell-davidson.research.mcgill.ca/articles/wild8-euro.pdf'])
    (out/'method.json').write_text(json.dumps(settings,indent=2))
    for edge_index,(tf,tg,path) in enumerate(edges):
        weights=read_edge(path,coords);input_hashes[str(path)]=sha(path)
        dest=out/safe(tg)/safe(tf);dest.mkdir(parents=True,exist_ok=True)
        fig,axes=plt.subplots(4,2,figsize=(12,14),layout='constrained');edge_records=[];allcurves=[]
        for dim in range(1,5):
            col=f'intrinsic_{dim}';arguments=[]
            for section in SECTIONS:
                c=coords[section];keep=masks[section]
                arguments.extend([c.loc[keep,col].to_numpy(float),weights[section][keep],c.loc[keep,['x','y']].to_numpy(float)])
            for mult in args.block_multipliers:
                result,curve,distribution=score_affine_shapes(*arguments,block_multiplier=mult,bootstraps=args.bootstraps,
                    seed=args.seed+1000*edge_index+dim)
                record=dict(TF=tf,TG=tg,test_type='offset_and_positive_scale',dimension=dim,primary=mult==args.block_multipliers[0],**result)
                records.append(record);edge_records.append(record)
                np.savez_compressed(dest/f'dimension_{dim}_blocks_{mult:g}_null.npz',null_scores=distribution)
                if record['primary']:
                    curve.insert(0,'dimension',dim);allcurves.append(curve)
                    for ax,left,right,ylabel in [(axes[dim-1,0],'centered_f2','centered_s18','Baseline-adjusted edge weight'),
                                                   (axes[dim-1,1],'normalized_f2','normalized_s18','Unit-RMS curve (shape test)')]:
                        a=curve[left].where(curve.evaluated);b=curve[right].where(curve.evaluated)
                        ax.plot(curve.coordinate,a,color='forestgreen',label='Forager f2')
                        ax.plot(curve.coordinate,b,color='darkorange',label='Soldier s18')
                        ax.set_xlabel(f'Shared intrinsic dimension {dim}');ax.set_ylabel(ylabel);ax.legend(fontsize=8)
                    p=result['p_spatial_bootstrap'];axes[dim-1,0].set_title('Baseline removed; amplitude retained (descriptive)')
                    axes[dim-1,1].set_title('Flat/unidentified: test withheld' if result['flat_or_nearly_flat_curve'] else f'Scale-free RMS={result["normalized_shape_rms"]:.3g}; exploratory p={p:.4g}')
                print(f'{edge_index+1}/{len(edges)} {tf} → {tg}, dim {dim}, blocks ×{mult:g}: normalized RMS={result["normalized_shape_rms"]:.5g}; exploratory p={result["p_spatial_bootstrap"]:.4g}; {result["status"]}',flush=True)
        pd.DataFrame(edge_records).to_csv(dest/'shape_tests.csv',index=False)
        pd.concat(allcurves).to_csv(dest/'shape_test_curves.csv',index=False)
        fig.suptitle(f'{tf} → {tg}: offset-and-amplitude-invariant shape pilot\nCombined source_d weights; sections are not biological replicates',fontsize=12)
        name=f'{safe(tf)}__to__{safe(tg)}__f2_vs_s18__offset_and_scale'
        fig.savefig(dest/f'{name}.png',dpi=160);fig.savefig(dest/f'{name}.pdf',dpi=160);plt.close(fig)
        figure_manifest.append(dict(TF=tf,TG=tg,test_type='offset_and_positive_scale',
            png=str((dest/f'{name}.png').relative_to(out)),pdf=str((dest/f'{name}.pdf').relative_to(out))))
        pd.DataFrame(records).to_csv(out/'shape_tests.partial.csv',index=False)
    table=pd.DataFrame(records)
    primary=table.primary.astype(bool);table['q_BH_pilot_primary']=np.nan
    if table.loc[primary,'p_spatial_bootstrap'].notna().all():table.loc[primary,'q_BH_pilot_primary']=bh(table.loc[primary,'p_spatial_bootstrap'])
    table.to_csv(out/'shape_test_summary.csv',index=False)
    pd.DataFrame(figure_manifest).to_csv(out/'figure_manifest.csv',index=False)
    summary=[]
    for (tf,tg,dim),group in table.groupby(['TF','TG','dimension']):
        ps=group.p_spatial_bootstrap.to_numpy(float)
        summary.append(dict(TF=tf,TG=tg,dimension=dim,min_p=np.min(ps),max_p=np.max(ps),
            all_block_sizes_p_below_005=bool(np.isfinite(ps).all() and (ps<.05).all()),
            any_block_size_p_below_005=bool((ps<.05).any()),note='Sensitivity diagnostic only; not a second hypothesis test'))
    pd.DataFrame(summary).to_csv(out/'block_size_sensitivity.csv',index=False)
    settings['cell_weight_file_hashes']=input_hashes;(out/'method.json').write_text(json.dumps(settings,indent=2))
    (out/'README.txt').write_text('PRIMARY: shape_test_summary.csv; q_BH_pilot_primary adjusts only the selected pilot edges × 4 dimensions, not all 618 edges.\nSee block_size_sensitivity.csv; results require the explicit spatial-block assumptions in method.json.\nLeft: baseline-adjusted descriptive curves. Right: normalized shapes and NEW exploratory offset-and-positive-scale-invariant p-values.\nEach PNG/PDF filename includes TF, TG, sections and test type.\nInput is combined_cell_weights.csv joined to alignment by node ID; no SVGRN rerun.\nConditional inference for f2/s18 only, not population soldier/forager significance.\n')
    (out/'completion.json').write_text(json.dumps(dict(edges=len(edges),primary_tests=int(primary.sum()),bootstrap_repetitions=args.bootstraps,all_requested_tests_evaluable=bool(table.p_spatial_bootstrap.notna().all()))))
    print(f'Pilot complete: {out}',flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version',action='version',version=VERSION)
    p.add_argument('--figures-root',default=r'D:\AHSVGRN\figures\THREE_combined_figures')
    p.add_argument('--alignment-dir',default='results/spaceexpress_f2_s18/shared_alignment')
    p.add_argument('--output-dir',default=r'D:\AHSVGRN\figures\curve_shape_affine_pilot')
    p.add_argument('--targets',nargs='+',default=list(TARGETS));p.add_argument('--top',type=int,default=2)
    p.add_argument('--bootstraps',type=int,default=499);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--block-multipliers',nargs='+',type=float,default=[20.,10.])
    return p

if __name__=='__main__':
    p=parser();args=p.parse_args()
    if args.top<1 or args.bootstraps<99 or any(x<=0 for x in args.block_multipliers) or len(set(args.block_multipliers))!=len(args.block_multipliers):p.error('Need positive top/block sizes, unique sizes, and >=99 bootstrap repetitions')
    print(VERSION+': using underlying per-cell weights; no SVGRN training',flush=True)
    run(args)
