"""Residual dependence and model-conditional false-positive audit of the V2 pilot.

No SVGRN training. No automatic promotion of p-values to validated inference.
Simulation uses a stationary isotropic exponential Gaussian field plus nugget,
sampled by positive-definite circulant embedding on a fine grid, then snapped
to actual locations. Both approximation and covariance-fit diagnostics are saved.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.fft import rfft2, irfft2, next_fast_len
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.stats import beta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from test_curve_shapes import (VERSION as TEST_VERSION, SECTIONS, TARGETS, sha,
    safe, choose_edges, read_edge, basis, fit_map, affine_null,
    supported_grid, make_blocks, score_affine_shapes)

VERSION='CURVE_SHAPE_VALIDATION_V1'


def json_write(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2),encoding='utf-8')
    os.replace(temporary,path)


def csv_write(path,table):
    temporary=path.with_suffix(path.suffix+'.tmp')
    table.to_csv(temporary,index=False)
    os.replace(temporary,path)


def spatial_pairs(xy,seed=42,anchors=2500,random_pairs=60000):
    """Unique unordered pairs spanning local and global distances, not iid data."""
    rng=np.random.default_rng(seed);n=len(xy);tree=cKDTree(xy)
    ranks=np.unique(np.minimum([1,2,4,8,16,32,64,128,256,512,1024],n-1))
    ids=rng.choice(n,min(n,anchors),replace=False)
    neighbors=tree.query(xy[ids],k=(ranks+1).tolist())[1]
    first=np.r_[np.repeat(ids,len(ranks)),rng.integers(n,size=random_pairs)]
    second=np.r_[neighbors.ravel(),rng.integers(n,size=random_pairs)]
    i,j=np.minimum(first,second),np.maximum(first,second)
    packed=np.unique(i[i!=j]*n+j[i!=j]);i,j=packed//n,packed%n
    delta=xy[i]-xy[j];distance=np.linalg.norm(delta,axis=1)
    spacing=float(np.median(tree.query(xy,k=2)[0][:,1]))
    if spacing<=0:raise ValueError('Duplicate coordinates in validation')
    diameter=float(np.linalg.norm(np.ptp(xy,axis=0)))
    edges=np.geomspace(spacing/4,diameter/2,23)
    bins=np.searchsorted(edges,distance,side='right')-1
    keep=(bins>=0)&(bins<len(edges)-1)
    return dict(i=i[keep],j=j[keep],distance=distance[keep],bins=bins[keep],
        dx=np.abs(delta[keep,0]),dy=np.abs(delta[keep,1]),edges=edges,
        spacing=spacing,diameter=diameter)


def variogram(residual,pairs):
    gamma=.5*(residual[pairs['i']]-residual[pairs['j']])**2
    records=[]
    for direction,mask in [('all',np.ones(len(gamma),bool)),
                           ('horizontal',pairs['dx']>=2*pairs['dy']),
                           ('vertical',pairs['dy']>=2*pairs['dx'])]:
        for b in range(len(pairs['edges'])-1):
            chosen=mask&(pairs['bins']==b);count=int(chosen.sum())
            if count:
                records.append(dict(direction=direction,bin=b,pairs=count,
                    distance=float(pairs['distance'][chosen].mean()),
                    semivariance=float(gamma[chosen].mean())))
    return pd.DataFrame(records)


def fit_covariance(profile,variance,spacing,diameter):
    """Fixed-sill moment fit; descriptive, not a likelihood or range CI."""
    if variance<=1e-20:raise ValueError('Residual variance too small to model')
    p=profile[(profile.direction=='all')&(profile.pairs>=30)]
    if len(p)<6:raise ValueError('Insufficient distance bins for covariance fit')
    d=p.distance.to_numpy();v=p.semivariance.to_numpy()/variance
    def predicted(theta):return theta[0]+(1-theta[0])*(-np.expm1(-d/np.exp(theta[1])))
    fits=[]
    for fraction in [.1,.7]:
        for scale in [spacing,diameter/20,diameter/4]:
            fits.append(least_squares(lambda t:predicted(t)-v,[fraction,np.log(scale)],
                bounds=([.0001,np.log(spacing/10)],[.9999,np.log(diameter)])))
    best=min(fits,key=lambda f:float(np.sum(f.fun**2)))
    fraction=float(best.x[0]);scale=float(np.exp(best.x[1]))
    rmse=float(np.sqrt(np.mean(best.fun**2)))
    return dict(variance=float(variance),nugget_fraction=fraction,exponential_scale=scale,
        practical_range_5pct=float(-np.log(.05)*scale),relative_variogram_rmse=rmse,
        range_not_resolved=bool(-np.log(.05)*scale>float(d.max())),
        poor_isotropic_fit=bool(rmse>.25),fit_success=bool(best.success),bins_fitted=len(p),
        fixed_sill_note='Sill fixed at unrestricted residual sample variance; no covariance-parameter CI')


class ExponentialField:
    """FFT simulation on an embedding with no material negative eigenvalues.

    Grid snapping is explicit; no dense N-by-N cell covariance is allocated.
    """
    def __init__(self,xy,model,range_factor=1.,max_grid_points=4000000):
        self.xy=np.asarray(xy,float);self.model=model
        self.scale=model['exponential_scale']*range_factor
        spacing=float(np.median(cKDTree(xy).query(xy,k=2)[0][:,1]))
        self.step=min(spacing,self.scale/5)
        index=np.rint((xy-xy.min(axis=0))/self.step).astype(int)
        self.index=index;span=np.max(index,axis=0)+1
        shape=tuple(next_fast_len(max(4,2*int(s-1))) for s in span)
        for attempt in range(5):
            if int(np.prod(shape))>max_grid_points:
                raise ValueError('Positive FFT embedding exceeds memory cap; covariance model needs review')
            distances=[np.minimum(np.arange(n),n-np.arange(n))*self.step for n in shape]
            cov=np.exp(-np.hypot(distances[0][:,None],distances[1][None,:])/self.scale)
            eigen=rfft2(cov)
            if np.max(np.abs(eigen.imag))>1e-8*max(1,float(eigen.real.max())):
                raise ValueError('Nonreal covariance embedding spectrum')
            eigen=eigen.real;tol=1e-10*max(1,float(eigen.max()))
            if eigen.min()>=-tol:break
            shape=tuple(next_fast_len(2*n) for n in shape)
        else:raise ValueError('Could not obtain a positive covariance embedding')
        self.shape=shape;self.sqrt_eigen=np.sqrt(np.maximum(eigen,0))
        snapped=xy.min(axis=0)+index*self.step
        self.info=dict(grid_shape=list(shape),grid_spacing=self.step,
            max_coordinate_snap_distance=float(np.linalg.norm(snapped-xy,axis=1).max()),
            max_snap_distance_over_covariance_scale=float(np.linalg.norm(snapped-xy,axis=1).max()/self.scale),
            minimum_embedding_eigenvalue=float(eigen.min()),range_factor=range_factor,
            simulation_scale=self.scale,
            approximation='Stationary exponential covariance exact on FFT grid; nearest-grid snapping at cell locations')

    def draw(self,rng):
        white=rng.normal(size=self.shape)
        field=irfft2(rfft2(white)*self.sqrt_eigen,s=self.shape)
        z=field[self.index[:,0],self.index[:,1]]
        m=self.model
        return np.sqrt(m['variance']*(1-m['nugget_fraction']))*z+np.sqrt(m['variance']*m['nugget_fraction'])*rng.normal(size=len(z))


def prepare_case(arguments,seed):
    xf,yf,xyf,xs,ys,xys=arguments
    lo,hi,_,_=supported_grid(xf,xs)
    data=[]
    for x,y,xy in [(xf,yf,xyf),(xs,ys,xys)]:
        keep=(x>=lo)&(x<=hi);x=x[keep];y=y[keep];xy=xy[keep]
        sd=float(y.std())
        if sd<=0:raise ValueError('Constant weights cannot calibrate a shape test')
        z=(y-y.mean())/sd;b=basis(x,lo,hi)
        residual=z-b@(fit_map(b)@z)
        data.append(dict(x=x,y=z,xy=xy,basis=b,unrestricted_residual=residual))
    fits,_,scale=affine_null(data[0]['basis'],data[0]['y'],data[1]['basis'],data[1]['y'])
    for i,d in enumerate(data):
        d['null_mean']=fits[i];d['null_residual']=d['y']-fits[i]
        d['pairs']=spatial_pairs(d['xy'],seed=seed+i)
        d['variogram']=variogram(d['unrestricted_residual'],d['pairs'])
        d['null_variogram']=variogram(d['null_residual'],d['pairs'])
        d['model']=fit_covariance(d['variogram'],float(np.var(d['unrestricted_residual'])),d['pairs']['spacing'],d['pairs']['diameter'])
        # Local variance and directional profiles help expose nonstationarity or anisotropy.
        q=(d['xy']>np.median(d['xy'],axis=0)).astype(int);region=2*q[:,0]+q[:,1]
        variances=[float(np.var(d['unrestricted_residual'][region==r])) for r in range(4) if (region==r).sum()>=30]
        d['model']['quadrant_variance_ratio']=max(variances)/max(min(variances),1e-20) if len(variances)>=2 else None
        d['model']['null_positive_scale_standardized']=scale
    return data


def interval(k,n):
    if not n:return np.nan,np.nan
    return (0. if k==0 else float(beta.ppf(.025,k,n-k+1)),
            1. if k==n else float(beta.ppf(.975,k+1,n-k)))


def summarize(rows,requested):
    output=[]
    if rows.empty:return pd.DataFrame()
    keys=['TF','TG','dimension','range_factor','block_multiplier']
    for identity,g in rows.groupby(keys):
        p=pd.to_numeric(g.p_spatial_bootstrap,errors='coerce');n=int(p.notna().sum());k=int((p<.05).sum())
        low,high=interval(k,n)
        flag='inconclusive_model_conditional'
        if len(g)<requested:flag='incomplete'
        elif n<len(g):flag='simulation_failures_review'
        elif low>.05:flag='false_positive_inflation_flag'
        elif high<.05:flag='conservative_under_this_model'
        output.append(dict(zip(keys,identity),requested_null_runs=requested,attempted=len(g),valid=n,
            failures=len(g)-n,false_positives=k,false_positive_rate=k/n if n else np.nan,
            binomial_ci_low=low,binomial_ci_high=high,diagnostic=flag,
            nominal_alpha=.05,note='Per-test raw-p calibration; not a validation of BH, TF selection, or population inference'))
    return pd.DataFrame(output)


def residual_plot(data,path,tf,tg,dim,multipliers):
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,d in enumerate(data):
        m=d['model'];variance=m['variance'];p=d['variogram']
        for direction,color in [('all','black'),('horizontal','tab:blue'),('vertical','tab:orange')]:
            a=p[(p.direction==direction)&(p.pairs>=30)]
            axes[i,0].plot(a.distance,a.semivariance/variance,'.-',color=color,label=f'{direction} pairs')
        a=d['null_variogram'];a=a[(a.direction=='all')&(a.pairs>=30)]
        axes[i,0].plot(a.distance,a.semivariance/variance,'--',color='gray',label='restricted-null residuals')
        grid=np.geomspace(d['pairs']['spacing']/4,d['pairs']['diameter']/2,200)
        gamma=m['nugget_fraction']+(1-m['nugget_fraction'])*(1-np.exp(-grid/m['exponential_scale']))
        axes[i,0].plot(grid,gamma,color='red',label='fitted exponential model')
        axes[i,0].axhline(1,color='gray',lw=.5);axes[i,0].set_xscale('log')
        axes[i,0].set_xlabel('Spatial distance (original coordinate units)');axes[i,0].set_ylabel('Semivariance / unrestricted residual variance')
        axes[i,0].set_title(f'{SECTIONS[i]}: residual dependence; fit RMSE={m["relative_variogram_rmse"]:.2f}')
        axes[i,0].legend(fontsize=7)
        scatter=axes[i,1].scatter(d['xy'][:,0],d['xy'][:,1],c=d['unrestricted_residual'],s=2,cmap='coolwarm',rasterized=True)
        fig.colorbar(scatter,ax=axes[i,1],label='Separate-spline residual (standardized response)')
        axes[i,1].set_aspect('equal');axes[i,1].set_title(f'{SECTIONS[i]}: residual spatial map')
        axes[i,1].set_xlabel('Original x');axes[i,1].set_ylabel('Original y')
        for mult in multipliers:
            _,info=make_blocks(d['xy'],mult)
            axes[i,0].axvline(info['block_width'],lw=.7,ls=':',color='green')
    fig.suptitle(f'{tf} → {tg} | dimension {dim}\nGreen dotted lines: tested block widths; spatial model requires review')
    fig.savefig(path,dpi=150);plt.close(fig)


def calibration_plot(table,path,tf,tg,dim):
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    for factor,g in table.groupby('range_factor'):
        g=g.sort_values('block_multiplier');keep=g.false_positive_rate.notna()
        a=g.loc[keep];rate=a.false_positive_rate.to_numpy()
        if len(a):
            error=np.vstack([rate-a.binomial_ci_low.to_numpy(),a.binomial_ci_high.to_numpy()-rate])
            ax.errorbar(a.block_multiplier,rate,yerr=error,fmt='o-',capsize=4,label=f'Noise covariance range ×{factor:g}')
    ax.axhline(.05,color='black',ls='--',label='Nominal false-positive rate: 5%')
    ax.set_ylim(bottom=0);ax.set_xlabel('Spatial block width / median nearest-neighbor spacing')
    ax.set_ylabel('Fraction of same-shape simulations with raw p < 0.05')
    ax.set_title(f'{tf} → {tg} | dimension {dim}\nApproximate Gaussian null; 95% binomial intervals; not certification')
    ax.legend(fontsize=8);fig.savefig(path,dpi=150);plt.close(fig)


def load_inputs(args):
    figures=Path(args.figures_root).resolve();alignment=Path(args.alignment_dir).resolve()
    status=json.loads((alignment/'alignment_status.json').read_text())
    for name,digest in status['output_hashes'].items():
        if sha(alignment/name)!=digest:raise ValueError(f'Changed alignment: {name}')
    method=json.loads((figures/'method.json').read_text())
    if method.get('alignment_hashes')!=status['output_hashes'] or 'Arithmetic mean' not in method.get('source_d_combination',''):
        raise ValueError('Need matching combined-source_d cell weight exports')
    coords={s:pd.read_csv(alignment/f'{s}_coordinates.csv',float_precision='round_trip').sort_values('node_id') for s in SECTIONS}
    with np.load(alignment/'support.npz',allow_pickle=False) as z:
        masks={'f2':z['supported_f2'].astype(bool),'s18':z['supported'].astype(bool)}
    for s,c in coords.items():
        if c.node_id.tolist()!=list(range(len(c))) or masks[s].shape!=(len(c),):raise ValueError('Invalid alignment/support order')
    edges=choose_edges(figures,args.top,args.targets)
    hashes={str(path):sha(path) for _,_,path in edges}
    return coords,masks,edges,dict(alignment=status['output_hashes'],weights=hashes)


def run(args):
    if TEST_VERSION!='CURVE_SHAPE_PILOT_V2_AFFINE':raise ValueError('Validation requires the V2 test_curve_shapes.py')
    coords,masks,edges,hashes=load_inputs(args);out=Path(args.output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    settings=dict(version=VERSION,test_version=TEST_VERSION,inputs=hashes,
        code_hashes={name:sha(Path(__file__).with_name(name)) for name in ['validate_curve_shapes.py','test_curve_shapes.py']},
        edges=[[tf,tg] for tf,tg,_ in edges],
        dimensions=args.dimensions,null_runs=args.null_runs,bootstraps=args.bootstraps,block_multipliers=args.block_multipliers,
        range_factors=args.range_factors,seed=args.seed,max_grid_points=args.max_grid_points,
        scope='Model-conditional calibration diagnostic, never automatic certification',
        noise_model='Unrestricted-residual variance; stationary isotropic exponential covariance plus nugget; FFT grid snapping',
        stress='Fitted covariance scale multiplied by each prespecified range factor; variance and nugget unchanged',
        limitations=['No SVGRN/embedding uncertainty or biological replication',
            'Gaussian stationary isotropic model may poorly describe actual residuals',
            'Simulated section errors are independent; cross-section dependence is not modeled',
            'Covariance fit uncertainty, top-TF selection and BH are not calibrated',
            '100 simulations have broad uncertainty; same-shape noise model is only an approximation',
            'Practical range compared with block width does not establish independence across block boundaries'],
        references=['https://epubs.siam.org/doi/10.1137/17M1149730',
                    'https://onlinelibrary.wiley.com/doi/full/10.3982/QE1626'])
    method=out/'method.json'
    if method.exists() and json.loads(method.read_text())!=settings:raise ValueError('Output settings/inputs changed; use a new output folder')
    json_write(method,settings);(out/'completion.json').unlink(missing_ok=True)
    allrows=[];diagnostics=[];manifest=[];failures=[]
    for edge_index,(tf,tg,path) in enumerate(edges):
        weights=read_edge(path,coords)
        for dim in args.dimensions:
            case=out/safe(tg)/safe(tf)/f'dimension_{dim}';case.mkdir(parents=True,exist_ok=True)
            stem=f'{safe(tf)}__to__{safe(tg)}__dim_{dim}'
            arguments=[]
            for s in SECTIONS:
                c=coords[s];keep=masks[s]
                arguments.extend([c.loc[keep,f'intrinsic_{dim}'].to_numpy(float),weights[s][keep],c.loc[keep,['x','y']].to_numpy(float)])
            print(f'Diagnosing {tf} → {tg}, dimension {dim}',flush=True)
            try:data=prepare_case(arguments,args.seed+edge_index*100+dim)
            except (ValueError,np.linalg.LinAlgError) as error:
                failures.append(dict(TF=tf,TG=tg,dimension=dim,reason=str(error)))
                csv_write(out/'case_failures.csv',pd.DataFrame(failures))
                print(f'  Cannot calibrate this case: {error}; saved for review',flush=True)
                continue
            residual_plot(data,case/f'{stem}__residual_dependence.png',tf,tg,dim,args.block_multipliers)
            manifest.append(dict(TF=tf,TG=tg,dimension=dim,png=str((case/f'{stem}__residual_dependence.png').relative_to(out))))
            for s,d in zip(SECTIONS,data):
                csv_write(case/f'{s}_unrestricted_variogram.csv',d['variogram'])
                csv_write(case/f'{s}_restricted_variogram.csv',d['null_variogram'])
                for mult in args.block_multipliers:
                    _,info=make_blocks(d['xy'],mult);m=d['model']
                    diagnostics.append(dict(TF=tf,TG=tg,dimension=dim,section=s,block_multiplier=mult,
                        **m,**info,practical_range_over_block_width=m['practical_range_5pct']/info['block_width'],
                        fitted_correlation_at_block_width=(1-m['nugget_fraction'])*np.exp(-info['block_width']/m['exponential_scale'])))
            json_write(case/'covariance_models.json',{s:d['model'] for s,d in zip(SECTIONS,data)})
            csv_write(out/'residual_dependence_summary.csv',pd.DataFrame(diagnostics))
            checkpoint=case/'null_simulations.csv'
            rows=pd.read_csv(checkpoint).to_dict('records') if checkpoint.exists() else []
            seen={(float(r['range_factor']),int(r['simulation']),float(r['block_multiplier'])) for r in rows}
            if len(seen)!=len(rows):raise ValueError('Duplicate simulation checkpoint rows')
            for factor_index,factor in enumerate(args.range_factors):
                needed=[r for r in range(args.null_runs) if any((factor,r,m) not in seen for m in args.block_multipliers)]
                if not needed and (case/f'simulation_variogram_check_range_{factor:g}.csv').exists():continue
                try:fields=[ExponentialField(d['xy'],d['model'],factor,args.max_grid_points) for d in data]
                except ValueError as error:
                    for rep in needed:
                        for mult in args.block_multipliers:
                            if (factor,rep,mult) not in seen:
                                rows.append(dict(TF=tf,TG=tg,dimension=dim,range_factor=factor,simulation=rep,
                                    block_multiplier=mult,p_spatial_bootstrap=np.nan,status=f'Simulation generator unavailable: {error}'))
                    csv_write(checkpoint,pd.DataFrame(rows))
                    json_write(case/f'fft_range_{factor:g}_failure.json',dict(error=str(error)))
                    print(f'  Range ×{factor:g} cannot be simulated within limits: {error}',flush=True)
                    continue
                json_write(case/f'fft_range_{factor:g}.json',{s:f.info for s,f in zip(SECTIONS,fields)})
                for rep in needed:
                    sequence=np.random.SeedSequence([args.seed,edge_index,dim,factor_index,rep])
                    children=sequence.spawn(3)
                    errors=[f.draw(np.random.default_rng(child)) for f,child in zip(fields,children[:2])]
                    samples=[d['null_mean']+e for d,e in zip(data,errors)]
                    simulation_args=[]
                    for d,y in zip(data,samples):simulation_args.extend([d['x'],y,d['xy']])
                    bootstrap_seed=int(children[2].generate_state(1)[0])
                    for mult in args.block_multipliers:
                        if (factor,rep,mult) in seen:continue
                        try:
                            result,_,_=score_affine_shapes(*simulation_args,bootstraps=args.bootstraps,seed=bootstrap_seed,block_multiplier=mult)
                            p=result['p_spatial_bootstrap'];state=result['status']
                        except (ValueError,np.linalg.LinAlgError) as error:p=np.nan;state=str(error)
                        rows.append(dict(TF=tf,TG=tg,dimension=dim,range_factor=factor,simulation=rep,
                            block_multiplier=mult,p_spatial_bootstrap=p,status=state))
                    csv_write(checkpoint,pd.DataFrame(rows))
                    if (rep+1)%10==0 or rep==needed[0]:
                        print(f'  {stem}: covariance range ×{factor:g}; null simulation {rep+1}/{args.null_runs}',flush=True)
                # Compare an independent noise ensemble with the covariance fit.
                checks=[]
                for section_index,(s,d,f) in enumerate(zip(SECTIONS,data,fields)):
                    profiles=[]
                    for repeat in range(12):
                        rng=np.random.default_rng(np.random.SeedSequence([args.seed,edge_index,dim,factor_index,999999,repeat,section_index]))
                        profiles.append(variogram(f.draw(rng),d['pairs']))
                    ensemble=pd.concat(profiles).groupby(['direction','bin'],as_index=False).agg(distance=('distance','mean'),simulated_semivariance=('semivariance','mean'))
                    m=d['model'];ensemble['model_semivariance']=m['variance']*(m['nugget_fraction']+(1-m['nugget_fraction'])*(1-np.exp(-ensemble.distance/(m['exponential_scale']*factor))))
                    ensemble['section']=s;checks.append(ensemble)
                csv_write(case/f'simulation_variogram_check_range_{factor:g}.csv',pd.concat(checks))
            allrows.extend(rows)
            calibration_plot(summarize(pd.DataFrame(rows),args.null_runs),case/f'{stem}__false_positive_rates.png',tf,tg,dim)
            manifest.append(dict(TF=tf,TG=tg,dimension=dim,png=str((case/f'{stem}__false_positive_rates.png').relative_to(out))))
            csv_write(out/'calibration_summary.partial.csv',summarize(pd.DataFrame(allrows),args.null_runs))
            csv_write(out/'residual_dependence_summary.csv',pd.DataFrame(diagnostics))
    summary=summarize(pd.DataFrame(allrows),args.null_runs)
    csv_write(out/'calibration_summary.csv',summary);csv_write(out/'figure_manifest.csv',pd.DataFrame(manifest))
    (out/'README.txt').write_text('Read residual_dependence_summary.csv and calibration_summary.csv together.\nFalse-positive rates are under an APPROXIMATE fitted Gaussian spatial null, not observed biological truth.\nA rate near 5% does NOT certify the method. Poor variogram fits, directional differences, spatial trends and long-range stress failures require review.\nDo not select the block size giving the desired result. New settings require a new output folder.\nNo SVGRN training; source_d remains combined. Individual simulations are checkpointed for resuming.\n',encoding='utf-8')
    json_write(out/'completion.json',dict(cases_requested=len(edges)*len(args.dimensions),case_failures=failures,calibration_rows=len(summary),
        attempted_simulation_tests=len(allrows),all_tests_evaluable=bool(not failures and len(summary) and summary.failures.eq(0).all()),
        inflation_flags=int(summary.diagnostic.eq('false_positive_inflation_flag').sum()) if len(summary) else 0,
        scientifically_validated=False,interpretation='Finished diagnostics; statistical review still required'))
    print(f'Validation diagnostics complete: {out}',flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--version',action='version',version=VERSION)
    p.add_argument('--figures-root',default=r'D:\AHSVGRN\figures\THREE_combined_figures')
    p.add_argument('--alignment-dir',default='results/spaceexpress_f2_s18/shared_alignment')
    p.add_argument('--output-dir',default=r'D:\AHSVGRN\figures\curve_shape_validation')
    p.add_argument('--targets',nargs='+',default=list(TARGETS));p.add_argument('--top',type=int,default=2)
    p.add_argument('--dimensions',nargs='+',type=int,default=[1,2,3,4])
    p.add_argument('--null-runs',type=int,default=100);p.add_argument('--bootstraps',type=int,default=499)
    p.add_argument('--block-multipliers',nargs='+',type=float,default=[20.,30.,40.])
    p.add_argument('--range-factors',nargs='+',type=float,default=[1.,2.])
    p.add_argument('--seed',type=int,default=42);p.add_argument('--max-grid-points',type=int,default=4000000)
    return p


if __name__=='__main__':
    p=parser();args=p.parse_args()
    if args.top<1 or args.null_runs<1 or args.bootstraps<99 or args.seed<0 or args.max_grid_points<16:p.error('Invalid positive counts, bootstrap repetitions >=99, or nonnegative seed')
    if any(d not in [1,2,3,4] for d in args.dimensions) or len(set(args.dimensions))!=len(args.dimensions):p.error('Unique dimensions must be in 1..4')
    for values in [args.block_multipliers,args.range_factors]:
        if any(not np.isfinite(v) or v<=0 for v in values) or len(set(values))!=len(values):p.error('Positive finite unique block widths/range factors required')
    print(VERSION+': CPU validation only; no SVGRN training',flush=True)
    run(args)
