"""Learn provisional shared f2/s18 intrinsic coordinates from completed graphs.

All locations are encoded; no SVGRN fitting or DSE statistics. Resume by repeating
an identical command. Output requires anatomical review before weight subtraction.
"""
import argparse
import copy
import hashlib
import json
import time
import importlib.metadata
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from spaceexpress_alignment.graph import sha256
from spaceexpress_alignment.shared import (atomic_json,distance_cache,make_encoder,pair_loss,
                                          sample_pairs,support_matches)


def inputs(parent, graphs):
    records={}
    for section in ['f2','s18']:
        folder=graphs/section
        status=json.loads((folder/'graph_status.json').read_text())
        if status['stage']!='shortest_paths_ready' or status['components']!=1:
            raise ValueError(f'{section} graph is not ready')
        if status['reference_source_d']!='02': raise ValueError('This workflow uses expression reference source_d=02')
        file=parent/f'{section}_by_source_d/partitions/{section}_source_d_02.h5ad'
        stat=file.stat()
        nodes=pd.read_csv(folder/'nodes.csv',float_precision='round_trip')
        if nodes.node_id.tolist()!=list(range(status['cells'])):
            raise ValueError('Invalid graph node order')
        records[section]=dict(partition=str(file),size=stat.st_size,mtime_ns=stat.st_mtime_ns,
            graph_status_sha256=sha256(folder/'graph_status.json'),
            nodes_sha256=sha256(folder/'nodes.csv'),mapping_sha256=sha256(folder/'cell_mapping.csv'),
            shortest_sha256=status['shortest_paths_sha256'],cells=status['cells'])
    return records


def atomic_checkpoint(path, state):
    import torch
    partial=path.with_suffix('.partial.pt')
    torch.save(state,partial)
    partial.replace(path)


def diagnostics(out, embeddings, graphs, k, factor):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    a,b=embeddings
    support=support_matches(a,b,k,factor)
    temp=out/'support.partial.npz'
    np.savez_compressed(temp,**support)
    temp.replace(out/'support.npz')
    projection=PCA(n_components=2).fit_transform(np.vstack([a,b]))
    frames=[]
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for row,(section,z,keep) in enumerate(zip(['f2','s18'],embeddings,[support['supported_f2'],support['supported']])):
        nodes=pd.read_csv(graphs/section/'nodes.csv',float_precision='round_trip').sort_values('node_id')
        low=0 if row==0 else len(a);p=projection[low:low+len(z)]
        frame=nodes.copy()
        for d in range(z.shape[1]):frame[f'intrinsic_{d+1}']=z[:,d]
        frame['display_PC1']=p[:,0];frame['display_PC2']=p[:,1];frame['local_support']=keep
        frame.to_csv(out/f'{section}_coordinates.csv',index=False)
        labels=nodes.copy();labels.insert(0,'section',section);labels['region']='';frames.append(labels)
        axes[row,0].scatter(nodes.x,nodes.y,s=1,c=np.arange(len(nodes)),cmap='viridis',linewidths=0)
        axes[row,0].set_title(f'{section}: original coordinates')
        axes[row,0].set_aspect('equal');axes[row,0].set_xlabel('Original x');axes[row,0].set_ylabel('Original y')
        axes[row,1].scatter(p[:,0],p[:,1],s=1,c=np.arange(len(nodes)),cmap='viridis',linewidths=0)
        axes[row,1].set_title(f'{section}: shared embedding PCA display')
        axes[row,1].set_xlabel('Joint PC1');axes[row,1].set_ylabel('Joint PC2')
        axes[row,2].scatter(nodes.x,nodes.y,s=1,c=np.where(keep,'#168574','#cccccc'),linewidths=0)
        axes[row,2].set_title(f'{section}: local support {keep.mean():.1%}')
        axes[row,2].set_aspect('equal');axes[row,2].set_xlabel('Original x');axes[row,2].set_ylabel('Original y')
    fig.suptitle('PROVISIONAL alignment: review anatomy; PCA is display only\nLeft/middle colors track node order within each section; right green = local support',fontsize=12)
    fig.savefig(out/'alignment_QC.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6),layout='constrained')
    ax.scatter(projection[:len(a),0],projection[:len(a),1],s=2,alpha=.3,label='f2')
    ax.scatter(projection[len(a):,0],projection[len(a):,1],s=2,alpha=.3,label='s18')
    ax.legend();ax.set_title('Shared intrinsic embedding (PCA display): overlap is not anatomical validation')
    fig.savefig(out/'embedding_overlay.png',dpi=180);plt.close(fig)
    template=out/'anatomical_regions_template.csv'
    if not template.exists():pd.concat(frames).to_csv(template,index=False)
    idx=support['indices'];dist=support['distances'];w=support['weights']
    rows=np.repeat(np.arange(len(b)),k)
    pd.DataFrame(dict(s18_node_id=rows,f2_node_id=idx.ravel(),embedding_distance=dist.ravel(),
        interpolation_weight=w.ravel(),used=w.ravel()>0)).to_csv(out/'correspondence.csv',index=False)
    report=dict(stage='embedding_complete_needs_anatomical_review',shared_intrinsic_dimensions=a.shape[1],
        f2_cells=len(a),s18_cells=len(b),supported_s18=int(support['supported'].sum()),
        supported_f2=int(support['supported_f2'].sum()),neighbors=k,support_factor=factor,
        support_rule='Cross-distance within both within-section kth-neighbor radii, plus reverse support; inverse-distance-squared interpolation',
        anatomical_validation=False,statistical_significance=False,
        direction='Later comparison = s18 minus interpolated f2 at supported s18 locations',
        interpretation='source_d versions are not independent biological replicates; separate SVGRN model offsets may affect raw differences',
        output_hashes={name:sha256(out/name) for name in ['support.npz','f2_coordinates.csv','s18_coordinates.csv']})
    atomic_json(out/'alignment_status.json',report)
    print(json.dumps(report),flush=True)


def run(args):
    import torch
    from spaceexpress_alignment.expression import load_expression
    parent,graphs,out=map(lambda p:Path(p).resolve(),[args.run_parent,args.graph_root,args.output_dir])
    out.mkdir(parents=True,exist_ok=True)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no silent CPU fallback')
    torch.set_num_threads(2)
    records=inputs(parent,graphs)
    settings={key:getattr(args,key) for key in ['epochs','pairs','seed','num_hvg','hidden','dimensions','lr','patience','neighbors','support_factor','layer','hvg_input']}
    versions={name:importlib.metadata.version(name) for name in ['torch','numpy','scipy','pandas','anndata','scikit-learn']}
    identity=dict(inputs=records,settings=settings,software_versions=versions,algorithm='sampled_SpaceExpress_KK_shared_encoder_v1')
    signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    manifest=out/'run_manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['signature']!=signature:
        allowed={'run_manifest.json','training.log','run_manifest.before_preprocessing_fix.json'}
        if any(p.name not in allowed for p in out.iterdir()):
            raise ValueError('Inputs/settings differ from this run with saved artifacts; choose a new --output-dir')
        # Failed expression preparation produced no arrays, distances, or model.
        # Preserve the old manifest before safely updating these unstarted runs.
        backup=out/'run_manifest.before_preprocessing_fix.json'
        if not backup.exists():backup.write_bytes(manifest.read_bytes())
        print('Updating settings for an unstarted run; previous manifest preserved. No completed work is discarded.',flush=True)
    atomic_json(manifest,dict(**identity,signature=signature,device=args.device,platform=platform.platform(),
        adaptation='Exact sampled L1 KK pair terms, mean normalized; uniform unique pairs without dense pair mask; fixed diagnostic pairs for early stopping',
        upstream='YeojinKim220/SpaceExpress @ 2d1100e373384dd8236233983edbce166a70139b'))
    arrays=[];distances=[]
    prep_path=out/'expression_preparation.json'
    try:
        ready=prep_path.exists() and all((out/f'{s}_expression.npy').exists() for s in ['f2','s18'])
        prep=json.loads(prep_path.read_text()) if ready else {}
        ready=ready and prep.get('signature')==signature and all(prep.get(f'{s}_sha256')==sha256(out/f'{s}_expression.npy') for s in ['f2','s18'])
        if ready:
            arrays=[np.load(out/f'{s}_expression.npy',allow_pickle=False) for s in ['f2','s18']]
        else:
            print('Preparing shared expression genes from all reference locations...',flush=True)
            arrays,prep=load_expression(parent,graphs,out,args.num_hvg,args.layer,args.hvg_input)
            for section,x in zip(['f2','s18'],arrays):
                p=out/f'{section}_expression.partial.npy';np.save(p,x);p.replace(out/f'{section}_expression.npy')
                prep[f'{section}_sha256']=sha256(out/f'{section}_expression.npy')
            atomic_json(prep_path,dict(**prep,signature=signature))
        for section,x in zip(['f2','s18'],arrays):
            if x.shape[0]!=records[section]['cells']:raise ValueError('Expression/node count mismatch')
            distances.append(distance_cache(graphs/section/'shortest_paths.pkl',out/f'{section}_distances.npy',len(x),records[section]['shortest_sha256']))
        device=torch.device(args.device)
        print(f'Device: {device}; cells={[len(x) for x in arrays]}; shared genes={arrays[0].shape[1]}',flush=True)
        torch.manual_seed(args.seed);rng=np.random.default_rng(args.seed)
        if device.type=='cuda':torch.cuda.manual_seed_all(args.seed)
        tensors=[torch.tensor(x,dtype=torch.float32,device=device) for x in arrays]
        model=make_encoder(arrays[0].shape[1],args.hidden,args.dimensions).to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
        fixed=[sample_pairs(len(x),min(args.pairs,8192),np.random.default_rng(args.seed+100+i)) for i,x in enumerate(arrays)]
        start=0;best=float('inf');stale=0;best_state=copy.deepcopy(model.state_dict());finished=False
        checkpoint=out/'last_checkpoint.pt'
        if checkpoint.exists():
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
            if saved['signature']!=signature:raise ValueError('Checkpoint belongs to different input/settings')
            model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
            for state in optimizer.state.values():
                for key,val in state.items():
                    if torch.is_tensor(val):state[key]=val.to(device)
            start=saved['epoch']+1;best=saved['best'];stale=saved['stale'];best_state=saved['best_model'];finished=saved['finished']
            rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng'])
            if device.type=='cuda' and saved.get('cuda_rng') is not None:torch.cuda.set_rng_state_all(saved['cuda_rng'])
            print(f'Resuming after epoch {start}; finished={finished}',flush=True)
        then=time.monotonic()
        for epoch in range(start,args.epochs if not finished else start):
            model.train();optimizer.zero_grad();loss=0
            for tensor,d in zip(tensors,distances):
                pairs=sample_pairs(len(tensor),args.pairs,rng)
                loss=loss+pair_loss(model(tensor),pairs,np.asarray(d[pairs[:,0],pairs[:,1]],dtype=np.float32))/len(tensors)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; previous checkpoint preserved')
            loss.backward();optimizer.step()
            model.eval()
            with torch.no_grad():
                diagnostic=sum(pair_loss(model(x),p,np.asarray(d[p[:,0],p[:,1]],np.float32)).item() for x,p,d in zip(tensors,fixed,distances))/len(tensors)
            if not np.isfinite(diagnostic):raise RuntimeError('Nonfinite diagnostic loss')
            if diagnostic<best:
                best=diagnostic;stale=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:stale+=1
            finished=stale>=args.patience or epoch+1==args.epochs
            progress=dict(epoch=epoch+1,max_epochs=args.epochs,training_loss=float(loss.detach()),diagnostic_loss=diagnostic,
                          best_loss=best,stale_epochs=stale,device=str(device),finished=finished,
                          seconds_per_epoch=(time.monotonic()-then)/(epoch-start+1))
            if epoch%10==0 or finished:print(json.dumps(progress),flush=True)
            atomic_json(out/'progress.json',progress)
            if (epoch+1)%10==0 or finished:
                atomic_checkpoint(checkpoint,dict(signature=signature,epoch=epoch,model=model.state_dict(),
                    optimizer=optimizer.state_dict(),best=best,stale=stale,best_model=best_state,
                    numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,finished=finished))
        model.load_state_dict(best_state);model.eval()
        with torch.no_grad():embeddings=[model(t).cpu().numpy() for t in tensors]
        diagnostics(out,embeddings,graphs,args.neighbors,args.support_factor)
    finally:
        for d in distances:d._mmap.close()


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-parent',default='results');p.add_argument('--graph-root',default='results/spaceexpress_f2_s18')
    p.add_argument('--output-dir',default='results/spaceexpress_f2_s18/shared_alignment')
    p.add_argument('--device',default='cuda:0');p.add_argument('--epochs',type=int,default=10000)
    p.add_argument('--pairs',type=int,default=65536);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--num-hvg',type=int,default=1000);p.add_argument('--hidden',type=int,default=32)
    p.add_argument('--dimensions',type=int,default=4);p.add_argument('--lr',type=float,default=.01)
    p.add_argument('--patience',type=int,default=100);p.add_argument('--neighbors',type=int,default=8)
    p.add_argument('--support-factor',type=float,default=1.0);p.add_argument('--layer')
    p.add_argument('--hvg-input',choices=['log','linear'],default='log',help='Use linear for supplied non-log/imputed values; no inverse-log is then applied for gene selection')
    return p

if __name__=='__main__':
    p=parser();args=p.parse_args()
    if min(args.epochs,args.pairs,args.num_hvg,args.hidden,args.dimensions,args.patience,args.neighbors)<1 or args.dimensions<2 or args.lr<=0 or args.support_factor<=0:
        p.error('Positive parameters required; dimensions must be at least two')
    import sys
    import traceback
    class Tee:
        def __init__(self,console,log):self.console,self.log=console,log
        def write(self,text):self.console.write(text);self.log.write(text);self.flush()
        def flush(self):self.console.flush();self.log.flush()
    logdir=Path(args.output_dir);logdir.mkdir(parents=True,exist_ok=True)
    console=sys.stdout
    with (logdir/'training.log').open('a',buffering=1,encoding='utf-8') as log:
        sys.stdout=Tee(console,log)
        try:run(args)
        except BaseException:
            traceback.print_exc(file=log)
            raise
        finally:sys.stdout=console
