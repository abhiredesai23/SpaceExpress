"""Prepare f2/s18 SpaceExpress graphs from completed SVGRN section partitions.

Generates shortest-path PKL files; no preexisting PKL, GPU, SVGRN fitting or
DSE statistical tests are required. This stage does not align the two sections.
"""
import argparse
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from spaceexpress_alignment.graph import make_graph, write_shortest_pickle, sha256, connect_two_components


def metadata(parent, section, reference):
    root=Path(parent)/f'{section}_by_source_d'
    records=json.loads((root/'partitions/manifest.json').read_text())
    labels=sorted({str(r['source_d']) for r in records if r.get('source')==section})
    if len(labels)!=4 or reference not in labels:
        raise ValueError(f'Need four {section} groups including reference {reference}')
    samples={}
    for label in labels:
        path=root/'partitions'/f'{section}_source_d_{label}.h5ad'
        data=ad.read_h5ad(path,backed='r')
        try:
            obs=data.obs.copy()
            if not obs.source.astype(str).eq(section).all() or not obs.source_d.astype(str).eq(label).all() or not obs.index.is_unique:
                raise ValueError(f'Wrong source labels or duplicate cell IDs: {path}')
            samples[label]=obs
        finally:
            data.file.close()
    base=samples[reference]
    xy=base[['x','y']].to_numpy(float)
    lookup={tuple(point):i for i,point in enumerate(xy)}
    if len(lookup)!=len(xy) or not np.isfinite(xy).all():
        raise ValueError(f'{section}: duplicate/nonfinite reference coordinates')
    mapping=[]
    for label,obs in samples.items():
        keys=[tuple(v) for v in obs[['x','y']].to_numpy(float)]
        if len(keys)!=len(xy) or len(set(keys))!=len(keys) or set(keys)!=set(lookup):
            raise ValueError(f'{section}: source_d={label} spatial locations differ; cannot reuse one graph')
        mapping.extend(dict(section=section,source_d=label,cell_index=i,cell_id=str(cell),node_id=lookup[key])
                       for i,(cell,key) in enumerate(zip(obs.index,keys)))
    return xy,pd.DataFrame(mapping),labels


def prepare(parent, output, reference='02', k=None, chunk=32, graphs_only=False, connect_components=False):
    parent,output=Path(parent).resolve(),Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    reports={}
    for section in ['f2','s18']:
        xy,mapping,labels=metadata(parent,section,reference)
        folder=output/section
        folder.mkdir(exist_ok=True)
        signature=hashlib.sha256(json.dumps(dict(xy=xy.tolist(),mapping=mapping.to_dict('records'),k=k,
            reference=reference,algorithm='undirected_binary_knn_no_bridges_v1'),sort_keys=True).encode()).hexdigest()
        status_path=folder/'graph_status.json'
        old=json.loads(status_path.read_text()) if status_path.exists() else {}
        if old and old.get('signature')!=signature:
            raise ValueError(f'Existing graph inputs differ in {folder}; use a new output directory')
        graph,info=make_graph(xy,k)
        if old.get('bridge_edges') and not connect_components:
            raise ValueError('This graph has an explicit bridge; repeat --connect-components to preserve it')
        original_labels=info['component_labels'].copy()
        before=info['components']
        bridges=[]
        if connect_components and before!=1:
            if not (folder/'knn_graph_before_bridge.npz').exists():
                sparse.save_npz(folder/'knn_graph_before_bridge.npz',graph)
                (folder/'graph_status_before_bridge.json').write_text(json.dumps(old,indent=2))
            graph,bridges=connect_two_components(graph,xy)
            info['components']=1
            info['edges']=int(graph.nnz//2)
            print(f'{section}: added explicit nearest-pair bridge: {bridges}',flush=True)
        if (folder/'shortest_paths.pkl').exists() and old.get('bridge_edges',[])!=bridges:
            raise ValueError('Existing shortest paths use a different bridge policy; preserved without overwrite')
        if bridges:
            pd.DataFrame(bridges).to_csv(folder/'bridge_edges.csv',index=False)
        nodes=pd.DataFrame(dict(node_id=np.arange(len(xy)),x=xy[:,0],y=xy[:,1]))
        nodes.to_csv(folder/'nodes.csv',index=False)
        mapping.to_csv(folder/'cell_mapping.csv',index=False)
        sparse.save_npz(folder/'knn_graph.npz',graph)
        nodes.assign(component=info.pop('component_labels')).to_csv(folder/'graph_components.csv',index=False)
        report=dict(section=section,reference_source_d=reference,source_d_groups=labels,signature=signature,
            **info,components_before_bridge=before,bridge_edges=bridges,dense_float64_distances_GiB=len(xy)**2*8/2**30,
            chunk_distance_memory_MiB=min(chunk,len(xy))*len(xy)*8/2**20,
            stage='graph_only',shared_coordinates_ready=False)
        path=folder/'shortest_paths.pkl'
        if info['components']!=1:
            report['stage']='disconnected_graph_needs_review'
            report['message']='No cross-gap bridges added. Review components/anatomical regions or choose k explicitly.'
        elif path.exists():
            if old.get('shortest_paths_sha256')!=sha256(path):
                raise ValueError(f'Unverified or damaged PKL preserved at {path}; use a new output directory')
            report['shortest_paths_sha256']=old['shortest_paths_sha256']
            report['stage']='shortest_paths_ready'
            print(f'Reusing verified {section} shortest paths',flush=True)
        elif not graphs_only:
            report['shortest_paths_sha256']=write_shortest_pickle(graph,path,chunk)
            report['stage']='shortest_paths_ready'
        status_path.write_text(json.dumps(report,indent=2)+'\n')
        reports[section]=report
        print(f'{section}: {len(xy):,} unique locations; k={info["k"]}; components={info["components"]}; {report["stage"]}',flush=True)
    (output/'preparation_status.json').write_text(json.dumps(reports,indent=2)+'\n')
    return reports


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-parent',default='results')
    parser.add_argument('--output-dir',default='results/spaceexpress_f2_s18')
    parser.add_argument('--reference-source-d',default='02')
    parser.add_argument('--k',type=int)
    parser.add_argument('--chunk',type=int,default=32)
    parser.add_argument('--graphs-only',action='store_true')
    parser.add_argument('--connect-components',action='store_true',help='Explicitly connect two components at their closest pair; retain all cells')
    args=parser.parse_args()
    if args.chunk<1:
        parser.error('chunk must be positive')
    prepare(args.run_parent,args.output_dir,args.reference_source_d,args.k,args.chunk,args.graphs_only,args.connect_components)
