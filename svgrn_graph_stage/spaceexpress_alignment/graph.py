"""Sparse adaptation of SpaceExpress's undirected, unweighted kNN graph stage.

Upstream: YeojinKim220/SpaceExpress, utils.shortest_path, MIT license.
Pinned reference: 2d1100e373384dd8236233983edbce166a70139b.
Disconnected components are preserved unless explicitly connected by the caller.
"""
import hashlib
import pickle
import shutil
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components, shortest_path
from sklearn.neighbors import kneighbors_graph


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def make_graph(xy, k=None):
    xy=np.asarray(xy,dtype=float)
    if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<2 or not np.isfinite(xy).all():
        raise ValueError('Need at least two finite 2D coordinates')
    if len(np.unique(xy,axis=0))!=len(xy):
        raise ValueError('Duplicate spatial locations: select one source_d version before building a graph')
    if k is not None and (isinstance(k,bool) or not isinstance(k,int) or not 1<=k<len(xy)):
        raise ValueError('k must be an integer between 1 and n_cells-1')
    candidates=[k] if k is not None else range(min(4,len(xy)-1),min(20,len(xy)-1)+1)
    for selected in candidates:
        directed=kneighbors_graph(xy,selected,mode='connectivity',include_self=False)
        graph=directed.maximum(directed.T).astype(np.uint8).tocsr()
        count, components=connected_components(graph,directed=False)
        if count==1:
            break
    return graph,dict(k=int(selected),components=int(count),component_labels=components,
                      cells=len(xy),edges=int(graph.nnz//2))


def write_shortest_pickle(graph, destination, chunk=32):
    """Write exactly the upstream stream of {node: [[all distances]]} records.

    Only chunk*n distances are materialized. A partial file is never published.
    """
    graph=sparse.csr_matrix(graph)
    if chunk<1 or graph.shape[0]!=graph.shape[1] or connected_components(graph,directed=False,return_labels=False)!=1:
        raise ValueError('Shortest paths require a connected square graph and positive chunk size')
    destination=Path(destination)
    required=graph.shape[0]**2*9+64*1024**2
    if shutil.disk_usage(destination.parent).free<required:
        raise OSError(f'Not enough free storage for conservative PKL estimate: {required/2**30:.2f} GiB')
    temporary=destination.with_suffix('.partial.pkl')
    try:
        with temporary.open('wb') as handle:
            for start in range(0,graph.shape[0],chunk):
                distances=shortest_path(graph,directed=False,unweighted=True,
                    indices=np.arange(start,min(start+chunk,graph.shape[0])),method='D')
                if not np.isfinite(distances).all():
                    raise ValueError('Nonfinite graph distance')
                for offset,row in enumerate(distances):
                    pickle.dump({start+offset:[row.astype(np.int64).tolist()]},handle,protocol=pickle.HIGHEST_PROTOCOL)
                print(f'Shortest paths: {min(start+chunk,graph.shape[0]):,}/{graph.shape[0]:,}',flush=True)
            handle.flush()
            import os
            os.fsync(handle.fileno())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return sha256(destination)


def connect_two_components(graph, xy):
    """Explicit nearest-pair fallback, equivalent to upstream for two components.

    The added edge counts as one hop, not its geometric distance.
    """
    from scipy.spatial import cKDTree
    count, labels=connected_components(graph,directed=False)
    if count==1:
        return graph, []
    if count!=2:
        raise ValueError('Explicit bridge supports exactly two components; review this graph')
    a,b=(np.flatnonzero(labels==i) for i in range(2))
    distances, nearest=cKDTree(np.asarray(xy)[a]).query(np.asarray(xy)[b])
    j=int(np.argmin(distances))
    u,v=int(a[nearest[j]]),int(b[j])
    result=graph.tolil(copy=True)
    result[u,v]=result[v,u]=1
    edge=dict(node_a=u,node_b=v,gap=float(distances[j]),
              component_a_size=len(a),component_b_size=len(b),graph_hops=1)
    return result.tocsr(),[edge]
