"""Memory-bounded adaptation of SpaceExpress's shared encoder and KK objective.

MIT upstream attribution: see LICENSE and UPSTREAM.json. No DSE/R is imported.
All cells are encoded; only training pairs are sampled. Intrinsic dimensions are
not anatomical x/y coordinates. Correspondence requires anatomical review.
"""
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .graph import sha256


def atomic_json(path, value):
    path=Path(path)
    partial=path.with_suffix('.partial.json')
    partial.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    partial.replace(path)


def distance_cache(source, destination, n, expected_sha):
    """Convert our own generated PKL stream to a uint16 memory map, one row at a time."""
    source,destination=Path(source),Path(destination)
    metadata=destination.with_suffix('.json')
    if sha256(source)!=expected_sha:
        raise ValueError(f'Shortest-path checksum mismatch: {source}')
    identity=dict(source_sha256=expected_sha,cells=n,format='uint16_hops_v1')
    if destination.exists() and metadata.exists():
        old=json.loads(metadata.read_text())
        if all(old.get(k)==v for k,v in identity.items()) and old.get('sha256')==sha256(destination):
            matrix=np.load(destination,mmap_mode='r',allow_pickle=False)
            if matrix.shape==(n,n) and matrix.dtype==np.uint16:
                return matrix
            matrix._mmap.close()
    partial=destination.with_suffix('.partial.npy')
    matrix=np.lib.format.open_memmap(partial,mode='w+',dtype=np.uint16,shape=(n,n))
    try:
        with source.open('rb') as handle:
            for i in range(n):
                record=pickle.load(handle)
                if set(record)!={i}:
                    raise ValueError('Shortest-path node order mismatch')
                row=np.asarray(record[i][0],dtype=float)
                if (row.shape!=(n,) or not np.isfinite(row).all() or row[i]!=0
                    or (row<0).any() or (row>=65535).any() or not np.equal(row,np.floor(row)).all()
                    or np.count_nonzero(row==0)!=1):
                    raise ValueError(f'Invalid graph-distance row {i}')
                matrix[i]=row
                if (i+1)%2000==0: print(f'Distance cache: {i+1:,}/{n:,}',flush=True)
            if handle.read(1): raise ValueError('Extra shortest-path records')
        matrix.flush()
    finally:
        matrix._mmap.close()
    partial.replace(destination)
    atomic_json(metadata,dict(**identity,sha256=sha256(destination)))
    return np.load(destination,mmap_mode='r',allow_pickle=False)


def sample_pairs(n, count, rng):
    """Uniform distinct unordered pairs without allocating an n-by-n mask."""
    total=n*(n-1)//2
    count=min(count,total)
    # Sampling triangular ranks avoids collision/rejection slowdowns on tiny data.
    ranks=rng.choice(total,size=count,replace=False)
    first=np.floor((2*n-1-np.sqrt((2*n-1)**2-8*ranks))/2).astype(np.int64)
    start=first*(2*n-first-1)//2
    # Correct any boundary roundoff in the inverse triangular-number formula.
    too_high=start>ranks
    first[too_high]-=1
    start=first*(2*n-first-1)//2
    second=first+1+ranks-start
    return np.column_stack([first,second])


def pair_loss(embedding, pairs, distances, reduction='mean'):
    import torch
    idx=torch.as_tensor(pairs,device=embedding.device,dtype=torch.long)
    d=torch.as_tensor(distances,device=embedding.device,dtype=embedding.dtype)
    if torch.any(d<=0) or not torch.isfinite(d).all():
        raise ValueError('Training pairs must have finite positive graph distances')
    delta=(embedding[idx[:,0]]-embedding[idx[:,1]]).abs().sum(dim=1)
    values=((delta-d)/d).square()
    return values.sum() if reduction=='sum' else values.mean()


def make_encoder(genes,hidden=32,dimensions=4):
    from torch import nn
    return nn.Sequential(nn.Linear(genes,hidden),nn.BatchNorm1d(hidden),nn.ReLU(),nn.Linear(hidden,dimensions))


def support_matches(a,b,k=8,factor=1.0):
    """Bidirectional local-distance support; no extrapolation or one-to-one claim.

    Keep neighbors inside BOTH sections' kth-within-section-neighbor radii,
    multiplied by factor. These are geometric diagnostics, not anatomical proof.
    """
    a,b=np.asarray(a,float),np.asarray(b,float)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or min(len(a),len(b))<=k or factor<=0:
        raise ValueError('Need finite embeddings with more than k cells per section and positive support factor')
    ta,tb=cKDTree(a),cKDTree(b)
    ra=ta.query(a,k=k+1)[0][:,-1]
    rb=tb.query(b,k=k+1)[0][:,-1]
    distances,indices=ta.query(b,k=k)
    if k==1: distances,indices=distances[:,None],indices[:,None]
    valid=(distances<=factor*rb[:,None]) & (distances<=factor*ra[indices])
    # A forager endpoint must itself be locally supported by a soldier location.
    reverse_d,reverse_i=tb.query(a,k=1)
    supported_a=(reverse_d<=factor*ra)&(reverse_d<=factor*rb[reverse_i])
    valid &= supported_a[indices]
    weights=np.where(valid,1/np.maximum(distances,1e-12)**2,0.)
    exact=valid & (distances<=1e-12)
    has_exact=exact.any(axis=1)
    weights[has_exact]=exact[has_exact].astype(float)
    sums=weights.sum(axis=1,keepdims=True)
    weights=np.divide(weights,sums,out=np.zeros_like(weights),where=sums>0)
    return dict(indices=indices,distances=distances,weights=weights,
                supported=(sums[:,0]>0),supported_f2=supported_a,
                f2_radius=ra,s18_radius=rb)
