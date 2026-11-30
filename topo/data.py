import json
import os
import shutil
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np


def _excluded(cfg):
    with open(cfg['data']['excluded']) as f:
        return {int(l.split()[0]) for l in f if l.strip() and not l.startswith('#')}


def _one(seed, i):
    from .features import g, features, coarse_simp
    from .scenarios import sample
    from .simp import optimize
    t = time.time()
    spec, F, fixed = sample(g, seed, i)
    density, _, _ = optimize(g, F, fixed, spec['vol'])
    y = np.round(density.reshape(40, 20, 20) * 255).astype(np.uint8)
    coarse = np.round(coarse_simp(g, spec)[0] * 255).astype(np.uint8)
    x = features(g, spec, coarse / 255.0).astype(np.float16)
    if x.shape != (13, 40, 20, 20) or y.shape != (40, 20, 20) or not np.isfinite(x).all():
        raise ValueError(f'Invalid sample {i}')
    return i, x, y, spec, time.time() - t


def _update(cfg, ids, workers, max_seconds=float('inf')):
    d = Path(cfg['data']['dir'])
    dest = d / 'dataset'
    stage = d / 'dataset.pending'
    backup = d / 'dataset.previous'
    d.mkdir(parents=True, exist_ok=True)
    if backup.exists():
        if not dest.exists():
            backup.rename(dest)
        else:
            shutil.rmtree(backup)
    old = None
    if dest.exists():
        old = load_dataset(cfg)
        if old[2].get('seed',cfg['seed']) != cfg['seed']:
            raise ValueError('Dataset seed differs from config')
    excluded = _excluded(cfg)
    prior = {} if old is None else {i:k for k,i in enumerate(old[2]['ids']) if i not in excluded}
    todo = sorted(set(ids) - set(prior) - excluded)
    if not todo and old is not None and len(prior)==len(old[2]['ids']):
        print('Dataset already complete; nothing to calculate.', flush=True)
        return
    if not todo and not prior:
        raise ValueError('No eligible samples')

    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    n = len(prior)+len(todo)
    X = np.lib.format.open_memmap(stage/'X.npy','w+',np.float16,(n,13,40,20,20))
    Y = np.lib.format.open_memmap(stage/'Y.npy','w+',np.uint8,(n,40,20,20))
    meta = {'seed':cfg['seed'],'ids':[],'vol':[],'kind':[],'spec':[]}
    def put(i,x,y,spec):
        k=len(meta['ids']); X[k]=x; Y[k]=y
        for key,value in [('ids',i),('vol',spec['vol']),('kind',spec['kind']),('spec',spec)]:
            meta[key].append(value)
    for i,k in sorted(prior.items()):
        put(i, old[0][k], old[1][k], old[2]['spec'][k])
    del old
    t=time.monotonic()
    print(f'{len(prior)} existing, {len(todo)} to process',flush=True)
    if todo:
        with Pool(max(1,workers)) as p:
            for j,(i,x,y,spec,sec) in enumerate(p.imap(partial(_one, cfg['seed']),todo),1):
                put(i,x,y,spec)
                if j%100==0 or j==len(todo): print(f'{j}/{len(todo)}',flush=True)
                if time.monotonic()-t>max_seconds: break
    count=len(meta['ids'])
    X.flush();Y.flush();del X,Y

    if count != n:
        for name,dtype,tail in [('X.npy',np.float16,(13,40,20,20)),('Y.npy',np.uint8,(40,20,20))]:
            path=stage/name
            with open(path,'r+b') as f:
                version=np.lib.format.read_magic(f)
                _,_,_=np.lib.format.read_array_header_1_0(f)
                offset=f.tell(); f.seek(0)
                np.lib.format.write_array_header_1_0(f,{'descr':np.lib.format.dtype_to_descr(np.dtype(dtype)),'fortran_order':False,'shape':(count,*tail)})
                if version!=(1,0) or f.tell()!=offset: raise RuntimeError('Unexpected NPY header size')
                f.truncate(offset+count*np.prod(tail).item()*np.dtype(dtype).itemsize)
    with open(stage/'meta.json','w',encoding='utf8') as f: json.dump(meta,f)
    if dest.exists(): dest.rename(backup)
    try: stage.rename(dest)
    except BaseException:
        if backup.exists(): backup.rename(dest)
        raise
    if backup.exists(): shutil.rmtree(backup)
    print(f'{count} samples -> {dest}',flush=True)


def generate(cfg, ids, workers, max_seconds):
    _update(cfg, ids, workers, max_seconds)


def load_dataset(cfg):
    d = Path(cfg['data']['dir'])/'dataset'
    with open(d/'meta.json',encoding='utf8') as f: meta=json.load(f)
    ids=np.array(meta['ids'])
    X=np.load(d/'X.npy',mmap_mode='r'); Y=np.load(d/'Y.npy',mmap_mode='r')
    if any(len(meta[k]) != len(ids) for k in ('vol', 'kind', 'spec')) or len(set(ids))!=len(ids) or X.shape!=(len(ids),13,40,20,20) or Y.shape!=(len(ids),40,20,20):
        raise ValueError('Dataset shape or ID mismatch')
    split = {'train': np.nonzero(ids % 10 >= 2)[0],
             'val': np.nonzero(ids % 10 == 1)[0],
             'test': np.nonzero(ids % 10 == 0)[0]}
    return X,Y,meta,split
