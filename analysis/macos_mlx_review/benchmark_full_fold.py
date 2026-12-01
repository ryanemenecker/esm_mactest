"""Diagnostic benchmark for MACOS_MLX_REVIEW.md; not a production backend.

Run in a temporary environment with the reviewed MLX checkout and cached model
weights. Results overwrite the matching JSON file beside this script.
"""

import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import mlx.core as mx

sys.path[:0]=[str(Path(__file__).resolve().parents[2]),str(Path(os.environ.get('ESM_MLX_PORT','/tmp/esmfold2-mlx-review'))/'src')]
from esm.models.esmfold2 import EsmFold2Model, ESMFold2InputBuilder, ProteinInput, StructurePredictionInput
from esmfold2_mlx.var_6b_mlx_trunks16k import apply as mlx_trunks

torch.set_num_threads(4)
root=Path(os.environ.get('ESM_HF_CACHE',str(Path.home()/'.cache/huggingface/hub')))
folder=root/'models--biohub--ESMFold2/snapshots/8fc3ff471022fdce52c77030685eb775de0c00a3'
lm=root/'models--biohub--ESMC-6B/snapshots/45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a'
model=EsmFold2Model.from_pretrained(folder,load_esmc=False,device='cpu').eval()
model.load_esmc(str(lm),precision='fp32')
model.to('mps')
model.set_kernel_backend(None)
builder=ESMFold2InputBuilder(ccd_cache=folder)
spi=StructurePredictionInput(sequences=[ProteinInput(id='A',sequence='MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG')])

def sync():
    mx.synchronize()
    torch.mps.synchronize()

def fold(seed=0):
    return builder.fold(model,spi,num_loops=3,num_sampling_steps=20,num_diffusion_samples=1,seed=seed,lm_dropout=0.0)

def coords(out):
    return np.asarray(out.complex.atom_coordinates,dtype=np.float64).reshape(-1,3)

def rmsd(x,y):
    x=x-x.mean(0)
    y=y-y.mean(0)
    u,_,v=np.linalg.svd(x.T@y)
    r=u@np.diag([1,1,np.sign(np.linalg.det(u@v))])@v
    return float(np.sqrt(np.mean(np.sum((x@r-y)**2,axis=-1))))

rows=[]
refs={}
for variant in ['torch_baseline','mlx_fp16_metal_trunks']:
    if variant.startswith('mlx'):
        mlx_trunks(model)
        gc.collect()
        torch.mps.empty_cache()
    fold()
    sync()
    times=[]
    for _ in range(3):
        sync()
        start=time.perf_counter()
        out=fold()
        sync()
        times.append(time.perf_counter()-start)
    xyz=coords(out)
    if not refs:
        refs[0]=xyz.copy()
    row={'variant':variant,'length':76,'loops':3,'steps':20,'sample_count':1,'seed':0,'lm_dropout':0.0,
         'median_s':statistics.median(times),'times_s':times,'coordinates_finite':bool(np.isfinite(xyz).all()),
         'plddt_mean':float(out.plddt.mean()),'ptm':float(out.ptm),'rmsd_vs_torch_seed0':rmsd(xyz,refs[0])}
    out=fold(seed=1)
    sync()
    xyz=coords(out)
    if variant=='torch_baseline':
        refs[1]=xyz.copy()
    row['seed1_rmsd_vs_torch']=rmsd(xyz,refs[1])
    row['seed1_plddt_mean']=float(out.plddt.mean())
    row['seed1_ptm']=float(out.ptm)
    rows.append(row)
    print(json.dumps(row),flush=True)
    Path(__file__).with_name('full_fold_results.json').write_text(json.dumps(rows,indent=2))
