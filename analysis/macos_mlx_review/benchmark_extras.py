"""Diagnostic benchmark for MACOS_MLX_REVIEW.md; not a production backend.

Run in a temporary environment with the reviewed MLX checkout and cached model
weights. Results overwrite the matching JSON file beside this script.
"""

import json
import os
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

source='''
    uint index=thread_position_in_grid.x;
    if (index >= L*D) return;
    uint token=index/D, feature=index%D;
    float sum=0.0f;
    for (uint atom=offsets[token]; atom<offsets[token+1]; atom++) {
        sum += metal::max(float(values[atom*D+feature]),0.0f)*valid[atom];
    }
    out[index]=sum/metal::max(float(counts[token]),1.0f);
'''
kernel=mx.fast.metal_kernel(name='esm_review_segment_mean',input_names=['values','offsets','valid','counts'],output_names=['out'],source=source)
rows=[]
def timed(name,fn,ref=None):
    warm=fn()
    mx.eval(warm)
    mx.synchronize()
    torch.mps.synchronize()
    times=[]
    for _ in range(9):
        start=time.perf_counter()
        out=fn()
        mx.eval(out)
        mx.synchronize()
        torch.mps.synchronize()
        times.append(time.perf_counter()-start)
    row=dict(name=name,median_ms=1000*statistics.median(times))
    if ref is not None:
        row['max_abs_error']=float(mx.max(mx.abs(out-ref)).item())
    rows.append(row)
    print(json.dumps(row),flush=True)

for length in [238,1000]:
    d=768
    n=8*length
    ids=np.arange(n,dtype=np.int32)//8
    offsets=mx.array(np.arange(length+1,dtype=np.uint32)*8)
    valid_np=np.ones(n,dtype=np.float32)
    valid_np[-3:]=0
    valid=mx.array(valid_np)
    counts=mx.array(np.bincount(ids,weights=valid_np,minlength=length).astype(np.float32))
    avg=np.zeros((length,n),dtype=np.float32)
    avg[ids,np.arange(n)]=valid_np
    avg/=np.maximum(np.array(counts)[:,None],1)
    avg=mx.array(avg)
    values=mx.random.normal((n,d))
    mx.eval(avg,values,offsets,valid,counts)
    dense=mx.compile(lambda x:avg@mx.maximum(x,0))
    def segment(x):
        return kernel(inputs=[x,offsets,valid,counts],template=[('L',length),('D',d)],grid=(length*d,1,1),threadgroup=(256,1,1),output_shapes=[(length,d)],output_dtypes=[mx.float32])[0]
    ref=dense(values)
    mx.eval(ref)
    cpu_values=np.array(values).reshape(length,8,d)
    cpu_ref=(np.maximum(cpu_values,0)*valid_np.reshape(length,8,1)).sum(1)/np.maximum(np.array(counts)[:,None],1)
    dense_cpu_error=float(np.max(np.abs(np.array(ref)-cpu_ref)))
    segment_cpu_error=float(np.max(np.abs(np.array(segment(values))-cpu_ref)))
    print(json.dumps({'length':length,'dense_max_abs_error_vs_numpy':dense_cpu_error,'segment_max_abs_error_vs_numpy':segment_cpu_error}),flush=True)
    timed(f'pool_dense_L{length}',lambda:dense(values),ref)
    timed(f'pool_segment_L{length}',lambda:segment(values),ref)
    print(json.dumps({'length':length,'dense_map_bytes':length*n*4,'offsets_and_counts_bytes':(length+1)*4+length*4}),flush=True)

shape=(1,238,238,256)
t=torch.randn(shape,device='mps')
torch.mps.synchronize()
def numpy_bridge():
    return mx.array(t.detach().cpu().numpy())
def dlpack_bridge():
    torch.mps.synchronize()
    return mx.from_dlpack(t,copy=False)
timed('torch_to_mlx_numpy_238',numpy_bridge)
try:
    timed('torch_to_mlx_dlpack_238',dlpack_bridge)
except Exception as exc:
    print(type(exc).__name__,str(exc),flush=True)
    rows.append({'name':'torch_to_mlx_dlpack_238','error':f'{type(exc).__name__}: {exc}'})
Path(__file__).with_name('extra_results.json').write_text(json.dumps(rows,indent=2))
