"""Diagnostic benchmark for MACOS_MLX_REVIEW.md; not a production backend.

Run in a temporary environment with the reviewed MLX checkout and cached model
weights. Results overwrite the matching JSON file beside this script.
"""

import copy
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import mlx.core as mx

sys.path[:0]=[str(Path(__file__).resolve().parents[2]),str(Path(os.environ.get('ESM_MLX_PORT','/tmp/esmfold2-mlx-review'))/'src')]
from esm.models.esmfold2 import EsmFold2Model
from esm.models.esmfold2.layers import TriangleMultiplicativeBlock, Transition
from esmfold2_mlx import fast_trunk, mlx_trunk, mlx_trunk_kernels
from esmfold2_mlx.var_mlx_trunk import MLXFoldingTrunk

torch.set_num_threads(4)
torch.manual_seed(17)
print(json.dumps({'torch':torch.__version__,'mlx':mx.__version__,'mps':torch.backends.mps.is_available(),'MLX_ENABLE_TF32':os.getenv('MLX_ENABLE_TF32','unset')}),flush=True)
folder=Path(os.environ.get('ESM_FOLD_WEIGHTS',str(Path.home()/'.cache/huggingface/hub/models--biohub--ESMFold2/snapshots/8fc3ff471022fdce52c77030685eb775de0c00a3')))
model=EsmFold2Model.from_pretrained(folder,load_esmc=False,device='cpu').eval()
model.set_kernel_backend(None)
trunk=model.folding_trunk
print('pretrained standard trunk blocks',len(trunk.blocks),flush=True)
del model
models={}
for name in ['torch_chunk64','torch_unchunked','torch_split_weights','torch_contiguous_splits']:
    m=copy.deepcopy(trunk).to('mps').eval()
    m.set_chunk_size(64 if name=='torch_chunk64' else None)
    if name=='torch_split_weights':
        fast_trunk.apply(m,chunk_size=None)
    models[name]=m

def tri_contig(self,pair_grid,visibility=None):
    n=self.norm_start(pair_grid)
    packed=self.proj_bundle(n)
    s,g=packed.split(2*self.latent_channels,dim=-1)
    routed=s.contiguous()*torch.sigmoid(g.contiguous())
    if visibility is not None:
        routed=routed*visibility.unsqueeze(-1)
    a,b=routed.float().chunk(2,dim=-1)
    c=self._triangular_contract(a,b)
    return self.proj_emit(self.norm_mix(c))*torch.sigmoid(self.proj_gate(n))

def trans_contig(self,x):
    h=self.norm(x)
    a,b=self.ffn.w12(h).split(self.ffn.hidden_features,dim=-1)
    return x+self.ffn.w3(F.silu(a.contiguous())*b.contiguous())

for m in models['torch_contiguous_splits'].modules():
    if isinstance(m,TriangleMultiplicativeBlock):
        m.forward=tri_contig.__get__(m)
    elif isinstance(m,Transition):
        m.forward=trans_contig.__get__(m)

models['mlx_fp32']=MLXFoldingTrunk(trunk,mx.float32)
models['mlx_fp16']=MLXFoldingTrunk(trunk,mx.float16)
models['mlx_fp16_metal']=MLXFoldingTrunk(trunk,mx.float16)
models['mlx_fp16_metal']._fn=mlx_trunk_kernels.make_trunk(mx.float16)
del trunk
results=[]

def sync():
    mx.synchronize()
    torch.mps.synchronize()

selected=os.getenv('ESM_MLX_VARIANTS')
if selected:
    models={k:v for k,v in models.items() if k in selected.split(',')}
for length in [int(v) for v in os.getenv('ESM_MLX_LENGTHS','76,146,238').split(',')]:
    x=(torch.randn(1,length,length,256)*0.2).to('mps')
    mask=torch.ones(1,length,length,device='mps')
    ref=None
    for name,m in models.items():
        try:
            with torch.inference_mode():
                out=m(x,pair_attention_mask=mask)
                sync()
                times=[]
                for _ in range(3):
                    start=time.perf_counter()
                    out=m(x,pair_attention_mask=mask)
                    sync()
                    times.append(time.perf_counter()-start)
                y=out.float().cpu()
            if ref is None:
                ref=y
            row={'length':length,'variant':name,'median_s':statistics.median(times),'times_s':times,
                 'finite':bool(y.isfinite().all()),'rms_vs_reference':float((y-ref).square().mean().sqrt()),
                 'relative_rms_vs_reference':float((y-ref).square().mean().sqrt()/ref.square().mean().sqrt())}
        except Exception as exc:
            import traceback
            traceback.print_exc(limit=4)
            row={'length':length,'variant':name,'error':f'{type(exc).__name__}: {exc}'}
        results.append(row)
        print(json.dumps(row),flush=True)
        Path(os.getenv('ESM_MLX_RESULTS',str(Path(__file__).with_name('trunk_results.json')))).write_text(json.dumps(results,indent=2))
    del x,mask,ref,y,out
    gc.collect()
    torch.mps.empty_cache()
    mx.clear_cache()
