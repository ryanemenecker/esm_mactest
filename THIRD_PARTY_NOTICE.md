The code in this repository depends on the following third-party libraries:

| Library | License | Link |
|----------|----------|----------|
| flash-attn | BSD | https://github.com/Dao-AILab/flash-attention/blob/main/LICENSE |
| PyTorch | BSD | https://github.com/pytorch/pytorch/blob/main/LICENSE |
| xformers | BSD | https://github.com/facebookresearch/xformers/blob/main/LICENSE |
| jaxtyping | MIT | https://github.com/patrick-kidger/jaxtyping/blob/main/LICENSE |
| einops | MIT | https://github.com/arogozhnikov/einops/blob/main/LICENSE |
| omegaconf | BSD | https://github.com/omry/omegaconf/blob/master/LICENSE |
| attrs | MIT | https://github.com/python-attrs/attrs/blob/main/LICENSE |
| scipy | BSD-3-Clause | https://github.com/scipy/scipy/blob/main/LICENSE.txt<br>https://github.com/scipy/scipy/blob/main/LICENSES_bundled.txt |
| lightning / torchmetrics | Apache 2.0 | https://github.com/Lightning-AI/torchmetrics/blob/master/LICENSE |
| MLX (optional) | MIT | https://github.com/ml-explore/mlx/blob/main/LICENSE |

The optional ESMFold2 MLX trunk adapts the triangle-contraction and FP16
rescaling implementation from [esmfold2-mlx](https://github.com/abhi0raj/esmfold2-mlx)
at revision 593ef3ee6a9cc12216a138550719567d8d6e1d72.
Copyright (c) 2026 the esmfold2-mlx authors. Its MIT license is included at
esm/models/esmfold2/mlx_backend/LICENSE.
