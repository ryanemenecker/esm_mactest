"""Experimental operation-level precision ablations; not runtime backends."""

from dataclasses import asdict, dataclass

import mlx.core as mx

from esm.models.esmfold2.mlx_backend import _trunk


@dataclass(frozen=True)
class Policy:
    input_half: bool = True
    contraction_half: bool = True
    emit_half: bool = True
    gate_half: bool = True
    ffn_in_half: bool = True
    ffn_out_half: bool = True
    strict_tail: int = 0
    main_only: bool = True


POLICIES = {
    "all_strict": Policy(
        input_half=False,
        contraction_half=False,
        emit_half=False,
        gate_half=False,
        ffn_in_half=False,
        ffn_out_half=False,
    ),
    "ffn_input_half_tail40": Policy(
        input_half=False,
        contraction_half=False,
        emit_half=False,
        gate_half=False,
        ffn_out_half=False,
        strict_tail=40,
    ),
    "ffn_input_half_tail44": Policy(
        input_half=False,
        contraction_half=False,
        emit_half=False,
        gate_half=False,
        ffn_out_half=False,
        strict_tail=44,
    ),
    "ffn_input_half_tail16": Policy(
        input_half=False,
        contraction_half=False,
        emit_half=False,
        gate_half=False,
        ffn_out_half=False,
        strict_tail=16,
    ),
    "ffn_input_half_tail24": Policy(
        input_half=False,
        contraction_half=False,
        emit_half=False,
        gate_half=False,
        ffn_out_half=False,
        strict_tail=24,
    ),
    "ffn_input_half_tail32": Policy(
        input_half=False,
        contraction_half=False,
        emit_half=False,
        gate_half=False,
        ffn_out_half=False,
        strict_tail=32,
    ),
    "small_strict": Policy(),
    "small_tail1_strict": Policy(strict_tail=1),
    "ffn_strict": Policy(ffn_in_half=False, ffn_out_half=False),
    "triangles_strict": Policy(
        input_half=False, contraction_half=False, emit_half=False, gate_half=False
    ),
    "outputs_strict": Policy(emit_half=False, gate_half=False, ffn_out_half=False),
    "inputs_strict": Policy(input_half=False, ffn_in_half=False),
    "contractions_strict": Policy(contraction_half=False),
    "ffn_input_half": Policy(
        input_half=False,
        contraction_half=False,
        emit_half=False,
        gate_half=False,
        ffn_out_half=False,
    ),
    "ffn_input_half_tail1": Policy(
        input_half=False,
        contraction_half=False,
        emit_half=False,
        gate_half=False,
        ffn_out_half=False,
        strict_tail=1,
    ),
    "ffn_input_half_tail8": Policy(
        input_half=False,
        contraction_half=False,
        emit_half=False,
        gate_half=False,
        ffn_out_half=False,
        strict_tail=8,
    ),
    "ffn_output_half": Policy(
        input_half=False,
        contraction_half=False,
        emit_half=False,
        gate_half=False,
        ffn_in_half=False,
    ),
    "contractions_half": Policy(
        input_half=False,
        emit_half=False,
        gate_half=False,
        ffn_in_half=False,
        ffn_out_half=False,
    ),
    "outputs_strict_tail12": Policy(
        emit_half=False, gate_half=False, ffn_out_half=False, strict_tail=12
    ),
    "tail16_strict": Policy(strict_tail=16),
}


def mm(x, weight):
    return (x.astype(weight.dtype) @ weight).astype(mx.float32)


def triangle(p, z, mask, outgoing, half):
    n = mx.fast.layer_norm(z, p["ln_w"], p["ln_b"], _trunk._EPS)
    projected = mm(n, p["input"])
    a, b, ga, gb = [v.transpose(0, 3, 1, 2) for v in mx.split(projected, 4, axis=-1)]
    a, b = a * mx.sigmoid(ga), b * mx.sigmoid(gb)
    if mask is not None:
        a, b = a * mask[:, None], b * mask[:, None]
    if half:
        a, b = a.astype(mx.float16), b.astype(mx.float16)
    contracted = (a @ b.swapaxes(2, 3) if outgoing else a.swapaxes(2, 3) @ b).astype(
        mx.float32
    )
    n_mix = mx.fast.layer_norm(
        contracted.transpose(0, 2, 3, 1),
        p["mix_w"],
        p["mix_b"],
        _trunk._EPS / (_trunk._SCALE**2 if half else 1),
    )
    return mm(n_mix, p["emit"]) * mx.sigmoid(mm(n, p["gate"]))


def forward(policy):
    def run(params, pair, mask):
        z = pair.astype(mx.float32)
        if mask is not None:
            mask = mask.astype(mx.float32)
        for index, p in enumerate(params):
            half = policy.contraction_half and index < len(params) - policy.strict_tail
            z = z + triangle(p["out"], z, mask, True, half)
            z = z + triangle(p["in"], z, mask, False, half)
            h = mx.fast.layer_norm(z, p["ln_w"], p["ln_b"], _trunk._EPS)
            a, b = mx.split(mm(h, p["ffn_in"]), 2, axis=-1)
            z = z + mm((a * mx.sigmoid(a)) * b, p["ffn_out"])
        return z

    return run


def parameters(full, policy):
    params = []
    for index, p in enumerate(full):
        strict = index >= len(full) - policy.strict_tail

        def convert(w, half):
            return w.astype(mx.float16) if half and not strict else w

        def tri(t):
            result = dict(t)
            weight = t["input"]
            if policy.contraction_half and not strict:
                c = weight.shape[-1] // 4
                weight = mx.concatenate(
                    [weight[:, :c] / _trunk._SCALE, weight[:, c:]], axis=-1
                )
            result["input"] = convert(weight, policy.input_half)
            result["emit"] = convert(t["emit"], policy.emit_half)
            result["gate"] = convert(t["gate"], policy.gate_half)
            return result

        params.append(
            {
                **p,
                "out": tri(p["out"]),
                "in": tri(p["in"]),
                "ffn_in": convert(p["ffn_in"], policy.ffn_in_half),
                "ffn_out": convert(p["ffn_out"], policy.ffn_out_half),
            }
        )
    return params


def install(runtime, original, policy):
    class PolicyTrunk(original):
        def __init__(self, trunk, dtype):
            super().__init__(trunk, "float32")
            if dtype == "mixed":
                with mx.stream(mx.gpu):
                    self.params = parameters(self.params, policy)
                    mx.eval(self.params)
                self._forward = mx.compile(forward(policy))

    setattr(runtime, "MlxTrunk", PolicyTrunk)
    return asdict(policy)
