"""Weight-only quantization of the codec through AIMET, materialized back into fp32.

The AIMET counterpart of weight_quant.apply_mixed. Every quantized block is split
into the standalone nets it is made of (g_a, g_s, h_a, h_mean_s, h_scale_s and the
per-slice context transforms), each net gets its own QuantizationSimModel, and the
quantized weights are copied back into the plain model. The codec itself never runs
inside a sim, so compress()/decompress() keep working.

Activations are not quantized (act_bits = 32). AIMET 2.42 rejects a config that turns
output quantization off by default, so the sims are built with it and every input /
output quantizer is then removed; the count is verified with named_quantizers(). With no activation
quantizer, every encoding is a function of the weights alone, so no calibration data
is needed - one forward of each sim on its own captured input computes them.
"""
import json
import os
import tempfile

import torch

import quant_defs  # noqa: F401  (registers GDN / LowerBound with AIMET)
from quant_defs import drop_gdn_param_quantizers

SCHEMES = ("min_max", "post_training_percentile", "post_training_tf_enhanced")


def nets_by_block(model):
    ctx = [f"{k}.{i}" for k in ("cc_mean_transforms", "cc_scale_transforms", "lrp_transforms")
           for i in range(model.num_slices)]
    return {"g_a": ["g_a"], "g_s": ["g_s"],
            "hyper": ["h_a", "h_mean_s", "h_scale_s"], "context": ctx}


def config_file(per_channel, symmetric):
    """AIMET config fixing weight granularity and symmetry; activations are stripped later."""
    pc = "True" if per_channel else "False"
    cfg = {
        "defaults": {"ops": {"is_output_quantized": "True"},
                     "params": {"is_quantized": "True", "is_symmetric": str(bool(symmetric))},
                     "strict_symmetric": "False", "per_channel_quantization": pc},
        "params": {"bias": {"is_quantized": "False"}},
        "op_type": {t: {"per_channel_quantization": pc} for t in ("Conv", "ConvTranspose", "Gemm", "MatMul")},
        "supergroups": [], "model_input": {"is_input_quantized": "True"}, "model_output": {},
    }
    # One file per process, so parallel sweeps never read a file another one is rewriting.
    path = os.path.join(tempfile.gettempdir(),
                        f"aimet_wonly_{'pc' if per_channel else 'pt'}_{'sym' if symmetric else 'asym'}_{os.getpid()}.json")
    with open(path, "w") as fh:
        json.dump(cfg, fh)
    return path


def capture_inputs(model, names, x):
    """First input each net receives during one forward pass of the codec."""
    got, handles = {}, []
    for n in names:
        handles.append(model.get_submodule(n).register_forward_pre_hook(
            lambda m, inp, n=n: got.setdefault(n, inp[0].detach().clone())))
    with torch.no_grad():
        model(x, training=False, stanh_level=0)
    for h in handles:
        h.remove()
    return got


def strip_activation_quantizers(sim_model):
    for m in sim_model.modules():
        for attr in ("input_quantizers", "output_quantizers"):
            qs = getattr(m, attr, None)
            if qs is not None:
                for i in range(len(qs)):
                    qs[i] = None


def count_quantizers(sim):
    n_param = n_act = 0
    for name, _q in sim.named_quantizers():
        # a sim whose model is a single layer names them without a prefix
        if name.startswith("param_quantizers.") or ".param_quantizers." in name:
            n_param += 1
        else:
            n_act += 1
    return n_param, n_act


def materialize(sim_model, fp32_net, prefix):
    """Copy every quantized parameter of the sim into the matching fp32 module.

    Returns {full_module_name: info}; info records the quantizer's shape, which
    tells per-channel from per-tensor and on which axis the channels lie.
    """
    out = {}
    with torch.no_grad():
        for name, m in sim_model.named_modules():
            for pname, q in (getattr(m, "param_quantizers", None) or {}).items():
                if q is None:
                    continue
                wq = q(getattr(m, pname)).as_subclass(torch.Tensor)
                getattr(fp32_net.get_submodule(name), pname).copy_(wq)
                full = f"{prefix}.{name}" if name else prefix
                out[full] = {"param": pname, "bitwidth": int(q.bitwidth),
                             "symmetric": bool(q.symmetric), "shape": list(q.shape),
                             "weight_shape": list(wq.shape)}
    return out


def apply_aimet(model, block_of, bits_by_block, dummies, per_channel=True,
                scheme="min_max", symmetric=True, percentile=99.9):
    """Quantize each block at its own bit-width through AIMET; 32 leaves it fp32.

    `dummies` maps each net name to the input captured by capture_inputs.
    Returns ({module_name: bits}, inventory) - the first matches what
    weight_quant.apply_mixed returns, so the complexity term is charged the same way.
    """
    from aimet_torch import QuantizationSimModel
    from aimet_torch.common.defs import QuantScheme

    cfg = config_file(per_channel, symmetric)
    touched, inv = {}, {"n_sims": 0, "n_param_quantizers": 0, "n_act_quantizers": 0, "params": {}}
    for block, nets in nets_by_block(model).items():
        bits = bits_by_block.get(block, 32)
        if bits >= 32:
            continue
        for n in nets:
            net = model.get_submodule(n)
            sim = QuantizationSimModel(net, dummy_input=dummies[n],
                                       quant_scheme=getattr(QuantScheme, scheme),
                                       default_param_bw=bits, default_output_bw=32,
                                       config_file=cfg)
            drop_gdn_param_quantizers(sim.model)
            strip_activation_quantizers(sim.model)
            if scheme == "post_training_percentile":
                sim.set_percentile_value(percentile)
            n_p, n_a = count_quantizers(sim)
            if n_a:
                raise RuntimeError(f"{n}: {n_a} activation quantizers in a weight-only sim")
            sim.compute_encodings(lambda m, x: m(x), dummies[n])
            info = materialize(sim.model, net, n)
            inv["n_sims"] += 1
            inv["n_param_quantizers"] += n_p
            inv["params"].update(info)
            touched.update({k: bits for k, v in info.items() if v["param"] == "weight"})
            del sim
    return touched, inv
