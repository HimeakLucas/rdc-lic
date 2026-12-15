"""Weight AND activation quantization of the codec, simulated by AIMET inside its forward.

aimet_quant.py materializes quantized weights back into the fp32 codec, which cannot
carry activation quantizers. Here every quantized net is replaced, for the duration of
a measurement, by its QuantizationSimModel, so the codec's own forward pass runs through
fake-quantized weights and activations and the usual evaluate() reads rate (from the
likelihoods) and distortion off it.

A configuration assigns each block (g_a, g_s, hyper, context) a (weight bits,
activation bits) pair; 32 means that half stays fp32. Encodings are computed over the
codec forward, on images that are not the evaluation set.

    sims = build_sims(model, {"g_s": (8, 8)}, dummies, scheme="tf_enhanced")
    with swapped(model, sims):
        calibrate(model, sims, calib_batches)
        result = evaluate(model, images, pads)

Calibrated sims stay valid after the `with` block and can be swapped in again, alone or
together with the sims of other blocks.

Quantizer placement is AIMET's default quantsim configuration: per-channel symmetric
weights, asymmetric activations on every op output and on each net's input. Kept in
fp32 whatever the configuration: biases, GDN beta/gamma, the STanH latent quantizer and
the factorized density of the entropy bottleneck.
"""
import contextlib
import json
import os
import tempfile

import torch

import quant_defs  # noqa: F401  (registers GDN / LowerBound with AIMET)
from aimet_quant import count_quantizers, nets_by_block, strip_activation_quantizers
from quant_defs import drop_gdn_param_quantizers

SCHEMES = {"minmax": "min_max", "tf_enhanced": "post_training_tf_enhanced",
           "percentile": "post_training_percentile"}


def config_file(per_channel=True):
    """AIMET's default quantsim config with the weight granularity made explicit."""
    import aimet_torch.common.quantsim_config as qc
    with open(os.path.join(os.path.dirname(qc.__file__), "default_config.json")) as fh:
        cfg = json.load(fh)
    pc = "True" if per_channel else "False"
    cfg["defaults"]["per_channel_quantization"] = pc
    for t in ("Conv", "ConvTranspose", "Gemm", "MatMul"):
        cfg["op_type"].setdefault(t, {})["per_channel_quantization"] = pc
    # One file per process: the rate points run as parallel processes, and a shared path let one
    # of them read the file while another was rewriting it (empty JSON, failed configuration).
    path = os.path.join(tempfile.gettempdir(), f"aimet_wa_{'pc' if per_channel else 'pt'}_{os.getpid()}.json")
    with open(path, "w") as fh:
        json.dump(cfg, fh)
    return path


def strip_param_quantizers(sim_model):
    for m in sim_model.modules():
        pq = getattr(m, "param_quantizers", None)
        if pq:
            for k in list(pq.keys()):
                pq[k] = None


def build_sims(model, spec, dummies, scheme="tf_enhanced", percentile=99.99, per_channel=True):
    """One QuantizationSimModel per net of every block that `spec` quantizes.

    `spec` maps a block to (weight_bits, activation_bits); a missing block, or (32, 32),
    is left alone. `dummies` maps each net name to an input it receives in the codec
    forward (aimet_quant.capture_inputs). Returns ({net_name: sim}, inventory); the sims
    hold copies, the codec is not modified.
    """
    from aimet_torch import QuantizationSimModel
    from aimet_torch.common.defs import QuantScheme

    cfg = config_file(per_channel)
    sims = {}
    inv = {"n_sims": 0, "n_param_quantizers": 0, "n_act_quantizers": 0}
    # a codec wrapper can list its own nets; WACNN's are listed by aimet_quant
    blocks = model.nets_by_block() if hasattr(model, "nets_by_block") else nets_by_block(model)
    for block, nets in blocks.items():
        w, a = spec.get(block, (32, 32))
        if w >= 32 and a >= 32:
            continue
        for n in nets:
            # a 32-bit half is stripped below; the width passed for it is a placeholder
            sim = QuantizationSimModel(model.get_submodule(n), dummy_input=dummies[n],
                                       quant_scheme=getattr(QuantScheme, SCHEMES[scheme]),
                                       default_param_bw=min(w, 16), default_output_bw=min(a, 16),
                                       config_file=cfg)
            drop_gdn_param_quantizers(sim.model)
            if w >= 32:
                strip_param_quantizers(sim.model)
            if a >= 32:
                strip_activation_quantizers(sim.model)
            if scheme == "percentile":
                sim.set_percentile_value(percentile)
            n_p, n_a = count_quantizers(sim)
            if (w >= 32 and n_p) or (a >= 32 and n_a):
                raise RuntimeError(f"{n}: {n_p} param / {n_a} activation quantizers left in a fp32 half")
            inv["n_sims"] += 1
            inv["n_param_quantizers"] += n_p
            inv["n_act_quantizers"] += n_a
            sims[n] = sim
    return sims, inv


def _set(model, name, new):
    parent, _, leaf = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, leaf, new)


@contextlib.contextmanager
def swapped(model, sims):
    """Run the codec with the given nets replaced by their sims; restore on exit."""
    originals = {n: model.get_submodule(n) for n in sims}
    try:
        for n, sim in sims.items():
            _set(model, n, sim.model)
        yield
    finally:
        for n, net in originals.items():
            _set(model, n, net)


def calibrate(model, sims, batches):
    """Compute the encodings of `sims` together, over the codec's own forward pass.

    The sims must be swapped in. Nets that are swapped in but not listed keep their
    encodings and simply take part in the forward.
    """
    import aimet_torch
    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        for sim in sims.values():
            stack.enter_context(aimet_torch.nn.compute_encodings(sim.model))
        for x in batches:
            model(x, training=False, stanh_level=0)
