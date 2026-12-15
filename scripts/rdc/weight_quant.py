"""Fake-quantization of the codec's weights, applied in place.

This is the cheap stand-in for a real toolkit (AIMET): round-to-nearest affine
quantization simulated in fp32. It exists to answer one question before any
toolkit is installed - does the RDC point cloud have genuine three-dimensional
structure, or do every configuration collapse onto a single trade-off curve?

What is quantized: the `weight` of Conv2d / ConvTranspose2d / Linear inside the
selected blocks. Biases stay fp32 (standard practice: they are few and sensitive)
and so do the STanH parameters, which are the LATENT quantizer, not model weights.
The factorized density's internal matrices are left alone as well - touching them
would force a CDF table rebuild and confounds a first reading.

Note on the entropy model: its weights are never used to build the CDF tables
(those are indexed by scale at runtime), so quantizing h_scale_s or the context
transforms changes the RATE through the predicted scales, with no table rebuild
needed. That rate coupling is what makes this a 3-D problem and not a 2-D one.
"""
import torch
import torch.nn as nn

QUANTIZABLE = (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)


def _out_channel_dim(module):
    # ConvTranspose2d stores weight as (in, out/groups, kH, kW)
    return 1 if isinstance(module, nn.ConvTranspose2d) else 0


def quantize_tensor(w, bits, per_channel=True, ch_dim=0, mode="minmax", pct=99.9):
    """Asymmetric affine round-to-nearest, returned as fp32."""
    if per_channel:
        perm = [ch_dim] + [d for d in range(w.dim()) if d != ch_dim]
        flat = w.permute(*perm).reshape(w.shape[ch_dim], -1)
    else:
        flat = w.reshape(1, -1)

    if mode == "percentile":
        hi = torch.quantile(flat.abs().float(), pct / 100.0, dim=1, keepdim=True)
        lo = -hi
        lo = torch.maximum(lo, flat.min(dim=1, keepdim=True).values)
        hi = torch.minimum(hi, flat.max(dim=1, keepdim=True).values)
    else:
        lo = flat.min(dim=1, keepdim=True).values
        hi = flat.max(dim=1, keepdim=True).values

    levels = 2 ** bits - 1
    scale = (hi - lo).clamp(min=1e-12) / levels
    zp = torch.round(-lo / scale)
    q = torch.clamp(torch.round(flat / scale) + zp, 0, levels)
    deq = (q - zp) * scale

    if per_channel:
        out = deq.reshape([w.shape[ch_dim]] + [w.shape[d] for d in range(w.dim()) if d != ch_dim])
        inv = [0] * w.dim()
        for i, d in enumerate([ch_dim] + [d for d in range(w.dim()) if d != ch_dim]):
            inv[d] = i
        return out.permute(*inv).contiguous()
    return deq.reshape(w.shape)


def apply_quantization(model, block_of, scopes, bits, per_channel=True, mode="minmax"):
    """Quantize every eligible weight whose block is in `scopes`.

    Returns {module_name: bits} for the modules actually touched, so the
    complexity term can charge each module its own precision.
    """
    touched = {}
    with torch.no_grad():
        for name, mod in model.named_modules():
            if not isinstance(mod, QUANTIZABLE) or block_of(name) not in scopes:
                continue
            w = mod.weight
            mod.weight.copy_(quantize_tensor(
                w.data, bits, per_channel=per_channel,
                ch_dim=_out_channel_dim(mod), mode=mode))
            touched[name] = bits
    return touched


def snapshot_weights(model):
    """CPU fp32 copy of every quantizable weight, for exact restore between configs."""
    return {n: m.weight.detach().clone().cpu()
            for n, m in model.named_modules() if isinstance(m, QUANTIZABLE)}


def restore_weights(model, snap):
    with torch.no_grad():
        for n, m in model.named_modules():
            if isinstance(m, QUANTIZABLE):
                m.weight.copy_(snap[n].to(m.weight.device))


def apply_mixed(model, block_of, bits_by_block, per_channel=True, mode="minmax"):
    """Quantize each block at its OWN bit-width.

    `bits_by_block` maps a block name to its weight precision; 32 means the block
    is left in fp32. Mixed assignments are the point of the sweep: the blocks do
    not share a failure mode, so the interesting vertices of the RDC hull are
    expected to be mixed rather than uniform.
    """
    touched = {}
    with torch.no_grad():
        for name, mod in model.named_modules():
            if not isinstance(mod, QUANTIZABLE):
                continue
            bits = bits_by_block.get(block_of(name), 32)
            if bits >= 32:
                continue
            mod.weight.copy_(quantize_tensor(
                mod.weight.data, bits, per_channel=per_channel,
                ch_dim=_out_channel_dim(mod), mode=mode))
            touched[name] = bits
    return touched
