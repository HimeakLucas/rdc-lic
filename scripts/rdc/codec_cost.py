"""Shared pieces for the rate-distortion-complexity (RDC) study of weight quantization.

Three things live here because every RDC script needs them:

  build_anchor_model  - the frozen WACNN+STanH anchor, built exactly the way
                        eval/eval_finetuned.py builds it (same configs, same
                        update() ordering), so rate numbers stay comparable with
                        everything already in results/.
  profile_macs        - multiply-accumulate counts per module, captured with
                        forward hooks during a real compress()/decompress() pass.
                        kMAC/pixel is the complexity axis of the RDC paper, but
                        it is blind to weight precision, so it is only half of C.
  bops                - MACs x weight_bits x activation_bits, the bit-aware
                        complexity term. This is what makes distinct quantization
                        configurations land on distinct points of the C axis.

Pixel normalisation matches the bpp convention of the evaluators: counts are
divided by the pixels of the ORIGINAL (unpadded) image.
"""
import math
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from compress.models.cnn_multiStanh import WACNNMultiSTanH  # noqa: E402

ANCHOR = "models/original_paper/STanH/anchor/0728_last_.pth.tar"

# top-level module -> block, same partition the parameter budget reports
BLOCK_OF = {
    "g_a": "g_a",
    "g_s": "g_s",
    "h_a": "hyper", "h_mean_s": "hyper", "h_scale_s": "hyper",
    "entropy_bottleneck": "hyper",
    "cc_mean_transforms": "context", "cc_scale_transforms": "context",
    "lrp_transforms": "context",
    # Cheng2020-attn (aimet/cheng2020.py); WACNN has no modules with these names
    "h_s": "hyper", "context_prediction": "context", "entropy_parameters": "context",
}


def block_of(param_or_module_name):
    return BLOCK_OF.get(param_or_module_name.split(".")[0], "other")


def build_anchor_model(anchor=ANCHOR, device="cuda"):
    ck = torch.load(anchor, map_location=device, weights_only=False)
    model = WACNNMultiSTanH(
        N=192, M=320, num_stanh=1,
        factorized_configuration=ck["factorized_configuration"],
        gaussian_configuration=ck["gaussian_configuration"],
    ).to(device)
    model.update(device=torch.device(device))
    model.load_state_dict(ck["state_dict"], state_dicts_stanh=None)
    model.eval()
    return model


def _macs_of(module, inp, out):
    """MACs of one call. Transposed convs are counted from the INPUT grid."""
    if isinstance(module, nn.ConvTranspose2d):
        x = inp[0]
        kh, kw = module.kernel_size
        return x.numel() * (module.out_channels // module.groups) * kh * kw
    if isinstance(module, nn.Conv2d):
        kh, kw = module.kernel_size
        return out.numel() * (module.in_channels // module.groups) * kh * kw
    if isinstance(module, nn.Linear):
        return out.numel() * module.in_features
    return 0


def profile_macs(model, x, stanh_level=0):
    """MACs per module name, split into the encoder pass and the decoder pass.

    Hooks fire on the modules actually executed, so the autoregressive context
    transforms are counted once per slice exactly as they run.
    """
    tally = {}
    active = {"phase": None}
    handles = []

    def hook(name):
        def fn(mod, inp, out):
            if active["phase"] is None:
                return
            key = (active["phase"], name)
            tally[key] = tally.get(key, 0) + _macs_of(mod, inp, out)
        return fn

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            handles.append(mod.register_forward_hook(hook(name)))

    with torch.no_grad():
        active["phase"] = "enc"
        data = model.compress(x, stanh_level=stanh_level)
        active["phase"] = "dec"
        model.decompress(data, stanh_level=stanh_level)
        active["phase"] = None

    for h in handles:
        h.remove()

    enc = {n: v for (p, n), v in tally.items() if p == "enc"}
    dec = {n: v for (p, n), v in tally.items() if p == "dec"}
    return enc, dec


def bops_per_pixel(macs_by_module, bits_by_module, act_bits, num_pixels):
    """C axis: sum_i MACs_i * b_w,i * b_a / pixels."""
    total = sum(m * bits_by_module(n) * act_bits for n, m in macs_by_module.items())
    return total / num_pixels


def mse_from_psnr(psnr_db, max_val=255.0):
    return (max_val ** 2) / (10 ** (psnr_db / 10.0))


def profile_macs_forward(model, x, stanh_level=0):
    """Same accounting as profile_macs, but over the single forward pass.

    Real compress()/decompress() is dominated by the serial arithmetic coder and
    costs minutes per image; the convolutional work it performs is identical to
    the forward pass, so MAC counts are taken here and split by module name.
    """
    tally = {}
    handles = []

    def hook(name):
        def fn(mod, inp, out):
            tally[name] = tally.get(name, 0) + _macs_of(mod, inp, out)
        return fn

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            handles.append(mod.register_forward_hook(hook(name)))
    with torch.no_grad():
        model(x, training=False, stanh_level=stanh_level)
    for h in handles:
        h.remove()

    ENC_BLOCKS = {"g_a", }
    enc, dec = {}, {}
    for n, v in tally.items():
        b = block_of(n)
        # h_a runs at the encoder; everything the decoder needs to reconstruct
        # (g_s, the two hyper-synthesis nets, the context transforms) is decoder side.
        if b == "g_a" or n.split(".")[0] == "h_a":
            enc[n] = v
        else:
            dec[n] = v
    return enc, dec


def curve_winners(D, R, C, lam, gam):
    """Winner map using the published curve cost (ICIP 2026, Eqs. 7-9).

    A configuration measured at several rate points is a CURVE in RDC space, and
    the paper scores a curve by the length-weighted mean of its points' distances
    to the cost plane D + lambda*R + gamma*C = 0, not by a plain average of the
    Lagrangian over those points:

        z_i      = (d_i + l r_i + g c_i) / sqrt(1 + l^2 + g^2)
        q_i      = (d_i + l r_i + g c_i) / (1 + l^2 + g^2)
        (projected point) d'_i = d_i - q_i, r'_i = r_i - q_i l, c'_i = c_i - q_i g
        l_{i,i+1}= |p'_i - p'_{i+1}|
        J        = sum l_{i,i+1} (z_i + z_{i+1})/2  /  sum l_{i,i+1}

    With a single segment (two rate points) this reduces to the plain mean, and
    the 1/sqrt(.) factor is common to every configuration at a given (lambda,
    gamma), so neither changes the argmin. With three or more points the length
    weighting does change it, and the weights themselves depend on (lambda, gamma)
    through the projection.

    D, R, C are (n_rate_points, n_configurations). Returns (len(lam), len(gam)).
    """
    import numpy as np

    if D.shape[0] == 1:
        J = D[0][None, None, :] + lam[:, None, None] * R[0][None, None, :] \
            + gam[None, :, None] * C[0][None, None, :]
        return np.argmin(J, axis=2).astype(np.int32)

    out = np.empty((len(lam), len(gam)), dtype=np.int32)
    for i, l in enumerate(lam):
        out[i] = np.argmin(curve_cost_row(D, R, C, l, gam), axis=1)
    return out


def curve_cost_row(D, R, C, l, gam):
    """Curve cost J (Eqs. 7-9) of every configuration at one lambda, for every gamma.

    D, R, C are (n_rate_points >= 2, n_configurations), rate points in curve order.
    Returns (len(gam), n_configurations).
    """
    import numpy as np

    s = D[None, :, :] + l * R[None, :, :] + gam[:, None, None] * C[None, :, :]
    scale = 1.0 + l * l + (gam ** 2)[:, None, None]
    z = s / np.sqrt(scale)
    q = s / scale
    dp = D[None, :, :] - q
    rp = R[None, :, :] - q * l
    cp = C[None, :, :] - q * gam[:, None, None]
    ell = np.sqrt((dp[:, :-1, :] - dp[:, 1:, :]) ** 2
                  + (rp[:, :-1, :] - rp[:, 1:, :]) ** 2
                  + (cp[:, :-1, :] - cp[:, 1:, :]) ** 2)
    den = ell.sum(axis=1)
    num = (ell * 0.5 * (z[:, :-1, :] + z[:, 1:, :])).sum(axis=1)
    # a curve collapsed to a point has no length to weight by
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), z.mean(axis=1))
