"""Cheng2020-attn (CompressAI, pretrained for MSE) for the weight-and-activation bench.

Six models, one per quality level; q1-q3 have N = 128 and q4-q6 N = 192, so C changes along the
curve. The wrapper exposes the interface the bench uses for WACNN: `model(x, training=False,
stanh_level=0)` and `model.nets_by_block()`.

The latent is decoded in the real decoder's order, y_hat = round(y - mu) + mu with mu from the
context of the positions already decoded, not as CompressAI's forward does (round(y)): otherwise a
quantized context model could never move the reconstruction. Positions sharing 3i + j are decoded
together (5x5 type-A mask). `order(model, "parallel")` runs one pass with the context on round(y),
for calibration and MAC counting. The mask is baked into a plain Conv2d, which AIMET can wrap.
"""
import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

QUALITIES = [1, 2, 3, 4, 5, 6]
NETS = {"g_a": ["g_a"], "g_s": ["g_s"], "hyper": ["h_a", "h_s"],
        "context": ["context_prediction", "entropy_parameters"]}
BLOCK_OF = {n: b for b, nets in NETS.items() for n in nets}
ENCODER_NETS = ("g_a", "h_a", "h_s", "context_prediction", "entropy_parameters")   # what compress() runs
DECODER_NETS = ("h_s", "context_prediction", "entropy_parameters", "g_s")          # what decompress() runs


def block_of(module_name):
    return BLOCK_OF.get(module_name.split(".")[0], "other")


class Cheng2020Codec(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.g_a, self.g_s, self.h_a, self.h_s = net.g_a, net.g_s, net.h_a, net.h_s
        self.entropy_parameters = net.entropy_parameters
        self.entropy_bottleneck = net.entropy_bottleneck
        self.gaussian_conditional = net.gaussian_conditional
        cp = net.context_prediction
        conv = nn.Conv2d(cp.in_channels, cp.out_channels, cp.kernel_size, stride=cp.stride, padding=cp.padding)
        with torch.no_grad():
            conv.weight.copy_(cp.weight * cp.mask)
            conv.bias.copy_(cp.bias)
        self.context_prediction = conv
        self.register_buffer("context_mask", cp.mask.clone())
        self.kernel = cp.kernel_size[0]
        self.order = "serial"

    def nets_by_block(self):
        return {b: list(n) for b, n in NETS.items()}

    def forward(self, x, training=False, stanh_level=0):
        y = self.g_a(x)
        z = self.h_a(y)
        z_hat, z_lik = self.entropy_bottleneck(z)
        params = self.h_s(z_hat)
        if self.order == "parallel":
            gp = self.entropy_parameters(torch.cat((params, self.context_prediction(torch.round(y))), dim=1))
            scales, means = gp.chunk(2, 1)
            y_hat = torch.round(y - means) + means
        else:
            y_hat, scales, means = self._decode_serial(y, params)
        gc = self.gaussian_conditional
        y_lik = gc._likelihood(y_hat, scales, means)
        if gc.use_likelihood_bound:
            y_lik = gc.likelihood_lower_bound(y_lik)
        return {"x_hat": self.g_s(y_hat), "likelihoods": {"y": y_lik, "z": z_lik}}

    def _decode_serial(self, y, params):
        """y_hat, scales and means exactly as the autoregressive decoder produces them."""
        H, W = y.shape[-2:]
        pad = self.kernel // 2
        rows = torch.arange(H, device=y.device)[:, None]
        cols = torch.arange(W, device=y.device)[None, :]
        wave = 3 * rows + cols
        y_hat, scales, means = torch.zeros_like(y), torch.zeros_like(y), torch.zeros_like(y)
        for t in range(3 * (H - 1) + W):
            lo, hi = max(0, -((W - 1 - t) // 3)), min(H - 1, t // 3)        # rows holding wavefront t
            if lo > hi:
                continue
            r0 = max(0, lo - pad)
            # context on a band of rows: rows above the band only feed output rows we discard
            ctx = self.context_prediction(y_hat[:, :, r0:hi + 1])[:, :, lo - r0:]
            gp = self.entropy_parameters(torch.cat((params[:, :, lo:hi + 1], ctx), dim=1))
            s, mu = gp.chunk(2, 1)
            sel = (wave[lo:hi + 1] == t)[None, None]
            band = slice(lo, hi + 1)
            y_hat[:, :, band] = torch.where(sel, torch.round(y[:, :, band] - mu) + mu, y_hat[:, :, band])
            scales[:, :, band] = torch.where(sel, s, scales[:, :, band])
            means[:, :, band] = torch.where(sel, mu, means[:, :, band])
        return y_hat, scales, means


def load(quality, device="cuda"):
    from compressai.zoo import cheng2020_attn
    net = cheng2020_attn(quality=quality, metric="mse", pretrained=True)
    model = Cheng2020Codec(net).to(device).eval()
    return model


@contextlib.contextmanager
def order(model, how):
    old = model.order
    model.order = how
    try:
        yield
    finally:
        model.order = old


def _macs_of(module, inp, out):
    if isinstance(module, nn.ConvTranspose2d):
        kh, kw = module.kernel_size
        return inp[0].numel() * (module.out_channels // module.groups) * kh * kw
    if isinstance(module, nn.Conv2d):
        kh, kw = module.kernel_size
        return out.numel() * (module.in_channels // module.groups) * kh * kw
    if isinstance(module, nn.Linear):
        return out.numel() * module.in_features
    return 0


def profile_macs(model, x):
    """MACs per module, split into what the encoder and the decoder run.

    One parallel pass: the serial decoder applies each convolution once per latent position,
    which is the same work. The masked convolution is charged its full 5x5 kernel, as
    CompressAI's coder computes it (the masked half is multiplied by zero, not skipped).
    """
    tally, handles = {}, []
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            handles.append(mod.register_forward_hook(
                lambda m, i, o, name=name: tally.__setitem__(name, tally.get(name, 0) + _macs_of(m, i, o))))
    with torch.no_grad(), order(model, "parallel"):
        model(x)
    for h in handles:
        h.remove()
    enc = {n: v for n, v in tally.items() if n.split(".")[0] in ENCODER_NETS}
    dec = {n: v for n, v in tally.items() if n.split(".")[0] in DECODER_NETS}
    return enc, dec


def real_codec_check(quality, x, device="cpu"):
    """Reconstruction and bits of CompressAI's real compress/decompress, for checking the wrapper."""
    from compressai.zoo import cheng2020_attn
    net = cheng2020_attn(quality=quality, metric="mse", pretrained=True).to(device).eval()
    net.update(force=True)
    with torch.no_grad():
        enc = net.compress(x.to(device))
        dec = net.decompress(enc["strings"], enc["shape"])
    nbits = sum(len(s[0]) for s in enc["strings"]) * 8
    return dec["x_hat"], nbits
