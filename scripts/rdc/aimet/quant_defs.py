"""AIMET quantized definitions for the codec's own modules.

AIMET refuses to wrap a leaf module it has no quantized definition for. Two of
the codec's module types reach it through g_s:

  LowerBound - max(x, bound) applied to GDN's beta/gamma PARAMETERS during
               reparametrization, not to activations. Excluded from quantization.
  GDN        - wrapped as a leaf whose output is quantized like any other layer.
               beta/gamma stay fp32: they are not Conv/Linear weights, and the
               in-house sweep leaves them in fp32 as well.

CompressAI's own GDN and LowerBound (Cheng2020-attn) get the same treatment.

Import this module before building a QuantizationSimModel.
"""
import torch
from aimet_torch.nn import QuantizationMixin

from compress.layers.gdn import GDN
from compress.ops.bound_ops import LowerBound
from compressai.layers import GDN as CompressaiGDN
from compressai.ops import LowerBound as CompressaiLowerBound

QuantizationMixin.ignore(LowerBound)
QuantizationMixin.ignore(CompressaiLowerBound)


@QuantizationMixin.implements(GDN)
class QuantizedGDN(QuantizationMixin, GDN):
    def __quant_init__(self):
        super().__quant_init__()
        self.input_quantizers = torch.nn.ModuleList([None])
        self.output_quantizers = torch.nn.ModuleList([None])

    def forward(self, x):
        if self.input_quantizers[0] is not None:
            x = self.input_quantizers[0](x)
        out = super().forward(x)
        if self.output_quantizers[0] is not None:
            out = self.output_quantizers[0](out)
        return out


@QuantizationMixin.implements(CompressaiGDN)
class QuantizedCompressaiGDN(QuantizationMixin, CompressaiGDN):
    def __quant_init__(self):
        super().__quant_init__()
        self.input_quantizers = torch.nn.ModuleList([None])
        self.output_quantizers = torch.nn.ModuleList([None])

    def forward(self, x):
        if self.input_quantizers[0] is not None:
            x = self.input_quantizers[0](x)
        out = super().forward(x)
        if self.output_quantizers[0] is not None:
            out = self.output_quantizers[0](out)
        return out


def drop_gdn_param_quantizers(sim_model):
    """Keep GDN's beta/gamma in fp32 whatever the quantsim config says."""
    n = 0
    for m in sim_model.modules():
        if isinstance(m, (QuantizedGDN, QuantizedCompressaiGDN)):
            for k in list(m.param_quantizers.keys()):
                if m.param_quantizers[k] is not None:
                    m.param_quantizers[k] = None
                    n += 1
    return n
