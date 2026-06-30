import torch
from fairseq2.models import load_model
from fairseq2.nn import batch_layout as bl

m = load_model("omniASR_CTC_300M")
x = torch.randn(1, 160000).cuda()

layout = bl.BatchLayout((1, 160000), [160000])
out = m(x, layout, return_logits=True)
print(type(out), len(out))
print(out[0].shape)  # logits shape
