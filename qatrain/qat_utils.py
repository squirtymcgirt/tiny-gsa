
import torch
from torch.ao.quantization import prepare_qat, fuse_modules
import torch.ao.quantization as tq
from torch import nn

class ConvBNReLU6(nn.Sequential):
    pass  # stub for isinstance guards if model defines this symbol

def fuse_for_qat(model):
    # Best-effort fusing of common Conv-BN-ReLU6 patterns
    try: fuse_modules(model, [['stem.0','stem.1','stem.2']], inplace=True)
    except Exception: pass
    try: fuse_modules(model, [['head_pw.0','head_pw.1','head_pw.2']], inplace=True)
    except Exception: pass
    for name, m in model.named_children():
        if isinstance(m, ConvBNReLU6):
            try: fuse_modules(m, [['0','1','2']], inplace=True)
            except Exception: pass
    return model

def build_qconfig(granularity='per_channel', observer='moving_avg'):
    if granularity == 'per_channel':
        w_obs = tq.PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric, ch_axis=0)
    else:
        w_obs = tq.MinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_tensor_symmetric)
    if observer == 'moving_avg':
        a_obs = tq.MovingAverageMinMaxObserver.with_args(dtype=torch.quint8, qscheme=torch.per_tensor_affine)
    else:
        a_obs = tq.MinMaxObserver.with_args(dtype=torch.quint8, qscheme=torch.per_tensor_affine)
    return tq.QConfig(
        activation=tq.FakeQuantize.with_args(observer=a_obs),
        weight=tq.FakeQuantize.with_args(observer=w_obs)
    )

def prepare_model_for_qat(model, backend='qnnpack', dequantize_embeddings=False, qconfig=None):
    torch.backends.quantized.engine = backend
    fuse_for_qat(model)
    model.qconfig = qconfig or build_qconfig()
    if dequantize_embeddings:
        for name, m in model.named_modules():
            if isinstance(m, (nn.Embedding, nn.EmbeddingBag)):
                m.qconfig = None
    prepare_qat(model, inplace=True)
    return model
