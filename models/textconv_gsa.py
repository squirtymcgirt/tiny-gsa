# textconv_gsa.py (patched)
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------
# Utility: ReLU6-based hard-sigmoid (quant-friendly)
# ------------------------
def hard_sigmoid(x):
    return torch.clamp(x + 3.0, 0.0, 6.0) / 6.0

# ------------------------
# Stochastic Depth (DropPath) – training-time only, no-op in eval
# ------------------------
class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        # x: [B,...]; per-sample mask
        shape = (x.size(0),) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep) / keep
        return x * mask

# ------------------------
# 2D Conv blocks over tensors shaped [B, C, 1, L]
# (height=1, width=L). Depthwise uses groups=C.
# ------------------------
class ConvBN(nn.Sequential):
    def __init__(self, in_ch, out_ch, k=(1,1), s=(1,1), g=1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, k, s, padding=(k[0]//2, k[1]//2), groups=g, bias=False),
            nn.BatchNorm2d(out_ch),
        )

class ConvBNReLU6(nn.Sequential):
    def __init__(self, in_ch, out_ch, k=(1,1), s=(1,1), g=1, pdrop=0.0):
        layers = [
            nn.Conv2d(in_ch, out_ch, k, s, padding=(k[0]//2, k[1]//2), groups=g, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        ]
        if pdrop and pdrop > 0.0:
            layers.append(nn.Dropout(pdrop, inplace=False))
        super().__init__(*layers)

class CausalDWConv2d(nn.Module):
    """
    Depthwise 1xK causal conv along width (time) dimension.
    Input/Output: [B, C, 1, L]. Causal via left-pad (K-1, 0) on width.
    Uses a module pad (ConstantPad2d) instead of functional F.pad to avoid extra alloc overhead.
    """
    def __init__(self, channels, kernel_w=3, stride_w=1, pdrop=0.0):
        super().__init__()
        self.pad2d = nn.ConstantPad2d((kernel_w - 1, 0, 0, 0), 0.0)  # (left, right, top, bottom)
        self.conv = nn.Conv2d(
            channels, channels,
            kernel_size=(1, kernel_w),
            stride=(1, stride_w),
            padding=(0, 0),
            groups=channels,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.ReLU6(inplace=True)
        self.drop = nn.Dropout(pdrop) if pdrop and pdrop > 0.0 else nn.Identity()

    def forward(self, x):
        x = self.pad2d(x)  # causal left pad
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.drop(x)
        return x

class GSA2D(nn.Module):
    """
    Grouped squeeze-and-excite over time dimension.
    - AdaptiveAvgPool2d((1,1)) → [B,C,1,1]
    - Grouped 1x1 conv: C → G gates
    - Hardsigmoid → broadcast multiply across subchannels (no repeat_interleave)
    """
    def __init__(self, channels, groups=8, seq_len=128):
        super().__init__()
        assert channels % groups == 0, "channels must be divisible by groups"
        self.groups = groups
        self.subc = channels // groups
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.gate = nn.Conv2d(channels, groups, kernel_size=1, groups=groups, bias=True)
        self.bn   = nn.BatchNorm2d(groups)
        self.hsig = nn.Hardsigmoid()

    def forward(self, x):
        # x: [B, C, 1, L]
        B, C, _, L = x.shape
        G = self.groups
        S = self.subc

        s = self.pool(x)          # [B,C,1,1]
        g = self.gate(s)          # [B,G,1,1]
        g = self.bn(g)
        g = self.hsig(g)          # [B,G,1,1], values in [0,1]

        # Broadcast without materializing copies:
        # reshape x -> [B, G, S, 1, L], g -> [B, G, 1, 1, 1]
        x = x.view(B, G, S, 1, L)
        g = g.view(B, G, 1, 1, 1)
        x = x * g
        x = x.view(B, C, 1, L)
        return x

class MicroGSABlock2D(nn.Module):
    """
    MBConv-ish: PW(1x1, expand) → GSA → DW(1xK causal) → PW(1x1, project) → Residual + ReLU6
    With optional DropPath on residual, and small dropout in sub-layers.
    """
    def __init__(self, in_ch, out_ch, expand=2, groups=8, k_w=3, seq_len=128, pdrop_block=0.0, drop_path=0.0):
        super().__init__()
        mid = in_ch * expand
        self.pw1 = ConvBNReLU6(in_ch, mid, k=(1,1), pdrop=pdrop_block)
        g = max(1, min(groups, mid))
        while mid % g != 0:
            g -= 1
        self.gsa = GSA2D(mid, groups=g, seq_len=seq_len)
        self.dw  = CausalDWConv2d(mid, kernel_w=k_w, stride_w=1, pdrop=pdrop_block)
        self.pw2 = ConvBN(mid, out_ch, k=(1,1))
        self.use_res = (in_ch == out_ch)
        self.out_act = nn.ReLU6(inplace=True)
        self.drop_path = DropPath(drop_path) if drop_path and drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        y = self.pw1(x)
        y = self.gsa(y)
        y = self.dw(y)
        y = self.pw2(y)
        if self.use_res:
            y = self.drop_path(y) + x
        return self.out_act(y)

class TextConvGSA(nn.Module):
    """
    Token-level LM. Input: token ids [B, L].
    Embedding → reshape to [B,C,1,L] → stages of MicroGSABlock2D → head → logits[V] at last step.
    - Embedding weight tying enabled by default. If final hidden dim != embed dim,
      a slim projection is learned and then tied to the embedding matrix for logits.
    """
    def __init__(self, vocab_size=8000, seq_len=128, width=1.0, channels=64,
                 num_blocks=(2,2,2), groups=8, expand=(2,2,3),
                 pdrop_embed=0.0, pdrop_block=0.0, pdrop_head=0.0,
                 drop_path_rate=0.0, tie_weights: bool = True):
        super().__init__()
        assert channels % 8 == 0, "channels should be multiple of 8"
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        C1 = int(channels * width)
        C2 = int(channels * 1.5 * width // 8 * 8)  # keep multiples of 8
        C3 = int(channels * 2.0 * width // 8 * 8)

        self.embed = nn.Embedding(vocab_size, C1)
        self.drop_embed = nn.Dropout(pdrop_embed) if pdrop_embed and pdrop_embed > 0.0 else nn.Identity()

        # Quant stubs (kept for your QAT flow)
        from torch.ao.quantization import QuantStub, DeQuantStub
        self.quant = QuantStub()
        self.dequant = DeQuantStub()

        self.stem = ConvBNReLU6(C1, C1, k=(1,1), pdrop=pdrop_block)

        # schedule droppath across blocks (linear)
        total_blocks = num_blocks[0] + 1 + num_blocks[1] + 1 + num_blocks[2]
        dp_ids = []
        cur = 0
        for _ in range(num_blocks[0]):
            dp_ids.append(cur); cur += 1
        dp_ids.append(cur); cur += 1
        for _ in range(num_blocks[1]):
            dp_ids.append(cur); cur += 1
        dp_ids.append(cur); cur += 1
        for _ in range(num_blocks[2]):
            dp_ids.append(cur); cur += 1

        def dp_at(i):
            return drop_path_rate * float(i) / max(1, total_blocks - 1)

        blocks = []
        for i in range(num_blocks[0]):
            blocks.append(MicroGSABlock2D(C1, C1, expand=expand[0], groups=groups, k_w=3,
                                          seq_len=seq_len, pdrop_block=pdrop_block, drop_path=dp_at(dp_ids[i])))
        blocks.append(MicroGSABlock2D(C1, C2, expand=expand[0], groups=groups, k_w=3,
                                      seq_len=seq_len, pdrop_block=pdrop_block, drop_path=dp_at(dp_ids[num_blocks[0]])))
        offset = num_blocks[0] + 1
        for j in range(num_blocks[1]):
            blocks.append(MicroGSABlock2D(C2, C2, expand=expand[1], groups=groups, k_w=3,
                                          seq_len=seq_len, pdrop_block=pdrop_block, drop_path=dp_at(dp_ids[offset + j])))
        offset = num_blocks[0] + 1 + num_blocks[1]
        blocks.append(MicroGSABlock2D(C2, C3, expand=expand[1], groups=groups, k_w=3,
                                      seq_len=seq_len, pdrop_block=pdrop_block, drop_path=dp_at(dp_ids[offset])))
        offset = num_blocks[0] + 1 + num_blocks[1] + 1
        for k in range(num_blocks[2]):
            blocks.append(MicroGSABlock2D(C3, C3, expand=expand[2], groups=groups, k_w=3,
                                          seq_len=seq_len, pdrop_block=pdrop_block, drop_path=dp_at(dp_ids[offset + k])))
        self.backbone = nn.Sequential(*blocks)

        self.head_pw = ConvBNReLU6(C3, C3, k=(1,1), pdrop=pdrop_block)
        self.drop_head = nn.Dropout(pdrop_head) if pdrop_head and pdrop_head > 0.0 else nn.Identity()

        # ---- Weight-tying head ----
        self.tie_weights = bool(tie_weights)
        if self.tie_weights:
            # If hidden dim equals embed dim, we can tie directly; else learn a slim projection.
            if C3 == C1:
                self.tie_proj = nn.Identity()
            else:
                self.tie_proj = nn.Linear(C3, C1, bias=False)
            # Optional bias for the tied softmax
            self.out_bias = nn.Parameter(torch.zeros(vocab_size))
            # No standalone fc when tying
            self.fc = None
        else:
            self.fc = nn.Linear(C3, vocab_size)
            self.tie_proj = None
            self.out_bias = None

    def forward(self, tokens):  # tokens: [B, L] (int64)
        x = self.embed(tokens)               # [B, L, C1]
        x = self.drop_embed(x)
        x = x.permute(0, 2, 1).unsqueeze(2)  # [B, C1, 1, L]
        x = self.quant(x)
        x = self.stem(x)
        x = self.backbone(x)
        x = self.head_pw(x)
        x = self.dequant(x)
        x = self.drop_head(x)
        x_last = x[:, :, 0, -1]              # [B, C3]

        if self.tie_weights:
            h = self.tie_proj(x_last)        # [B, C1]
            logits = F.linear(h, self.embed.weight) + self.out_bias  # tied weights
        else:
            logits = self.fc(x_last)         # [B, vocab]
        return logits
