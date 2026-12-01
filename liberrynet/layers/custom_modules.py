import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule


def make_divisible(x: float, divisor: int = 8) -> int:
    """Round channel count up to the nearest multiple of `divisor`."""
    return int(math.ceil(x / divisor) * divisor)


def autopad(k, p=None, d=1):
    """Pad to 'same' spatial output size."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(BaseModule):
    """Standard Conv2d + BatchNorm2d + Activation."""

    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True, init_cfg=None):
        super().__init__(init_cfg)
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = (
            self.default_act
            if act is True
            else act
            if isinstance(act, nn.Module)
            else nn.Identity()
        )

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DWConv(Conv):
    """Depthwise convolution (groups = gcd(c1, c2))."""

    def __init__(self, c1, c2, k=1, s=1, p=None, d=1, act=True, init_cfg=None):
        super().__init__(c1, c2, k, s, p=p, g=math.gcd(c1, c2), d=d, act=act, init_cfg=init_cfg)


class CAM(BaseModule):
    """Context Aggregation Module (SPPF-style multi-scale pooling)."""

    def __init__(self, c1, c2, k=5, init_cfg=None):
        super().__init__(init_cfg)
        c_ = max(1, c1 // 2)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat([x, y1, y2, self.m(y2)], dim=1))


class HGStem(BaseModule):
    """Lightweight Stem from HGNetV2."""

    def __init__(self, c1, cm, c2=None, init_cfg=None):
        super().__init__(init_cfg)
        if c2 is None:
            c2 = cm
        cm_half = max(1, cm // 2)
        self.stem1 = Conv(c1, cm, 3, 2, act=nn.ReLU())
        self.stem2a = Conv(cm, cm_half, 2, 1, 0, act=nn.ReLU())
        self.stem2b = Conv(cm_half, cm, 2, 1, 0, act=nn.ReLU())
        self.stem3 = Conv(cm * 2, cm, 3, 2, act=nn.ReLU())
        self.stem4 = Conv(cm, c2, 1, 1, act=nn.ReLU())
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True)

    def forward(self, x):
        x = self.stem1(x)
        x = F.pad(x, [0, 1, 0, 1])
        x2 = self.stem2a(x)
        x2 = F.pad(x2, [0, 1, 0, 1])
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class LightConv(BaseModule):
    """Pointwise + Depthwise lightweight convolution unit."""

    def __init__(self, c1, c2, k=1, act=nn.ReLU(), init_cfg=None):
        super().__init__(init_cfg)
        self.conv1 = Conv(c1, c2, 1, act=False)
        self.conv2 = DWConv(c2, c2, k, act=act)

    def forward(self, x):
        return self.conv2(self.conv1(x))


class HGBlock(BaseModule):
    """HG Block with stepwise feature concatenation and Squeeze/Excitation 1x1 convolutions."""

    def __init__(self, c1, cm, c2, k=3, n=6, light=False, shortcut=False, act=nn.ReLU(), init_cfg=None):
        super().__init__(init_cfg)
        block = LightConv if light else Conv
        self.m = nn.ModuleList(block(c1 if i == 0 else cm, cm, k=k, act=act) for i in range(n))
        self.sc = Conv(c1 + n * cm, max(1, c2 // 2), 1, 1, act=act)
        self.ec = Conv(max(1, c2 // 2), c2, 1, 1, act=act)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = [x]
        y.extend(m(y[-1]) for m in self.m)
        y = self.ec(self.sc(torch.cat(y, dim=1)))
        return y + x if self.add else y


class FGlo(BaseModule):
    """Global context channel recalibration (SE-style)."""

    def __init__(self, channel, reduction=16, init_cfg=None):
        super().__init__(init_cfg)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        inter_channel = max(1, channel // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channel, inter_channel),
            nn.ReLU(inplace=True),
            nn.Linear(inter_channel, channel),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class MRF(BaseModule):
    """Multi-scale Receptive-Field unit (local 3x3 DWConv + dilated 3x3 DW-DConv + FGlo)."""

    def __init__(self, nIn, nOut, dilation_rate=2, reduction=16, add=True, act='prelu', init_cfg=None):
        super().__init__(init_cfg)
        assert nOut % 2 == 0, f'MRF requires even nOut, got {nOut}'
        n = nOut // 2
        self.conv1x1 = Conv(nIn, n, 1, 1)
        self.F_loc = nn.Conv2d(n, n, 3, padding=1, groups=n, bias=False)
        self.F_sur = nn.Conv2d(
            n, n, 3, padding=autopad(3, None, dilation_rate), dilation=dilation_rate, groups=n, bias=False
        )
        act_layer = nn.PReLU(nOut) if act == 'prelu' else nn.SiLU()
        self.bn_act = nn.Sequential(nn.BatchNorm2d(nOut), act_layer)
        self.add = add and (nIn == nOut)
        self.F_glo = FGlo(nOut, reduction)

    def forward(self, x):
        proj = self.conv1x1(x)
        loc = self.F_loc(proj)
        sur = self.F_sur(proj)
        joi_feat = self.bn_act(torch.cat([loc, sur], dim=1))
        out = self.F_glo(joi_feat)
        if self.add:
            out = x + out
        return out


class MRF_Block(BaseModule):
    """CSP-style Multi-scale Receptive-Field Block."""

    def __init__(self, c1, c2, n=1, shortcut=True, e=0.5, act='prelu', init_cfg=None):
        super().__init__(init_cfg)
        c_ = max(2, int(c2 * e))
        if c_ % 2 != 0:
            c_ += 1
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1, 1)
        self.m = nn.Sequential(*(MRF(c_, c_, add=shortcut, act=act) for _ in range(n)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class ContextExtraction(BaseModule):
    """Local context extraction with Depthwise Conv + Depthwise Dilated Conv (Dw-DConv)."""

    def __init__(self, dim, reduction=None, init_cfg=None):
        super().__init__(init_cfg)
        self.reduction = 1 if reduction is None else 2
        self.dconv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, 1, 2, dilation=2, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(dim, max(1, dim // self.reduction), 1, bias=False),
            nn.BatchNorm2d(max(1, dim // self.reduction)),
        )

    def forward(self, x):
        return self.proj(self.dconv(x))


class GlobalExtraction(BaseModule):
    """Global spatial semantic descriptor via channel-wise AvgPool and MaxPool."""

    def __init__(self, init_cfg=None):
        super().__init__(init_cfg)
        self.proj = nn.Sequential(nn.Conv2d(2, 1, 1, 1, bias=False), nn.BatchNorm2d(1))

    def forward(self, x):
        x_avg = x.mean(dim=1, keepdim=True)
        x_max = x.max(dim=1, keepdim=True)[0]
        return self.proj(torch.cat((x_avg, x_max), dim=1))


class MultiscaleFusion(BaseModule):
    """Dual-path local + global feature fusion inside AG_Unit."""

    def __init__(self, dim, init_cfg=None):
        super().__init__(init_cfg)
        self.local = ContextExtraction(dim)
        self.global_ = GlobalExtraction()
        self.bn = nn.BatchNorm2d(num_features=dim)

    def forward(self, x, g):
        return self.bn(self.local(x) + self.global_(g))


class AG_Unit(BaseModule):
    """Adaptive Gating Unit for dynamic dual-branch interaction."""

    def __init__(self, dim, init_cfg=None):
        super().__init__(init_cfg)
        self.multi = MultiscaleFusion(dim)
        self.selection = nn.Conv2d(dim, 2, 1, 1, 0)
        self.proj = nn.Conv2d(dim, dim, 1, 1, 0, bias=False)
        self.bn = nn.BatchNorm2d(dim)
        self.conv_block = nn.Conv2d(dim, dim, 1, 1, 0, bias=False)
        self.bn_2 = nn.BatchNorm2d(dim)

    def forward(self, inputs):
        x, g = inputs
        multi = self.selection(self.multi(x, g))
        attention_weights = F.softmax(multi, dim=1)
        a_weight, b_weight = attention_weights.split(1, dim=1)

        x_att = a_weight * x + x
        g_att = b_weight * g + g

        g_att_2 = torch.sigmoid(x_att) * g_att
        x_att_2 = torch.sigmoid(g_att) * x_att

        interaction = x_att_2 * g_att_2
        projected = torch.sigmoid(self.bn(self.proj(interaction)))
        weighted = projected * x
        return self.bn_2(self.conv_block(weighted))


class DCRM(BaseModule):
    """Dual-Channel Recalibration Module (AvgPool + MaxPool shared MLP)."""

    def __init__(self, in_planes, ratio=4, flag=True, init_cfg=None):
        super().__init__(init_cfg)
        hidden = max(1, in_planes // ratio)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.conv1 = nn.Conv2d(in_planes, hidden, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(hidden, in_planes, 1, bias=False)
        self.flag = flag
        self.sigmoid = nn.Sigmoid()

        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.xavier_uniform_(self.conv2.weight)

    def forward(self, x):
        avg_out = self.conv2(self.relu(self.conv1(self.avg_pool(x))))
        max_out = self.conv2(self.relu(self.conv1(self.max_pool(x))))
        weights = self.sigmoid(avg_out + max_out)
        return weights * x if self.flag else weights


class DySample(BaseModule):
    """Lightweight dynamic point-resampling upsampler (Liu et al., ICCV 2023)."""

    def __init__(self, in_channels, scale=2, style='lp', groups=4, dyscope=False, init_cfg=None):
        super().__init__(init_cfg)
        self.scale = scale
        self.style = style
        self.groups = groups
        assert style in ['lp', 'pl']
        if style == 'pl':
            assert in_channels >= scale ** 2 and in_channels % scale ** 2 == 0
        assert in_channels >= groups and in_channels % groups == 0

        if style == 'pl':
            out_channels = 2 * groups
            in_channels = in_channels // scale ** 2
        else:
            out_channels = 2 * groups * scale ** 2

        self.offset = nn.Conv2d(in_channels, out_channels, 1)
        nn.init.normal_(self.offset.weight, std=0.001)
        if self.offset.bias is not None:
            nn.init.constant_(self.offset.bias, 0.0)

        if dyscope:
            self.scope = nn.Conv2d(in_channels, out_channels, 1)
            nn.init.constant_(self.scope.weight, 0.0)
            if self.scope.bias is not None:
                nn.init.constant_(self.scope.bias, 0.0)

        self.register_buffer('init_pos', self._init_pos())

    def _init_pos(self):
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1) / self.scale
        grid_h, grid_w = torch.meshgrid(h, h, indexing='ij')
        return torch.stack([grid_w, grid_h]).transpose(1, 2).repeat(1, self.groups, 1).reshape(1, -1, 1, 1)

    def sample(self, x, offset):
        b, _, h, w = offset.shape
        num_points = offset.size(1) // 2
        offset = offset.view(b, num_points, 2, h, w).permute(0, 2, 1, 3, 4)

        coords_h = torch.arange(h, device=x.device, dtype=x.dtype) + 0.5
        coords_w = torch.arange(w, device=x.device, dtype=x.dtype) + 0.5
        coords_h, coords_w = torch.meshgrid(coords_h, coords_w, indexing='ij')
        coords = torch.stack([coords_w, coords_h]).unsqueeze(0).unsqueeze(2)

        normalizer = torch.tensor([w, h], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)
        coords = 2.0 * (coords + offset) / normalizer - 1.0

        coords = (
            F.pixel_shuffle(coords.reshape(b, -1, h, w), self.scale)
            .reshape(b, 2, -1, self.scale * h, self.scale * w)
            .permute(0, 2, 3, 4, 1)
            .contiguous()
            .flatten(0, 1)
        )

        x_reshaped = x.reshape(b * self.groups, -1, h, w)
        return F.grid_sample(
            x_reshaped, coords, mode='bilinear', align_corners=False, padding_mode='border'
        ).reshape(b, -1, self.scale * h, self.scale * w)

    def forward(self, x):
        if self.style == 'lp':
            if hasattr(self, 'scope'):
                offset = self.offset(x) * self.scope(x).sigmoid() * 0.5 + self.init_pos
            else:
                offset = self.offset(x) * 0.25 + self.init_pos
            return self.sample(x, offset)
        x_ = F.pixel_shuffle(x, self.scale)
        if hasattr(self, 'scope'):
            offset = F.pixel_unshuffle(self.offset(x_) * self.scope(x_).sigmoid(), self.scale) * 0.5 + self.init_pos
        else:
            offset = F.pixel_unshuffle(self.offset(x_), self.scale) * 0.25 + self.init_pos
        return self.sample(x, offset)


class Attention(BaseModule):
    """Multi-head self-attention with depthwise positional encoding."""

    def __init__(self, dim, num_heads=4, attn_ratio=0.5, init_cfg=None):
        super().__init__(init_cfg)
        self.num_heads = max(1, num_heads)
        self.head_dim = dim // self.num_heads
        self.key_dim = max(1, int(self.head_dim * attn_ratio))
        self.scale = self.key_dim ** -0.5
        nh_kd = self.key_dim * self.num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x):
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(x)
        q, k, v = qkv.view(b, self.num_heads, self.key_dim * 2 + self.head_dim, n).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )
        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        out = (v @ attn.transpose(-2, -1)).view(b, c, h, w) + self.pe(v.reshape(b, c, h, w))
        return self.proj(out)


class PSABlock(BaseModule):
    def __init__(self, c, attn_ratio=0.5, num_heads=4, shortcut=True, init_cfg=None):
        super().__init__(init_cfg)
        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x):
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class PSA(BaseModule):
    """Position-Sensitive Self-Attention block on deep P5 features."""

    def __init__(self, c1, c2, n=1, e=0.5, init_cfg=None):
        super().__init__(init_cfg)
        assert c1 == c2
        self.c = int(c1 * e)
        num_heads = max(1, self.c // 64)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1, 1)
        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=num_heads) for _ in range(n)))

    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), dim=1))


class Multiply(BaseModule):
    def __init__(self, init_cfg=None):
        super().__init__(init_cfg)

    def forward(self, x):
        return x[0] * x[1]


class Add(BaseModule):
    def __init__(self, init_cfg=None):
        super().__init__(init_cfg)

    def forward(self, x):
        return x[0] + x[1]
