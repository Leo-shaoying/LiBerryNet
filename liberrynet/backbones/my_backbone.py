from mmengine.model import BaseModule
from mmdet.registry import MODELS

from ..layers.custom_modules import (
    AG_Unit,
    CAM,
    Conv,
    DWConv,
    HGBlock,
    HGStem,
    MRF_Block,
    PSA,
    make_divisible,
)


@MODELS.register_module()
class Hybrid_SHGNet(BaseModule):
    """Hybrid Symmetric Heterogeneous Gated Network (Hybrid SHGNet) backbone.

    Uses compound width/depth scaling (default: width_multiple=0.25, depth_multiple=0.50,
    max_channels=1024) so the lightweight configuration outputs multi-scale features
    (P3, P4, P5) with channels [16, 32, 256] at strides [8, 16, 32].

    Args:
        in_channels (int): Number of input image channels (default: 3).
        width_multiple (float): Channel width scaling factor (default: 0.25).
        depth_multiple (float): Block repeat depth scaling factor (default: 0.50).
        max_channels (int): Upper cap on unscaled channels before width scaling (default: 1024).
        mrf_act (str): Activation inside MRF units ('prelu' or 'silu', default: 'prelu').
        init_cfg (dict, optional): MMDetection weight initialization config.
    """

    def __init__(
        self,
        in_channels=3,
        width_multiple=0.25,
        depth_multiple=0.50,
        max_channels=1024,
        mrf_act='prelu',
        init_cfg=None,
    ):
        super().__init__(init_cfg)

        def ch(c):
            return make_divisible(min(c, max_channels) * width_multiple, 8)

        def dp(n):
            return max(round(n * depth_multiple), 1) if n > 1 else n

        c0 = ch(32)    # 8  at width=0.25 (P2/4)
        c1 = ch(64)    # 16 at width=0.25 (P3/8)
        c2 = ch(128)   # 32 at width=0.25 (P4/16)
        c3 = ch(256)   # 64 at width=0.25 (P5/32)
        c4 = ch(1024)  # 256 at width=0.25 (P5/32 after CAM+PSA)

        self.out_channels = [c1, c2, c4]

        # Stem (P2/4)
        self.layer_0 = HGStem(in_channels, ch(16), c0)

        # Stage 1 & 2 (P2/4 -> P3/8)
        self.layer_1 = MRF_Block(c0, c0, n=dp(2), e=0.25, shortcut=False, act=mrf_act)
        self.layer_2 = Conv(c0, c1, k=3, s=2)
        self.layer_3 = MRF_Block(c1, c1, n=dp(2), e=0.25, shortcut=False, act=mrf_act)

        self.layer_4 = HGBlock(c0, ch(16), c0, k=3, n=dp(3))
        self.layer_5 = DWConv(c0, c1, k=3, s=2, p=1, act=False)
        self.layer_6 = HGBlock(c1, ch(32), c1, k=3, n=dp(3))
        self.layer_7 = AG_Unit(dim=c1)

        # Stage 3 (P3/8 -> P4/16)
        self.layer_8 = Conv(c1, c2, k=3, s=2)
        self.layer_9 = MRF_Block(c2, c2, n=dp(2), shortcut=True, act=mrf_act)

        self.layer_10 = DWConv(c1, c2, k=3, s=2, p=1, act=False)
        self.layer_11 = HGBlock(c2, ch(64), c2, k=5, n=dp(3), light=True, shortcut=False)
        self.layer_12 = HGBlock(c2, ch(64), c2, k=5, n=dp(3), light=True, shortcut=True)
        self.layer_13 = HGBlock(c2, ch(64), c2, k=5, n=dp(3), light=True, shortcut=True)
        self.layer_14 = AG_Unit(dim=c2)

        # Stage 4 (P4/16 -> P5/32)
        self.layer_15 = Conv(c2, c3, k=3, s=2)
        self.layer_16 = MRF_Block(c3, c3, n=dp(2), shortcut=True, act=mrf_act)

        self.layer_17 = DWConv(c2, c3, k=3, s=2, p=1, act=False)
        self.layer_18 = HGBlock(c3, ch(128), c3, k=5, n=dp(3), light=True, shortcut=False)
        self.layer_19 = AG_Unit(dim=c3)

        # Deep context aggregation (P5/32)
        self.layer_20 = CAM(c3, c4, k=5)
        self.layer_21 = PSA(c4, c4)

    def forward(self, x):
        outputs = {}

        outputs[0] = self.layer_0(x)

        # Dual branch P2 -> P3
        outputs[1] = self.layer_1(outputs[0])
        outputs[2] = self.layer_2(outputs[1])
        outputs[3] = self.layer_3(outputs[2])

        l4_out = self.layer_4(outputs[0])
        l5_out = self.layer_5(l4_out)
        l6_out = self.layer_6(l5_out)
        outputs[7] = self.layer_7([outputs[3], l6_out])

        # Dual branch P3 -> P4
        l8_out = self.layer_8(outputs[7])
        outputs[9] = self.layer_9(l8_out)

        l10_out = self.layer_10(outputs[7])
        l11_out = self.layer_11(l10_out)
        l12_out = self.layer_12(l11_out)
        outputs[13] = self.layer_13(l12_out)
        outputs[14] = self.layer_14([outputs[9], outputs[13]])

        # Dual branch P4 -> P5
        l15_out = self.layer_15(outputs[14])
        outputs[16] = self.layer_16(l15_out)

        l17_out = self.layer_17(outputs[14])
        outputs[18] = self.layer_18(l17_out)
        l19_out = self.layer_19([outputs[16], outputs[18]])

        l20_out = self.layer_20(l19_out)
        outputs[21] = self.layer_21(l20_out)

        return (outputs[7], outputs[14], outputs[21])
