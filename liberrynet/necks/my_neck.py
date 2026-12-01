import torch.nn as nn
from mmengine.model import BaseModule
from mmdet.registry import MODELS

from ..layers.custom_modules import Add, DCRM, DySample, MRF_Block, Multiply


@MODELS.register_module()
class LightNeck(BaseModule):
    """Lightweight Bi-directional Gated Feature Pyramid Neck (Light Neck).

    Integrates DySample dynamic upsampling and DCRM-guided gated residual fusion
    across three multi-scale feature levels (P3, P4, P5).

    Args:
        in_channels (list[int]): Input channels from backbone [P3, P4, P5] (default: [16, 32, 256]).
        out_channels (int): Unified neck output channel width (default: 72).
        depth_multiple (float): Repeat scaling factor for MRF_Block units (default: 0.50).
        mrf_act (str): Activation inside MRF units ('prelu' or 'silu', default: 'prelu').
        init_cfg (dict, optional): MMDetection weight initialization config.
    """

    def __init__(
        self,
        in_channels=(16, 32, 256),
        out_channels=72,
        depth_multiple=0.50,
        mrf_act='prelu',
        init_cfg=None,
    ):
        super().__init__(init_cfg)

        def dp(n):
            return max(round(n * depth_multiple), 1) if n > 1 else n

        n_td = dp(2)
        n_bu = dp(3)

        # Top-down pathway: P5 -> P4 -> P3
        self.layer_22 = DCRM(in_channels[2])
        self.layer_23 = nn.Conv2d(in_channels[2], out_channels, 1)
        self.layer_24 = DySample(out_channels, scale=2, style='lp')

        self.layer_25 = DCRM(in_channels[1])
        self.layer_26 = nn.Conv2d(in_channels[1], out_channels, 1)
        self.layer_27 = DCRM(out_channels, ratio=4, flag=False)
        self.layer_28 = Multiply()
        self.layer_29 = Add()
        self.layer_30 = MRF_Block(out_channels, out_channels, n=n_td, shortcut=False, act=mrf_act)

        self.layer_31 = DySample(out_channels, scale=2, style='lp')
        self.layer_32 = DCRM(in_channels[0])
        self.layer_33 = nn.Conv2d(in_channels[0], out_channels, 1)
        self.layer_34 = DCRM(out_channels, ratio=4, flag=False)
        self.layer_35 = Multiply()
        self.layer_36 = Add()
        self.layer_37 = MRF_Block(out_channels, out_channels, n=n_td, shortcut=False, act=mrf_act)

        # Bottom-up pathway: P3 -> P4 -> P5
        self.layer_38 = nn.Conv2d(out_channels, out_channels, 3, 2, 1)
        self.layer_39 = DCRM(out_channels)
        self.layer_40 = nn.Conv2d(out_channels, out_channels, 1)
        self.layer_41 = DCRM(out_channels, ratio=4, flag=False)
        self.layer_42 = Multiply()
        self.layer_43 = Add()
        self.layer_44 = MRF_Block(out_channels, out_channels, n=n_bu, shortcut=False, act=mrf_act)

        self.layer_45 = nn.Conv2d(out_channels, out_channels, 3, 2, 1)
        self.layer_46 = DCRM(out_channels)
        self.layer_47 = nn.Conv2d(out_channels, out_channels, 1)
        self.layer_48 = DCRM(out_channels, ratio=4, flag=False)
        self.layer_49 = Multiply()
        self.layer_50 = Add()
        self.layer_51 = MRF_Block(out_channels, out_channels, n=n_bu, shortcut=False, act=mrf_act)

    def forward(self, inputs):
        feat_p3, feat_p4, feat_p5 = inputs

        # Top-down
        m5 = self.layer_23(self.layer_22(feat_p5))
        up_p4 = self.layer_24(m5)

        p4_proj = self.layer_26(self.layer_25(feat_p4))
        p4_gate = self.layer_27(up_p4)
        m4 = self.layer_30(self.layer_29([self.layer_28([p4_gate, p4_proj]), up_p4]))

        up_p3 = self.layer_31(up_p4)
        p3_proj = self.layer_33(self.layer_32(feat_p3))
        p3_gate = self.layer_34(up_p3)
        f3 = self.layer_37(self.layer_36([self.layer_35([p3_gate, p3_proj]), up_p3]))

        # Bottom-up
        dn_p4 = self.layer_38(f3)
        m4_proj = self.layer_40(self.layer_39(m4))
        dn_p4_gate = self.layer_41(dn_p4)
        f4 = self.layer_44(self.layer_43([self.layer_42([dn_p4_gate, m4_proj]), dn_p4]))

        dn_p5 = self.layer_45(dn_p4)
        m5_proj = self.layer_47(self.layer_46(m5))
        dn_p5_gate = self.layer_48(dn_p5)
        f5 = self.layer_51(self.layer_50([self.layer_49([dn_p5_gate, m5_proj]), dn_p5]))

        return (f3, f4, f5)
