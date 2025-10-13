import torch
import torch.nn as nn
from mmengine.model import BaseModule
from mmdet.registry import MODELS

from ..layers.custom_modules import (MRF_Block, DCRM, DySample, Multiply, Add, Conv)

@MODELS.register_module()
class LightNeck(BaseModule):
    def __init__(self,
                 in_channels,
                 out_channels=256,
                 init_cfg=None):
        super().__init__(init_cfg)
        
        self.layer_22 = DCRM(in_channels[2])
        self.layer_23 = nn.Conv2d(in_channels[2], out_channels, 1)
        self.layer_24 = DySample(out_channels, scale=2, style='lp')

        self.layer_25 = DCRM(in_channels[1])
        self.layer_26 = nn.Conv2d(in_channels[1], out_channels, 1)
        self.layer_27 = DCRM(out_channels, ratio=4, flag=False)
        self.layer_28 = Multiply()
        self.layer_29 = Add()
        self.layer_30 = MRF_Block(out_channels, out_channels, n=2, shortcut=False)

        self.layer_31 = DySample(out_channels, scale=2, style='lp')
        self.layer_32 = DCRM(in_channels[0])
        self.layer_33 = nn.Conv2d(in_channels[0], out_channels, 1)
        self.layer_34 = DCRM(out_channels, ratio=4, flag=False)
        self.layer_35 = Multiply()
        self.layer_36 = Add()
        self.layer_37 = MRF_Block(out_channels, out_channels, n=2, shortcut=False)
        
        self.layer_38 = nn.Conv2d(out_channels, out_channels, 3, 2, 1)
        self.layer_39 = DCRM(out_channels)
        self.layer_40 = nn.Conv2d(out_channels, out_channels, 1)
        self.layer_41 = DCRM(out_channels, ratio=4, flag=False)
        self.layer_42 = Multiply()
        self.layer_43 = Add()
        self.layer_44 = MRF_Block(out_channels, out_channels, n=3, shortcut=False)
        
        self.layer_45 = nn.Conv2d(out_channels, out_channels, 3, 2, 1)
        self.layer_46 = DCRM(out_channels)
        self.layer_47 = nn.Conv2d(out_channels, out_channels, 1)
        self.layer_48 = DCRM(out_channels, ratio=4, flag=False)
        self.layer_49 = Multiply()
        self.layer_50 = Add()
        self.layer_51 = MRF_Block(out_channels, out_channels, n=3, shortcut=False)

    def forward(self, inputs):
        feat_l7, feat_l14, feat_l21 = inputs
        
        outputs = {}
        
        l22_out = self.layer_22(feat_l21)
        outputs[23] = self.layer_23(l22_out)
        outputs[24] = self.layer_24(outputs[23])
        
        l25_out = self.layer_25(feat_l14)
        l26_out = self.layer_26(l25_out)
        l27_out = self.layer_27(outputs[24])
        l28_out = self.layer_28([l27_out, l26_out])
        l29_out = self.layer_29([l28_out, outputs[24]])
        outputs[30] = self.layer_30(l29_out)

        outputs[31] = self.layer_31(outputs[24])
        l32_out = self.layer_32(feat_l7)
        l33_out = self.layer_33(l32_out)
        l34_out = self.layer_34(outputs[31])
        l35_out = self.layer_35([l34_out, l33_out])
        l36_out = self.layer_36([l35_out, outputs[31]])
        outputs[37] = self.layer_37(l36_out)
        
        outputs[38] = self.layer_38(outputs[37])
        l39_out = self.layer_39(outputs[30])
        l40_out = self.layer_40(l39_out)
        l41_out = self.layer_41(outputs[38])
        l42_out = self.layer_42([l41_out, l40_out])
        l43_out = self.layer_43([l42_out, outputs[38]])
        outputs[44] = self.layer_44(l43_out)
        
        outputs[45] = self.layer_45(outputs[38])
        l46_out = self.layer_46(outputs[23])
        l47_out = self.layer_47(l46_out)
        l48_out = self.layer_48(outputs[45])
        l49_out = self.layer_49([l48_out, l47_out])
        l50_out = self.layer_50([l49_out, outputs[45]])
        outputs[51] = self.layer_51(l50_out)

        return (outputs[37], outputs[44], outputs[51])