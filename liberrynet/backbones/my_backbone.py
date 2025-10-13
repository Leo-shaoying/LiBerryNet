import torch
import torch.nn as nn
from mmengine.model import BaseModule
from mmdet.registry import MODELS

from ..layers.custom_modules import (Conv, DWConv, SPPF, C2PSA, HGStem, MRF_Block, HGBlock, AG_Unit)

@MODELS.register_module()
class Hybrid_SHGNet(BaseModule):
    def __init__(self,
                 in_channels=3,
                 init_cfg=None):
        super().__init__(init_cfg)
        
        self.layer_0 = HGStem(in_channels, 32)
        self.layer_1 = MRF_Block(32, 32, n=2, e=0.25, shortcut=False)
        self.layer_2 = Conv(32, 64, k=3, s=2)
        self.layer_3 = MRF_Block(64, 64, n=2, e=0.25, shortcut=False)
        self.layer_4 = HGBlock(32, 16, 32, n=3)
        self.layer_5 = DWConv(32, 64, k=3, s=2, p=1, act=False)
        self.layer_6 = HGBlock(64, 32, 64, n=3)
        self.layer_7 = AG_Unit(dim=64)
        self.layer_8 = Conv(64, 128, k=3, s=2)
        self.layer_9 = MRF_Block(128, 128, n=2, shortcut=True)
        self.layer_10 = DWConv(64, 128, k=3, s=2, p=1, act=False)
        self.layer_11 = HGBlock(128, 64, 128, n=5, light=True, shortcut=False)
        self.layer_12 = HGBlock(128, 64, 128, n=5, light=True, shortcut=True)
        self.layer_13 = HGBlock(128, 64, 128, n=5, light=True, shortcut=True)
        self.layer_14 = AG_Unit(dim=128)
        self.layer_15 = Conv(128, 256, k=3, s=2)
        self.layer_16 = MRF_Block(256, 256, n=2, shortcut=True)
        self.layer_17 = DWConv(128, 256, k=3, s=2, p=1, act=False)
        self.layer_18 = HGBlock(256, 128, 256, n=5, light=True, shortcut=False)
        self.layer_19 = AG_Unit(dim=256)
        self.layer_20 = SPPF(256, 1024, k=5)
        self.layer_21 = C2PSA(1024, 1024)

    def forward(self, x):
        """
        Forward pass logic.
        """
        outputs = {}
        
        outputs[0] = self.layer_0(x)
        outputs[1] = self.layer_1(outputs[0])
        outputs[2] = self.layer_2(outputs[1])
        outputs[3] = self.layer_3(outputs[2])
        
        l4_in = outputs[0]
        l4_out = self.layer_4(l4_in)
        l5_out = self.layer_5(l4_out)
        l6_out = self.layer_6(l5_out)
        
        l7_in = [outputs[3], l6_out]
        outputs[7] = self.layer_7(l7_in)
        
        l8_out = self.layer_8(outputs[7])
        outputs[9] = self.layer_9(l8_out)
        
        l10_out = self.layer_10(outputs[7])
        l11_out = self.layer_11(l10_out)
        l12_out = self.layer_12(l11_out)
        outputs[13] = self.layer_13(l12_out)

        l14_in = [outputs[9], outputs[13]]
        outputs[14] = self.layer_14(l14_in)

        l15_out = self.layer_15(outputs[14])
        outputs[16] = self.layer_16(l15_out)
        
        l17_out = self.layer_17(outputs[14])
        outputs[18] = self.layer_18(l17_out)
        
        l19_in = [outputs[16], outputs[18]]
        l19_out = self.layer_19(l19_in)
        l20_out = self.layer_20(l19_out)
        outputs[21] = self.layer_21(l20_out)

        return (outputs[7], outputs[14], outputs[21])