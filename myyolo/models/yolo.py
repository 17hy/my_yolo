import torch
import torch.nn as nn

from ..nn.backbone import Backbone
from ..nn.neck import Neck
from ..nn.head import Detection

class YOLO(nn.Module):
    def __init__(self, nc=80):
        super().__init__()

        self.backbone=Backbone()
        self.neck=Neck()
        self.head=Detection(
            nc=nc,
            ch=(128,256,512)
        )

    def forward(self,x):
        p3,p4,p5=self.backbone(x)
        p3,p4,p5=self.neck(
            p3,
            p4,
            p5
        )
        outputs = self.head(
            [p3,p4,p5]
        )

        return  outputs