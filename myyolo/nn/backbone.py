import torch
import torch.nn as nn
from .modules import Conv,C2f,SPPF

class Backbone(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1=Conv(
            c1=3,
            c2=32,
            k=3,
            s=2,
        )
            
        self.conv2=Conv(
            c1=32,
            c2=64,
            k=3,
            s=2,
        )

        self.c2f1=C2f(
            c1=64,
            c2=64,
            n=1,
        )
        self.conv3=Conv(
            c1=64,
            c2=128,
            k=3,
            s=2,
        )
        self.c2f2=C2f(
            c1=128,
            c2=128,
            n=2,
        )
        self.conv4=Conv(
            c1=128,
            c2=256,
            k=3,
            s=2,
        )
        self.c2f3=C2f(
            c1=256,
            c2=256,
            n=2,
        )
        self.conv5=Conv(
            c1=256,
            c2=512,
            k=3,
            s=2,
        )
        self.c2f4=C2f(
            c1=512,
            c2=512,
            n=1,
        )
        self.sppf=SPPF(
            c1=512,
            c2=512,
            k=5,
        )
    def forward(self,x):
        x=self.conv1(x)
        x=self.conv2(x)
        x=self.c2f1(x)

        x=self.conv3(x)
        p3=self.c2f2(x)

        x=self.conv4(x)
        p4=self.c2f3(x)

        x=self.conv5(p4)
        x=self.c2f4(x)

        p5=self.sppf(x)

        return  p3,p4,p5
