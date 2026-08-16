import torch
import torch.nn as nn
from .modules import Conv,C2f
class Neck(nn.Module):
    def __init__(self):
        super().__init__()

        self.reduce1=Conv(
            c1=512,
            c2=256,
            k=1,
            s=1,
        )

        self.upsample = nn.Upsample(
            scale_factor=2,
            mode="nearest",
        )

        self.c2f1=C2f(
            c1=512,
            c2=256,
            n=1,
        )

        self.reduce2 = Conv(
            c1=256,
            c2=128,
            k=1,
            s=1,
        )

        self.c2f2 = C2f(
            c1=256,
            c2=128,
            n=1,
        )
        self.down1=Conv(
            c1=128,
            c2=128,
            k=3,
            s=2,
        )
        self.c2f3=C2f(
            c1=128+256,
            c2=256,
            n=1,
        )
        self.down2=Conv(
            c1=256,
            c2=256,
            k=3,
            s=2,
        )
        self.c2f4=C2f(
            c1=256+512,
            c2=512,
            n=1,
        )
    def forward(self,p3,p4,p5):
        x=self.reduce1(p5)
        x=self.upsample(x)
        x=torch.cat([x,p4],dim=1)

        x=self.c2f1(x)
        p4_fused=x

        x=self.reduce2(x)
        x= self.upsample(x)
        x=torch.cat([x,p3],dim=1)

        x=self.c2f2(x)
        p3_fused=x

        x=self.down1(p3_fused)
        x=torch.cat(
            [x,p4_fused],
            dim=1
        )
        x=self.c2f3(x)
        p4_out=x
        x=self.down2(p4_out)
        x=torch.cat(
            [x,p5],
            dim=1
        )
        x=self.c2f4(x)
        p5_out=x

        return p3_fused,p4_out,p5_out