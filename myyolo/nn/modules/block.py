import torch 
import torch.nn as nn
from .conv import Conv
class Bottleneck(nn.Module):
    def __init__(
            self,
            c1:int,
            c2:int,
            shortcut:bool=True,
            e:float=0.5,
    ):
        super().__init__()
        c_=int(c2*e)
        self.cv1=Conv(c1,c_,k=1,s=1)
        self.cv2=Conv(c_,c2,k=3,s=1)
        self.add=shortcut and c1==c2

    def forward(self,x):
        y=self.cv1(x)
        y=self.cv2(y)

        if self.add:
            y=x+y
        return y

class C2f(nn.Module):
    """
    分裂 加和
    """
    def __init__(
            self,
            c1:int,
            c2:int,
            n:int=1,
            shortcut:bool=False,
            e:float=0.5,
    ):
        super().__init__()
        self.c=int(c2*e)
        self.cv1=Conv(
            c1,
            2*self.c,
            k=1,
            s=1,
        )
        self.cv2=Conv(
            (2+n)*self.c,
            c2,
            k=1,
            s=1,
        )
        self.m=nn.ModuleList(
            Bottleneck(
                self.c,
                self.c,
                shortcut=shortcut,
                e=1.0,
            )
            for _ in range(n)
        )
    def forward(self,x):
        x=self.cv1(x)
        y=list(x.chunk(2,dim=1))
        for bottleneck in self.m:
            y.append(
                bottleneck(y[-1])
            )

        x=torch.cat(y,dim=1)

        x=self.cv2(x)
        return x    

class SPPF(nn.Module):
    def __init__(
            self,
            c1:int,
            c2:int,
            k:int=5,
    ):
        super().__init__()
        c_=c1//2
        self.cv1=Conv(
            c1,
            c_,
            k=1,
            s=1,
        )
        self.m=nn.MaxPool2d(
            kernel_size=k,
            stride=1,
            padding=k//2,
        )
        self.cv2=Conv(
            4*c_,
            c2,
            k=1,
            s=1,
        )
    def forward(self,x):
        
        x=self.cv1(x)
        y1=self.m(x)
        y2=self.m(y1)
        y3=self.m(y2)
        x=torch.cat(
            [x,y1,y2,y3],
            dim=1,
        )
        x=self.cv2(x)
        return x