import torch
import torch.nn as nn
class Conv(nn.Module):
    """
    Basic convolution block:
    input -> conv2d -> BatchNorm2d ->  SiLU -> output
    c1 输入通道数
    c2 输出通道数
    k 卷积核
    s 步数
    p 填充
    """
    def __init__(
            self,
            c1:int,
            c2:int,
            k:int=1,
            s:int=1,
            p:int|None=None,
    ):
        super().__init__()

        if p is None:
            p=k//2

        self.conv=nn.Conv2d(
            in_channels=c1,
            out_channels=c2,
            kernel_size=k,
            stride=s,
            padding=p,
            bias=False,
        )

        self.bn = nn.BatchNorm2d(c2)
        self.act=nn.SiLU()

    def forward(self,x):
        x=self.conv(x)
        x=self.bn(x)
        x=self.act(x)

        return x