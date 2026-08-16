import torch 
import torch.nn as nn
from myyolo.nn.modules import Conv,Bottleneck,C2f,SPPF
import torch



def test_sppf():
    # 假设输入：
    # batch = 1
    # channel = 64
    # H = 20
    # W = 20
    x = torch.randn(1, 64, 20, 20)

    # SPPF：
    # 输入通道 64
    # 输出通道 128
    model = SPPF(
        c1=64,
        c2=128,
        k=5,
    )

    # 前向传播
    y = model(x)

    print("input shape :", x.shape)
    print("output shape:", y.shape)

    # 检查输出尺寸
    assert y.shape == (1, 128, 20, 20)

    print("SPPF test passed!")


if __name__ == "__main__":
    test_sppf()