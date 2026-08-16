import torch

from myyolo.nn.modules.block import Bottleneck


def test_bottleneck():

    model = Bottleneck(
        c1=64,
        c2=64
    )

    x = torch.randn(1, 64, 80, 80)

    y = model(x)

    print("input shape :", x.shape)
    print("output shape:", y.shape)
    print(model)

    assert y.shape == (1, 64, 80, 80)


if __name__ == "__main__":
    test_bottleneck()