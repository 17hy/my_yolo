import torch

from myyolo.nn.backbone import Backbone
from myyolo.nn.neck import Neck


def test_backbone_neck():

    backbone = Backbone()
    neck = Neck()

    x = torch.randn(1, 3, 640, 640)

    # Backbone
    p3, p4, p5 = backbone(x)

    print("========== Backbone ==========")
    print("P3:", p3.shape)
    print("P4:", p4.shape)
    print("P5:", p5.shape)

    # Neck
    p3_out, p4_out, p5_out = neck(
        p3,
        p4,
        p5
    )

    print("\n========== Neck ==========")
    print("P3_out:", p3_out.shape)
    print("P4_out:", p4_out.shape)
    print("P5_out:", p5_out.shape)


if __name__ == "__main__":
    test_backbone_neck()