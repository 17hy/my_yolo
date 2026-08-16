import torch
from myyolo.nn.backbone import Backbone

def test_backbone():
    model = Backbone()
    x=torch.randn(
        1,
        3,
        640,
        640,
    )
    p3,p4,p5=model(x)
    print(x.shape)
    print(p3.shape)
    print(p4.shape)
    print(p5.shape)

if __name__ == "__main__":
    test_backbone()