import torch
import torch.nn as nn

class Detection(nn.Module):
    def __init__(
            self,
            nc=80,
            ch=(128,256,512)
    ):
        super().__init__()
        self.nc=nc
        self.no=nc+4
        self.detect_layers = nn.ModuleList(
            nn.Conv2d(
                in_channels=c,
                out_channels=self.no,
                kernel_size=1
            )
            for c in ch
        )
    def forward(self,x):
        outputs=[]
        for feature,detect_layer in zip(
            x,
            self.detect_layers
        ):
            y=detect_layer(feature)
            outputs.append(y)

        return outputs
