import torch 
import torch.nn as nn
from myyolo.nn.modules import Conv,Bottleneck,C2f
A=C2f(32,64)
print(A.cv1)