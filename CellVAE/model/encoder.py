import torch.nn as nn
from .blocks import DownBlock3D, get_groups

def init_weights_he(m):
    if isinstance(m, nn.Conv3d) or isinstance(m, nn.ConvTranspose3d):
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)

    # GroupNorm
    elif isinstance(m, nn.GroupNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)

class Encoder(nn.Module):
    def __init__(self, depth, base_dims):
        super().__init__()

        conv_in_layers = []
        conv_in_layers += [
            nn.Conv3d(1, base_dims, kernel_size= 3, stride= 1, padding= 1, bias=False),
            nn.GroupNorm(get_groups(base_dims), base_dims),
            # nn.SiLU(inplace=True),
            nn.Conv3d(base_dims, base_dims, kernel_size= 3, stride= 1, padding= 1, bias=False),
            nn.GroupNorm(get_groups(base_dims), base_dims),
            nn.SiLU(inplace=True),
        ]
        self.conv_in = nn.Sequential(*conv_in_layers)

        downs = []
        in_ch = base_dims
        for i in range(depth-1):
            out_ch = in_ch * 2
            downs.append(DownBlock3D(in_ch, out_ch, downsample_depth=i==0))
            in_ch = out_ch

        self.down_layers = nn.ModuleList(downs)

        # Apply He initialization to all submodules
        self.apply(init_weights_he)

    def forward(self, x):
        x = self.conv_in(x)
        skips = [x]
        for down in self.down_layers:
            x = down(x)
            skips.append(x)
        return x, skips[:-1][::-1]
