import torch.nn as nn
import torch

def get_groups(cout):
    if cout >= 1024: return 32
    elif cout >= 512: return 16
    else: return 8

class ResBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.norm1 = nn.GroupNorm(get_groups(in_ch), in_ch)
        self.act1  = nn.SiLU(inplace=True)
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=1, padding=1, bias=False)

        self.norm2 = nn.GroupNorm(get_groups(out_ch), out_ch)
        self.act2  = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)

        # projection shortcut if channel mismatch
        self.shortcut = (
            nn.Conv3d(in_ch, out_ch, 1, bias=False)
            if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.act1(self.norm1(x))
        out = self.conv1(out)

        out = self.act2(self.norm2(out))
        out = self.conv2(out)

        return out + identity

class DownBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, downsample_depth=False):
        super().__init__()

        # Define downsample kernel configuration
        if downsample_depth:
            kernel, stride, pad = (3, 3, 3), (2, 2, 2), (1, 1, 1)
        else:
            kernel, stride, pad = (1, 3, 3), (1, 2, 2), (0, 1, 1)

        self.down = nn.Conv3d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=pad, bias=False)

        self.resblock = ResBlock3D(out_ch, out_ch)
    
    def forward(self, x):
        x = self.down(x)
        x = self.resblock(x)
        return x

class UpConcatBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, upsample_depth=False, dual_latent=False, pruned=False):
        super().__init__()

        # Transpose Conv Kernel Configuration
        if upsample_depth:
            k, s, p, op = (3, 3, 3), (2, 2, 2), (1, 1, 1), (1, 1, 1)
        else:
            k, s, p, op = (1, 3, 3), (1, 2, 2), (0, 1, 1), (0, 1, 1)
        
        self.up_block = nn.Sequential(
            nn.ConvTranspose3d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, output_padding=op, bias=False),
            nn.GroupNorm(get_groups(out_ch), out_ch),
            nn.SiLU(inplace=True), 
        )
        
        concat_in_ch = out_ch if pruned else out_ch * 2
        self.resblock = ResBlock3D(concat_in_ch, out_ch)

    def forward(self, x , skip_x, pruned=False):
        x = self.up_block(x)

        if not pruned:
            x = torch.cat([x, skip_x], dim=1)

        x = self.resblock(x)
        return x
    
    def print_block(self):
        print(self.up_block)
        print(self.resblock)