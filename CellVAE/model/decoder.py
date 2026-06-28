import torch.nn as nn
from .blocks import UpConcatBlock3D, get_groups

def init_weights(m):
    # Regular convolution blocks (SiLU)
    if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
        # Final output conv: out_channels = 1 → use Xavier
        if m.out_channels == 1:
            nn.init.xavier_uniform_(m.weight)
        else:
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')

        if m.bias is not None:
            nn.init.zeros_(m.bias)

    # GroupNorm
    elif isinstance(m, nn.GroupNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)

class Decoder(nn.Module):
    def __init__(self, depth, base_dims, prune_depth=0, dual_latent=False):
        super().__init__()
        self.prune_depth = prune_depth

        ups = []
        in_ch = base_dims*(2**(depth-1)) if not dual_latent else base_dims*(2**depth)
        for i in range(depth-1, 0, -1):
            # out_ch = in_ch // 2 if in_ch <= 512 else in_ch // 4 
            out_ch = in_ch // 2
            # print(f"out_ch: {out_ch}")
            ups.append(UpConcatBlock3D(in_ch, out_ch, upsample_depth=i==1, dual_latent=dual_latent, pruned=(i <= prune_depth)))
            in_ch = out_ch
        self.up_layers = nn.ModuleList(ups)

        # --- final output ---
        self.out_conv = nn.Sequential(
            nn.Conv3d(base_dims, base_dims, 3, 1, 1),
            nn.GroupNorm(get_groups(base_dims), base_dims),
            nn.SiLU(inplace=True),
            nn.Conv3d(base_dims, 1, 3, 1, 1),
            nn.Sigmoid()
        )

        # Apply Weight Initialization
        self.apply(init_weights)

    def forward(self, z, skips):
        for i, up in enumerate(self.up_layers):
            if i >= len(self.up_layers) - self.prune_depth:
                # print("Pruning at layer:", i)
                z = up(z, skips[i], pruned=True)
            else:
                z = up(z, skips[i])
            # print("Done layer:", i, "from", len(self.up_layers)-1)
               
        # # final output
        z = self.out_conv(z)
        return z
