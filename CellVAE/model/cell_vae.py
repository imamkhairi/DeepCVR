import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoder import Encoder
from .decoder import Decoder

class CellVAE(nn.Module):
    def __init__(self, depth, base_dims, z_dims=8, prune_depth=0):
        super(CellVAE, self).__init__()
        self.encoder = Encoder(depth=depth, base_dims=base_dims)
        self.decoder = Decoder(depth=depth, base_dims=base_dims, prune_depth=prune_depth)

        self.quant_conv = nn.Conv3d(base_dims*(2**(depth-1)), z_dims, kernel_size=1)
        self.post_quant_conv = nn.Conv3d(z_dims//2, base_dims*(2**(depth-1)), kernel_size=1)

    # def encode(self, x):
    #     x, skips = self.encoder(x)
    #     moments = self.quant_conv(x)
    #     mu, logvar = torch.chunk(moments, chunks=2, dim=1)
    #     z = self.reparameterize(mu, logvar)
    #     return mu, logvar, z, skips

    def encode(self, x):
        x, skips = self.encoder(x)
        moments = self.quant_conv(x)
        mu, logvar = torch.chunk(moments, chunks=2, dim=1)

        logvar = torch.clamp(logvar, min=-10.0, max=10.0)

        z = self.reparameterize(mu, logvar)
        return mu, logvar, z, skips

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar) # why 0.5 
        eps = torch.randn_like(std)
        if self.training:
            return mu + eps * std
        else:
            return mu

    def decode(self, z, skips):
        h = self.post_quant_conv(z)
        return self.decoder(h, skips)

    def forward(self, x): #(UPDATE): not being used
        mu, logvar, z, skips = self.encode(x)
        recon = self.decode(z, skips)
        return {"recon": recon, "mu": mu, "logvar": logvar} #(UPDATE) why would we keep the mu logvar here?
    
    def predict(self, x, rand_z=False): # rand_z for debugging only
        self.eval()
        with torch.no_grad():
            mu, logvar, z, skips = self.encode(x)
            z = self.reparameterize(mu, logvar)
            if rand_z:
                z = torch.randn_like(z)
                # skips = [torch.randn_like(s) for s in skips]
            y = self.decode(z, skips)
        return y