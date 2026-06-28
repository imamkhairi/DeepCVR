import torch
import torch.nn as nn
import torch.nn.functional as F
# from .encoder import Encoder
from .decoder import Decoder
from .cell_vae import CellVAE

class CellVAEModule():
    def __init__(self, base_model):
        self.encoder = base_model.encoder
        self.quant_conv = base_model.quant_conv
        self.post_quant_conv = base_model.post_quant_conv

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
        
class DualLatentCellVAE(nn.Module):
    def __init__(self, depth, base_dims, mf_ckpt_path, cell3d_ckpt_path):
        super(DualLatentCellVAE, self).__init__()

        cell3dVAE = self.load_module(depth=depth, base_dims=base_dims, ckpt_path=cell3d_ckpt_path)
        mfVAE = self.load_module(depth=depth, base_dims=base_dims, ckpt_path=mf_ckpt_path)

        self.cell3d_module = CellVAEModule(cell3dVAE)
        self.mf_module = CellVAEModule(mfVAE)
        
        self.decoder = Decoder(depth, base_dims, dual_latent=True) 

    # (UPDATE): change this correctly
    # def initilize_weight():
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar) 
        eps = torch.randn_like(std)
        return mu + eps * std

    def load_module(self, depth, base_dims, ckpt_path):
        module = CellVAE(depth=depth, base_dims=base_dims)
        self.load_parameter(module, ckpt_path)
        for p in module.parameters():
            p.requires_grad = False
        return module
    
    def load_parameter(self, model, param_path, device='cuda'):
        model.load_state_dict(torch.load(param_path, map_location='cpu'))
        model.to(device)
        model.eval()
    
    def encode(self, module:CellVAEModule, x):
        x, skips = module.encoder(x)
        moments = module.quant_conv(x)
        mu, logvar = torch.chunk(moments, chunks=2, dim=1)
        z = module.reparameterize(mu, logvar)
        return z, skips
    
    def decode(self, z_3d, z_mf, skips_mf):
        h_3d = self.cell3d_module.post_quant_conv(z_3d)
        h_mf = self.mf_module.post_quant_conv(z_mf)
        h = torch.cat([h_3d, h_mf], dim=1)
        return self.decoder(h, skips_mf)
    
    def forward(self, x, mf, rand_z=False):
        z_3d, _ = self.encode(self.cell3d_module, x)
        z_mf, skips_mf = self.encode(self.mf_module, mf)

        z_mf = torch.randn_like(z_mf) if rand_z else z_mf

        recon = self.decode(z_3d, z_mf, skips_mf)
        return {"recon": recon, "mu": None, "logvar": None}
    
    # def loss(self, output, x, reduction='mean'): # (UPDATE): should use imaging model for this 
    #     recon = output["recon"]

    #     loss = F.mse_loss(recon, x, reduction=reduction)
    #     return loss, loss, None # no KL for dual