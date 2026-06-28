import torch
import torch.nn.functional as F
from CellVAE.utils.utility import unpad


class EvaluationMertic():
    def __init__(self, encoder):
        self.psnr3d = PSNR3D()
        self.ssim3d = SSIM3D()
        self.lpips3d = LPIPS3D(encoder=encoder)

    def __call__(self, x, recon):
        x = unpad(x)
        recon = unpad(recon)

        psnr =  []
        ssim = []
        lpips = []

        psnr.extend(self.psnr3d(x, recon).tolist())
        ssim.extend(self.ssim3d(x, recon).tolist())
        lpips.extend(self.lpips3d(x, recon).tolist())

        return {
            "PSNR": psnr,
            "SSIM": ssim,
            "LPIPS": lpips
        }


class PSNR3D():
    def __init__(self):
        pass
    
    def __call__(self, x, x_hat, max_val = 1.0):
        mse  = torch.mean((x_hat - x) ** 2, dim=(1,2,3,4))
        psnr = 10 * torch.log10(max_val**2 / mse)
        return psnr.cpu().numpy()

class SSIM3D():
    def __init__(self):
        pass

    def create_3d_gaussian(self, window_size, sigma, channels):
        coords = torch.arange(window_size) - window_size // 2
        g = torch.exp(-(coords**2) / (2 * sigma**2)) # compute gaussian value
        g = g / g.sum()
        # 1D → 3D separable kernel
        kernel = g[:, None, None] * g[None, :, None] * g[None, None, :]
        kernel = kernel.unsqueeze(0).unsqueeze(0)
        kernel = kernel.repeat(channels, 1, 1, 1, 1)
        return kernel
    
    def __call__(self, x, y, window_size=11, sigma=1.5, data_range=1.0):
        C1 = (0.01 * data_range) ** 2
        C2 = (0.03 * data_range) ** 2
        channels = x.size(1)

        window = self.create_3d_gaussian(window_size, sigma, channels).to(x.device)

        # gaussian blurred version of the volume
        mu_x = F.conv3d(x, window, padding=window_size//2, groups=channels)
        mu_y = F.conv3d(y, window, padding=window_size//2, groups=channels)

        mu_x2 = mu_x ** 2
        mu_y2 = mu_y ** 2
        mu_xy = mu_x * mu_y

        sigma_x2 = F.conv3d(x * x, window, padding=window_size//2, groups=channels) - mu_x2
        sigma_y2 = F.conv3d(y * y, window, padding=window_size//2, groups=channels) - mu_y2
        sigma_xy = F.conv3d(x * y, window, padding=window_size//2, groups=channels) - mu_xy

        ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
                ((mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2))
        
        ssim_map = torch.clamp(ssim_map, 0, 1)

        ssim_per_sample = ssim_map.view(ssim_map.size(0), -1).mean(dim=1)
        return ssim_per_sample.cpu().numpy()

class LPIPS3D(torch.nn.Module):
    def __init__(self, encoder, layers=("conv_in", "down_0", "down_1")):
        super().__init__()
        self.encoder = encoder
        self.layers = layers
        self.weights = torch.nn.Parameter(torch.ones(len(layers)))

    def extract_features(self, x):
        feats = []

        # conv_in output always first
        conv = self.encoder.conv_in(x)
        if "conv_in" in self.layers:
            feats.append(conv)

        # iterating down_layers
        out = conv
        for idx, down in enumerate(self.encoder.down_layers):
            out = down(out)
            if f"down_{idx}" in self.layers:
                feats.append(out)

        return feats
    
    def forward(self, x, y):
        fx = self.extract_features(x)
        fy = self.extract_features(y)

        layer_scores = []
        for w, a, b in zip(self.weights, fx, fy):
            diff = (a - b) ** 2
            # Mean over channels + 3D volume → keeps (B,)
            per_sample = diff.mean(dim=[1, 2, 3, 4])
            layer_scores.append(w * per_sample)

        # Sum over all selected layers → shape (B,)
        return torch.stack(layer_scores, dim=1).sum(dim=1)