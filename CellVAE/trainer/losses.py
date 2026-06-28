import torch

from CellVAE.utils.utility import unpad
import torch.nn.functional as F

def kl_beta(epoch, ramp_epochs=50, max_beta=1e-3):
    """KL annealing schedule"""
    return min(max_beta, max_beta * (epoch + 1) / ramp_epochs)


def VAELoss(
    output, x, mf, epoch,
    recon_3d=False,
    imaging_model=None,
    beta=1e-4,
    lambda_3d=0.5,
    lambda_mf=1.0,
    reduction='mean'
):
    recon = unpad(output["recon"])
    x = unpad(x)
    mf = unpad(mf)

    mu = output["mu"]
    logvar = output["logvar"]

    loss_3d = F.mse_loss(recon, x, reduction=reduction)

    mf_from_3d = None
    if recon_3d and imaging_model is not None:
        mf_from_3d = imaging_model(recon)
        mf_from_3d = mf_from_3d.unsqueeze(1)
        loss_mf = F.mse_loss(mf_from_3d, mf, reduction=reduction)
        recon_loss = lambda_3d * loss_3d + lambda_mf * loss_mf
    else:
        recon_loss = loss_3d  # fallback

    # KL (normalized)
    if (mu is not None) and (logvar is not None):
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        total = recon_loss + beta * kl_loss
    else:
        kl_loss = None
        total = recon_loss

    return total, recon_loss, kl_loss, mf_from_3d


def distill_loss(
        z_e3d,
        z_emf,
        s_e3d, 
        s_emf,
        lambda_z=1.0,
        lambda_s=1.0,
        reduction='mean'
    ):
    loss_z = F.mse_loss(z_e3d, z_emf, reduction=reduction)
    loss_s = F.mse_loss(s_e3d, s_emf, reduction=reduction)
    

    lambdas = [lambda_z, lambda_s]
    lambdas = [l/ sum(lambdas) for l in lambdas] # normalize

    total_loss = lambdas[0] * loss_z + lambdas[1] * loss_s

    return total_loss, loss_z, loss_s