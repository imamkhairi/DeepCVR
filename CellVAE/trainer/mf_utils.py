import torch
import numpy as np
import os
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from DeepCVR.CellVAE.paths import DATA_DIR_2D

def convert3dmf(img_model, omega):
    B = omega.shape[0]
    output = []
    for i in range(B):
        sample = omega[i:i+1]
        mf = img_model(sample)

        if isinstance(mf, list):
            mf = torch.stack(mf)
            
        output.append(mf)
    output = torch.stack(output)
    return output

def get_mf_from_3d(imaging_model, x_3d):
    """
    Generate multifocal images from 3D volumes using the imaging model.
    x_3d: (B, 1, D=11, H, W)
    """
    mf_from_3d = imaging_model(x_3d)
    mf_from_3d = mf_from_3d.unsqueeze(1).cuda()
    return mf_from_3d


def prepare_mf_batch(fnames, angles, hflips, vflips, device, apply_transform=True):
    """
    Load and transform multifocal images to match the augmentation of the 3D inputs.
    Returns a tensor of shape (B, 1, D, H, W).
    """
    mf_batch = []
    for i, fname in enumerate(fnames):
        base_name = fname.split('-')[0] + ".npy"
        mf_path = os.path.join(DATA_DIR_2D, base_name)

        # load tensor
        mf = get_tensor(mf_path)  # expected shape: (1, D, H, W)

        # get augmentation params
        mf_angle = int(angles[i])
        mf_hflip = bool(hflips[i])
        mf_vflip = bool(vflips[i])

        # apply same transformation slice-wise
        slices = []
        for d in range(mf.shape[1]):
            img = mf[:, d, :, :]
            if apply_transform:
                img = TF.rotate(img, mf_angle)
                if mf_hflip: img = TF.hflip(img)
                if mf_vflip: img = TF.vflip(img)
            slices.append(img)

        mf = torch.stack(slices, dim=1)  # (1, D, H, W)
        mf_batch.append(mf)

    mf_batch = torch.stack(mf_batch, dim=0).to(device)
    return mf_batch


def get_tensor(file_path):
        data = np.load(file_path)  # shape: (11,384,384) or (1,11,384,384)

        # Convert to tensor
        tensor = torch.tensor(data, dtype=torch.float32)

        if tensor.shape[1] % 2 != 0:
            tensor = F.pad(tensor, (0,0,0,0,0,1), mode="reflect") # pad 1 at the end of depth

        return tensor.squeeze(0)