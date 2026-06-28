from torchvision.utils import save_image, make_grid
from DeepCVR.CellVAE.utils.utility import unpad

import os

def save_volume_slices(x, ckpt_dir, fnames, type:str, epoch, gt_epoch_limit=10):
    # Extract slices: (B, D, H, W)
    x = unpad(x)
    imgs2d = x[:, 0]

    for i in range(imgs2d.shape[0]):  # loop batches
        # Choose center 4 slices
        center = imgs2d.shape[1] // 2
        selected_slices = imgs2d[i, center:center+3]  # shape (4, H, W)

        # Add channel dimension for each slice (C=1)
        selected_slices = selected_slices.unsqueeze(1)  # (4,1,H,W)

        # Make grid: nrow=4 means 4 images side by side
        grid = make_grid(selected_slices, nrow=4, padding=2, normalize=True)

        type_dir = os.path.join(ckpt_dir, type)
        os.makedirs(type_dir, exist_ok=True)

        # Save to file
        base_name = fnames[i].split('-')[0]
        if type == "gt":
            if epoch > gt_epoch_limit:
                return
            file_name = f"{type}_{base_name}.png"
        else:
            file_name = f"{type}_{base_name}_epoch{epoch}.png"

        output_path = os.path.join(type_dir, file_name)
        save_image(grid, output_path)
