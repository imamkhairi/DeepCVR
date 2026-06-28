import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms.functional as TF
import torch.nn.functional as F
import numpy as np
import random
import os

from DeepCVR.CellVAE.utils.utility import set_seed
from DeepCVR.CellVAE.paths import DATA_DIR_2D, DATA_DIR_3D


class CellDataset(Dataset):
    def __init__(self, data_dir, augment=False):
        self.data_dir = data_dir
        self.augment = augment
        self.files = [
            os.path.join(data_dir, f)
            for f in os.listdir(data_dir)
            if f.endswith('.npy')
        ]

    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        path = self.files[idx]
        data = np.load(path)  # shape: (11,384,384) or (1,11,384,384)

        data = np.squeeze(data, axis=0)

        tensor = torch.tensor(data, dtype=torch.float32)

        # Pad depth if needed (→ 12)
        if tensor.shape[1] % 2 != 0:
            tensor = F.pad(tensor, (0, 0, 0, 0, 0, 1))

        # --- Augmentation parameters ---
        angle = 0
        hflip = False
        vflip = False

        # --- Augmentation (applied identically to all depth slices) ---
        if self.augment:
            angle = random.choice([90, 180, 270])
            hflip = random.random() > 0.5
            vflip = random.random() > 0.5

            # Apply to each slice
            slices = []
            for d in range(tensor.shape[1]):
                img = tensor[:, d, :, :]  # (1,H,W)
                img = TF.rotate(img, angle)
                if hflip:
                    img = TF.hflip(img)
                if vflip:
                    img = TF.vflip(img)
                slices.append(img)
            tensor = torch.stack(slices, dim=1)  # (1,12,H,W)

        assert tensor.shape == (1, 12, 384, 384), \
            f"Unexpected tensor shape {tensor.shape} for file: {path}"

        filename = os.path.basename(path)
        return tensor, filename, angle, hflip, vflip

class CellVAEDataset:  # assume same batch_size
    def __init__(self, batch_size):
        set_seed()
        # ----------------------- Split Dataset -----------------------
        # 1) create ONE base dataset just to get total length
        base_dataset = CellDataset(DATA_DIR_3D, augment=False)
        print(f"Using dataset: {DATA_DIR_3D}")


        n_total = len(base_dataset)
        n_train, n_val = int(0.8 * n_total), int(0.1 * n_total)
        n_test  = n_total - n_train - n_val

        # 2) generate indices (do NOT split actual dataset object)
        train_idx, val_idx, test_idx = random_split(
            range(n_total),
            [n_train, n_val, n_test],
            generator=torch.Generator().manual_seed(42)
        )

        # 3) now create 3 separate dataset objects
        train_dataset = CellDataset(DATA_DIR_3D, augment=True)   # <— augmentation ON
        val_dataset   = CellDataset(DATA_DIR_3D, augment=False)  # <— no augmentation
        test_dataset  = CellDataset(DATA_DIR_3D, augment=False)  # <— no augmentation

        # 4) wrap them using Subset so they only see their own indices
        train_set = torch.utils.data.Subset(train_dataset, train_idx.indices)
        val_set   = torch.utils.data.Subset(val_dataset,   val_idx.indices)
        test_set  = torch.utils.data.Subset(test_dataset,  test_idx.indices)

        self.train_dataset = train_set
        self.val_dataset   = val_set
        self.test_dataset  = test_set


        # 5) dataloaders remain the same
        # self.train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,  num_workers=4)
        # self.val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False, num_workers=2)
        # self.test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False, num_workers=2)
