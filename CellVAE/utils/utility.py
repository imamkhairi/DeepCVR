import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import random
import os

def load_params(model, params_path, device):
    model.load_state_dict(torch.load(params_path, map_location='cpu'))
    model.to(device)

def unpad(x, dim=2):
    if x.size(dim) > 11:
        return x.narrow(dim, 0, 11)
    return x    

def printCellImages(arrayData, dir_name, file_name, idx, show_all=False, save = False):
    for i in range(arrayData.shape[2]):
        plt.imshow(arrayData[0, 0, i], cmap='gray')
        plt.title(f"Slice {i}")
        plt.axis('off')

        if save and i == idx:
            plt.savefig(os.path.join(dir_name, file_name + f"_{i}.png"))
        
        if show_all: plt.show()
    
def get_tensor(file_path):
    data = np.load(file_path)  # shape: (11,384,384) or (1,11,384,384)

    # Convert to tensor
    tensor = torch.tensor(data, dtype=torch.float32)

    # Normalize to [0,1]
    tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min() + 1e-8)

    if tensor.shape[1] % 2 != 0:
        tensor = F.pad(tensor, (0,0,0,0,0,1))  # pad 1 at the end of depth

    return tensor.squeeze(0)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False