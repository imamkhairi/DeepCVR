import argparse
import torch
import os
import numpy as np
import torch.nn.functional as F

from preprocessor import Preprocessor
from CellVAE.model.cell_vae import CellVAE

def prep_tensor(mf_numpy: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(mf_numpy).to(device, dtype=torch.float32)
    if tensor.shape[1] % 2 != 0:
        tensor = F.pad(tensor, (0,0,0,0,0,1), mode="reflect") 
    
    tensor = tensor.unsqueeze(0) 
    return tensor

def load_params(model: CellVAE, ckpt_dir: str, device: torch.device) -> None:
    state_dict = torch.load(ckpt_dir, map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

def unpad(x: torch.Tensor, dim: int=2) -> torch.Tensor:
    if x.size(dim) > 11:
        return x.narrow(dim, 0, 11)
    return x  

def recon3D(preprocessor: Preprocessor, args: argparse.Namespace, mfVAE: CellVAE, cellVAE: CellVAE, device: torch.device, 
            class_dir: str = None, file_dir: str = None) -> None:
    file_name, mf_slices = preprocessor(data_dir=os.path.join(class_dir, file_dir)) if class_dir is not None else preprocessor(data_dir=args.input_dir)
    mf_tensor = prep_tensor(mf_slices, device)

    with torch.no_grad():
        z, skips = mfVAE.encode(mf_tensor)[2:4]
        recon = cellVAE.decode(z, skips)
        recon = unpad(recon)
        recon_npy = recon.cpu().detach().numpy()
    
    # Save the preprocessed multi-focus image
    recon = unpad(recon)
    recon_npy = recon.cpu().detach().numpy()
    output_path = os.path.join(args.output_dir, f"{file_name}_recon3D.npy")
    np.save(output_path, recon_npy)

    print(f"Processed {file_dir}, saved reconstructed 3D image to {output_path}")


def main()->None:
    parser = argparse.ArgumentParser(description="Preprocess 2D cell images")
    parser.add_argument("-c", "--class_dir", type=str, help="Path to the class directory containing multiple subdirectories of multi-focus images")
    parser.add_argument("-o", "--output_dir", type=str, default="./Recon3D_fromMF", help="Directory to save preprocessed data")
    parser.add_argument("-i", "--input_dir", type=str, help="Path to the directory of one multi-focus image")
    args = parser.parse_args()

    assert (args.class_dir is not None) or (args.input_dir is not None), "Either --class_dir or --input_dir must be provided."

    os.makedirs(args.output_dir, exist_ok=True)

    preprocessor = Preprocessor()
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    
    # ----------------------- Prepare Model -----------------------
    base_dims = 32
    z_dims = 8
    prune_depth = 0

    cellVAE = CellVAE(depth=4, base_dims=base_dims, z_dims=z_dims, prune_depth=prune_depth)
    mfVAE = CellVAE(depth=4, base_dims=base_dims, z_dims=z_dims, prune_depth=prune_depth)

    ckpt_dir_cell3d = os.path.join("CellVAE", "checkpoints", f"cell3d_depth4_basedims{base_dims}_bs1_zdims{z_dims}_pruned{prune_depth}", "cell3d_best.pt")
    ckpt_dir_mf = os.path.join("CellVAE", "checkpoints", f"mf_depth4_basedims{base_dims}_bs1_zdims{z_dims}_pruned{prune_depth}_distilled", "mf_distilled_best.pt")

    load_params(cellVAE, ckpt_dir_cell3d, device)
    load_params(mfVAE, ckpt_dir_mf, device)

    # ----------------------- Reconstruction -----------------------
    # If single multi-focus image is provided, process it directly
    if args.input_dir is not None: 
        recon3D(preprocessor, args, mfVAE, cellVAE, device, class_dir=args.class_dir, file_dir=os.path.basename(args.input_dir))
    # Otherwise, process all subdirectories in the class directory
    else:
        assert args.class_dir is not None, "Either --input_dir or --class_dir must be provided."
        for file_dir in os.listdir(args.class_dir):
            if os.path.isdir(os.path.join(args.class_dir, file_dir)):
                recon3D(preprocessor, args, mfVAE, cellVAE, device, class_dir=args.class_dir, file_dir=file_dir)

if __name__ == "__main__":
    main()
