import numpy as np

from DeepCVR.utils.lighting import *

import torch
import torch.nn.functional as F
import yaml
import os

class ImagingModel:
    def __init__(self, device, psf_mask=None):
        self.read_config()

        diameter = set_diameter(self.NA, self.layers, self.z_res)
        self.ray_num, ray_check = set_incidental_light(diameter, self.apa_size)
        self.intensity = 1 / self.ray_num

        self.ray_mat = range_matrix_generation(self.ray_num, ray_check, self.layers,
                                               diameter, self.apa_size, self.xy_res, self.z_res)

        ray_check = np.array(ray_check).reshape((self.apa_size, self.apa_size))
        self.ray_sel = ray_check != -1
        self.rescale = 1
        if psf_mask is not None:
            mask = np.load(psf_mask, allow_pickle=True)
            self.rescale = mask.mean()
            self.ray_sel = np.logical_and(self.ray_sel, mask)
            self.ray_mat = self.ray_mat[ray_check[self.ray_sel]]

        self.ray_mat = torch.from_numpy(self.ray_mat).clone()  # (ray_num, 2*layer-1, , )
        self.ray_mat = self.ray_mat.to(torch.float32).to(device)

        self.padding_size = int((self.ray_mat.size()[2] - 1) / 2)

        psf_stack = []
        for s in range(self.layers):
            psf_s = self.ray_mat[:, self.layers - 1 - s : 2 * self.layers - 1 - s, :, :]
            psf_stack.append(psf_s)
        
        self.psf_all = torch.cat(psf_stack, dim=0)

    def read_config(self):
        module_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(module_dir, "config.yaml")
        with open(config_path) as f:
            params = yaml.load(f, Loader=yaml.SafeLoader)
        img_params = params["ImgModelParams"]

        self.apa_size = img_params["apa_size"]
        self.xy_res = img_params["xy_res"]
        self.z_res = img_params["z_res"]
        self.NA = img_params["NA"]
        self.layers = img_params["layers"]

    # def __call__(self, omega):
    #     img_list = []
    #     for s in range(self.layers):
    #         # print(omega[0].shape)
    #         # print(self.ray_mat[:, self.layers - 1 - s:2 * self.layers - 1 - s, :, :].shape)

    #         out = F.conv2d(omega[0],
    #                        self.ray_mat[:, self.layers - 1 - s:2 * self.layers - 1 - s, :, :],
    #                        padding=self.padding_size)
    #         # print(out.shape)
    #         out = self.intensity * torch.sum(torch.exp(out), dim=1).squeeze()
    #         # print(out.shape)
    #         out = torch.clamp(out / self.rescale, 0, 1)
    #         img_list.append(out)
    #     return img_list
    
    # def __call__(self, omega):
    #     B, _, L, H, W = omega.shape
    #     omega = torch.log(omega)

    #     omega_flat = omega.squeeze(1)

    #     # Step 2 — expand L slices → each slice repeated for each ray
    #     omega_expanded = omega_flat.repeat(1, self.layers, 1, 1)
    #     # (B, L*R, H, W)
    #     out = F.conv2d(
    #         omega_expanded,
    #         self.psf_all,
    #         padding=self.padding_size,
    #         groups=self.layers
    #     )

    #     # print(out.shape)
    #     out = out.reshape(1, self.layers, self.ray_num, H, W)
    #     out = self.intensity * torch.sum(torch.exp(out), dim=2)
    #     out = torch.clamp(out / self.rescale, 0, 1)

    #     return out

    def __call__(self, omega):
        B, _, L, H, W = omega.shape
        C = 489
        omega = torch.clamp(omega, min=1e-6)
        omega = torch.log(omega)

        # omega_flat = omega.squeeze(1)
        omega_2 = omega.reshape(1, B*L, H, W)
        # print(omega_2.shape)
        groups = B*L

        psf = self.psf_all.repeat(B, 1, 1, 1).cuda()

        # Step 2 — expand L slices → each slice repeated for each ray
        omega_expanded = omega_2.repeat(1, self.layers, 1, 1)
        # (B, L*R, H, W)
        out = F.conv2d(
            omega_expanded,
            psf,
            padding=self.padding_size,
            groups=groups
        )

        # print(out.shape)
        out = out.reshape(B, L, C, H, W)
        # print(out.shape)
        # out = out.reshape(1, self.layers, self.ray_num, H, W)
        out = self.intensity * torch.sum(torch.exp(out), dim=2)
        out = torch.clamp(out / self.rescale, 0, 1)

        return out



