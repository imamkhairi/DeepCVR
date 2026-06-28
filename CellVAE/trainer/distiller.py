import os
import torch
import argparse
import datetime
import torch.distributed as dist
from tqdm import tqdm
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from DeepCVR.CellVAE.paths import CHECKPOINT_DIR
from DeepCVR.CellVAE.trainer.mf_utils import prepare_mf_batch
from DeepCVR.CellVAE.trainer.callbacks import EarlyStopping
from DeepCVR.CellVAE.utils.utility import unpad, set_seed, load_params
from DeepCVR.CellVAE.utils.visualization import save_volume_slices
from DeepCVR.CellVAE.dataset.dataset import CellVAEDataset
from DeepCVR.CellVAE.model.cell_vae import CellVAE
from DeepCVR.img_model import ImagingModel


def set_trainable(module, trainable: bool):
    for p in module.parameters():
        p.requires_grad = trainable


def main(args):
    # ----------------------- DDP init -----------------------
    dist.init_process_group(backend="nccl")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    set_seed(42 + rank)  # slightly different seed per rank

    if rank == 0:
        print(f"[DDP] World size: {world_size}, using device: {device}")

    # ----------------------- Create Dataset Class -----------------------
    cellvae_dataset = CellVAEDataset(batch_size=args.batch_size)

    train_dataset = cellvae_dataset.train_dataset
    val_dataset = cellvae_dataset.val_dataset

    # test_dataset  = cellvae_dataset.test_dataset
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=False,
    )
    val_sampler = torch.utils.data.distributed.DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        drop_last=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        sampler=val_sampler,
        num_workers=4,
        pin_memory=True,
    )

    # ----------------------- Model & Optimizer -----------------------
    teacher_model = CellVAE(depth=args.depth, base_dims=args.base_dims, z_dims=args.z_dims, prune_depth=0).to(device)
    teacher_ckpt_path = os.path.join(CHECKPOINT_DIR, f"cell3d_depth{args.depth}_basedims{args.base_dims}_bs1_zdims{args.z_dims}", "cell3d_best.pt")
    load_params(teacher_model, teacher_ckpt_path, device)
    set_trainable(teacher_model, False)
    teacher_model.eval()

    model = CellVAE(depth=args.depth, base_dims=args.base_dims, z_dims=args.z_dims, prune_depth=0).to(device)  # (UPDATE): hardcoded prune_depth=1

    model.to(device)
    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=False,
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    num_epochs = args.epochs

    # [UPDATE]: not being usedv
    # ----------------------- Checkpoint name  -----------------------
    load_name = f"mf_depth{args.depth}_basedims{args.base_dims}_bs1" # (UPDATE): hardcoded bs1 for loading mf model
    base_name = (
        f"mf_depth{args.depth}_basedims{args.base_dims}_bs{args.batch_size}_zdims{args.z_dims}_distilled"
    )
    exp_dir = os.path.join(CHECKPOINT_DIR, base_name)
    load_dir = os.path.join(CHECKPOINT_DIR, load_name)
    if rank == 0:
        os.makedirs(exp_dir, exist_ok=True)

    best_ckpt_filename = os.path.join(load_dir, f"mf_distilled_best.pt")
    best_ckpt_filename_save = os.path.join(exp_dir, f"mf_distilled_best.pt")
    initial_training = not args.load_param

    # [UPDATE]: not being used
    # ----------------------- Load Pretrained weights -----------------------
    if args.load_param:
        checkpoint_path = best_ckpt_filename
        if os.path.exists(checkpoint_path):
            if rank == 0:
                print(f"Loading pretrained weights from {checkpoint_path}")
            # model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            state_dict = torch.load(checkpoint_path, map_location=device)

            try:
                model.module.load_state_dict(state_dict, strict=False)
            except:
                if rank == 0:
                    print("Error loading stat_dict; check key names.")
                raise
        else:
            if rank == 0:
                print(
                    f"No pretrained checkpoint found — starting from scratch. {checkpoint_path}"
                )
    elif initial_training and rank == 0:
        print("Initial training (no pretrained weights)")

    # --------- TensorBoard & Early Stopping Setup ---------------
    if rank == 0:
        tb_logs_dir = os.path.join(exp_dir, "tensorboard_logs")
        os.makedirs(tb_logs_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        log_dir = os.path.join(tb_logs_dir, f"clmp{args.clamp}_lr{args.lr}_{timestamp}")
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=log_dir)
        writer.add_text("Hyperparameters", str(vars(args)))

        early_stopper = EarlyStopping(
            patience=args.patience,
            min_delta=args.min_delta,
            lr_patience=args.lr_patience,
            min_lr=args.min_lr,
            lr_factor=args.lr_factor,
            verbose=True,
            checkpoint_path=best_ckpt_filename_save,
        )
    else:
        writer = None
        early_stopper = None
        log_dir = None

    imaging_model = ImagingModel(device)

    # ----------------------- Training Loop -----------------------
    for epoch in range(num_epochs):
        train_sampler.set_epoch(epoch)

        model.train()
        total_loss = 0.0

        if rank == 0:
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        else:
            pbar = train_loader

        for batch in pbar:
            x, fnames, angles, hflips, vflips = batch
            mf_batch = prepare_mf_batch(fnames, angles, hflips, vflips, device)

            x = x.to(device)

            # Currently only distill mu
            with torch.no_grad():
                teacher_mu, teacher_logvar, teacher_z, teacher_skips = teacher_model.encode(x)
        
            student_mu, student_logvar, student_z, student_skips = model.module.encode(mf_batch)

            skip_losses = 0.0
            for i, s in enumerate(student_skips):
                skip_losses += F.mse_loss(student_skips[i], teacher_skips[i], reduction='mean')
            distillation_loss = F.mse_loss(student_mu, teacher_mu, reduction='mean') + F.mse_loss(student_logvar, teacher_logvar, reduction='mean') + skip_losses
            optimizer.zero_grad()
            distillation_loss.backward()

            if args.clamp:
                total_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )  # Try 1.0, 5.0, or 10.0 — depends on scale
                if rank == 0 and writer is not None:
                    writer.add_scalar("GradNorm/Total", total_norm, epoch + 1)

            optimizer.step()

            bs = x.size(0)
            total_loss += distillation_loss.item() * bs

            if rank == 0:
                postfix = {
                    "loss": distillation_loss.item()
                }
                pbar.set_postfix(postfix)

        # Average train loss across all ranks
        total_loss_tensor = torch.tensor(total_loss, device=device)
        num_samples_tensor = torch.tensor(len(train_loader.dataset), device=device)

        dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(num_samples_tensor, op=dist.ReduceOp.SUM)

        train_loss = (total_loss_tensor / num_samples_tensor).item()

        # ----------------------- Validation -----------------------
        model.eval()
        val_loss_sum = 0.0

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                x, fnames, angles, hflips, vflips = batch
                mf_batch = prepare_mf_batch(fnames, angles, hflips, vflips, device)
                x = x.to(device)

                with torch.no_grad():
                    teacher_mu, teacher_logvar, teacher_z, teacher_skips = teacher_model.encode(x)
            
                student_mu, student_logvar, student_z, student_skips = model.module.encode(mf_batch)

                skip_losses = 0.0
                for i, s in enumerate(student_skips):
                    skip_losses += F.mse_loss(student_skips[i], teacher_skips[i], reduction='mean')
                distillation_loss = F.mse_loss(student_mu, teacher_mu, reduction='mean') + F.mse_loss(student_logvar, teacher_logvar, reduction='mean') + skip_losses
          
                bs = x.size(0)
                val_loss_sum += distillation_loss.item() * bs

                # Image Logging
                if rank == 0 and (epoch + 1) % 10 == 0:
                    teacher_3d = teacher_model.decode(teacher_z, teacher_skips)
                    student_3d = teacher_model.decode(student_z, student_skips)
                    teacher_3d = unpad(teacher_3d)
                    student_3d = unpad(student_3d)
                    mf_from_teacher = imaging_model(teacher_3d)
                    mf_from_teacher = mf_from_teacher.unsqueeze(1)  
                    mf_from_student = imaging_model(student_3d)
                    mf_from_student = mf_from_student.unsqueeze(1)  
                    save_volume_slices(mf_from_teacher, exp_dir, fnames, "gt", epoch + 1)
                    save_volume_slices(mf_from_student, exp_dir, fnames, "student", epoch + 1)

        # Gather val sums across ranks
        val_loss_tensor = torch.tensor(val_loss_sum, device=device)
        val_num_samples = torch.tensor(len(val_loader.dataset), device=device)

        dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_num_samples, op=dist.ReduceOp.SUM)

        val_loss = (val_loss_tensor / val_num_samples).item()
        

        if rank == 0:
            print(
                f"[Epoch {epoch+1}] train={train_loss:.6f} | "
                f"val={val_loss:.6f} )"
            )

        # ----------------------- TensorBoard Logging -----------------------
        if rank == 0 and writer is not None:
            writer.add_scalars(
                "Loss", {"train": train_loss, "val": val_loss}, epoch + 1
            )
            writer.add_scalar(
                "Hyperparam/LearningRate", optimizer.param_groups[0]["lr"], epoch + 1
            )

        # ----------------------- Model Saving & Early Stop -----------------------
        stop_flag = torch.zeros(1, device=device, dtype=torch.int)

        if rank == 0 and early_stopper is not None:
            early_stopper(val_loss, model.module, optimizer)
            if early_stopper.early_stop:
                print(f"Early stopping at epoch {epoch+1}")
                stop_flag[0] = 1

            if (epoch + 1) % 25 == 0:
                ckpt_path = os.path.join(exp_dir, f"mf_distilled_epoch{epoch+1}.pt")
                # torch.save(model.state_dict(), ckpt_path)
                torch.save(model.module.state_dict(), ckpt_path)
                print(f"Checkpoint saved: {ckpt_path}")

        dist.broadcast(stop_flag, src=0)
        if stop_flag.item() == 1:
            break

    if rank == 0 and writer is not None:
        writer.close()
        print("Training complete. TensorBoard logs saved to:", log_dir)

    dist.destroy_process_group()


if __name__ == "__main__":
    # ----------------------- Argument Parser -----------------------
    parser = argparse.ArgumentParser(
        description="Train with configurable hyperparameters"
    )

    # Dataset parameter
    parser.add_argument(
        "-bs", "--batch_size", type=int, default=1, help="Batch size for training"
    )

    parser.add_argument(
        "-z", "--z_dims", type=int, default=8, help="Latent dimensions size"
    )

    # Training parameter
    parser.add_argument(
        "-e", "--epochs", type=int, default=200, help="Number of training epochs"
    )
    parser.add_argument(
        "-lr", "--lr", type=float, default=1e-3, help="Learning rate"  # default to 1e-4
    )
    parser.add_argument(
        "-d", "--depth", type=int, default=4, help="Encoder and Decoder dept"
    )
    parser.add_argument(
        "-bd",
        "--base_dims",
        type=int,
        default=64,
        help="Encoder and Decoder base dimensions size",
    )
    parser.add_argument(
        "-l", "--load_param", action="store_true", help="Use pretrained weight"
    )
    parser.add_argument(
        "-c",
        "--clamp",
        type=float,
        nargs="?",
        const=1.0,
        default=None,
        help="Clamp gradient norm to this value (default=1.0 if used without value)",
    )

    # Early Stopping parameter
    parser.add_argument(
        "-p", "--patience", type=int, default=20, help="Early stopping patience"
    )
    parser.add_argument(
        "-md", "--min_delta", type=float, default=2e-5, help="Early stopping min delta"
    )
    parser.add_argument(
        "-wd",
        "--weight_decay",
        type=float,
        default=1e-5,
        help="Weight decay for optimizer",
    )

    parser.add_argument("--lr_patience", type=int, default=15)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--lr_factor", type=float, default=0.1)  # divide by 10

    args = parser.parse_args()

    main(args)
