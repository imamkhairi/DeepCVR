import os
import torch
import argparse
import datetime
import torch.distributed as dist
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from DeepCVR.CellVAE.paths import CHECKPOINT_DIR
from DeepCVR.CellVAE.trainer.mf_utils import prepare_mf_batch
from DeepCVR.CellVAE.trainer.callbacks import EarlyStopping
from DeepCVR.CellVAE.trainer.losses import VAELoss, kl_beta
from DeepCVR.CellVAE.utils.visualization import save_volume_slices
from DeepCVR.CellVAE.utils.utility import unpad, set_seed
from DeepCVR.CellVAE.dataset.dataset import CellVAEDataset
from DeepCVR.CellVAE.model.cell_vae import CellVAE
from DeepCVR.CellVAE.model.dual_latent_cell_vae import DualLatentCellVAE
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
    if args.model == "dual":
        ckpt_dir_mf = os.path.join(
            CHECKPOINT_DIR, "mf_depth4_basedims64_bs1", "mf_best.pt"
        )
        ckpt_dir_cell3d = os.path.join(
            CHECKPOINT_DIR, "cell3d_depth4_basedims64_bs1", "cell3d_best.pt"
        )
        model = DualLatentCellVAE(
            depth=args.depth,
            base_dims=args.base_dims,
            mf_ckpt_path=ckpt_dir_mf,
            cell3d_ckpt_path=ckpt_dir_cell3d,
        )
    else:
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

    # ----------------------- Checkpoint name  -----------------------
    load_name = f"{args.model}_depth{args.depth}_basedims{args.base_dims}_bs2"
    base_name = (
        f"{args.model}_depth{args.depth}_basedims{args.base_dims}_bs{args.batch_size}_zdims{args.z_dims}"
    )
    exp_dir = os.path.join(CHECKPOINT_DIR, base_name)
    load_dir = os.path.join(CHECKPOINT_DIR, load_name)
    if rank == 0:
        os.makedirs(exp_dir, exist_ok=True)

    """
    freeze_hint = f"{args.freeze_mode}_{'-'.join(args.freeze_modules) if args.freeze_mode != 'none' else 'nofreeze'}"# 

    suffix
    if args.freeze_mode == "none":
        match (args.load_param, args.mf_skips):
            case (False, False): suffix = "base"
            case (True,  True):  suffix = "loaded"
            case _:              suffix = "all"
    else:
        suffix = ""
    """

    best_ckpt_filename = os.path.join(load_dir, f"{args.model}_best.pt")
    best_ckpt_filename_save = os.path.join(exp_dir, f"{args.model}_best.pt")
    initial_training = not args.load_param
    # load_ckpt_filename = os.path.join(exp_dir, f"cellvae_best_none_nofreeze_base.pt") if not initial_training else None

    # ----------------------- Load Pretrained weights -----------------------
    if args.load_param:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, best_ckpt_filename)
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
        # log_dir = os.path.join(tb_logs_dir, f"clmp{args.clamp}_lr{args.lr}_{freeze_hint}_{suffix}_{timestamp}")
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

    # ----------------------- Freeze Components -------------------
    if args.freeze_mode != "none":
        if rank == 0:
            print(f"Freezing modules: {args.freeze_modules}")
        for m in args.freeze_modules:
            module = getattr(model.module, m, None)
            if module is not None:
                set_trainable(module, False)
                if rank == 0 and writer is not None:
                    print(f"Froze module: {m}")
                    writer.add_text("Freeze_State", f"Initial: Froze {m}")
            else:
                if rank == 0:
                    print(f"Warning: model has no module named {m}")
        if rank == 0:
            if args.freeze_mode == "early":
                print(
                    f"Modules will remain frozen for the first {args.freeze_early_epochs_num} epochs."
                )
            elif args.freeze_mode == "always":
                print("Modules will stay frozen for the entire training process.")
    else:
        if rank == 0:
            print("No freezing will be applied")

    recon_3d = args.model == "dual" or args.model == "cell3d"

    if recon_3d:
        imaging_model = ImagingModel(device)
    else:
        imaging_model = None

    # ----------------------- Training Loop -----------------------
    for epoch in range(num_epochs):

        # (UPDATE): this part not being used
        """
        # --- Unfreeze after alignment stage ---
        if args.freeze_mode == "early" and epoch == args.freeze_early_epochs_num:
            for m in args.freeze_modules:
                module = getattr(model, m, None)
                if module is not None:
                    set_trainable(module, True)
                    print(f"Unfroze module: {m}")
                    writer.add_text("Freeze_State", f"Epoch {epoch+1}: Unfroze {m}")
            # Optionally reduce LR slightly for stability
            for g in optimizer.param_groups:
                g['lr'] = g['lr'] * 0.5
            print(f"Unfroze modules: {args.freeze_modules} — joint fine-tuning started.")
        """

        train_sampler.set_epoch(epoch)

        model.train()
        total_loss = 0.0
        # train_loss_3d_sum = 0.0
        # train_loss_mf_sum = 0.0
        beta = kl_beta(epoch)

        if rank == 0:
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        else:
            pbar = train_loader

        for batch in pbar:
            x, fnames, angles, hflips, vflips = batch
            mf_batch = prepare_mf_batch(fnames, angles, hflips, vflips, device)

            if args.model == "mf":
                x = mf_batch
            else:
                x = x.to(device)

            if args.model == "dual":
                output = model(x, mf_batch)
            else:
                output = model(x)

            loss, recon_loss, kl_loss, _ = VAELoss(
                output,
                x,
                mf_batch,
                epoch + 1,
                recon_3d,
                imaging_model = None,
                beta=beta,
                lambda_3d=1.0,
                lambda_mf=1.0,
            )

            optimizer.zero_grad()
            loss.backward()

            if args.clamp:
                total_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )  # Try 1.0, 5.0, or 10.0 — depends on scale
                if rank == 0 and writer is not None:
                    writer.add_scalar("GradNorm/Total", total_norm, epoch + 1)

            optimizer.step()

            bs = x.size(0)
            total_loss += loss.item() * bs

            # train_loss_3d_sum += loss_3d.item() * bs
            # if loss_mf is not None:
            #     train_loss_mf_sum += loss_mf.item() * bs

            if rank == 0:
                postfix = {
                    "loss": loss.item(),
                    "recon": recon_loss.item(),
                }
                if kl_loss is not None:  # BaseVAE
                    postfix["kl"] = kl_loss.item()
                    postfix["beta"] = beta
                pbar.set_postfix(postfix)

        # Average train loss across all ranks
        total_loss_tensor = torch.tensor(total_loss, device=device)
        num_samples_tensor = torch.tensor(len(train_loader.dataset), device=device)

        dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(num_samples_tensor, op=dist.ReduceOp.SUM)

        # train_3d_tensor = torch.tensor(train_loss_3d_sum, device=device)
        # train_mf_tensor = torch.tensor(train_loss_mf_sum, device=device)

        # dist.all_reduce(train_3d_tensor, op=dist.ReduceOp.SUM)
        # dist.all_reduce(train_mf_tensor, op=dist.ReduceOp.SUM)

        train_loss = (total_loss_tensor / num_samples_tensor).item()
        # train_loss_3d = (train_3d_tensor / num_samples_tensor).item()
        # train_loss_mf = (train_mf_tensor / num_samples_tensor).item() if train_mf_tensor.item() > 0 else None

        # ----------------------- Validation -----------------------
        model.eval()
        val_loss_sum = 0.0
        val_recon_loss_sum = 0.0
        val_kl_loss_sum = 0.0
        # val_loss_3d_sum = 0.0
        # val_loss_mf_sum = 0.0

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                x, fnames, angles, hflips, vflips = batch
                mf_batch = prepare_mf_batch(fnames, angles, hflips, vflips, device)

                if args.model == "mf":
                    x = mf_batch
                else:
                    x = x.to(device)

                if args.model == "dual":
                    output = model(x, mf_batch)
                else:
                    output = model(x)

                loss, recon_loss, kl_loss, mf_from_3d = VAELoss(
                    output,
                    x,
                    mf_batch,
                    epoch + 1,
                    recon_3d,
                    imaging_model=None,
                    beta=beta,
                    lambda_3d=1.0,
                    lambda_mf=1.0,
                )

                bs = x.size(0)
                val_loss_sum += loss.item() * bs
                val_recon_loss_sum += recon_loss.item() * bs
                # val_loss_3d_sum   += loss_3d.item() * bs
                # if loss_mf is not None:
                #     val_loss_mf_sum += loss_mf.item() * bs

                if kl_loss is not None:
                    val_kl_loss_sum += kl_loss.item() * bs

                # Image Logging
                if rank == 0 and (epoch + 1) % 10 == 0:
                    recon = output["recon"]
                    recon = unpad(recon)
                    mf_from_3d = imaging_model(recon)
                    mf_from_3d = mf_from_3d.unsqueeze(1)  # add channel dim
                    save_volume_slices(mf_batch, exp_dir, fnames, "gt", epoch + 1, gt_epoch_limit=10)
                    # save_volume_slices(output["recon"], exp_dir, fnames, "recon", epoch+1)
                    save_volume_slices(mf_from_3d, exp_dir, fnames, "recon", epoch + 1, gt_epoch_limit=10)
                    # (UPDATE): adjust logging image to mf only

        # val_loss = val_loss_sum / len(cellvae_dataset.val_loader)

        # Gather val sums across ranks
        val_loss_tensor = torch.tensor(val_loss_sum, device=device)
        val_recon_tensor = torch.tensor(val_recon_loss_sum, device=device)
        val_kl_tensor = torch.tensor(val_kl_loss_sum, device=device)
        val_num_samples = torch.tensor(len(val_loader.dataset), device=device)
        # val_3d_tensor = torch.tensor(val_loss_3d_sum, device=device)
        # if loss_mf is not None:
        #     val_mf_tensor = torch.tensor(val_loss_mf_sum, device=device)

        dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_recon_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_kl_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_num_samples, op=dist.ReduceOp.SUM)
        # dist.all_reduce(val_3d_tensor, op=dist.ReduceOp.SUM)
        # if loss_mf is not None:
        #     dist.all_reduce(val_mf_tensor, op=dist.ReduceOp.SUM)

        val_loss = (val_loss_tensor / val_num_samples).item()
        val_recon_loss = (val_recon_tensor / val_num_samples).item()
        # val_loss_3d = (val_3d_tensor / val_num_samples).item()
        # val_loss_mf = (val_mf_tensor / val_num_samples).item() if loss_mf is not None else None
        val_kl_loss = (
            (val_kl_tensor / val_num_samples).item()
            if val_kl_tensor.item() > 0
            else 0.0
        )

        if rank == 0:
            if val_kl_loss == 0.0:
                print(
                    f"[Epoch {epoch+1}] train={train_loss:.7f} | "
                    f"val={val_loss:.7f} (recon={val_recon_loss:.7f})"
                )
            else:
                print(
                    f"[Epoch {epoch+1}] train={train_loss:.7f} | "
                    f"val={val_loss:.7f} "
                    f"(recon={val_recon_loss:.7f}, kl={val_kl_loss:.7f}, β={beta:.1e})"
                )

        # ----------------------- TensorBoard Logging -----------------------
        if rank == 0 and writer is not None:
            writer.add_scalars(
                "Loss", {"train": train_loss, "val": val_loss}, epoch + 1
            )
            writer.add_scalar("ValLoss/ReconLoss", val_recon_loss, epoch + 1)

            if val_kl_loss > 0:
                writer.add_scalar("ValLoss/KLdivergence", val_kl_loss, epoch + 1)
                writer.add_scalar("Hyperparam/KL_Beta", beta, epoch + 1)

            writer.add_scalar(
                "Hyperparam/LearningRate", optimizer.param_groups[0]["lr"], epoch + 1
            )

            # New: log averaged 3D and MF component losses
            # writer.add_scalar("Train/Loss_3D_raw", train_loss_3d, epoch + 1)
            # if train_loss_mf is not None:
            #     writer.add_scalar("Train/Loss_MF_raw", train_loss_mf, epoch + 1)

            # writer.add_scalar("Val/Loss_3D_raw", val_loss_3d, epoch + 1)
            # if val_loss_mf is not None:
            #     writer.add_scalar("Val/Loss_MF_raw", val_loss_mf, epoch + 1)

        # ----------------------- Model Saving & Early Stop -----------------------
        stop_flag = torch.zeros(1, device=device, dtype=torch.int)

        if rank == 0 and early_stopper is not None:
            early_stopper(val_loss, model.module, optimizer)
            if early_stopper.early_stop:
                print(f"Early stopping at epoch {epoch+1}")
                stop_flag[0] = 1

            if (epoch + 1) % 25 == 0:
                ckpt_path = os.path.join(exp_dir, f"{args.model}_epoch{epoch+1}.pt")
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

    # Model setting
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        required=True,
        choices=["mf", "cell3d", "dual"],
        help="Select which model to train",
    )

    parser.add_argument(
        "-z", "--z_dims", type=int, default=8, help="Latent dimensions size"
    )

    # Dataset parameter
    parser.add_argument(
        "-bs", "--batch_size", type=int, default=1, help="Batch size for training"
    )

    # Training parameter
    parser.add_argument(
        "-e", "--epochs", type=int, default=200, help="Number of training epochs"
    )
    parser.add_argument(
        "-lr", "--lr", type=float, default=1e-4, help="Learning rate"  # default to 1e-4
    )
    parser.add_argument(
        "-d", "--depth", type=int, default=4, help="Encoder and Decoder depth"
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
        "-md", "--min_delta", type=float, default=2e-7, help="Early stopping min delta"
        # 5e-6 -> consider for without imaging model
    )
    parser.add_argument(
        "-wd",
        "--weight_decay",
        type=float,
        default=1e-5,
        help="Weight decay for optimizer",
    )

    parser.add_argument("--lr_patience", type=int, default=10)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--lr_factor", type=float, default=0.1)  # divide by 10

    # Weight freezing setup
    parser.add_argument(
        "-fm",
        "--freeze_mode",
        type=str,
        default="none",
        choices=["none", "early", "always"],
        help="Freezing strategy: 'none' (no freezing), 'early' (freeze for a few epochs), or 'always' (frozen for entire training).",
    )
    parser.add_argument(
        "-fn",
        "--freeze_early_epochs_num",
        type=int,
        default=15,
        help="Number of epochs to keep modules frozen when using 'early' mode.",
    )
    parser.add_argument(
        "-fl",
        "--freeze_modules",
        nargs="+",
        default=["encoder_3d"],
        choices=["encoder_3d", "decoder"],
        help="List of modules to freeze (e.g., --freeze_modules encoder_3d decoder).",
    )
    args = parser.parse_args()

    main(args)
