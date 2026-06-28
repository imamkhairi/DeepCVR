import torch

class EarlyStopping:
    def __init__(self, patience=12, min_delta=1e-4, lr_patience=5, min_lr=1e-5, lr_factor=0.1, verbose=True, checkpoint_path=None):
        """
        Args:
            patience (int): Number of epochs with no improvement after which training will be stopped.
            min_delta (float): Minimum change in the monitored value to qualify as improvement.
            verbose (bool): Whether to print messages when early stopping is triggered.
            checkpoint_path (str): Path to save the best model.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.lr_patience = lr_patience
        self.min_lr = min_lr
        self.lr_factor = lr_factor
        self.verbose = verbose
        self.checkpoint_path = checkpoint_path

        self.best_loss = float('inf')
        self.no_improve = 0
        self.early_stop = False

    def __call__(self, val_loss, model, optimizer):
        current_lr = optimizer.param_groups[0]['lr']

        # ----------------------- Improvement Check -----------------------
        if val_loss < self.best_loss - self.min_delta: # (QUESTION)
            self.best_loss = val_loss
            self.no_improve = 0

            if self.checkpoint_path is not None: 
                torch.save(model.state_dict(), self.checkpoint_path)
            if self.verbose:
                print(f"[ES] improvement → saved checkpoint")
        else:
            self.no_improve += 1
            if self.verbose:
                print(f"[ES] no improvement ({self.no_improve})")

        # ----------------------- LR Reduction if plateu -----------------------
        if self.no_improve >= self.lr_patience and current_lr > self.min_lr:
            new_lr = max(current_lr * self.lr_factor, self.min_lr)
            for g in optimizer.param_groups:
                g['lr'] = new_lr

            if self.verbose:
                print(f"[ES] LR reduced: {current_lr:.3e} → {new_lr:.3e}")

            self.no_improve = 0  # reset after LR change
            return  # Do not check early stop this epoch

        # ---------- Early stop only when LR == min_lr AND no improvement long time ----------
        if current_lr <= self.min_lr and self.no_improve >= self.patience:
            self.early_stop = True
            if self.verbose:
                print("[ES] EARLY STOPPING TRIGGERED")