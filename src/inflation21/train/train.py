import logging
import glob
import os
import gc
import numpy as np
import matplotlib.pyplot as plt
from omegaconf import DictConfig
from hydra.utils import instantiate
from typing import Tuple, List
import torch
import torch.nn as nn
import torch.optim as optim


from inflation21.utils.data_loader import setup_loader_for_training
from inflation21.utils.separator import separator


class Training:
    """
    Class for training a network using the Inflation21cmSBI package.
    """

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.train_cfg = cfg.training
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.inference = instantiate(cfg.inference_net).to(self.device)
        self.summary_net = instantiate(cfg.summary_net).to(self.device)

        self.batch_size = self.train_cfg.batch_size
        self.n_dim = cfg.inference_net.n_dim
        self.fix_summary = (cfg.training.network == "inference") & ("ska" in cfg.data.type)

    def setup_optimizer_and_scheduler(self) -> None:
        """
        Sets up the optimizer and scheduler for training.
        """
        lr = self.train_cfg.lr
        scheduler_type = self.train_cfg.scheduler
        scheduler_params = self.train_cfg.scheduler_params
        model = self.train_cfg.network
        weight_decay = self.train_cfg.weight_decay
        if model == "inference":
            optimizer = torch.optim.AdamW(
                self.inference.parameters(), lr=lr, weight_decay=weight_decay
            )
        elif model == "summary":
            optimizer = torch.optim.AdamW(
                self.summary_net.parameters(), lr=lr, weight_decay=weight_decay
            )
        elif model == "joint":
            optimizer = torch.optim.AdamW(
                [*self.inference.parameters(), *self.summary_net.parameters()],
                lr=lr,
                weight_decay=weight_decay,
            )
        else:
            raise ValueError(f"Unsupported model type: {model}")
        if scheduler_type == "StepLR":
            scheduler = optim.lr_scheduler.StepLR(optimizer, **scheduler_params)
        elif scheduler_type == "ExponentialLR":
            scheduler = optim.lr_scheduler.ExponentialLR(optimizer, **scheduler_params)
        elif scheduler_type == "ReduceLROnPlateau":
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, **scheduler_params)
        elif scheduler_type == "CosineAnnealing":
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, **scheduler_params
            )
        else:
            raise ValueError(f"Unsupported scheduler type: {scheduler_type}")
        self.optimizer = optimizer
        self.scheduler = scheduler

    def _calc_loss(self, model: str, x, y, loss_fn):
        """
        Centralised loss dispatch.  Returns scalar loss tensor (no reduction or /acc).
        """
        if model == "inference":
            return self.inference.batch_loss(y, x)

        if model == "summary":
            logging.info(len(x) if isinstance(x, list) else 1)
            logging.info(x[0].shape if isinstance(x, list) else x.shape)
            pred = self.summary_net(x[0])
            return loss_fn(pred, y)

        if model == "joint":
            # in joint mode delta t should always be present
            delta_t = x[0]
            pred = self.summary_net(delta_t)
            # x is a list of tensors, where the first tensor is delta_t
            # the rest are tt and or ps tensors
            # concatenate them if they exist
            cond = pred
            for i in range(1, len(x)):
                cond = torch.cat((cond, x[i]), dim=1)
            return self.inference.batch_loss(y, cond)

        raise ValueError(f"Unsupported model type: {model}")

    def train_epoch(
        self,
        train_loader,
        model: str,
        loss_fn=nn.MSELoss(),
        data=("ska",),
        virtual_batch_size: int = 0,
    ):
        self.inference.train()
        self.summary_net.train()

        bs = train_loader.batch_size or 1
        vbs = virtual_batch_size or bs
        acc = max(1, vbs // bs)  # accumulation steps

        total_loss, n_batches = 0.0, 0

        for step, (x, y) in enumerate(train_loader, start=1):
            x = (
                [x_.to(self.device, non_blocking=True) for x_ in x]
                if isinstance(x, list)
                else x.to(self.device, non_blocking=True)
            )  # data
            y = y.to(self.device, non_blocking=True)  # targets

            loss = self._calc_loss(model, x, y, loss_fn) / acc
            loss.backward()

            total_loss += loss.item() * acc
            n_batches += 1

            if step % acc == 0 or step == len(train_loader):
                self.optimizer.step()
                self.optimizer.zero_grad()

        return total_loss / n_batches

    @torch.no_grad()
    def val_epoch(
        self,
        val_loader,
        model: str,
        loss_fn=nn.MSELoss(),
        data=("ska",),
    ):
        self.inference.eval()
        self.summary_net.eval()

        total_loss, n_batches = 0.0, 0

        for x, y in val_loader:
            x = (
                [x_.to(self.device, non_blocking=True) for x_ in x]
                if isinstance(x, list)
                else x.to(self.device, non_blocking=True)
            )
            y = y.to(self.device, non_blocking=True)

            loss = self._calc_loss(model, x, y, loss_fn)

            total_loss += loss.item()
            n_batches += 1

        return total_loss / n_batches

    def plot_loss(self, trn_loss: List, val_loss: List, model: str, lr: List) -> None:
        """
        Plots and saves the training and validation loss, as well as the learning rate on a secondary y-axis.

        Args:
            trn_loss (List): A list containing the training loss.
            val_loss (List): A list containing the validation loss.
            model (str): The type of model being trained ("summary", 'inference', or 'joint').
            lr (List): A list containing the learning rate.
        """
        fig, ax1 = plt.subplots()

        # Plot training and validation loss on the primary y-axis (left)
        ax1.plot(trn_loss, label="Training Loss", color="tab:blue")
        ax1.plot(val_loss, label="Validation Loss", color="tab:orange")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend(loc="upper left")

        # Create a secondary y-axis for the learning rate
        ax2 = ax1.twinx()
        ax2.plot(lr, label="Learning Rate", color="tab:green", linestyle="--")
        ax2.set_ylabel("Learning Rate")
        ax2.legend(loc="upper right")

        fig.tight_layout()
        plt.savefig(f"loss/loss_{model}.pdf")
        plt.close()
        np.save(f"loss/loss_{model}.npy", [trn_loss, val_loss, lr])

    def save_checkpoint(self, model: str, epoch: int) -> None:
        """
        Saves a comprehensive checkpoint including the model state(s),
        optimizer state, scheduler state, and epoch number.

        Args:
            model (str): The type of model to save ("summary", 'inference', or 'joint').
            epoch (int): The current epoch number.
        """
        # Create a dictionary to hold all checkpoint information.
        checkpoint = {"epoch": epoch}

        # Save model state(s)
        if model in ["inference", "joint"]:
            checkpoint["inference_state_dict"] = self.inference.state_dict()
        if model in ["summary", "joint"]:
            checkpoint["summary_state_dict"] = self.summary_net.state_dict()

        # Save optimizer and scheduler state dicts.
        # These should have been set up previously as self.optimizer and self.scheduler.
        checkpoint["optimizer_state_dict"] = self.optimizer.state_dict()
        checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        # Define the directory to save the checkpoint.
        save_checkpoint_dir = os.path.join("checkpoints", model)
        os.makedirs(save_checkpoint_dir, exist_ok=True)

        # Save the checkpoint file.
        checkpoint_file = os.path.join(save_checkpoint_dir, f"epoch_{epoch}.pth")
        torch.save(checkpoint, checkpoint_file)

    def load_checkpoint(self, checkpoint_path: str) -> int:
        """
        Loads a checkpoint and restores model, optimizer, and scheduler states.

        Args:
            checkpoint_path (str): The path to the checkpoint file.

        Returns:
            int: The epoch number from which to resume training.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        epoch = checkpoint["epoch"]

        # Load model state(s)
        if "inference_state_dict" in checkpoint:
            self.inference.load_state_dict(checkpoint["inference_state_dict"])
            logging.info(f"Loaded inference state dict from {checkpoint_path}")
        if "summary_state_dict" in checkpoint:
            self.summary_net.load_state_dict(checkpoint["summary_state_dict"])
            logging.info(f"Loaded summary state dict from {checkpoint_path}")
        # Restore optimizer and scheduler states
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        return epoch

    def main(self) -> int:
        """
        Trains the network.
        """

        model = self.train_cfg.network
        data = self.cfg.data.type

        os.makedirs("loss/", exist_ok=True)

        separator()
        logging.info(f"Training {model} network for {self.train_cfg.epochs} epochs.")
        separator()

        self.setup_optimizer_and_scheduler()

        ckpt = getattr(self.train_cfg, "resume_ckpt", None)

        if self.fix_summary:
            self.summary_net.transfer_overlapping_weights(ckpt)
            load_epoch = -1
        elif ckpt is not None:
            if getattr(self.train_cfg, "restart_optimizer", False):
                logging.info(f"Startin fresh run with networks from:{ckpt}")
                self.inference.transfer_overlapping_inputs(ckpt)
                self.summary_net.transfer_overlapping_weights(ckpt)
                load_epoch = -1
            else:
                load_epoch = self.load_checkpoint(ckpt)
        else:
            load_epoch = -1
        separator()
        logging.info("Data loading...")
        separator()
        train_loader, val_loader = setup_loader_for_training(
            self.cfg,
            device=self.device,
            fix_summary=self.fix_summary,
            summary_net=self.summary_net if self.fix_summary else None,
        )
        separator()

        try:
            loss_data = np.load(f"loss/loss_{model}.npy", allow_pickle=True)
            trn_loss, val_loss, lr = [data[:load_epoch].tolist() for data in loss_data]
        except:
            trn_loss = []
            val_loss = []
            lr = []
        logging.info(f"Starting training from epoch {load_epoch+1}.")
        separator()
        # ensure the interval is at least 1 to avoid division by zero
        interval = max(1, self.train_cfg.epochs // 100)
        for epoch in range(load_epoch + 1, self.train_cfg.epochs):
            # get current learning rate
            lr.append(self.optimizer.param_groups[0]["lr"])

            trn_loss.append(
                self.train_epoch(
                    train_loader,
                    model,
                    data=data,
                    virtual_batch_size=getattr(self.train_cfg, "virtual_batch_size", 0),
                )
            )

            val_loss.append(self.val_epoch(val_loader, model, data=data))

            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss[-1])
            else:
                self.scheduler.step()

            # save something every 1 percent
            if (epoch + 1) % interval == 0:
                logging.info(f"Epoch {epoch+1}/{self.train_cfg.epochs}")
                logging.info(f"avg trn loss per batch: {trn_loss[-1]:>8f}")
                logging.info(f"avg val loss per batch: {val_loss[-1]:>8f}")

                self.plot_loss(trn_loss, val_loss, model, lr)
                separator()
            if val_loss[-1] == np.min(val_loss):
                # remove old checkpoints
                if os.path.exists(os.path.join("checkpoints", model)):
                    for file in glob.glob(os.path.join("checkpoints", model, "*.pth")):
                        os.remove(file)
            self.save_checkpoint(model, epoch)

        logging.info("Training completed.")
        logging.info(f"Best model at epoch {np.argmin(val_loss)+1}")
        if self.fix_summary:
            logging.info("Copy state dict of summary network to inference network.")
            # load best inference model
            self.load_checkpoint(
                os.path.join("checkpoints", "inference", f"epoch_{int(np.argmin(val_loss))}.pth")
            )
            self.save_checkpoint("joint", int(np.argmin(val_loss)))
        separator()
        logging.info("Cleaning up memory...")
        separator()
        # clean up memory
        del train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()
        return np.argmin(val_loss) + 1
