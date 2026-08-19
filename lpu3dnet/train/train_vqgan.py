"""Stage 1: train the VQ-VAE on 64^3 binary sub-volumes.

    python -m lpu3dnet.train.train_vqgan [--epochs N] [--max-steps N] [--clean]

Checkpoints and loss histories are written every 5 epochs to
<CKPT_ROOT>/vqvae/vqgan_epoch_{epoch}.pth. The released checkpoint is epoch 25.
"""
import argparse
import os
import pickle
import time
from datetime import timedelta

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from lpu3dnet.frame import vqgan
from lpu3dnet.train import dataset_vqgan

CKPT_SUBDIR = "vqvae"


def save_to_pkl(obj, file_path):
    with open(file_path, 'wb') as f:
        pickle.dump(obj, f)


class TrainVQGAN:
    def __init__(self, cfg_dataset, cfg_vqgan, device):
        self.cfg_dataset = cfg_dataset
        self.cfg_vqgan = cfg_vqgan
        self.device = device
        self.load_model = cfg_vqgan.train.load_model
        self.pretrained_model_epoch = cfg_vqgan.train.pretrained_model_epoch
        self.PATH = os.path.join(cfg_dataset.checkpoints.PATH, CKPT_SUBDIR)

        self.vqgan = vqgan.VQGAN(cfg_vqgan).to(device=self.device)
        if self.load_model:
            self.vqgan.load_state_dict(
                torch.load(self.get_path(self.pretrained_model_epoch),
                           map_location=torch.device(self.device)))

        self.lr_vqgan = cfg_vqgan.train.lr_vqgan
        if self.load_model:
            self.lr_vqgan = cfg_vqgan.train.lr_vqgan / 1.5
        self.beta1 = cfg_vqgan.train.beta1
        self.beta2 = cfg_vqgan.train.beta2
        self.epochs = cfg_vqgan.train.epochs
        self.codebook_weight_increase_per_epoch = cfg_vqgan.train.codebook_weight_increase_per_epoch
        self.drop_last = cfg_vqgan.train.drop_last
        self.batch_size = cfg_vqgan.train.batch_size
        self.max_weight_q_loss = cfg_vqgan.train.max_weight_q_loss
        self.max_steps = None   # optional cap on total optimisation steps (smoke tests)

        self.opt_vq = self.configure_optimizers()
        self.training_losses = {}

    def get_path(self, epoch):
        return os.path.join(self.PATH, f"vqgan_epoch_{epoch}.pth")

    def configure_optimizers(self):
        return torch.optim.Adam(
            list(self.vqgan.encoder.parameters()) +
            list(self.vqgan.decoder.parameters()) +
            list(self.vqgan.codebook.parameters()) +
            list(self.vqgan.quant_conv.parameters()) +
            list(self.vqgan.post_quant_conv.parameters()),
            lr=self.lr_vqgan, eps=1e-08, betas=(self.beta1, self.beta2)
        )

    def prepare_training(self, removed_files=False):
        for key in ('q_loss', 'rec_loss', 'total_loss', 'total_loss_per_epoch',
                    'perplexity', 'time'):
            self.training_losses[key] = []

        os.makedirs(self.PATH, exist_ok=True)
        if removed_files:
            for filename in os.listdir(self.PATH):
                file_path = os.path.join(self.PATH, filename)
                if os.path.isfile(file_path):
                    os.remove(file_path)

    def train(self):
        print("Training VQ-VAE:")
        self.vqgan.save_checkpoint(self.get_path(-1))
        start_time = time.time()

        train_dataset = dataset_vqgan.Dataset_vqgan(self.cfg_dataset)
        train_data_loader = DataLoader(train_dataset, batch_size=self.batch_size,
                                       shuffle=True, drop_last=self.drop_last)

        steps_per_epoch = len(train_data_loader)
        # the codebook-loss weight warms up linearly per step, capped at max_weight_q_loss
        weight_increase_per_step = self.codebook_weight_increase_per_epoch / steps_per_epoch
        global_step = 0

        for epoch in range(self.epochs):
            if self.load_model:
                epoch += self.pretrained_model_epoch
            train_loss_per_epoch = 0

            with tqdm(train_data_loader, total=steps_per_epoch,
                      desc=f"Epoch {epoch + 1}/{self.epochs}") as pbar:
                for i, imgs in enumerate(pbar):
                    imgs = imgs.to(device=self.device)

                    decoded_images, codebook_info, q_loss = self.vqgan(imgs)
                    perplexity = codebook_info[0]
                    q_loss = q_loss or 0   # None when running as a plain autoencoder

                    rec_loss = F.mse_loss(imgs, decoded_images)
                    weight_q_loss = min(weight_increase_per_step * (epoch * steps_per_epoch + i),
                                        self.max_weight_q_loss)
                    q_loss = weight_q_loss * q_loss
                    vq_loss = q_loss + rec_loss

                    self.opt_vq.zero_grad()
                    vq_loss.backward()
                    self.opt_vq.step()

                    train_loss = vq_loss.clone()
                    pbar.set_description(f"Epoch {epoch} at Step: {i+1}/{steps_per_epoch}")
                    pbar.set_postfix(Loss=train_loss.item())
                    train_loss_per_epoch += train_loss.item()

                    self.training_losses['q_loss'].append(
                        q_loss.item() if isinstance(q_loss, torch.Tensor) else q_loss)
                    self.training_losses['rec_loss'].append(rec_loss.item())
                    self.training_losses['total_loss'].append(train_loss.item())
                    if not self.cfg_vqgan.architecture.codebook.autoencoder:
                        self.training_losses['perplexity'].append(perplexity.item())

                    global_step += 1
                    if self.max_steps is not None and global_step >= self.max_steps:
                        print(f"max_steps={self.max_steps} reached, stopping")
                        return

            if epoch % 5 == 0:
                duration = timedelta(seconds=time.time() - start_time)
                print(f'Training took {duration} so far')
                self.training_losses['total_loss_per_epoch'].append(train_loss_per_epoch / steps_per_epoch)
                self.training_losses['time'].append(duration)
                self.vqgan.save_checkpoint(self.get_path(epoch))
                save_to_pkl(self.training_losses,
                            os.path.join(self.PATH, f"training_losses_epoch_{epoch}.pkl"))


def main():
    from lpu3dnet.config import load_cfg
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=None, help="override vqgan.yaml train.epochs")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many steps (smoke test)")
    ap.add_argument("--clean", action="store_true", help="delete existing files in the checkpoint dir first")
    args = ap.parse_args()

    cfg_vqgan = load_cfg("vqgan")
    cfg_dataset = load_cfg("dataset")
    if args.epochs is not None:
        cfg_vqgan.train.epochs = args.epochs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = TrainVQGAN(device=device, cfg_vqgan=cfg_vqgan, cfg_dataset=cfg_dataset)
    trainer.max_steps = args.max_steps
    trainer.prepare_training(removed_files=args.clean)
    trainer.train()


if __name__ == "__main__":
    main()
