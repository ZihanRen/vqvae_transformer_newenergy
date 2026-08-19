"""Stage 2: train the porosity-conditioned transformer on VQ-VAE token sets.

    python -m lpu3dnet.train.train_transformer [--epochs N] [--max-steps N] [--clean]

Each training sample is one 128^3 window = 2x2x2 token sets of 64 tokens (512
positions). A start-of-sequence token set is prepended, the sequence is shifted by
one token set, and the loss is 0.95 * CE(all positions) + 0.05 * CE(last token set).
Checkpoints are written every 5 epochs to
<CKPT_ROOT>/transformer/transformer_epoch_{epoch}.pth. The released checkpoint is epoch 50.
"""
import argparse
import os
import pickle
import time
from datetime import timedelta

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from lpu3dnet.frame import transformer
from lpu3dnet.train import dataset_transformer_cond

CKPT_SUBDIR = "transformer"


def save_to_pkl(obj, file_path):
    with open(file_path, 'wb') as f:
        pickle.dump(obj, f)


class TrainTransformer:
    def __init__(self, cfg_transformer, cfg_dataset, device):
        self.cfg_transformer = cfg_transformer
        self.cfg_dataset = cfg_dataset
        self.transformer_path = os.path.join(self.cfg_dataset.checkpoints.PATH, CKPT_SUBDIR)
        self.device = device
        self.max_steps = None   # optional cap on total optimisation steps (smoke tests)

        self.transformer = transformer.Transformer(self.cfg_transformer).to(device=self.device)
        self.opt = self.transformer.configure_optimizers(device=self.device)

        self.training_losses = {
            'total_loss': [],
            'loss_last': [],
            'loss_all': [],
            'total_loss_per_epoch': [],
            'time': []
        }

    def prepare_training(self, clear_all=False):
        print("Transformer checkpoints will be saved in:", self.transformer_path)
        os.makedirs(self.transformer_path, exist_ok=True)
        if clear_all:
            for filename in os.listdir(self.transformer_path):
                file_path = os.path.join(self.transformer_path, filename)
                if os.path.isfile(file_path):
                    os.remove(file_path)

    def train(self):
        sos_token = self.cfg_transformer.train.sos_token
        features_num = self.cfg_transformer.architecture.features_num
        epochs = self.cfg_transformer.train.epochs

        print("Training transformer:")
        start_time = time.time()
        # token sets + conditioning produced by lpu3dnet.data.tokenize
        train_dataset = dataset_transformer_cond.Dataset_transformer(self.cfg_dataset, device=self.device)
        train_data_loader = DataLoader(train_dataset,
                                       batch_size=self.cfg_transformer.train.batch_size,
                                       shuffle=True, drop_last=False)
        steps_per_epoch = len(train_data_loader)
        global_step = 0

        for epoch in range(epochs):
            train_loss_per_epoch = 0
            with tqdm(train_data_loader, total=steps_per_epoch,
                      desc=f"Epoch {epoch + 1}/{epochs}") as pbar:
                for i, (img_tokens, cond) in enumerate(pbar):
                    # conditioning is porosity only (first feature)
                    cond = cond[:, :, 0].unsqueeze(2)

                    sos_tokens = torch.ones(img_tokens.shape[0], features_num) * sos_token
                    sos_tokens = sos_tokens.long().to(self.device)
                    input_tokens = torch.cat((sos_tokens, img_tokens), dim=1)
                    input_tokens = input_tokens[:, :-features_num]   # shift by one token set
                    target = img_tokens.clone()

                    logits = self.transformer(idx=input_tokens, cond=cond)
                    loss_last = self.transformer.loss_func_last(logits, target)
                    loss_all = self.transformer.loss_func_all(logits, target)
                    loss = loss_last * 0.05 + loss_all * 0.95
                    self.opt.zero_grad()
                    loss.backward()
                    self.opt.step()

                    pbar.set_description(f"Epoch {epoch} at Step: {i+1}/{steps_per_epoch}")
                    pbar.set_postfix(Loss=loss.item())
                    train_loss_per_epoch += loss.item()
                    self.training_losses['total_loss'].append(loss.item())
                    self.training_losses['loss_last'].append(loss_last.item())
                    self.training_losses['loss_all'].append(loss_all.item())

                    global_step += 1
                    if self.max_steps is not None and global_step >= self.max_steps:
                        print(f"max_steps={self.max_steps} reached, stopping")
                        return

            self.training_losses['total_loss_per_epoch'].append(train_loss_per_epoch / steps_per_epoch)

            if epoch % 5 == 0:
                duration = timedelta(seconds=time.time() - start_time)
                print(f'Training took {duration} so far')
                self.training_losses['time'].append(duration)
                torch.save(self.transformer.state_dict(),
                           os.path.join(self.transformer_path, f"transformer_epoch_{epoch}.pth"))
                save_to_pkl(self.training_losses,
                            os.path.join(self.transformer_path, f"transformer_losses_epoch_{epoch}.pkl"))


def main():
    from lpu3dnet.config import load_cfg
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=None, help="override transformer.yaml train.epochs")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many steps (smoke test)")
    ap.add_argument("--clean", action="store_true", help="delete existing files in the checkpoint dir first")
    args = ap.parse_args()

    cfg_transformer = load_cfg("transformer")
    cfg_dataset = load_cfg("dataset")
    if args.epochs is not None:
        cfg_transformer.train.epochs = args.epochs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainer = TrainTransformer(cfg_transformer, cfg_dataset, device)
    trainer.max_steps = args.max_steps
    trainer.prepare_training(clear_all=args.clean)
    trainer.train()


if __name__ == "__main__":
    main()
