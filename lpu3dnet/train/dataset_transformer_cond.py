import glob
import os

import torch
from torch.utils.data import Dataset, DataLoader

def extract_index(filename):
    # Extracts the numeric index from a filename
    return int(filename.split('_')[-1].split('.')[0])


class Dataset_transformer(Dataset):
  
  def __init__(
      self,
      cfg,
      device
      ):
    # token sets and conditioning of the 128^3 windows of the scans in cfg.ct_idx
    self.device = device
    if cfg.target == 'validation':
        self.ct_idx = cfg.ct_idx_val
    elif cfg.target == 'train':
        self.ct_idx = cfg.ct_idx
    else:
        raise ValueError('Invalid target value in config file. Must be either "train" or "validation"')
    
    self.img_tokens_path = cfg.PATH.image_tokens
    self.img_cond_path = cfg.PATH.image_tokens_cond

    # Collecting paths for tokens and conditions
    self.token_files = []
    self.cond_files = []
    self.cfg = cfg

    
    for idx in self.ct_idx:
        token_files_ct = glob.glob(os.path.join(self.img_tokens_path, f'ct_{idx}', 'tokens_*.pt'))
        cond_files_ct = glob.glob(os.path.join(self.img_cond_path, f'ct_{idx}', 'cond_*.pt'))
        self.token_files.extend(sorted(token_files_ct, key=extract_index))
        self.cond_files.extend(sorted(cond_files_ct, key=extract_index))
    assert len(self.token_files) == len(self.cond_files) 

  def __len__(self):
    return len(self.token_files)

  def reshape(self, token,cond):
     features_num = token.size(-1)
     patch_num = cond.size(0)
     token_flatten = token.view(1,-1)
     cond_patch_list = [cond[i].unsqueeze(0).expand(features_num, -1) for i in range(patch_num)]
     cond_flatten = torch.cat(cond_patch_list, dim=0)
     return token_flatten, cond_flatten
     

  def __getitem__(self, index):
    token_path = self.token_files[index]
    cond_path = self.cond_files[index]
    
    token = torch.load(token_path).to(self.device)
    cond = torch.load(cond_path).to(self.device)
    token_flat, cond_flat = self.reshape(token,cond)
    
    return token_flat[0], cond_flat.float()

  def print_file_counts(self):

    for ct_index in self.ct_idx:
        token_count = len(os.listdir(os.path.join(self.img_tokens_path, f'ct_{ct_index}')))
        cond_count = len(os.listdir(os.path.join(self.img_cond_path, f'ct_{ct_index}')))
        print(f'CT Index: {ct_index}, Tokens: {token_count}, Conditions: {cond_count}')    

  def print_parameters(self):
      print("training CT index is {}".format(self.ct_idx))
      print("training image tokens root path is {}".format(self.img_tokens_path))
      print("training image conditions root path is {}".format(self.img_cond_path))
      print("Total number of training data samples is {}".format(len(self)))


if __name__ == "__main__":
  from lpu3dnet.config import load_cfg
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  data = Dataset_transformer(load_cfg("dataset"), device)
  data.print_parameters()
  data.print_file_counts()
  loader = DataLoader(data, batch_size=16, shuffle=True)
  for i, (tokens, cond) in enumerate(loader):
    cond = cond[:, :, 0].unsqueeze(2)   # porosity only
    print(f'Batch {i}: tokens {tuple(tokens.size())} {tokens.dtype}, cond {tuple(cond.size())} {cond.dtype}')
    if i == 1:
      break
