import inspect

import torch
from torch import nn
from torch.nn import functional as F

from lpu3dnet.modules import nanogpt


class Transformer(nn.Module):
    def __init__(self, cfg):
        super(Transformer, self).__init__()
        self.cfg = cfg
        self.cfg_architecture = cfg.architecture
        self.cfg_train = cfg.train

        self.model = nanogpt.GPT(
            self.cfg_architecture
        )


    def forward(self, idx, cond, inference=False):
        logits = self.model(idx,cond, inference=inference)
        return logits

    def loss_func_all(self, logits, target):
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            target.view(-1),
            ignore_index=-1
            )

    def loss_func_last(self, logits, target):

        logits_last_patch = logits[:, -self.cfg_architecture.features_num:, :]
        # Extract the last patch of tokens from target
        target_last_patch = target[:, -self.cfg_architecture.features_num:]

        loss = F.cross_entropy(
            logits_last_patch.reshape(-1, logits_last_patch.size(-1)),
            target_last_patch.reshape(-1),
            ignore_index=-1
        )

        return loss

    def configure_optimizers(self,device):
        weight_decay = self.cfg_train.weight_decay
        learning_rate = self.cfg_train.learning_rate 
        betas = self.cfg_train.betas
        device_type = device

        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.model.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def load_checkpoint(self, path):
        self.load_state_dict(torch.load(path))

    def save_checkpoint(self,path):
        torch.save(self.state_dict(), path)
    

if __name__ == "__main__":
    from lpu3dnet.config import load_cfg
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_cfg("transformer")
    model = Transformer(cfg).to(device)
    b, patch_num = 2, 8
    features_num = cfg.architecture.features_num
    idx = torch.randint(0, cfg.architecture.vocab_size, (b, patch_num * features_num)).to(device)
    cond = torch.rand(b, patch_num * features_num, cfg.architecture.cond_dim).to(device)
    logits = model(idx, cond)
    print("logits", tuple(logits.shape),
          "loss_all", float(model.loss_func_all(logits, idx)),
          "loss_last", float(model.loss_func_last(logits, idx)))
