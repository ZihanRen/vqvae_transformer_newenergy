"""Configuration loading.

Three YAML files live next to this module:

    dataset.yaml      data / checkpoint locations (via DATA_ROOT and CKPT_ROOT env vars)
    vqgan.yaml        VQ-VAE architecture and training hyper-parameters
    transformer.yaml  transformer architecture and training hyper-parameters

`load_cfg(name)` returns an OmegaConf DictConfig; environment variables referenced
as ${oc.env:VAR} are resolved lazily on attribute access.
"""
import os

from omegaconf import OmegaConf

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_cfg(name):
    """Load `<name>.yaml` from this directory (name in {dataset, vqgan, transformer})."""
    path = os.path.join(_HERE, f"{name}.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no config named '{name}' in {_HERE}")
    return OmegaConf.load(path)
