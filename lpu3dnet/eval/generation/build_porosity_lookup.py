"""Build a sorted lookup table of (porosity, token set) from the VQ-VAE-encoded
training data -- the basis of the stitched arm.

    python -m lpu3dnet.eval.generation.build_porosity_lookup

Data sources (dataset.yaml PATH.image_tokens / PATH.image_tokens_cond, written by
lpu3dnet.data.tokenize) for the training scans (dataset.yaml ct_idx):
    tokens/ct_{ct}/tokens_*.pt   shape (8, 64)
    cond/ct_{ct}/cond_*.pt       shape (8, 4), column 0 = porosity
4 scans x 8000 windows x 8 sub-volumes = 256,000 entries.

Output: config.yaml `paths.porosity_lookup` with keys
    'porosities' -- numpy array of floats, sorted ascending
    'tokens'     -- list of torch tensors (shape 64 each), sorted by porosity
"""

import glob
import os
import pickle

import numpy as np
import torch

from lpu3dnet.config import load_cfg
from lpu3dnet.eval import exp_config as ec


def find_nearest_token(target_porosity, lookup, stochastic=True):
    """Find the token sequence whose porosity is closest to `target_porosity`.

    Args:
        target_porosity: The desired porosity value.
        lookup: Dict with 'porosities' (sorted numpy array) and 'tokens' (list of tensors).
        stochastic: If True, randomly sample from a narrow porosity window around
                    the target instead of returning the single closest match.

    Returns:
        A token tensor (shape 64) from the lookup table.
    """
    porosities = lookup['porosities']
    idx = np.searchsorted(porosities, target_porosity)
    idx = min(idx, len(porosities) - 1)

    if stochastic:
        window = 0.005
        low = np.searchsorted(porosities, target_porosity - window)
        high = np.searchsorted(porosities, target_porosity + window)
        if high - low < 1:
            low = max(0, idx - 5)
            high = min(len(porosities), idx + 5)
        chosen_idx = np.random.randint(low, max(low + 1, high))
    else:
        if idx > 0 and abs(porosities[idx - 1] - target_porosity) < abs(
            porosities[min(idx, len(porosities) - 1)] - target_porosity
        ):
            chosen_idx = idx - 1
        else:
            chosen_idx = idx

    return lookup['tokens'][chosen_idx]


def build_lookup():
    """Load all training tokens and conditioning data, sort by porosity, and save."""
    cfg_dataset = load_cfg("dataset")
    token_base = cfg_dataset.PATH.image_tokens
    cond_base = cfg_dataset.PATH.image_tokens_cond
    ct_indices = list(cfg_dataset.ct_idx)

    all_porosities = []
    all_tokens = []

    total_loaded = 0

    for ct_idx in ct_indices:
        token_dir = os.path.join(token_base, f"ct_{ct_idx}")
        cond_dir = os.path.join(cond_base, f"ct_{ct_idx}")

        num_files = len(glob.glob(os.path.join(token_dir, "tokens_*.pt")))
        for file_idx in range(num_files):
            token_path = os.path.join(token_dir, f"tokens_{file_idx}.pt")
            cond_path = os.path.join(cond_dir, f"cond_{file_idx}.pt")

            tokens = torch.load(token_path, map_location="cpu")  # (8, 64)
            cond = torch.load(cond_path, map_location="cpu")  # (8, 4)
            porosities = cond[:, 0]  # (8,)

            for patch_idx in range(tokens.shape[0]):
                all_porosities.append(porosities[patch_idx].item())
                all_tokens.append(tokens[patch_idx])  # shape (64,)

            total_loaded += 1
            if total_loaded % 1000 == 0:
                print(
                    f"  Loaded {total_loaded} files "
                    f"({len(all_porosities)} patches so far) ..."
                )

    print(f"Total patches collected: {len(all_porosities)}")

    # Sort by porosity
    sort_indices = np.argsort(all_porosities)
    sorted_porosities = np.array([all_porosities[i] for i in sort_indices])
    sorted_tokens = [all_tokens[i] for i in sort_indices]

    lookup = {
        "porosities": sorted_porosities,
        "tokens": sorted_tokens,
    }

    out_path = ec.porosity_lookup_path()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(out_path, "wb") as f:
        pickle.dump(lookup, f)

    print(f"Saved lookup table to {out_path}")
    print(f"  Porosity range: [{sorted_porosities[0]:.6f}, {sorted_porosities[-1]:.6f}]")
    print(f"  Total entries:  {len(sorted_porosities)}")


if __name__ == "__main__":
    build_lookup()
