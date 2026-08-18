"""Crop the ground-truth target volumes from the raw micro-CT scans.

    python -m lpu3dnet.eval.generation.build_gt_samples [--ct ...] [--vol-dim ...] [--force]

For every (CT, vol_dim) in config.yaml the script cuts `sampling[vol_dim].samples`
random cubes of side 64*vol_dim from `<DATA_ROOT>/main_vol/main_{ct}.tif` and
writes them to `paths.gt_data/sample_{ct}/img_gen_vol_{vol_dim}.pkl` as
    {sample_idx: {'original': bool volume}}
The crop origins are drawn from numpy's default_rng seeded with
[seed_base, ct, vol_dim], so the target set is reproducible. Every generated arm
conditions on (or is compared with) these volumes; run this before generate.py.
"""

import argparse
import os
import pickle

import numpy as np
from tifffile import imread

from lpu3dnet.config import load_cfg
from lpu3dnet.eval import exp_config as ec

CUBE = 64


def tif_to_np(f_name):
    img = imread(f_name)
    img = img.astype('float32') / 255
    return img > 0.5


def sample_subvolumes(img, vol_dim, num_samples, rng):
    side = CUBE * vol_dim
    if any(side > d for d in img.shape):
        raise ValueError(f"target side {side} exceeds scan shape {img.shape}")
    out = []
    for _ in range(num_samples):
        i = rng.integers(0, img.shape[0] - side + 1)
        j = rng.integers(0, img.shape[1] - side + 1)
        k = rng.integers(0, img.shape[2] - side + 1)
        out.append(img[i:i + side, j:j + side, k:k + side].astype(bool))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ct', nargs='+', type=int, default=ec.ct_indices())
    ap.add_argument('--vol-dim', nargs='+', type=int, default=ec.vol_dims())
    ap.add_argument('--force', action='store_true', help='overwrite existing pickles')
    args = ap.parse_args()

    cfg_dataset = load_cfg("dataset")
    ec.ensure_scaffold()
    seed_base = ec.seed_base()

    for ct in args.ct:
        img = None
        for vol_dim in args.vol_dim:
            out_path = ec.img_path('GT', ct, vol_dim)
            if os.path.exists(out_path) and not args.force:
                print(f"SKIP -- {out_path} exists (use --force)")
                continue
            if img is None:
                tif = os.path.join(cfg_dataset.PATH.main_vol, f'main_{ct}.tif')
                print(f"Loading {tif}")
                img = tif_to_np(tif)
            sample_indices, _ = ec.sampling(vol_dim)
            rng = np.random.default_rng([seed_base, ct, vol_dim])
            volumes = sample_subvolumes(img, vol_dim, len(sample_indices), rng)
            results = {s: {'original': v} for s, v in zip(sample_indices, volumes)}
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, 'wb') as f:
                pickle.dump(results, f)
            phis = ", ".join(f"{v.mean():.3f}" for v in volumes)
            print(f"CT {ct} vol_dim {vol_dim}: {len(volumes)} targets of {CUBE*vol_dim}^3, "
                  f"porosity [{phis}] -> {out_path}")


if __name__ == "__main__":
    main()
