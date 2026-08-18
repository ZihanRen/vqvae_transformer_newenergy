"""Crop training patches from the segmented micro-CT scans.

Each scan is `<DATA_ROOT>/main_vol/main_{ct}.tif` (8-bit, 255 = pore). Patches of
side `--size` are cut on a regular grid of stride `--stride` and written as
`<out_dir>/ct_{ct}/{index}.tif`. With a 636-voxel scan both settings below give
20^3 = 8000 patches per scan:

    # 64^3 sub-volumes for VQ-VAE training
    python -m lpu3dnet.data.crop_patches --size 64 --stride 28 --out sub_vol
    # 128^3 windows (2x2x2 sub-volumes) for transformer training
    python -m lpu3dnet.data.crop_patches --size 128 --stride 25 --out sub_vol_large

`--out` is a key of dataset.yaml PATH (sub_vol / sub_vol_large) or an explicit directory.
"""
import argparse
import math
import os

import numpy as np
from tifffile import imread, imwrite

from lpu3dnet.config import load_cfg


def tif_to_np(f_name):
    """Read an 8-bit tif and return a boolean array (True = pore)."""
    img = imread(f_name)
    img = img.astype('float32') / 255
    return img > 0.5


def np_to_tif(img, f_name):
    """Write a boolean/0-1 array as an 8-bit tif (255 = pore)."""
    imwrite(f_name, (img * 255).astype('uint8'))


def patches_per_side(im_size, crop_s, stride):
    return math.floor(((im_size - 1) - crop_s) / stride)


def crop_scan(img, crop_s, stride, save_dir, limit=None):
    """Cut `img` into crop_s^3 patches on a stride grid; returns the number written."""
    os.makedirs(save_dir, exist_ok=True)
    n = patches_per_side(min(img.shape), crop_s, stride)
    idx = 0
    for i in range(n):
        for j in range(n):
            for k in range(n):
                sample = img[stride * i:stride * i + crop_s,
                             stride * j:stride * j + crop_s,
                             stride * k:stride * k + crop_s]
                np_to_tif(sample, os.path.join(save_dir, f'{idx}.tif'))
                idx += 1
                if limit is not None and idx >= limit:
                    return idx
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, required=True, help="patch side in voxels (64 or 128)")
    ap.add_argument("--stride", type=int, required=True, help="grid stride in voxels")
    ap.add_argument("--out", required=True, help="dataset.yaml PATH key (sub_vol, sub_vol_large) or a directory")
    ap.add_argument("--ct", type=int, nargs="+", default=list(range(6)), help="scan indices (default 0-5)")
    ap.add_argument("--limit", type=int, default=None, help="write at most N patches per scan (smoke test)")
    args = ap.parse_args()

    cfg = load_cfg("dataset")
    out_root = cfg.PATH[args.out] if args.out in cfg.PATH else args.out

    for ct in args.ct:
        img = tif_to_np(os.path.join(cfg.PATH.main_vol, f'main_{ct}.tif'))
        n = crop_scan(img, args.size, args.stride, os.path.join(out_root, f'ct_{ct}'), args.limit)
        print(f"CT {ct}: wrote {n} patches of {args.size}^3 (stride {args.stride}) "
              f"to {os.path.join(out_root, f'ct_{ct}')}")


if __name__ == "__main__":
    main()
