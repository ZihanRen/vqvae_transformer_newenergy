"""
Tile the raw GT CT volumes into non-overlapping 64^3 cubes and record each
cube's true porosity by voxel counting.

This is the stratification frame for the Carman-Kozeny calibration:
simulate_gt_cubes.py draws its stratified sample from it, and fit_ck.py never
re-measures phi. All 6 CTs are tiled even though only
ck.calibration_cts are simulated in stage 1, so a later held-out check on
CTs 0-1 needs no rebuild.

Each main_{ct}.tif is (636, 656, 636), so the tiling is 9 x 10 x 9 = 810
cubes per CT -- the full 656 axis is used, unlike the training crops which
hardcode 636 and drop 20 slices.

Output: {ck_calibration}/phi_frame.pkl
    {'cube': 64, 'tif_shape': {ct: shape}, 'grid': {ct: (ni, nj, nk)},
     'ct', 'i', 'j', 'k', 'phi': parallel numpy arrays over all cubes}

Usage (~1 min):
    python -m lpu3dnet.eval.ck.build_phi_frame [--force]
"""

import argparse
import os
import pickle

import numpy as np
from tifffile import imread

from lpu3dnet.eval import exp_config as ec

CUBE = 64
ALL_CTS = ec.ct_indices()


def phi_frame_path():
    return os.path.join(ec.ck_calibration_dir(), 'phi_frame.pkl')


def tif_to_np(f_name):
    # Binarization convention of the whole pipeline: pore == True.
    img = imread(f_name)
    img = img.astype('float32') / 255
    return img > 0.5


def build():
    raw_dir = ec.ck()['raw_tif_dir']
    frame = {'cube': CUBE, 'tif_shape': {}, 'grid': {},
             'ct': [], 'i': [], 'j': [], 'k': [], 'phi': []}

    for ct in ALL_CTS:
        path = os.path.join(raw_dir, f'main_{ct}.tif')
        img = tif_to_np(path)
        ni, nj, nk = (s // CUBE for s in img.shape)
        frame['tif_shape'][ct] = img.shape
        frame['grid'][ct] = (ni, nj, nk)

        phis = []
        for i in range(ni):
            for j in range(nj):
                for k in range(nk):
                    cube = img[i * CUBE:(i + 1) * CUBE,
                               j * CUBE:(j + 1) * CUBE,
                               k * CUBE:(k + 1) * CUBE]
                    frame['ct'].append(ct)
                    frame['i'].append(i)
                    frame['j'].append(j)
                    frame['k'].append(k)
                    phis.append(cube.mean())
        frame['phi'].extend(phis)
        phis = np.asarray(phis)
        print(f'CT {ct}: shape {img.shape} -> {ni}x{nj}x{nk} = {ni*nj*nk} '
              f'cubes, phi mean {phis.mean():.4f} '
              f'[{phis.min():.4f}, {phis.max():.4f}]')
        # void==True means mean(cube) IS porosity; a flipped convention would
        # put the mean near 1 - 0.15.
        assert phis.mean() < 0.5, (
            f'CT {ct}: mean phi {phis.mean():.3f} >= 0.5 -- binarization '
            f'convention looks inverted, refusing to write a bad frame')

    for key in ('ct', 'i', 'j', 'k', 'phi'):
        frame[key] = np.asarray(frame[key])

    os.makedirs(os.path.dirname(phi_frame_path()), exist_ok=True)
    with open(phi_frame_path(), 'wb') as f:
        pickle.dump(frame, f)
    print(f'wrote {len(frame["phi"])} cubes -> {phi_frame_path()}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true',
                        help='rebuild even if phi_frame.pkl exists')
    args = parser.parse_args()

    if os.path.exists(phi_frame_path()) and not args.force:
        print(f'phi_frame.pkl already exists at {phi_frame_path()}')
        print('Use --force to rebuild.  Exiting.')
        sys.exit(0)
    build()
