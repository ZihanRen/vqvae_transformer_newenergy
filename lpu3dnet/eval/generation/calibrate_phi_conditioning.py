"""
Calibration: how faithfully does the transformer track its porosity
conditioning, and where does the generated medium stop percolating?

Conditions whole volumes at a constant target phi across a grid and measures
what actually comes out:

    realized per-patch phi   does the model hit the value it was asked for?
    spanning cluster         does a connected path survive across the volume?
    largest-component share  how much of the pore space is on that path?

This is THE conditioning-fidelity measurement. The generated volumes cannot
provide it: the conditioning search forces |phi_gen - phi_req| <= tol, so
agreement measured on them is guaranteed by construction. Run this with the
search off (the default) and quote it for any claim about how well the model
tracks its porosity condition, and to compare checkpoints.

Cheap by design: vol_dim=3 (192^3, 27 patches per realization) at a few
seconds per generation, no PNM simulation. Writes a JSON table to
config.yaml `paths.calibration`.

Usage:
    python -m lpu3dnet.eval.generation.calibrate_phi_conditioning
"""

import argparse
import json
import os
import pickle

import numpy as np
from scipy import ndimage

# Reusing TransformerConstPhi keeps this measurement on exactly the same code
# path the experiments use.
from lpu3dnet.eval.generation.generate import TransformerConstPhi
from lpu3dnet.eval import exp_config as ec

PATCH = 64

# Scope lives in config.yaml `calibration:` -- the CLI flags only override it.
_CAL = ec.calibration()
DEFAULT_TARGETS = _CAL.get(
    "targets",
    [0.005, 0.01, 0.02, 0.03, 0.05, 0.06, 0.08, 0.10,
     0.12, 0.14, 0.16, 0.18, 0.20, 0.25, 0.30, 0.40, 0.50])

# A patch this empty or this full is not porous medium -- it is a decoder
# collapse. Real patches essentially never land here. Taken from config so
# that "degenerate" here means exactly what it means to the accept/reject
# search in lpu3dnet/inference/block_generation.py.
_REJ = ec.cfg().get("rejection") or {}
SOLID_MAX = _REJ.get("solid_max", 0.005)
VOID_MIN = _REJ.get("void_min", 0.75)
TOL = _REJ.get("tol", 0.02)


def patch_porosities(volume):
    """Per-64^3-patch porosity of an assembled volume."""
    n = volume.shape[0] // PATCH
    return np.array([
        volume[i * PATCH:(i + 1) * PATCH,
               j * PATCH:(j + 1) * PATCH,
               k * PATCH:(k + 1) * PATCH].mean()
        for i in range(n) for j in range(n) for k in range(n)
    ])


def connectivity(volume):
    """(spans, largest_component_share) for the pore phase.

    spans: a single connected component touches both faces along at least one
    axis, i.e. flow could cross the volume at all.
    """
    labels, n = ndimage.label(volume)
    if n == 0:
        return False, 0.0
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0                       # background
    largest = sizes.argmax()
    share = float(sizes[largest] / max(volume.sum(), 1))

    spans = False
    for axis in range(3):
        lo = set(np.unique(np.take(labels, 0, axis=axis))) - {0}
        hi = set(np.unique(np.take(labels, -1, axis=axis))) - {0}
        if lo & hi:
            spans = True
            break
    return spans, share


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ct', type=int, default=_CAL.get('ct', 0))
    parser.add_argument('--vol-dim', type=int,
                        default=_CAL.get('vol_dim', 3))
    parser.add_argument('--realizations', type=int,
                        default=_CAL.get('realizations', 3))
    parser.add_argument('--targets', nargs='+', type=float,
                        default=DEFAULT_TARGETS)
    parser.add_argument('--rejection', action='store_true',
                        help='Leave the conditioning search ENABLED. Off by '
                             'default: this script exists to measure the RAW '
                             'model, and the search forces agreement, so '
                             'measuring through it would be circular.')
    args = parser.parse_args()

    gt_path = ec.img_path('GT', args.ct, args.vol_dim)
    print(f'Reference volume for initialization: {gt_path}')
    with open(gt_path, 'rb') as f:
        img_sample = pickle.load(f)[0]['original']

    gen = TransformerConstPhi()
    # Build the model up front so the search can be switched off before any
    # sampling happens. _prepare() is idempotent; later realize() calls take
    # the re-init branch and leave `rejection` as set here.
    gen._prepare(img_sample, args.vol_dim)
    if not args.rejection:
        gen.generator.rejection = None
    print(f'Conditioning search: '
          f'{"ENABLED" if gen.generator.rejection else "disabled (raw model)"}')
    ckpt = ec.checkpoints()
    print(f'Checkpoints: vqgan epoch {ckpt["epoch_vqgan"]}, '
          f'transformer epoch {ckpt["epoch_transformer"]}')
    rows = []

    print(f'\nSweeping {len(args.targets)} targets x {args.realizations} '
          f'realizations at vol_dim={args.vol_dim} '
          f'({args.vol_dim * PATCH}^3)\n')
    print('%8s | %9s %9s | %7s %7s %8s %8s %8s' %
          ('target', 'realized', 'patch_sd', 'solid', 'void', 'degen',
           'off_tol', 'reject'))
    print('-' * 76)

    for target in args.targets:
        phis, vol_phis, spans_list, shares = [], [], [], []
        for real_idx in range(args.realizations):
            # Same seeding convention as the experiment pipeline (config.yaml
            # `seed_base`), so this measurement is reproducible.
            rng = np.random.default_rng([ec.cfg().get('seed_base', 42),
                                         args.ct, real_idx])
            volume, _ = gen.realize(img_sample, args.vol_dim,
                                    {'constant_phi': target}, rng)
            volume = np.asarray(volume).astype(bool)
            phis.append(patch_porosities(volume))
            vol_phis.append(float(volume.mean()))
            spans, share = connectivity(volume)
            spans_list.append(bool(spans))
            shares.append(share)

        phis = np.concatenate(phis)
        row = {
            'target': float(target),
            'realized_mean': float(phis.mean()),
            'realized_patch_sd': float(phis.std()),
            'volume_phi_mean': float(np.mean(vol_phis)),
            'spans_fraction': float(np.mean(spans_list)),
            'lcc_share_mean': float(np.mean(shares)),
            'frac_solid': float((phis < SOLID_MAX).mean()),
            'frac_void': float((phis > VOID_MIN).mean()),
            'frac_degenerate': float(((phis < SOLID_MAX) |
                                      (phis > VOID_MIN)).mean()),
            # The search's actual criterion: how far off target the raw model
            # lands. This is the per-cube intervention rate you would pay if
            # this target were phi_req.
            'frac_outside_tol': float((np.abs(phis - target) > TOL).mean()),
            'frac_rejected': float(((phis < SOLID_MAX) |
                                    (phis > VOID_MIN) |
                                    (np.abs(phis - target) > TOL)).mean()),
            'n_patches': int(phis.size),
        }
        rows.append(row)
        print('%8.3f | %9.4f %9.4f | %7.2f %7.2f %8.2f %8.2f %8.2f' %
              (target, row['realized_mean'], row['realized_patch_sd'],
               row['frac_solid'], row['frac_void'], row['frac_degenerate'],
               row['frac_outside_tol'], row['frac_rejected']))

    # ---- what this run is for ----
    #
    # Nothing in config.yaml is derived from this curve. It measures the RAW
    # model's conditioning fidelity, which the generated volumes cannot give
    # you -- the search forces |phi_gen - phi_req| <= tol, so fidelity read off
    # them is circular. Quote THIS for conditioning claims, and to compare
    # checkpoints.
    print('\n' + '=' * 60)
    if args.rejection:
        print('Search was ENABLED -- this is the corrected curve.')
        print('Do NOT quote it as conditioning fidelity: the search forces')
        print(f'|phi_gen - phi_req| <= tol={TOL}, so agreement is guaranteed.')
    else:
        print('RAW model (search off) -- this IS the conditioning fidelity')
        print('measurement. Worst |realized - target| over the swept range:')
        worst = max(rows, key=lambda r: abs(r['realized_mean'] - r['target']))
        print(f"  target {worst['target']:.3f} -> realized "
              f"{worst['realized_mean']:.4f} "
              f"(off by {worst['realized_mean'] - worst['target']:+.4f})")
    print('=' * 60)

    out_dir = ec.calibration_dir()
    os.makedirs(out_dir, exist_ok=True)
    # Search-on and search-off are different measurements of different things;
    # they must never overwrite each other.
    stem = ('phi_conditioning_calibration_search' if args.rejection
            else 'phi_conditioning_calibration')
    json_path = os.path.join(out_dir, stem + '.json')
    with open(json_path, 'w') as f:
        json.dump({
            'checkpoints': ec.checkpoints(),
            'search_enabled': bool(gen.generator.rejection),
            'thresholds': {'solid_max': SOLID_MAX, 'void_min': VOID_MIN,
                           'tol': TOL},
            'rows': rows,
        }, f, indent=2)
    print(f'\nSaved data: {json_path}')


if __name__ == '__main__':
    main()
