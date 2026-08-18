"""Ablation summary table: what does each broken arm cost against ground truth?

Each arm removes one ingredient of the full method (see config.yaml):

  spatial        real phi(i,j,k) per cube             nothing removed (ours)
  stitched       no transformer, independent decode   spatial autoregression
  unconstrained  i.i.d. uniform phi                   mean, spread, arrangement
  global         i.i.d. Gaussian on the volume mean   arrangement (mean kept)

Reported per arm and scale:
  k_abs accuracy       mean |log10(k/k_GT)|, geometric-mean bias, and MAE in mD
  porosity error       does the volume have the right pore fraction at all?
  Euler characteristic connectivity/topology of the pore space
  two-point L2         structural correlation vs GT

Usage:
    python -m lpu3dnet.eval.report_ablation
"""

import numpy as np

from lpu3dnet.eval import exp_config as ec
from lpu3dnet.eval import metrics as mx


def kabs_stats(key, vol_dim, cts=None):
    """(mean |log10 ratio|, geometric-mean ratio, n) against paired GT."""
    pairs = mx.kabs_pairs(key, vol_dim, ct_indices=cts)
    ratios = [p / g for g, p in pairs if g and p and g > 0 and p > 0]
    if not ratios:
        return None
    lr = np.log10(ratios)
    return float(np.mean(np.abs(lr))), float(10 ** np.mean(lr)), len(ratios)


def scalar_vs_gt(key, vol_dim, field, cts=None):
    """Mean signed and absolute error of a scalar field against GT."""
    cts = ec.ct_indices() if cts is None else cts
    diffs = []
    for ct in cts:
        gt_vals = mx.scalars('GT', ct, vol_dim, field)
        if not gt_vals:
            continue
        gt_mean = float(np.mean(gt_vals))
        for v in mx.scalars(key, ct, vol_dim, field):
            diffs.append(v - gt_mean)
    if not diffs:
        return None
    return float(np.mean(diffs)), float(np.mean(np.abs(diffs))), len(diffs)


def two_point_l2(key, vol_dim, cts=None):
    """Mean L2 distance between an arm's S2 curve and GT's, per CT."""
    cts = ec.ct_indices() if cts is None else cts
    out = []
    for ct in cts:
        gt = mx.two_point_curves('GT', ct, vol_dim)
        if not gt:
            continue
        gd, gp = gt[0]
        for d, p in mx.two_point_curves(key, ct, vol_dim):
            n = min(len(gp), len(p))
            if n < 5:
                continue
            out.append(float(np.sqrt(np.mean((gp[:n] - p[:n]) ** 2))))
    if not out:
        return None
    return float(np.mean(out)), len(out)


def main():
    keys = [k for k in ec.active_keys() if k != 'GT']
    labels = {k: ec.label_of_key(k, short=True) for k in keys}

    for vol_dim in ec.vol_dims():
        print('\n' + '=' * 104)
        print(f'ABLATION -- vol_dim {vol_dim} ({vol_dim*64}^3)')
        print('=' * 104)
        hdr = ('%-22s %9s %9s %9s %6s | %9s %9s | %9s %9s | %9s' %
               ('arm', 'k |log10|', 'k bias', 'k MAE', 'n',
                'phi bias', 'phi |err|', 'euler bias', 'euler|err|',
                'S2 L2'))
        print(hdr)
        print('-' * len(hdr))
        for key in keys:
            k = kabs_stats(key, vol_dim)
            if k is None:
                continue
            phi = scalar_vs_gt(key, vol_dim, 'porosity')
            eul = scalar_vs_gt(key, vol_dim, 'euler')
            s2 = two_point_l2(key, vol_dim)
            k_mae = mx.mae(mx.kabs_pairs(key, vol_dim))
            print('%-22s %9.3f %9.3f %9.1f %6d | %9s %9s | %9s %9s | %9s' % (
                labels[key][:22], k[0], k[1], k_mae, k[2],
                f'{phi[0]:+.4f}' if phi else '-',
                f'{phi[1]:.4f}' if phi else '-',
                f'{eul[0]:+.1f}' if eul else '-',
                f'{eul[1]:.1f}' if eul else '-',
                f'{s2[0]:.4f}' if s2 else '-'))
        print('\n  k |log10| : mean |log10(k_pred/k_GT)|, lower = more accurate')
        print('  k bias    : geometric-mean ratio, 1.0 = unbiased')
        print('  k MAE     : mean |k_pred - k_GT| in mD')
        print('  phi/euler : signed and absolute error vs the GT of the same CT')
        print('  S2 L2     : RMS gap to the GT two-point curve')


if __name__ == '__main__':
    main()
