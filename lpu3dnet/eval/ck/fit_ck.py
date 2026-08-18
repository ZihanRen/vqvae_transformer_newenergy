"""
Fit the calibrated Carman-Kozeny trend  k = A * phi^3 / (1 - phi)^2  on the
GT 64^3 cube permeabilities from simulate_gt_cubes.py (stage 1). A is fitted
ONCE, on GT cubes from ck.calibration_cts only, in log space, and then frozen
for every later prediction -- no per-scale or per-arm refitting.

Reports alongside A: R^2 of the fit, the RMSE in dex and the scatter factor
10^RMSE (how many-fold a typical cube deviates from the trend -- the "how much
does phi alone explain" headline), per-CT A for stability, and the
non-percolation rate per phi bin (the CK percolation failure, reported plain;
the Mavko-Nur (phi - phi_c) correction is noted, not applied).

Output: {ck_calibration}/ck_fit.json

Usage (numpy only):
    python -m lpu3dnet.eval.ck.fit_ck
"""

import json
import os
import pickle

import numpy as np

from lpu3dnet.eval import exp_config as ec

CK = ec.ck()
OUT_DIR = ec.ck_calibration_dir()
FIT_PATH = os.path.join(OUT_DIR, 'ck_fit.json')


def ck_shape(phi):
    return phi ** 3 / (1.0 - phi) ** 2


def load_all():
    rows = []
    for ct in CK['calibration_cts']:
        path = os.path.join(OUT_DIR, f'gt_cube_kabs_64_ct{ct}.pkl')
        if not os.path.exists(path):
            print(f'WARNING: no results for CT {ct} ({path}); fitting without it')
            continue
        with open(path, 'rb') as f:
            results = pickle.load(f)
        for (i, j, k), rec in results.items():
            rows.append({'ct': ct, 'ijk': (i, j, k), **rec})
    if not rows:
        sys.exit(f'no gt_cube_kabs_64_ct*.pkl found under {OUT_DIR} -- '
                 f'run simulate_gt_cubes.py first')
    return rows


def fit(rows):
    def usable(r):
        return not r['failed'] and r['kabs_mD'] is not None and r['kabs_mD'] > 0
    ok = [r for r in rows if usable(r)]
    failed = [r for r in rows if not usable(r)]
    assert len(ok) + len(failed) == len(rows)

    phi = np.array([r['phi'] for r in ok])
    k = np.array([r['kabs_mD'] for r in ok])
    resid_to_shape = np.log10(k) - np.log10(ck_shape(phi))
    log_a = float(resid_to_shape.mean())

    pred = log_a + np.log10(ck_shape(phi))
    resid = np.log10(k) - pred
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((np.log10(k) - np.log10(k).mean()) ** 2).sum())
    rmse_dex = float(np.sqrt((resid ** 2).mean()))

    per_ct = {}
    for ct in sorted(set(r['ct'] for r in ok)):
        m = np.array([r['ct'] == ct for r in ok])
        per_ct[ct] = {'n': int(m.sum()),
                      'log10_A': float(resid_to_shape[m].mean()),
                      'rmse_dex': float(np.sqrt((resid[m] ** 2).mean()))}

    width = CK['phi_bin_width']
    bins = {}
    for r in rows:
        b = int(np.floor(r['phi'] / width))
        bins.setdefault(b, {'n': 0, 'failed': 0})
        bins[b]['n'] += 1
        bins[b]['failed'] += int(r['failed'])
    failure_by_bin = {
        f'{b * width:.2f}-{(b + 1) * width:.2f}':
            {'n': v['n'], 'failed': v['failed'],
             'rate': round(v['failed'] / v['n'], 3)}
        for b, v in sorted(bins.items())}

    return {
        'model': 'k_mD = A * phi^3 / (1 - phi)^2',
        'units': f'mD at {ec.voxel_size()*1e6:.4f} um/voxel',
        'calibration_cts': CK['calibration_cts'],
        'n_attempted': len(rows),
        'n_ok': len(ok),
        'n_failed': len(failed),
        'failure_rate': round(len(failed) / len(rows), 3),
        'log10_A': log_a,
        'A': float(10 ** log_a),
        'se_log10_A': float(resid.std(ddof=1) / np.sqrt(len(ok))),
        'r2_log_space': 1.0 - ss_res / ss_tot,
        'rmse_dex': rmse_dex,
        'scatter_factor': float(10 ** rmse_dex),
        'per_ct': per_ct,
        'failure_rate_by_phi_bin': failure_by_bin,
        'note': ('Non-percolating cubes are the known CK percolation failure '
                 'at sub-REV scale; Mavko-Nur phi -> (phi - phi_c), '
                 'phi_c ~ 0.02-0.03, is the standard correction but is NOT '
                 'applied here.'),
    }, ok, failed


def main():
    rows = load_all()
    fit_d, ok, failed = fit(rows)
    with open(FIT_PATH, 'w') as f:
        json.dump(fit_d, f, indent=2)
    print(json.dumps({key: fit_d[key] for key in
                      ('n_attempted', 'n_ok', 'n_failed', 'failure_rate',
                       'A', 'log10_A', 'se_log10_A', 'r2_log_space',
                       'rmse_dex', 'scatter_factor')}, indent=2))
    print(f'fit -> {FIT_PATH}')


if __name__ == '__main__':
    main()
