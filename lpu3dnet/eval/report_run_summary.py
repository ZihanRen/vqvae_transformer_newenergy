"""Run accounting: what actually completed, and what did not.

Reports per arm, and per (arm, CT):
  - volumes generated vs simulated
  - PNM network-extraction failures (stored as None in the phys pickle)
  - two-point coverage
  - k_abs geometric-mean ratio to ground truth

A simulation failure rate of a few percent is normal for the extraction; this
exists so that number is stated rather than assumed, and so a partially
complete arm cannot be mistaken for a complete one.

Usage:
    python -m lpu3dnet.eval.report_run_summary
"""

import numpy as np

from lpu3dnet.eval import exp_config as ec
from lpu3dnet.eval import metrics as mx


def phys_counts(name, ct_idx, vol_dim):
    """(n_entries, n_failed) for one (arm, CT, vol_dim) physics pickle."""
    try:
        data = ec.load_phys(name, ct_idx, vol_dim)
    except (FileNotFoundError, KeyError):
        return None
    total = failed = 0
    for s_key in (k for k in data if isinstance(k, int)):
        entry = data[s_key]
        results = entry.get('generate', []) if 'generate' in entry else []
        for r in results:
            total += 1
            if r is None:
                failed += 1
    return total, failed


def geo_mean_ratio(key, vol_dim):
    """Geometric mean of k_pred / k_GT over every paired realization."""
    pairs = mx.kabs_pairs(key, vol_dim)
    ratios = [p / g for g, p in pairs if g and p and g > 0 and p > 0]
    if not ratios:
        return None, 0
    return float(np.exp(np.mean(np.log(ratios)))), len(ratios)


def main():
    names = ec.generated_experiments()
    vol_dims = ec.vol_dims()
    cts = ec.ct_indices()

    ck = ec.checkpoints()
    print('=' * 96)
    print('Run accounting')
    print(f"  transformer data : {ec.transformer_data_dir()}")
    print(f"  vqvae data       : {ec.vqvae_data_dir()}")
    print(f"  GT data          : {ec.gt_data_dir()}")
    print(f"  epochs           : vqgan {ck['epoch_vqgan']}, "
          f"transformer {ck['epoch_transformer']}")
    print('=' * 96)

    print('\n--- PNM simulation completeness and failures ---')
    hdr = '%-34s %6s %8s %8s %9s' % ('arm / scale', 'CTs', 'volumes',
                                     'failed', 'fail %')
    print(hdr)
    print('-' * len(hdr))
    for name in names:
        key = ec.key_of_name(name)
        for vol_dim in vol_dims:
            tot = fail = n_ct = 0
            missing = []
            for ct in cts:
                c = phys_counts(name, ct, vol_dim)
                if c is None:
                    missing.append(ct)
                    continue
                n_ct += 1
                tot += c[0]
                fail += c[1]
            label = f'{key} ({vol_dim*64}^3)'
            pct = (100.0 * fail / tot) if tot else float('nan')
            print('%-34s %6d %8d %8d %8.1f%%' % (label, n_ct, tot, fail, pct))
            if missing:
                print(f'{"":34s}   MISSING CTs: {missing}')

    print('\n--- two-point coverage ---')
    for name in names:
        key = ec.key_of_name(name)
        for vol_dim in vol_dims:
            have = sum(1 for ct in cts
                       if mx.two_point_curves(key, ct, vol_dim))
            print('%-34s %d/%d CTs' % (f'{key} ({vol_dim*64}^3)',
                                       have, len(cts)))

    print('\n--- k_abs geometric-mean ratio to GT (1.0 = unbiased) ---')
    hdr = '%-34s %10s %8s' % ('arm / scale', 'k/k_GT', 'n')
    print(hdr)
    print('-' * len(hdr))
    for key in ec.method_keys():
        if key == 'GT':
            continue
        for vol_dim in vol_dims:
            r, n = geo_mean_ratio(key, vol_dim)
            if r is None:
                continue
            print('%-34s %10.3f %8d' % (f'{key} ({vol_dim*64}^3)', r, n))

    print('\n' + '=' * 96)


if __name__ == '__main__':
    main()
