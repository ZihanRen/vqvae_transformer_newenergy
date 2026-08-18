"""
Predict volume-scale permeability from the calibrated Carman-Kozeny trend and
compare against GT and the transformer pipeline at 192^3 / 384^3 / 576^3.

The CK route receives literally the transformer's input: the per-cube
conditioning field phi_req (stored as 'phi_target' in the generation meta
sidecars -- the untouched GT per-cube porosity, phi_floor is 0 for transformer
arms). Per-cube k_i = A * phi^3/(1-phi)^2 with A frozen from ck_fit.json,
combined with the three classical averages (harmonic <= geometric <=
arithmetic); geometric is the point estimate, harmonic-arithmetic the band.
No Mavko-Nur correction, no per-scale refit.

Output: {ck_calibration}/ck_predictions.json (per-volume rows + MAE summary,
also printed).

Usage (numpy only):
    python -m lpu3dnet.eval.ck.predict_ck
"""

import json
import os
import pickle

import numpy as np

from lpu3dnet.eval import exp_config as ec
from lpu3dnet.eval import metrics as mx
from lpu3dnet.eval.ck.fit_ck import ck_shape

OUT_DIR = ec.ck_calibration_dir()
FIT_PATH = os.path.join(OUT_DIR, 'ck_fit.json')
PRED_PATH = os.path.join(OUT_DIR, 'ck_predictions.json')

KEY = ec.primary_key()            # the spatial arm
NAME = ec.name_of_key(KEY)
HELD_OUT_CTS = [0, 1]             # transformer validation split; A never saw these


def load_a():
    with open(FIT_PATH) as f:
        fit = json.load(f)
    return fit['A'], fit


def phi_fields(ct, vol_dim):
    """{sample_idx: phi array} from the meta sidecar; phi_req is realization-
    independent for the spatial arm, asserted rather than assumed. Empty when
    the (CT, vol_dim) pair has not been generated."""
    path = ec.meta_path(NAME, ct, vol_dim)
    if not os.path.exists(path):
        return {}
    with open(path, 'rb') as f:
        meta = pickle.load(f)
    out = {}
    for s_key, realizations in meta.items():
        first = realizations[0]['phi_target']
        for r in realizations[1:]:
            assert r['phi_target'] == first, \
                f'phi_target differs across realizations (ct={ct}, vd={vol_dim}, sample={s_key})'
        out[s_key] = np.array([first[k] for k in sorted(first)])
    return out


def ck_averages(phi, a):
    """(arith, geo, harm) of per-cube CK permeabilities, in mD.

    A phi=0 cube has k=0: the geometric and harmonic means are then 0 by
    continuity (a blocking element in series kills both).
    """
    k = a * ck_shape(phi)
    arith = float(k.mean())
    if (k <= 0).any():
        return arith, 0.0, 0.0
    geo = float(np.exp(np.log(k).mean()))
    harm = float(1.0 / (1.0 / k).mean())
    return arith, geo, harm


def build_rows(a):
    rows = []
    for vd in ec.vol_dims():
        for ct in ec.ct_indices():
            truth = mx.gt_kabs(ct, vd)
            for s_key, phi in sorted(phi_fields(ct, vd).items()):
                if s_key not in truth:
                    print(f'skip ct={ct} vd={vd} sample={s_key}: no GT kabs')
                    continue
                arith, geo, harm = ck_averages(phi, a)
                preds = mx.scalars(KEY, ct, vd, 'kabs', sample_idx=s_key)
                rows.append({
                    'ct': ct, 'vol_dim': vd, 'sample_idx': s_key,
                    'n_cubes': int(phi.size),
                    'phi_mean': float(phi.mean()),
                    'gt_kabs': truth[s_key],
                    'transformer_kabs_mean': float(np.mean(preds)) if preds else None,
                    'transformer_n_realizations': len(preds),
                    'ck_arith': arith, 'ck_geo': geo, 'ck_harm': harm,
                })
    return rows


def mae_of(rows, pred_field, cts=None):
    pairs = [(r['gt_kabs'], r[pred_field]) for r in rows
             if r[pred_field] is not None and (cts is None or r['ct'] in cts)]
    return mx.mae(pairs)


def summarize(rows, fit):
    summary = {}
    for vd in ec.vol_dims():
        sel = [r for r in rows if r['vol_dim'] == vd]
        if not sel:
            continue
        entry = {'n_volumes': len(sel)}
        for field in ('transformer_kabs_mean', 'ck_geo', 'ck_arith', 'ck_harm'):
            short = field.replace('_kabs_mean', '')
            entry[f'mae_{short}'] = mae_of(sel, field)
            entry[f'mae_{short}_heldout_ct01'] = mae_of(sel, field, HELD_OUT_CTS)
            entry[f'mae_{short}_calib_ct2345'] = mae_of(sel, field, fit['calibration_cts'])
        summary[f'vol_{vd}'] = entry
    return summary


def main():
    a, fit = load_a()
    rows = build_rows(a)
    summary = summarize(rows, fit)
    out = {
        'model': fit['model'],
        'units': fit['units'],
        'A': a,
        'phi_source': f"meta 'phi_target' of {NAME} (the transformer's conditioning input)",
        'held_out_cts': HELD_OUT_CTS,
        'summary': summary,
        'rows': rows,
    }
    with open(PRED_PATH, 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f'predictions -> {PRED_PATH}')


if __name__ == '__main__':
    main()
