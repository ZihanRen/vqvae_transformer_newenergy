"""Shared extraction of physics and structure metrics from the experiment
pickles -- the layer between exp_config.py (paths) and the report scripts.

Two facts about the storage layout are encoded here and nowhere else:

1. The GT physics pickle stores the ground-truth result of each target volume
   under 'original'. Generated arms store their realization ensemble under
   'generate'.
2. Generated arms carry no 'original' key: their ground-truth counterpart is
   always read from the GT pickle for the same (ct_idx, vol_dim, sample_idx).

Everything returns plain lists/dicts of floats and arrays; no plotting.

Missing data is never an error: a (CT, vol_dim) pair that was never generated
or simulated yields an empty result, so reports degrade to fewer arms rather
than crashing.

Usage:
    from lpu3dnet.eval import metrics as mx
    mx.scalars('global', 0, 9, 'euler')      -> [float, ...] per realization
    mx.kabs_pairs('stitched', 9)             -> [(gt_kabs, pred_kabs), ...]
    mx.curves('spatial', 0, 9, 'kr')         -> [{'snw', 'air', 'water'}, ...]
    mx.two_point_curves('unconstrained', 0, 9) -> [(distance, probability), ...]
"""

import numpy as np

from lpu3dnet.eval import exp_config as ec

# Physics dicts store kabs as a one-element list; everything else is scalar.
_LIST_VALUED = ('kabs',)

# Curve kinds: which phys_results keys hold the air/water branch.
_CURVE_FIELDS = {
    'kr': ('kr_air', 'kr_water'),
    'keff': ('k_air', 'k_water'),
}


# ---------------------------------------------------------------------------
# Loading -- every loader tolerates absent files
# ---------------------------------------------------------------------------
def _load_phys(key, ct_idx, vol_dim):
    """Physics pickle for a short key, or None if it does not exist."""
    try:
        return ec.load_phys(ec.name_of_key(key), ct_idx, vol_dim)
    except FileNotFoundError:
        return None


def _load_two_p(key, ct_idx, vol_dim):
    try:
        return ec.load_two_p(ec.name_of_key(key), ct_idx, vol_dim)
    except FileNotFoundError:
        return None


def sample_keys(key, ct_idx, vol_dim):
    """Integer sample indices present for a method, sorted."""
    data = _load_phys(key, ct_idx, vol_dim)
    if data is None:
        return []
    return sorted(k for k in data if isinstance(k, int))


def available(key, ct_idx, vol_dim):
    """True when this method has simulated results for the pair."""
    return _load_phys(key, ct_idx, vol_dim) is not None


# ---------------------------------------------------------------------------
# Realization iteration -- the one place the original/generate split lives
# ---------------------------------------------------------------------------
def iter_results(key, ct_idx, vol_dim, sample_idx=None):
    """Yield (sample_idx, phys_dict) for every realization of a method.

    GT yields the single 'original' entry per sample; every other method
    yields its 'generate' ensemble. Failed simulations (stored as None) are
    skipped, so callers never see a None phys dict.
    """
    data = _load_phys(key, ct_idx, vol_dim)
    if data is None:
        return
    wanted = 'original' if key == 'GT' else 'generate'
    for s_key in sorted(k for k in data if isinstance(k, int)):
        if sample_idx is not None and s_key != sample_idx:
            continue
        entry = data[s_key].get(wanted)
        if entry is None:
            continue
        results = [entry] if wanted == 'original' else entry
        for result in results:
            if result is not None:
                yield s_key, result


# ---------------------------------------------------------------------------
# Scalars (kabs, euler, porosity, coordination, pore/throat diameter, ...)
# ---------------------------------------------------------------------------
def _scalar(result, field):
    """Pull one scalar out of a phys dict, or None if absent/malformed."""
    if result is None:
        return None
    try:
        val = result[field]
    except (KeyError, TypeError):
        return None
    try:
        if isinstance(val, (list, tuple, np.ndarray)):
            if len(val) == 0:
                return None
            # Diameter/coordination fields are per-pore arrays -> mean.
            return float(val[0]) if field in _LIST_VALUED else float(np.mean(val))
        return float(val)
    except (TypeError, ValueError, IndexError):
        return None


def scalars(key, ct_idx, vol_dim, field, sample_idx=None):
    """All values of a scalar field, one per realization."""
    out = []
    for _, result in iter_results(key, ct_idx, vol_dim, sample_idx):
        val = _scalar(result, field)
        if val is not None:
            out.append(val)
    return out


def scalars_by_ct(key, vol_dim, field, ct_indices=None):
    """{ct_idx: [values]} for a scalar field across CTs."""
    cts = ec.ct_indices() if ct_indices is None else ct_indices
    return {ct: scalars(key, ct, vol_dim, field) for ct in cts}


# ---------------------------------------------------------------------------
# kabs paired against ground truth
# ---------------------------------------------------------------------------
def gt_kabs(ct_idx, vol_dim):
    """{sample_idx: gt_kabs} -- always read from the GT pickle."""
    out = {}
    for s_key, result in iter_results('GT', ct_idx, vol_dim):
        val = _scalar(result, 'kabs')
        if val is not None:
            out[s_key] = val
    return out


def kabs_pairs(key, vol_dim, ct_indices=None, ensemble_mean=False):
    """[(gt_kabs, predicted_kabs), ...] across CTs for one method.

    Each predicted realization is paired with the GT value for its own
    (CT, sample); generated arms carry no 'original' of their own.
    With ensemble_mean=True the realizations of a sample collapse to one point.
    """
    cts = ec.ct_indices() if ct_indices is None else ct_indices
    pairs = []
    for ct_idx in cts:
        truth = gt_kabs(ct_idx, vol_dim)
        if not truth:
            continue
        per_sample = {}
        for s_key, result in iter_results(key, ct_idx, vol_dim):
            if s_key not in truth:
                continue
            val = _scalar(result, 'kabs')
            if val is not None:
                per_sample.setdefault(s_key, []).append(val)
        for s_key, preds in sorted(per_sample.items()):
            if ensemble_mean:
                pairs.append((truth[s_key], float(np.mean(preds))))
            else:
                pairs.extend((truth[s_key], p) for p in preds)
    return pairs


def mae(pairs):
    """Mean absolute error of [(truth, pred), ...]; None when empty."""
    if not pairs:
        return None
    truth, pred = zip(*pairs)
    return float(np.mean(np.abs(np.asarray(truth) - np.asarray(pred))))


# ---------------------------------------------------------------------------
# Saturation curves (kr and keff)
# ---------------------------------------------------------------------------
def curves(key, ct_idx, vol_dim, kind='kr', sample_idx=None):
    """[{'snw', 'air', 'water'}, ...] -- one dict per realization.

    kind='kr'   normalized relative permeability
    kind='keff' effective permeability in mD
    """
    if kind not in _CURVE_FIELDS:
        raise ValueError(f"kind must be one of {list(_CURVE_FIELDS)}")
    air_field, water_field = _CURVE_FIELDS[kind]
    out = []
    for _, result in iter_results(key, ct_idx, vol_dim, sample_idx):
        try:
            out.append({
                'snw': np.asarray(result['snw']),
                'air': np.asarray(result[air_field]),
                'water': np.asarray(result[water_field]),
            })
        except (KeyError, TypeError):
            continue
    return out


# ---------------------------------------------------------------------------
# Two-point correlation
# ---------------------------------------------------------------------------
def two_point_curves(key, ct_idx, vol_dim, sample_idx=0):
    """[(distance, probability), ...] for one method and sample.

    GT curves are stored under 'real'; every generated ensemble under 'pred'.
    """
    data = _load_two_p(key, ct_idx, vol_dim)
    if data is None or sample_idx not in data:
        return []
    entry = data[sample_idx]
    records = [entry.get('real')] if key == 'GT' else entry.get('pred', [])
    return [_curve(rec) for rec in records if _curve(rec) is not None]


def _curve(rec):
    """(distance, probability) from a stored record: a dict written by
    run_two_pt.py, or a PoreSpy Results object from older pickles."""
    if rec is None:
        return None
    try:
        if isinstance(rec, dict):
            return np.asarray(rec['distance']), np.asarray(rec['probability'])
        return np.asarray(rec.distance), np.asarray(rec.probability)
    except (AttributeError, KeyError):
        return None


def two_point_reference(ct_idx, vol_dim, sample_idx=0):
    """The 'compare' reference curves stored alongside GT, if present."""
    data = _load_two_p('GT', ct_idx, vol_dim)
    if data is None or sample_idx not in data:
        return []
    return [_curve(rec) for rec in data[sample_idx].get('compare', []) or []
            if _curve(rec) is not None]
