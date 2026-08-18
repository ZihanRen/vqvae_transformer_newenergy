"""
PNM permeability on GT 64^3 cubes for the Carman-Kozeny calibration (stage 1).

Draws a phi-stratified, CT-balanced sample from phi_frame.pkl (restricted to
ck.calibration_cts -- the transformer's training CTs), runs the kabs-only PNM
path on each cube (SNOW extraction + StokesFlow; no invasion percolation, no
Kr -- those dominate the cost and CK needs neither), and records every outcome.
A cube whose network has no inlet-outlet connection is a NON-PERCOLATION
failure: it is stored with its reason, because the failure rate versus phi is
one of the benchmark's deliverables, not noise.

kabs comes out of Pnm_sim in millidarcy at config.yaml `voxel_size_m`, directly
comparable to every phys_results pickle.

Output: {ck_calibration}/gt_cube_kabs_64_ct{N}.pkl, one per CT, keyed by
(i, j, k): {'phi', 'kabs_mD', 'failed', 'reason', 'seconds'}. Idempotent:
already-present cubes are skipped; --force redoes the selection's cubes.

Usage:
    python -m lpu3dnet.eval.ck.simulate_gt_cubes --pilot   # ck.pilot_n cubes, serial, timing
    python -m lpu3dnet.eval.ck.simulate_gt_cubes           # full stratified batch
Options: --workers N (default ck.workers), --force
"""

import argparse
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

from lpu3dnet.eval import exp_config as ec
from lpu3dnet.eval.ck.build_phi_frame import tif_to_np, CUBE, phi_frame_path

CK = ec.ck()
OUT_DIR = ec.ck_calibration_dir()
PHI_FRAME_PATH = phi_frame_path()
SAVE_EVERY = 10


def result_path(ct):
    return os.path.join(OUT_DIR, f'gt_cube_kabs_64_ct{ct}.pkl')


def load_results(ct):
    path = result_path(ct)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    return {}


def save_results(ct, results):
    path = result_path(ct)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(results, f)
    os.replace(tmp, path)


def stratified_selection(frame):
    """Up to ck.per_bin cubes per phi bin, filled round-robin across CTs.

    Deterministic under ck.seed. Sparse bins (the low- and high-phi tails)
    contribute every cube they have; the dense middle is capped so the sample
    is flat in phi rather than mirroring the centered natural distribution.
    """
    cts = CK['calibration_cts']
    width = CK['phi_bin_width']
    per_bin = CK['per_bin']
    rng = np.random.default_rng(CK['seed'])

    mask = np.isin(frame['ct'], cts)
    ct_a, i_a, j_a, k_a, phi_a = (frame[key][mask]
                                  for key in ('ct', 'i', 'j', 'k', 'phi'))
    bins = np.floor(phi_a / width).astype(int)

    selected = []
    for b in sorted(set(bins)):
        in_bin = np.flatnonzero(bins == b)
        # One shuffled queue per CT, then round-robin so no CT dominates a bin.
        queues = []
        for ct in cts:
            q = in_bin[ct_a[in_bin] == ct]
            queues.append(list(rng.permutation(q)))
        take = []
        while len(take) < min(per_bin, len(in_bin)):
            progressed = False
            for q in queues:
                if q and len(take) < per_bin:
                    take.append(q.pop(0))
                    progressed = True
            if not progressed:
                break
        selected.extend(take)

    selected = sorted(selected, key=lambda n: phi_a[n])
    return [(int(ct_a[n]), int(i_a[n]), int(j_a[n]), int(k_a[n]),
             float(phi_a[n])) for n in selected]


def full_census(frame):
    """Every 64^3 cube of the calibration CTs, in phi order."""
    cts = CK['calibration_cts']
    mask = np.isin(frame['ct'], cts)
    order = np.flatnonzero(mask)[np.argsort(frame['phi'][mask])]
    return [(int(frame['ct'][n]), int(frame['i'][n]), int(frame['j'][n]),
             int(frame['k'][n]), float(frame['phi'][n])) for n in order]


def pilot_subset(selection):
    """ck.pilot_n cubes evenly spaced through the selection's phi order."""
    n = min(CK['pilot_n'], len(selection))
    idx = np.linspace(0, len(selection) - 1, n).round().astype(int)
    return [selection[q] for q in sorted(set(idx))]


def simulate_cube(job):
    """kabs-only PNM: extraction + single-phase Stokes flow."""
    ct, i, j, k, phi, cube = job
    t0 = time.time()
    rec = {'phi': phi, 'kabs_mD': None, 'failed': False, 'reason': None,
           'voxel_size_m': ec.voxel_size()}
    try:
        import openpnm as op
        from lpu3dnet.physics import pnm
        sim = pnm.Pnm_sim(im=cube, voxel_size=ec.voxel_size())
        try:
            sim.network_extract()
            if sim.error == 1:
                rec.update(failed=True, reason='non_percolating')
            else:
                sim.init_physics()
                sim.get_absolute_perm()
                rec['kabs_mD'] = float(np.asarray(sim.data_tmp['kabs']).ravel()[0])
        finally:
            # Pool workers are long-lived; leaked OpenPNM projects accumulate.
            op.Workspace().clear()
    except Exception as e:
        rec.update(failed=True, reason=f'{type(e).__name__}: {e}')
    rec['seconds'] = round(time.time() - t0, 2)
    return (ct, i, j, k), rec


def extract_cubes(jobs_meta):
    """Load each needed tif once and slice out the requested cubes."""
    raw_dir = CK['raw_tif_dir']
    jobs = []
    for ct in sorted(set(m[0] for m in jobs_meta)):
        img = tif_to_np(os.path.join(raw_dir, f'main_{ct}.tif'))
        for (mct, i, j, k, phi) in jobs_meta:
            if mct != ct:
                continue
            cube = img[i * CUBE:(i + 1) * CUBE,
                       j * CUBE:(j + 1) * CUBE,
                       k * CUBE:(k + 1) * CUBE].copy()
            jobs.append((ct, i, j, k, phi, cube))
        del img
    return jobs


def run(selection, workers, force):
    done = {ct: load_results(ct) for ct in CK['calibration_cts']}
    pending = [m for m in selection
            if force or (m[1], m[2], m[3]) not in done[m[0]]]
    print(f'selection {len(selection)} cubes; already done '
          f'{len(selection) - len(pending)}; to run {len(pending)}')
    if not pending:
        return

    jobs = extract_cubes(pending)
    t_start = time.time()
    n_ok = n_fail = 0
    unsaved = 0

    def handle(key_rec):
        nonlocal n_ok, n_fail, unsaved
        (ct, i, j, k), rec = key_rec
        done[ct][(i, j, k)] = rec
        unsaved += 1
        if rec['failed']:
            n_fail += 1
        else:
            n_ok += 1
        n = n_ok + n_fail
        tag = (f"FAIL {rec['reason']}" if rec['failed']
               else f"kabs {rec['kabs_mD']:.3f} mD")
        print(f'[{n}/{len(jobs)}] ct{ct} ({i},{j},{k}) phi {rec["phi"]:.4f} '
              f'-> {tag} ({rec["seconds"]}s)', flush=True)
        if unsaved >= SAVE_EVERY:
            save_results(ct, done[ct])
            unsaved = 0

    if workers <= 1:
        for job in jobs:
            handle(simulate_cube(job))
    else:
        with Pool(processes=workers, maxtasksperchild=25) as pool:
            for key_rec in pool.imap_unordered(simulate_cube, jobs):
                handle(key_rec)

    for ct in done:
        save_results(ct, done[ct])
    dt = time.time() - t_start
    print(f'done: {n_ok} ok, {n_fail} failed '
          f'({n_fail / max(1, n_ok + n_fail):.1%}), '
          f'{dt:.0f}s total, {dt / max(1, len(jobs)):.1f}s/cube '
          f'at {workers} worker(s)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true',
                        help=f'run only ck.pilot_n cubes spanning phi, '
                             f'serially, and report per-cube timing')
    parser.add_argument('--all', action='store_true',
                        help='simulate every calibration-CT cube (full census)'
                             ' instead of the stratified sample; only worth it'
                             ' when the pilot shows ~1 s/cube')
    parser.add_argument('--workers', type=int, default=None,
                        help='process pool size (default ck.workers)')
    parser.add_argument('--force', action='store_true',
                        help='re-simulate cubes that already have results')
    args = parser.parse_args()

    if not os.path.exists(PHI_FRAME_PATH):
        sys.exit(f'{PHI_FRAME_PATH} missing -- run build_phi_frame first')
    with open(PHI_FRAME_PATH, 'rb') as f:
        frame = pickle.load(f)

    os.makedirs(OUT_DIR, exist_ok=True)
    selection = full_census(frame) if args.all else stratified_selection(frame)
    if args.pilot:
        selection = pilot_subset(selection)
        workers = 1
    else:
        workers = args.workers or CK['workers']
    run(selection, workers, args.force)
