"""Run pore-network simulations on the target (GT) and generated volumes.

Loads the image pickles produced by generation/build_gt_samples.py (GT) or
generation/generate.py (arms), runs pore-network modelling on every volume
(network extraction, absolute permeability, drainage by invasion percolation,
relative permeability) and saves the physics results next to the images.

For GT the single 'original' volume of each sample is simulated and stored
under 'original'; for generated arms every realization is simulated and stored
as a list under 'generate'. Failed extractions are stored as None.

All parameters and paths come from lpu3dnet/eval/config.yaml (via exp_config).
Skips (CT, vol_dim) pairs whose output pickle exists (--force to redo).

Usage:
    python -m lpu3dnet.eval.simulation.run_simulation --experiment GT
    python -m lpu3dnet.eval.simulation.run_simulation --experiment stitched
    python -m lpu3dnet.eval.simulation.run_simulation --experiment spatial --ct 3 4 --vol-dim 6
"""

import argparse
import os
import pickle
import time

from lpu3dnet.eval import exp_config as ec
from lpu3dnet.physics import pnm


# ---------------------------------------------------------------------------
# PNM simulation
# ---------------------------------------------------------------------------
def simulation_phys(img):
    """Run the full PNM pipeline on a binary 3D image.

    Returns the physics result dict, or None if network extraction fails.
    """
    data_pnm = pnm.Pnm_sim(im=img, voxel_size=ec.voxel_size())
    data_pnm.network_extract()
    if data_pnm.error == 1:
        print("Error in network extraction")
        return None
    data_pnm.init_physics()
    data_pnm.get_absolute_perm()
    data_pnm.invasion_percolation()
    data_pnm.kr_simulation()
    data_pnm.close_ws()
    # Record the resolution the numbers were computed at.
    data_pnm.data_tmp['voxel_size_m'] = ec.voxel_size()
    return data_pnm.data_tmp


def _timed(volume, tag, counters):
    print(f"    [{tag}] ... ", end="", flush=True)
    t0 = time.time()
    counters['runs'] += 1
    try:
        phys = simulation_phys(volume)
    except Exception as e:      # noqa: BLE001 -- a failed volume must not stop the sweep
        print(f"EXCEPTION: {e}")
        phys = None
    elapsed = time.time() - t0
    if phys is not None:
        counters['success'] += 1
        print(f"done ({elapsed:.1f}s)")
    else:
        counters['failed'] += 1
        print(f"FAILED ({elapsed:.1f}s)")
    return phys


# ---------------------------------------------------------------------------
# I/O helpers (paths resolved by exp_config)
# ---------------------------------------------------------------------------
def load_image_pickle(experiment, ct_idx, vol_dim):
    file_path = ec.img_path(experiment, ct_idx, vol_dim)
    print(f"  Loading {file_path}")
    with open(file_path, "rb") as f:
        return pickle.load(f)


def save_results(sim_results, experiment, ct_idx, vol_dim):
    out_path = ec.phys_path(experiment, ct_idx, vol_dim)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    print(f"  Saving results to {out_path}")
    with open(out_path, "wb") as f:
        pickle.dump(sim_results, f)
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', required=True,
                        choices=['GT'] + ec.generated_experiments(),
                        help='GT or an experiment name from config.yaml')
    parser.add_argument('--ct', nargs='+', type=int, default=ec.ct_indices())
    parser.add_argument('--vol-dim', nargs='+', type=int, default=ec.vol_dims())
    parser.add_argument('--force', action='store_true',
                        help='Re-simulate even if output pickle already exists')
    args = parser.parse_args()
    experiment = args.experiment
    is_gt = experiment == 'GT'

    total_start = time.time()
    counters = {'runs': 0, 'success': 0, 'failed': 0}

    for ct_idx in args.ct:
        for vol_dim in args.vol_dim:
            print(f"\n{'='*60}")
            print(f"{experiment} | CT {ct_idx} | vol_dim {vol_dim} ({vol_dim*64}^3)")
            print(f"{'='*60}")

            out_check = ec.phys_path(experiment, ct_idx, vol_dim)
            if os.path.exists(out_check) and not args.force:
                print(f"  SKIP -- {out_check} exists (use --force to redo)")
                continue
            try:
                img_data = load_image_pickle(experiment, ct_idx, vol_dim)
            except FileNotFoundError:
                print(f"  SKIP -- no image pickle for CT {ct_idx}, vol_dim {vol_dim} "
                      "(generation not run yet)")
                continue
            sample_keys = sorted(k for k in img_data if isinstance(k, int))
            print(f"  Samples: {sample_keys}")

            sim_results = {}
            for sample_idx in sample_keys:
                print(f"\n  --- Sample {sample_idx} (CT {ct_idx}, vol_dim={vol_dim}) ---")
                if is_gt:
                    sim_results[sample_idx] = {
                        'original': _timed(img_data[sample_idx]['original'],
                                           f"original sample {sample_idx}", counters)}
                else:
                    gen_volumes = img_data[sample_idx]["generate"]
                    sim_results[sample_idx] = {'generate': [
                        _timed(vol, f"generate {g}/{len(gen_volumes)-1} sample {sample_idx}", counters)
                        for g, vol in enumerate(gen_volumes)]}

            save_results(sim_results, experiment, ct_idx, vol_dim)

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print("Simulation complete.")
    print(f"  Total runs:   {counters['runs']}")
    print(f"  Successful:   {counters['success']}")
    print(f"  Failed:       {counters['failed']}")
    print(f"  Total time:   {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
