"""Compute the radially averaged two-point correlation S2(r) of target (GT) and
generated volumes with PoreSpy 2.x (`porespy.metrics.two_point_correlation`).

GT results are stored under 'real' (one record per sample); generated arms
under 'pred' (one record per realization). All parameters and paths come from
lpu3dnet/eval/config.yaml (via exp_config). Skips (CT, vol_dim) pairs whose
output pickle exists (--force to redo).

This is the only step that runs in the two-point environment
(requirements-two-point.txt); it needs no torch or OpenPNM.

Usage:
    python -m lpu3dnet.eval.two_point.run_two_pt --experiment GT
    python -m lpu3dnet.eval.two_point.run_two_pt --experiment stitched --vol-dim 6 9
"""

import argparse
import os
import pickle

import numpy as np
import porespy as ps

from lpu3dnet.eval import exp_config as ec


def _two_point(volume, tag):
    """S2(r) as a plain dict {'distance', 'probability'} (numpy arrays), so the
    pickle can be read in any environment, not only the PoreSpy 2.x one."""
    try:
        res = ps.metrics.two_point_correlation(volume)
        return {'distance': np.asarray(res.distance),
                'probability': np.asarray(res.probability)}
    except Exception as e:      # noqa: BLE001 -- one failure must not stop the sweep
        print(f"    Error ({tag}): {e}")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', required=True,
                        choices=['GT'] + ec.generated_experiments(),
                        help='GT or an experiment name from config.yaml')
    parser.add_argument('--ct', nargs='+', type=int, default=ec.ct_indices())
    parser.add_argument('--vol-dim', nargs='+', type=int, default=ec.vol_dims())
    parser.add_argument('--force', action='store_true',
                        help='Recompute even if output pickle already exists')
    args = parser.parse_args()
    experiment = args.experiment
    is_gt = experiment == 'GT'

    for ct_idx in args.ct:
        for vol_dim in args.vol_dim:
            print(f"\n{experiment} | CT {ct_idx}, vol_dim {vol_dim}")

            out_check = ec.two_p_path(experiment, ct_idx, vol_dim)
            if os.path.exists(out_check) and not args.force:
                print(f"  SKIP -- {out_check} exists (use --force to redo)")
                continue
            try:
                img_data = ec.load_img(experiment, ct_idx, vol_dim)
            except FileNotFoundError:
                print(f"  SKIP -- no image pickle for CT {ct_idx}, vol_dim {vol_dim} "
                      "(generation not run yet)")
                continue

            two_p_data = {}
            for sample_idx in sorted(k for k in img_data if isinstance(k, int)):
                print(f"  Sample {sample_idx}")
                if is_gt:
                    two_p_data[sample_idx] = {
                        'real': _two_point(img_data[sample_idx]['original'], f"sample {sample_idx}")}
                else:
                    preds = []
                    volumes = img_data[sample_idx]["generate"]
                    for i, vol in enumerate(volumes):
                        print(f"    Realization {i}/{len(volumes) - 1}")
                        out = _two_point(vol, f"sample {sample_idx}, realization {i}")
                        if out is not None:
                            preds.append(out)
                    two_p_data[sample_idx] = {'pred': preds}

            os.makedirs(os.path.dirname(out_check), exist_ok=True)
            with open(out_check, "wb") as f:
                pickle.dump(two_p_data, f)
            print(f"  Saved to {out_check}")

    print("\nDone.")


if __name__ == "__main__":
    main()
