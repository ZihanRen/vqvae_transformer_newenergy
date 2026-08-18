"""Config-driven volume generation for every arm of the evaluation study.

All parameters (CT indices, vol_dims, sampling plan, seeds, checkpoint epochs,
storage locations) come from lpu3dnet/eval/config.yaml. Output goes to the
storage root of the experiment's `family`: transformer arms to
transformer_{epoch}_data/, the VQ-VAE-only arm to vqvae_{epoch}_data/.

Generators (selected by the experiment's `generator` field in config.yaml):
    vqvae_lookup             -- independent VQ-VAE decode, porosity-matched
                                tokens from porosity_lookup.pkl (no transformer)
    transformer_spatial_phi  -- full transformer, every cube keeps its true
                                porosity (ours)
    transformer_uniform_phi  -- full transformer, per-cube phi i.i.d. uniform
                                over one global range
    transformer_gaussian_phi -- full transformer, per-cube phi i.i.d. from a
                                truncated normal on the volume's own mean
    transformer_const_phi    -- full transformer, every cube asked for the same
                                phi (used only by calibrate_phi_conditioning.py)

Requires the GT target volumes written by build_gt_samples.py. Skips any
(CT, vol_dim) whose output pickle exists (use --force to redo).

Usage:
    python -m lpu3dnet.eval.generation.generate --experiment stitched
    python -m lpu3dnet.eval.generation.generate --experiment unconstrained --ct 0 --vol-dim 3
    python -m lpu3dnet.eval.generation.generate --experiment global --vol-dim 6
"""

import argparse
import os
import pickle

import numpy as np
import torch

from lpu3dnet.config import load_cfg
from lpu3dnet.eval import exp_config as ec

cfg_vqgan = load_cfg("vqgan")
cfg_transformer = load_cfg("transformer")
cfg_dataset = load_cfg("dataset")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

VQVAE_SUBDIR = "vqvae"


# ---------------------------------------------------------------------------
# Generator: vqvae_lookup (independent VQ-VAE decode)
# ---------------------------------------------------------------------------
class VqvaeLookupGenerator:
    def __init__(self):
        import porespy as ps
        from lpu3dnet.frame import vqgan
        from lpu3dnet.eval.generation.build_porosity_lookup import (
            find_nearest_token,
        )
        from lpu3dnet.physics.image import Image_process

        self.ps = ps
        self.find_nearest_token = find_nearest_token
        self.img_prc = Image_process()

        epoch_vqgan = ec.cfg()["checkpoints"]["epoch_vqgan"]
        vqgan_path = os.path.join(cfg_dataset.checkpoints.PATH, VQVAE_SUBDIR,
                                  f"vqgan_epoch_{epoch_vqgan}.pth")
        print(f"Loading VQGAN from {vqgan_path}")
        self.model = vqgan.VQGAN(cfg_vqgan)
        self.model.load_checkpoint(vqgan_path)
        self.model = self.model.to(device)
        self.model.eval()

        lookup_path = ec.porosity_lookup_path()
        print(f"Loading porosity lookup from {lookup_path}")
        with open(lookup_path, "rb") as f:
            self.lookup = pickle.load(f)

    def _decode(self, tokens_1d):
        tokens_batch = tokens_1d.unsqueeze(0).long().to(device)
        with torch.no_grad():
            z = self.model.tokens_to_z(tokens_batch, total_features_vec_num=64)
            img = self.model.decode(z)
            img = self.img_prc.clean_img(img)
        return img[0]

    def realize(self, img_sample, vol_dim, exp_cfg, rng):
        """One realization: independent porosity-matched decode per patch."""
        vol_size = vol_dim * 64
        volume = np.zeros((vol_size, vol_size, vol_size))
        for i in range(vol_dim):
            for j in range(vol_dim):
                for k in range(vol_dim):
                    patch = img_sample[
                        i * 64:(i + 1) * 64,
                        j * 64:(j + 1) * 64,
                        k * 64:(k + 1) * 64,
                    ]
                    # The stitched arm's own floor: a single VQ-VAE decode with
                    # no search cannot recover a target it cannot render. See
                    # config.yaml `generation.phi_floor_stitched`.
                    phi = max(self.ps.metrics.porosity(patch),
                              ec.phi_floor(stitched=True))
                    token = self.find_nearest_token(
                        phi, self.lookup, stochastic=True)
                    volume[
                        i * 64:(i + 1) * 64,
                        j * 64:(j + 1) * 64,
                        k * 64:(k + 1) * 64,
                    ] = self._decode(token)
        return volume.astype(bool), None


# ---------------------------------------------------------------------------
# Generators: transformer variants
# ---------------------------------------------------------------------------
class TransformerGenerator:
    def __init__(self):
        from lpu3dnet.inference.block_generation import Block_generator_compare
        self.Block_generator_compare = Block_generator_compare
        self.generator = None

    def _prepare(self, img_sample, vol_dim):
        ckpt = ec.checkpoints()
        if self.generator is None:
            self.generator = self.Block_generator_compare(
                cfg_dataset=cfg_dataset,
                cfg_vqgan=cfg_vqgan,
                cfg_transformer=cfg_transformer,
                epoch_vqgan=ckpt["epoch_vqgan"],
                epoch_transformer=ckpt["epoch_transformer"],
                device=device,
                img=img_sample,
                volume_dimension=vol_dim,
                # None when disabled -> the un-gated single-draw code path.
                rejection=ec.rejection(),
                phi_floor=ec.phi_floor(),
            )
        else:
            g = self.generator
            g.img = img_sample
            g.volume_dimension = vol_dim
            g.generate_sliding_windows()
            g.init_ds_spatial_info()
            g.patchify_img()   # sets true per-patch phi from the image
        return self.generator

    @staticmethod
    def _assemble(generator, vol_dim):
        vol_size = vol_dim * 64
        volume = np.zeros((vol_size, vol_size, vol_size), dtype=bool)
        for (i, j, k), data in generator.ds_spatial.items():
            volume[
                i * 64:(i + 1) * 64,
                j * 64:(j + 1) * 64,
                k * 64:(k + 1) * 64,
            ] = data['img']
        return volume

    def _condition(self, generator, exp_cfg, rng):
        """Override ds_spatial phi per the experiment; return extra record."""
        raise NotImplementedError

    @staticmethod
    def _collapsed(generator):
        """Cubes the model filled solid or empty instead of making rock.

        Returns {(i,j,k): realized phi} for the offenders, per config's
        `rejection` thresholds. Collapse is the model failing to produce a
        porous medium at all -- a different failure from missing the target
        porosity, and the only one it is legitimate to resample on.
        """
        rej = ec.cfg().get("rejection") or {}
        lo = rej.get("solid_max", 0.005)
        hi = rej.get("void_min", 0.75)
        bad = {}
        for key, data in generator.ds_spatial.items():
            phi = float(np.asarray(data['img']).astype(bool).mean())
            data['phi_gen'] = phi
            if phi < lo or phi > hi:
                bad[key] = phi
        return bad

    def realize(self, img_sample, vol_dim, exp_cfg, rng):
        generator = self._prepare(img_sample, vol_dim)
        extra = self._condition(generator, exp_cfg, rng)
        generator.generate_block()

        # Post-hoc audit of what survived the conditioning search.
        # Cubes still collapsed here are the ones that exhausted it.
        collapsed = self._collapsed(generator)
        n_cubes = len(generator.ds_spatial)
        if collapsed:
            print(f"      COLLAPSED {len(collapsed)}/{n_cubes} cubes: "
                  + ", ".join(f"{k}->{v:.4f}" for k, v in
                              list(collapsed.items())[:5])
                  + (" ..." if len(collapsed) > 5 else ""))

        stats = dict(generator.rejection_stats or {})
        if stats.get('n_resampled') or stats.get('n_escalated'):
            print(f"      search: {stats['n_resampled']}/{n_cubes} resampled, "
                  f"{stats['n_escalated']} escalated, "
                  f"{stats['n_exhausted']} exhausted, "
                  f"{stats['total_attempts']} draws")

        # phi_target is what was ASKED for and is never rewritten by the
        # search; phi_fed is what the model was actually conditioned on.
        # Porosity fidelity is scored against phi_target -- see the
        # `rejection:` comment block in config.yaml.
        return self._assemble(generator, vol_dim), {
            'extra': extra,
            'collapsed': collapsed,
            'n_cubes': n_cubes,
            'rejection_stats': stats,
            'phi_gen': {k: d['phi_gen']
                        for k, d in generator.ds_spatial.items()},
            'phi_target': {k: d['phi']
                           for k, d in generator.ds_spatial.items()},
            'phi_fed': {k: d['phi_fed']
                        for k, d in generator.ds_spatial.items()},
            'n_attempts': {k: d['n_attempts']
                           for k, d in generator.ds_spatial.items()},
            'n_escalation_steps': {k: d['n_escalation_steps']
                                   for k, d in generator.ds_spatial.items()},
            'exhausted': {k: d['exhausted']
                          for k, d in generator.ds_spatial.items()},
        }


class TransformerSpatialPhi(TransformerGenerator):
    """Ours: every cube keeps the true porosity `patchify_img` gave it."""

    def _condition(self, generator, exp_cfg, rng):
        return None


class TransformerConstPhi(TransformerGenerator):
    def _condition(self, generator, exp_cfg, rng):
        constant_phi = exp_cfg["constant_phi"]
        for key in generator.ds_spatial:
            generator.ds_spatial[key]['phi'] = constant_phi
        return None


class TransformerGaussianPhi(TransformerGenerator):
    """Per-cube phi drawn i.i.d. from a truncated normal on the volume's mean.

    Keeps the mean and (roughly) the spread of the real porosity field while
    discarding both its spatial arrangement and its real marginal shape.

    Truncation would otherwise pull the realized mean toward the interior of
    the bounds -- badly so when the target sits near one, as it does for CT 5
    (true mean 0.091 against a 0.02 floor). `match_mean` therefore solves for
    the pre-truncation mean `mu` whose TRUNCATED mean lands on the target, so
    arms with different sigma differ in spread and never in mean.
    """

    def _condition(self, generator, exp_cfg, rng):
        from scipy import optimize, stats

        g_cfg = exp_cfg["gaussian"]
        sigma = float(g_cfg["sigma"])
        lo, hi = (float(b) for b in g_cfg["bounds"])

        keys = sorted(generator.ds_spatial.keys())
        target = float(np.mean([generator.ds_spatial[k]['phi'] for k in keys]))

        def truncated_mean(mu):
            return float(stats.truncnorm.mean(
                (lo - mu) / sigma, (hi - mu) / sigma, loc=mu, scale=sigma))

        mu = target
        if g_cfg.get("match_mean", True):
            # truncated_mean is monotone in mu; bracket generously and solve.
            f = lambda m: truncated_mean(m) - target        # noqa: E731
            span = max(hi - lo, 4 * sigma)
            a, b = target - span, target + span
            if f(a) < 0 < f(b):
                mu = float(optimize.brentq(f, a, b, xtol=1e-10))
            else:
                # Target outside what truncation to [lo, hi] can ever produce.
                print(f"      WARNING: cannot match mean {target:.4f} within "
                      f"bounds [{lo}, {hi}] at sigma={sigma}; using mu=target")

        draws = stats.truncnorm.rvs(
            (lo - mu) / sigma, (hi - mu) / sigma, loc=mu, scale=sigma,
            size=len(keys), random_state=rng)

        phi_map = {}
        for key, phi in zip(keys, draws):
            generator.ds_spatial[key]['phi'] = float(phi)
            phi_map[key] = float(phi)

        print(f"      gaussian phi: target mean {target:.4f}, "
              f"drawn mean {draws.mean():.4f}, sd {draws.std():.4f}, "
              f"range [{draws.min():.4f}, {draws.max():.4f}]")
        return phi_map


class TransformerUniformPhi(TransformerGenerator):
    """Per-cube phi drawn i.i.d. uniform over one GLOBAL range.

    The transformer still receives a conditioning value for every cube, but the
    values carry no information about the volume being reproduced: mean, spread,
    and spatial arrangement are destroyed at once. This is "no porosity
    conditioning" in its strongest form -- unlike the constant-phi arm it does
    not even feed one self-consistent value, and unlike the gaussian arm it does
    not keep the volume's own mean.

    The range is fixed in config, never derived from the target volume; a
    per-volume range would smuggle back the mean this arm is meant to remove.
    """

    def _condition(self, generator, exp_cfg, rng):
        lo, hi = (float(b) for b in exp_cfg["uniform"]["bounds"])
        keys = sorted(generator.ds_spatial.keys())
        draws = rng.uniform(lo, hi, size=len(keys))
        phi_map = {}
        for key, phi in zip(keys, draws):
            generator.ds_spatial[key]['phi'] = float(phi)
            phi_map[key] = float(phi)

        print(f"      uniform phi: bounds [{lo}, {hi}], "
              f"drawn mean {draws.mean():.4f}, sd {draws.std():.4f}, "
              f"range [{draws.min():.4f}, {draws.max():.4f}]")
        return phi_map


GENERATORS = {
    "vqvae_lookup": VqvaeLookupGenerator,
    "transformer_spatial_phi": TransformerSpatialPhi,
    "transformer_const_phi": TransformerConstPhi,
    "transformer_gaussian_phi": TransformerGaussianPhi,
    "transformer_uniform_phi": TransformerUniformPhi,
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', required=True,
                        choices=ec.generated_experiments())
    parser.add_argument('--ct', nargs='+', type=int, default=ec.ct_indices())
    parser.add_argument('--vol-dim', nargs='+', type=int,
                        default=ec.vol_dims())
    parser.add_argument('--force', action='store_true',
                        help='Regenerate even if output pickle exists')
    args = parser.parse_args()

    exp_cfg = ec.exp(args.experiment)
    # Create the per-model storage roots before anything writes into them.
    ec.ensure_scaffold()
    print(f"Output root: {ec.family_root(args.experiment)}")
    gen = GENERATORS[exp_cfg["generator"]]()
    seed_base = ec.seed_base()

    # Arm-level rollup of the conditioning search. The intervention
    # rate is a reported result, not just a diagnostic -- see config.yaml.
    arm_totals = {'n_cubes': 0, 'n_resampled': 0, 'n_escalated': 0,
                  'n_exhausted': 0, 'total_attempts': 0}

    for ct_idx in args.ct:
        np.random.seed(seed_base + ct_idx)
        torch.manual_seed(seed_base + ct_idx)

        print(f"\n{'='*60}\n{args.experiment} -- CT {ct_idx}\n{'='*60}")

        for vol_dim in args.vol_dim:
            out_path = ec.img_path(args.experiment, ct_idx, vol_dim)
            print(f"\n  Volume dimension: {vol_dim} ({vol_dim*64}^3)")
            if os.path.exists(out_path) and not args.force:
                print(f"  SKIP -- {out_path} exists (use --force)")
                continue

            gt_path = ec.img_path("GT", ct_idx, vol_dim)
            print(f"  Loading originals from {gt_path}")
            with open(gt_path, "rb") as f:
                pp_data = pickle.load(f)

            sample_indices, num_realizations = ec.sampling(vol_dim)
            results = {}

            for sample_idx in sample_indices:
                img_sample = pp_data[sample_idx]["original"]
                print(f"\n    Sample {sample_idx}/{sample_indices[-1]} "
                      f"(CT {ct_idx}, vol_dim={vol_dim})")

                results[sample_idx] = {
                    "original": img_sample.astype(bool),
                    "generate": [],
                    # Per-realization record: the phi actually requested and
                    # realized for every cube, plus any cubes that collapsed.
                    # Downstream diagnostics read this instead of re-deriving
                    # conditioning fidelity from the volumes.
                    "meta": [],
                }

                for real_idx in range(num_realizations):
                    print(f"      Realization {real_idx}/{num_realizations-1}"
                          " ...", flush=True)
                    rng = np.random.default_rng(
                        [seed_base, ct_idx, vol_dim, sample_idx, real_idx])
                    volume, meta = gen.realize(
                        img_sample, vol_dim, exp_cfg, rng)
                    results[sample_idx]["generate"].append(volume)
                    results[sample_idx]["meta"].append(meta)
                    n_bad = len((meta or {}).get('collapsed', {}))
                    print(f"      done. phi_orig="
                          f"{np.mean(img_sample.astype(bool)):.4f}, "
                          f"phi_gen={np.mean(volume):.4f}, collapsed={n_bad}")
                    for k, v in (meta or {}).get('rejection_stats', {}).items():
                        if k in arm_totals:
                            arm_totals[k] += v

            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            print(f"\n    Saving to {out_path}")
            with open(out_path, "wb") as f:
                pickle.dump(results, f)
            print(f"    Saved. Keys: {list(results.keys())}")

            # Sidecar with just the conditioning records. The main pickle is
            # gigabytes of volumes; diagnostics only want these few hundred
            # floats per realization, so they should not have to load it.
            meta_path = ec.meta_path(args.experiment, ct_idx, vol_dim)
            with open(meta_path, "wb") as f:
                pickle.dump({s: results[s]["meta"] for s in results}, f)
            print(f"    Saved meta sidecar: {meta_path}")

    if arm_totals['n_cubes']:
        n = arm_totals['n_cubes']
        print(f"\n{'='*60}\nPorosity conditioning search -- {args.experiment}\n"
              f"{'='*60}")
        print(f"  cubes generated : {n}")
        print(f"  resampled       : {arm_totals['n_resampled']} "
              f"({100*arm_totals['n_resampled']/n:.1f}%)")
        print(f"  escalated       : {arm_totals['n_escalated']} "
              f"({100*arm_totals['n_escalated']/n:.1f}%)")
        print(f"  exhausted       : {arm_totals['n_exhausted']} "
              f"({100*arm_totals['n_exhausted']/n:.1f}%)")
        print(f"  draws per cube  : {arm_totals['total_attempts']/n:.2f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
