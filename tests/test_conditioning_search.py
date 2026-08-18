"""Unit-test the porosity conditioning search without loading any model.

Builds a Block_generator_compare via object.__new__ and stubs out the three
model calls (generate_token / tokens_to_z / gen_img_from_z) with a scripted
sequence of realized porosities, so we can assert exactly how many draws
happened and where the search moved the conditioning value to.

The scheme under test has ONE criterion at every porosity: |phi_gen - phi_req|
must be <= tol. There is no porosity-dependent branch to cover.

    python tests/test_conditioning_search.py
"""
import sys

import numpy as np
import torch

from lpu3dnet.inference import block_generation as B
from lpu3dnet.eval import exp_config as ec

# Round numbers so the arithmetic below is readable. The DEPLOYED values are
# exercised separately at the bottom of this file.
REJ = {
    'enabled': True,
    'tol': 0.02,
    'solid_max': 0.005,
    'void_min': 0.75,
    'draws_per_step': 2,
    'damping': 0.5,
    'max_total_attempts': 60,
}


def make_gen(phi_sequence, rejection=REJ):
    """phi_sequence: realized porosity each successive draw should produce."""
    g = object.__new__(B.Block_generator_compare)
    g.device = 'cpu'
    g.total_features = 64
    g.patch_num = 8
    g.volume_dimension = 1
    g.rejection = rejection
    g.init_ds_spatial_info()

    calls = {'n': 0, 'phi_fed_seen': []}

    def fake_generate_token(token_input, cond_input, top_k, temperature):
        # cond_input carries phi in channel 0; record what was conditioned on
        calls['phi_fed_seen'].append(float(cond_input[0, -1, 0]))
        calls.setdefault('top_k_seen', []).append(top_k)
        calls['n'] += 1
        return torch.zeros(1, 64).long()

    class FakeVQ:
        def tokens_to_z(self, token, total_features_vec_num):
            return token

    def fake_gen_img_from_z(z):
        i = min(calls['n'] - 1, len(phi_sequence) - 1)
        phi = phi_sequence[i]
        # build a 64^3 binary cube with exactly this porosity
        n = 64 ** 3
        flat = np.zeros(n, dtype=bool)
        flat[:int(round(phi * n))] = True
        return flat.reshape(64, 64, 64)

    g.generate_token = fake_generate_token
    g.model_vqgan = FakeVQ()
    g.gen_img_from_z = fake_gen_img_from_z
    g._calls = calls
    return g


def run_cube(g, phi_req):
    cond_vec = g._make_cond(phi_req, 0, 0, 0)
    cond_list = [cond_vec]
    token_input = torch.zeros(1, 64).long()
    return g._sample_cube(token_input, cond_list, phi_req, (0, 0, 0),
                          top_k=2, temperature=1)


def check(label, got, want):
    ok = 'PASS' if got == want else 'FAIL'
    print(f'  [{ok}] {label}: got {got}, want {want}')
    return got == want


fails = 0

print('\n1. Draw already inside tol -> one draw, no correction')
g = make_gen([0.30])
_, _, _, _, phi_fed, phi_gen, att, steps, exh = run_cube(g, 0.30)
fails += not check('attempts', att, 1)
fails += not check('steps', steps, 0)
fails += not check('phi_fed unchanged', round(phi_fed, 4), 0.30)
fails += not check('exhausted', exh, False)

print('\n2. The SAME criterion applies at high phi (no phi_low escape hatch)')
#    asked 0.30, got 0.20 -> off by 0.10, far outside tol -> must be redrawn.
#    The old scheme accepted this because 0.30 was above phi_low.
g = make_gen([0.20, 0.295])
*_, att, steps, exh = run_cube(g, 0.30)
fails += not check('attempts', att, 2)
fails += not check('exhausted', exh, False)

print('\n3. Undershoot and overshoot are treated identically')
#    Values are kept clear of the tol boundary on purpose: a 64^3 cube can only
#    represent porosity in steps of 1/262144, so a draw placed exactly at
#    +/- tol lands on either side of the test by ~1e-6 and the assertion would
#    be testing voxel rounding rather than the acceptance rule.
g = make_gen([0.285, 0.30])         # under by 0.015 -> inside tol, accepted
*_, att, _, _ = run_cube(g, 0.30)
fails += not check('undershoot within tol accepted', att, 1)
g = make_gen([0.315, 0.30])         # over by 0.015 -> inside tol, accepted
*_, att, _, _ = run_cube(g, 0.30)
fails += not check('overshoot within tol accepted', att, 1)
g = make_gen([0.25, 0.30])          # under by 0.05 -> outside, redrawn
*_, att, _, _ = run_cube(g, 0.30)
fails += not check('undershoot outside tol redrawn', att, 2)
g = make_gen([0.35, 0.30])          # over by 0.05 -> outside, redrawn
*_, att, _, _ = run_cube(g, 0.30)
fails += not check('overshoot outside tol redrawn', att, 2)

print('\n4. Correction is residual-driven and BIDIRECTIONAL')
#    asked 0.30, consistently rendering 0.20 -> gap +0.10, damping 0.5,
#    draws_per_step 2 -> phi_fed goes 0.30 -> 0.35
g = make_gen([0.20] * 2 + [0.30])
*_, phi_fed, _, att, steps, exh = run_cube(g, 0.30)
fails += not check('phi_fed corrected UP', round(phi_fed, 4), 0.35)
fails += not check('steps', steps, 1)
#    the reverse: rendering too HIGH must walk phi_fed DOWN.
g = make_gen([0.40] * 2 + [0.30])
*_, phi_fed, _, att, steps, exh = run_cube(g, 0.30)
fails += not check('phi_fed corrected DOWN', round(phi_fed, 4), 0.25)

print('\n5. Solid collapse is rejected even when it is inside tol')
#    asked 0.01 with tol 0.02: a fully solid cube is off by only 0.01, so the
#    error test alone would ACCEPT it. solid_max is what stops that.
g = make_gen([0.0, 0.011])
*_, phi_gen, att, steps, exh = run_cube(g, 0.01)
fails += not check('solid cube redrawn', att, 2)
fails += not check('accepted phi_gen', round(phi_gen, 4), 0.011)
fails += not check('exhausted', exh, False)

print('\n6. Void collapse is rejected at any target')
g = make_gen([0.90, 0.30])
*_, att, steps, exh = run_cube(g, 0.30)
fails += not check('attempts', att, 2)
fails += not check('exhausted', exh, False)

print('\n7. A target the model cannot reach exhausts and is recorded')
g = make_gen([0.60] * 100)
*_, phi_fed, phi_gen, att, steps, exh = run_cube(g, 0.10)
fails += not check('attempts', att, REJ['max_total_attempts'])
fails += not check('exhausted', exh, True)
fails += not check('search did move phi_fed', steps > 0, True)

print('\n8. phi_fed is clipped to a valid porosity')
#    asked 0.02, always rendering 0.90 -> huge negative residuals; phi_fed must
#    not run off below 0
g = make_gen([0.90] * 100)
*_, phi_fed, _, att, steps, exh = run_cube(g, 0.02)
fails += not check('phi_fed >= 0', phi_fed >= 0.0, True)
fails += not check('phi_fed <= 1', phi_fed <= 1.0, True)

print('\n9. rejection=None reproduces the single-draw legacy path')
g = make_gen([0.0], rejection=None)
*_, phi_fed, phi_gen, att, steps, exh = run_cube(g, 0.02)
fails += not check('attempts', att, 1)
fails += not check('steps', steps, 0)
fails += not check('exhausted', exh, False)

print('\n10. stats accumulate correctly')
g = make_gen([0.20] * 2 + [0.30])
res = run_cube(g, 0.30)
g._record_cube((0, 0, 0), 0.30, res[4], res[5], res[6], res[7], res[8])
s = g.rejection_stats
fails += not check('n_cubes', s['n_cubes'], 1)
fails += not check('n_resampled', s['n_resampled'], 1)
fails += not check('n_escalated', s['n_escalated'], 1)
fails += not check('n_exhausted', s['n_exhausted'], 0)
fails += not check('total_attempts', s['total_attempts'], 3)

print('\n14. Collapsed draws never slam phi_fed; at most a capped nudge')
#    asked 0.30, draws_per_step 2: two void collapses then a good draw. An
#    all-collapse rung takes a CAPPED 0.05 step (test 16); it must never take
#    the raw damped step -- before this fix the ~-0.69 residuals moved
#    phi_fed straight to 0, the fully degenerate zone, and the search could
#    never climb back out.
g = make_gen([0.985, 0.985, 0.295])
*_, phi_fed, phi_gen, att, steps, exh = run_cube(g, 0.30)
fails += not check('attempts', att, 3)
fails += not check('phi_fed nudged by cap only', round(phi_fed, 4), 0.25)
fails += not check('steps', steps, 1)
fails += not check('accepted phi_gen', round(phi_gen, 4), 0.295)
#    genuine (non-collapsed) residuals still steer as before: mixing one
#    collapse into [0.20, 0.20] must give the same step as [0.20, 0.20] alone.
g = make_gen([0.20, 0.985, 0.20, 0.30])
*_, phi_fed, _, att, steps, exh = run_cube(g, 0.30)
fails += not check('collapse skipped, real residuals kept', round(phi_fed, 4),
                   0.35)
fails += not check('steps', steps, 1)

print('\n15. Exhaustion keeps the BEST non-collapsed draw, not the last')
REJ_SHORT = dict(REJ, max_total_attempts=4)
#    asked 0.30, tol 0.02: all four draws miss, best is 0.36 (off by 0.06).
g = make_gen([0.40, 0.36, 0.50, 0.45], rejection=REJ_SHORT)
*_, phi_fed, phi_gen, att, steps, exh = run_cube(g, 0.30)
fails += not check('exhausted', exh, True)
fails += not check('kept best draw', round(phi_gen, 4), 0.36)
#    the trap case: last draw is a void collapse; the best draw must win.
g = make_gen([0.40, 0.36, 0.985, 0.985], rejection=REJ_SHORT)
*_, phi_gen, att, steps, exh = run_cube(g, 0.30)
fails += not check('best beats trailing collapse', round(phi_gen, 4), 0.36)
print('\n16. All-collapse rung walks phi_fed gently toward the exit')
#    asked 0.01, tol 0.02, draws_per_step 2: two void collapses give no
#    genuine residual, so the search takes a CAPPED (0.05) step in the
#    collapse's opposite direction instead of freezing (or slamming). Here
#    phi_fed walks 0.01 -> 0 (clip), where the model produces a genuine
#    0.008 draw -> accepted, err 0.002 <= tol. Before this fix the search
#    froze at phi_fed=0.01 drawing voids until the budget died.
g = make_gen([0.90, 0.90, 0.008])
*_, phi_fed, phi_gen, att, steps, exh = run_cube(g, 0.01)
fails += not check('converged, not exhausted', exh, False)
fails += not check('attempts', att, 3)
fails += not check('capped step taken', steps, 1)
fails += not check('phi_fed walked down (clipped at 0)', round(phi_fed, 4),
                   0.0)
fails += not check('accepted phi_gen', round(phi_gen, 4), 0.008)
#    the all-collapse rung also widens the sampling: with top_k=2 a context
#    whose two top tokens both encode void can never escape by redrawing.
fails += not check('top_k widened after collapse rung',
                   g._calls['top_k_seen'], [2, 2, 4])
#    a MIXED rung (one genuine draw present) must NOT take the collapse step:
#    two collapses accumulate but the genuine 0.26 residual is waiting for
#    its own full rung, so phi_fed stays put until then.
g = make_gen([0.90, 0.26, 0.90, 0.295])
*_, phi_fed, phi_gen, att, steps, exh = run_cube(g, 0.30)
fails += not check('mixed rung: attempts', att, 4)
fails += not check('mixed rung: no collapse step', steps, 0)
fails += not check('mixed rung: phi_fed unchanged', round(phi_fed, 4), 0.30)

#    degenerate worst case: every draw collapsed -> keep the CLOSEST collapse.
#    For a near-solid target that is the solid draw (physically near-correct;
#    the real rock there has phi ~0.005), never the void one, which would
#    silently inflate permeability. `exhausted` still flags the cube.
g = make_gen([0.985, 0.002, 0.985, 0.985], rejection=REJ_SHORT)
*_, phi_gen, att, steps, exh = run_cube(g, 0.01)
fails += not check('all-collapsed still exhausts', exh, True)
fails += not check('all-collapsed keeps closest (solid over void)',
                   round(phi_gen, 4), 0.002)

# ---------------------------------------------------------------------------
# Everything above uses the synthetic REJ fixture, whose round numbers make the
# arithmetic readable. These last cases load config.yaml directly, so a change
# to the DEPLOYED values cannot silently pass this file.
# ---------------------------------------------------------------------------
DEPLOYED = ec.rejection()

print('\n11. deployed config: one threshold, no porosity-dependent knobs')
print(f'      {DEPLOYED}')
fails += not check('enabled', DEPLOYED is not None, True)
fails += not check('tol is set', DEPLOYED.get('tol') is not None, True)
#    The whole point of the redesign: these must be GONE, not merely unused.
for gone in ('phi_low', 'escalate_max', 'escalate_step',
             'tol_over', 'tol_under', 'retries_per_step'):
    fails += not check(f'{gone} removed', gone in DEPLOYED, False)
#    tol must exceed solid_max, or the solid guard and the error test disagree
#    about what a near-zero target means.
fails += not check('tol > solid_max', DEPLOYED['tol'] > DEPLOYED['solid_max'],
                   True)

print('\n12. deployed config: no floor on what may be asked')
fails += not check('phi_floor is 0', ec.phi_floor(), 0.0)
fails += not check('stitched keeps its floor', ec.phi_floor(stitched=True), 0.05)

print('\n13. deployed config drives the same search')
g = make_gen([0.30 - DEPLOYED['tol'] * 2] * DEPLOYED['draws_per_step']
             + [0.30], rejection=DEPLOYED)
*_, phi_fed, phi_gen, att, steps, exh = run_cube(g, 0.30)
fails += not check('attempts', att, DEPLOYED['draws_per_step'] + 1)
fails += not check('steps', steps, 1)
fails += not check('phi_fed moved up', phi_fed > 0.30, True)
fails += not check('exhausted', exh, False)

print(f"\n{'ALL PASS' if fails == 0 else str(fails) + ' FAILURES'}")
sys.exit(1 if fails else 0)
