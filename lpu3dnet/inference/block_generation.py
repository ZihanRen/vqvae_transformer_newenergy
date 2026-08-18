"""Sliding-window autoregressive assembly of 64^3 sub-volumes into large volumes.

Two generators share the same machinery (2x2x2 attention windows over a
volume_dimension^3 grid of 64^3 sub-volumes, SOS-seeded corner cube, multi-token
sampling, VQ-VAE decoding + Otsu segmentation):

* Block_generator_stochastic  -- free generation; per-sub-volume porosity is drawn
  at random and may be overwritten by the caller in `ds_spatial`.
* Block_generator_compare     -- conditioned on the per-sub-volume porosity map of a
  reference volume `img`, with the optional iterative porosity-constraint search
  (`rejection=` dict, see lpu3dnet/eval/config.yaml `rejection:`).

Checkpoints are read from <CKPT_ROOT>/vqvae/vqgan_epoch_{E}.pth and
<CKPT_ROOT>/transformer/transformer_epoch_{E}.pth.
"""
import os

import porespy as ps
import torch

from lpu3dnet.frame import vqgan
from lpu3dnet.frame import transformer
from lpu3dnet.physics import image as img_process

img_prc = img_process.Image_process()

VQVAE_SUBDIR = "vqvae"
TRANSFORMER_SUBDIR = "transformer"


def checkpoint_paths(cfg_dataset, epoch_vqgan, epoch_transformer):
    root = cfg_dataset.checkpoints.PATH
    return (os.path.join(root, VQVAE_SUBDIR, f'vqgan_epoch_{epoch_vqgan}.pth'),
            os.path.join(root, TRANSFORMER_SUBDIR, f'transformer_epoch_{epoch_transformer}.pth'))


class Block_generator_stochastic:
    def __init__(self,
                 cfg_dataset,
                 cfg_vqgan,
                 cfg_transformer,
                 epoch_vqgan,
                 epoch_transformer,
                 device,
                 total_features=64,
                 patch_num=8,
                 volume_dimension = 3):

        # model initialization
        self.epoch_vqgan = epoch_vqgan
        self.epoch_transformer = epoch_transformer

        self.device = device
        vqgan_path, transformer_path = checkpoint_paths(cfg_dataset, self.epoch_vqgan, self.epoch_transformer)

        self.model_vqgan = vqgan.VQGAN(cfg_vqgan)
        self.model_transformer = transformer.Transformer(cfg_transformer)

        self.model_vqgan.load_checkpoint(vqgan_path)
        self.model_transformer.load_checkpoint(transformer_path)

        self.model_vqgan = self.model_vqgan.to(device)
        self.model_transformer = self.model_transformer.to(device)

        self.model_transformer.eval()
        self.model_vqgan.eval()

        self.total_features = total_features
        self.patch_num = patch_num

        self.sos_token = cfg_transformer.train.sos_token
        self.sos_tokens = torch.ones(1, self.total_features) * self.sos_token
        self.sos_tokens = self.sos_tokens.long().to(self.device)

        # some results 
        self.ds_spatial = None
        self.windows_idx = None

        self.window_size = 2   # attention window of 2x2x2 sub-volumes (the 128^3 training window)
        self.volume_dimension = volume_dimension 

        # initialize data structure
        self.generate_sliding_windows()
        self.init_ds_spatial_info()


  
    

    def generate_sliding_windows(self, window_size=2):
        """
        Generates coordinates for sliding windows in a 3D cubic volume.
        Args:
        - volume_dimension: The size of the cubic volume
        - window_size: The size of the sliding attention window (default is 2 for a 2x2x2 window)
        
        Returns:
        - A list of lists, where each inner list contains tuples of (i, j, k) coordinates
        for all points within a window.
        e.g. (3,3,3) ijk here are absolute coordinates of the window
        """

        self.windows_idx = []

        # Traverse the 3D volume
        for i in range(self.volume_dimension - window_size + 1):
            for j in range(self.volume_dimension - window_size + 1):
                for k in range(self.volume_dimension - window_size + 1):
                    # Initialize the current window's list of coordinates
                    current_window = []
                    
                    # Populate the current window with coordinates
                    for di in range(window_size):
                        for dj in range(window_size):
                            for dk in range(window_size):
                                current_window.append((i+di, j+dj, k+dk))
                    
                    # Add the current window's coordinates to the main list
                    self.windows_idx.append(current_window)

    
    def init_ds_spatial_info(self,phi_small=0.11,phi_large=0.4):
        self.ds_spatial = {}
        for i in range(self.volume_dimension):
            for j in range(self.volume_dimension):
                for k in range(self.volume_dimension):
                    # store spatial info
                    self.ds_spatial[(i, j, k)] = {}
                    phi_gen = torch.rand(1) * (phi_large - phi_small) + phi_small
                    self.ds_spatial[(i, j, k)]['phi'] = phi_gen.item()
                    self.ds_spatial[(i, j, k)]['token'] = None
                    self.ds_spatial[(i, j, k)]['z'] = None
                    self.ds_spatial[(i, j, k)]['cond'] = None
                    self.ds_spatial[(i, j, k)]['img'] = None
                    self.ds_spatial[(i, j, k)]['img_raw'] = None


    def expand_cond_single(self,cond_base):
        cond_flatten = cond_base.unsqueeze(0).expand(self.total_features, -1)
        return cond_flatten.unsqueeze(0).float()


    def gen_img_from_z(self,z):
        with torch.no_grad():
            img = self.model_vqgan.decode(z)
            img = img_prc.clean_img(img)[0]
        return img

    def decode_raw(self, z):
        """Return raw float decoder output (no binarization) as numpy (64,64,64)."""
        with torch.no_grad():
            img = self.model_vqgan.decode(z)
        return img.detach().cpu().numpy()[0][0]

    def generate_token(self,token_input,cond_input,top_k,temperature):

        cond_input = cond_input[:,:,0].unsqueeze(2)

        token_nxt = self.model_transformer.model.sample(
            token_input,
            cond_input,
            temperature=temperature,
            top_k=top_k,
            features_num=self.total_features
            )

        return token_nxt


    def init_with_dummy(self,repeat=2,top_k=12,temperature=1):
        '''
        repeat 1 time, no dummy at all
        repeat 2 times, the second generation (conditioned to original) will be the first tokens
        repeat 3 times, the third generation will be the first token
        '''

        # set up constant cond info
        phi = self.ds_spatial[(0,0,0)]['phi']
        cond_vec = torch.tensor([phi, 0, 0, 0]).to(self.device)
        cond_vec = self.expand_cond_single(cond_vec)
        cond_list = []
        token_list = [self.sos_tokens]
        # dummy generation
        for _ in range(repeat):
            cond_list.append(cond_vec)
            cond_input = torch.cat(cond_list,dim=1)
            token_input = torch.cat(token_list,dim=1)
            token_nxt = self.generate_token(token_input,cond_input,top_k=top_k,temperature=temperature)
            token_list.append(token_nxt)
        
        z_current = self.model_vqgan.tokens_to_z(token_list[-1],total_features_vec_num=self.total_features)
        self.ds_spatial[(0,0,0)]['cond'] = cond_vec
        self.ds_spatial[(0,0,0)]['z'] = z_current
        self.ds_spatial[(0,0,0)]['token'] = token_list[-1]
        self.ds_spatial[(0,0,0)]['img'] = self.gen_img_from_z(z_current)
        self.ds_spatial[(0,0,0)]['img_raw'] = self.decode_raw(z_current)

        # return accumulative dummy tokens and cond info - ignoring the last one (which is the first token)
        return token_list[:-1],cond_list[:-1]


    def generate_block_per_window(self,slide_window_idx,first_window,temperature=1,top_k=4,repeat=2):

        # input: slide window idx: list of ijk in certain attention window
        # output: updated ds_spatial
        # token and condition list initialization
        if first_window:
            # len(cond_list) + 1 = len(token_list)
            token_list, cond_list = self.init_with_dummy(repeat=repeat)
        else:
            token_list = [self.sos_tokens]
            cond_list = []


        flat_idx = 0

        # create normalized ijk condition vector
        for i in range(self.window_size):
            for j in range(self.window_size):
                for k in range(self.window_size):
                    # get absolute
                    abs_ijk = slide_window_idx[flat_idx]


                    if self.ds_spatial[abs_ijk]['token'] is not None:
                        cond_vec = self.ds_spatial[abs_ijk]['cond'].clone()
                        token_current = self.ds_spatial[abs_ijk]['token'].clone()
                        cond_list.append(cond_vec)
                        token_list.append(token_current)
                        flat_idx += 1
                        continue # no need for inference


                    phi = self.ds_spatial[abs_ijk]['phi']
                    # generate conditional informatino
                    cond_vec = torch.tensor([phi, i, j, k]).to(self.device)
                    cond_vec = self.expand_cond_single(cond_vec)

                    # add current conditioanl vector
                    cond_list.append(cond_vec)
                    cond_input = torch.cat(cond_list[-self.patch_num:], dim=1)

                    # aggregate previous tokens
                    token_input = torch.cat(token_list[-self.patch_num:], dim=1)
                    token_nxt = self.generate_token(token_input,cond_input,top_k=top_k,temperature=temperature)

                    # evaluate image quality first
                    z_current = self.model_vqgan.tokens_to_z(token_nxt,total_features_vec_num=self.total_features)
                    img_tmp = self.gen_img_from_z(z_current)

                    # write into data structure
                    token_list.append(token_nxt)
                    self.ds_spatial[abs_ijk]['token'] = token_nxt
                    self.ds_spatial[abs_ijk]['cond'] = cond_vec
                    self.ds_spatial[abs_ijk]['z'] = z_current
                    self.ds_spatial[abs_ijk]['img'] = img_tmp
                    self.ds_spatial[abs_ijk]['img_raw'] = self.decode_raw(z_current)

                    flat_idx += 1

    def generate_block(self,temperature=1,top_k=4,repeat=2):
        # temperature and top_k are not designed for dummy sampling
        # only for general transformer generation
        first_window = True
        for idx in range(len(self.windows_idx)):
            slide_window_idx = self.windows_idx[idx]
            self.generate_block_per_window(slide_window_idx,first_window,temperature=temperature,top_k=top_k,repeat=repeat)
            first_window = False


    



class Block_generator_compare:
    def __init__(self,
                 cfg_dataset,
                 cfg_vqgan,
                 cfg_transformer,
                 epoch_vqgan,
                 epoch_transformer,
                 device,
                 img,
                 total_features=64,
                 patch_num=8,
                 volume_dimension = 3,
                 rejection=None,
                 phi_floor=0.05):

        # model initialization
        self.epoch_vqgan = epoch_vqgan
        self.epoch_transformer = epoch_transformer
        self.img = img
        # Lowest porosity a cube may be asked for; patchify_img() clips to it.
        # Defaults to the historical 0.05 so existing callers are unaffected.
        self.phi_floor = phi_floor
        print("The shape of comparing image is {}".format(img.shape))

        # Gradual porosity conditioning. None (the default) disables it
        # entirely and reproduces the original single-draw code path, so
        # existing callers are unaffected unless they opt in.
        # See lpu3dnet/eval/config.yaml `rejection:` for the parameters.
        self.rejection = rejection
        self.rejection_stats = None



        self.device = device
        vqgan_path, transformer_path = checkpoint_paths(cfg_dataset, self.epoch_vqgan, self.epoch_transformer)

        self.model_vqgan = vqgan.VQGAN(cfg_vqgan)
        self.model_transformer = transformer.Transformer(cfg_transformer)

        self.model_vqgan.load_checkpoint(vqgan_path)
        self.model_transformer.load_checkpoint(transformer_path)

        self.model_vqgan = self.model_vqgan.to(device)
        self.model_transformer = self.model_transformer.to(device)

        self.model_transformer.eval()
        self.model_vqgan.eval()

        self.total_features = total_features
        self.patch_num = patch_num

        self.sos_token = cfg_transformer.train.sos_token
        self.sos_tokens = torch.ones(1, self.total_features) * self.sos_token
        self.sos_tokens = self.sos_tokens.long().to(self.device)

        # some results 
        self.ds_spatial = None
        self.windows_idx = None

        self.window_size = 2   # attention window of 2x2x2 sub-volumes (the 128^3 training window)
        self.volume_dimension = volume_dimension 

        # initialize data structure
        self.generate_sliding_windows()
        self.init_ds_spatial_info()
        self.patchify_img()

  

    def patchify_img(self):

        assert self.img.shape[0] == 64*self.volume_dimension

        # segment images into 64^3 cubic voxels in 2*2*2 spatial grid
        for i in range(self.volume_dimension):
            for j in range(self.volume_dimension):
                for k in range(self.volume_dimension):
                    subset_image = self.img[i*64:(i+1)*64, j*64:(j+1)*64, k*64:(k+1)*64]
                    key_idx = (i, j, k)
                    self.ds_spatial[key_idx]['img_original'] = subset_image
                    porosity = ps.metrics.porosity(subset_image)
                    # Floor on what the model is ASKED for. This exists because
                    # a target the generator cannot render is worse than a
                    # slightly wrong one -- but it is a bias in the input, not
                    # the model, and it is invisible downstream because phi_req
                    # is recorded as the floored value. Keep it as low as the
                    # generator can actually serve. See config.yaml
                    # `generation.phi_floor`.
                    porosity = max(porosity, self.phi_floor)
                    self.ds_spatial[key_idx]['phi'] = porosity


    def generate_sliding_windows(self, window_size=2):
        """
        Generates coordinates for sliding windows in a 3D cubic volume.
        Args:
        - volume_dimension: The size of the cubic volume
        - window_size: The size of the sliding attention window (default is 2 for a 2x2x2 window)
        
        Returns:
        - A list of lists, where each inner list contains tuples of (i, j, k) coordinates
        for all points within a window.
        e.g. (3,3,3) ijk here are absolute coordinates of the window
        """

        self.windows_idx = []

        # Traverse the 3D volume
        for i in range(self.volume_dimension - window_size + 1):
            for j in range(self.volume_dimension - window_size + 1):
                for k in range(self.volume_dimension - window_size + 1):
                    # Initialize the current window's list of coordinates
                    current_window = []
                    
                    # Populate the current window with coordinates
                    for di in range(window_size):
                        for dj in range(window_size):
                            for dk in range(window_size):
                                current_window.append((i+di, j+dj, k+dk))
                    
                    # Add the current window's coordinates to the main list
                    self.windows_idx.append(current_window)

    
    def init_ds_spatial_info(self):
        self.ds_spatial = {}
        for i in range(self.volume_dimension):
            for j in range(self.volume_dimension):
                for k in range(self.volume_dimension):
                    # store spatial info
                    self.ds_spatial[(i, j, k)] = {}
                    # 'phi' is what was ASKED for and is never rewritten;
                    # 'phi_fed' is what the model was actually conditioned on,
                    # which the search moves in either direction.
                    self.ds_spatial[(i, j, k)]['phi'] = None
                    self.ds_spatial[(i, j, k)]['phi_fed'] = None
                    self.ds_spatial[(i, j, k)]['token'] = None
                    self.ds_spatial[(i, j, k)]['z'] = None
                    self.ds_spatial[(i, j, k)]['cond'] = None
                    self.ds_spatial[(i, j, k)]['img'] = None
                    self.ds_spatial[(i, j, k)]['phi_gen'] = None
                    self.ds_spatial[(i, j, k)]['n_attempts'] = None
                    self.ds_spatial[(i, j, k)]['n_escalation_steps'] = None
                    self.ds_spatial[(i, j, k)]['exhausted'] = None
        self.rejection_stats = {
            'enabled': self.rejection is not None,
            'n_cubes': 0,
            'n_resampled': 0,      # cubes that needed more than one draw
            'n_escalated': 0,      # cubes whose conditioning value was moved
            'n_exhausted': 0,      # cubes still off target when the budget ran out
            'total_attempts': 0,
        }



    def expand_cond_single(self,cond_base):
        cond_flatten = cond_base.unsqueeze(0).expand(self.total_features, -1)
        return cond_flatten.unsqueeze(0).float()


    def gen_img_from_z(self,z):
        with torch.no_grad():
            img = self.model_vqgan.decode(z)
            img = img_prc.clean_img(img)[0]
        return img

    def generate_token(self,token_input,cond_input,top_k,temperature):

        cond_input = cond_input[:,:,0].unsqueeze(2)
        token_nxt = self.model_transformer.model.sample(
            token_input,
            cond_input,
            temperature=temperature,
            top_k=top_k,
            features_num=self.total_features
            )

        return token_nxt


    # -----------------------------------------------------------------
    # Porosity conditioning by search
    #
    # ONE criterion, at every porosity: the realized phi of a cube must be
    # within `tol` of what was ASKED. Otherwise the cube is redrawn and the
    # value being conditioned on is corrected toward whatever closes the gap.
    # The search finds the right conditioning value per cube, so no threshold
    # has to declare in advance where the model is trustworthy, and nothing
    # needs re-measuring when the checkpoint changes.
    #
    # The correction is the measured residual, damped: asked 0.30, rendered
    # 0.24 -> gap 0.06 -> the next rung moves by `damping` x 0.06. `damping`
    # and averaging over `draws_per_step` exist because one draw is noisy
    # (sd 0.026 at low phi, 0.076 at high); correcting by the full residual
    # of a single sample oscillates.
    #
    # solid_max / void_min are a separate, non-negotiable guard: a cube that
    # is entirely solid or entirely void is not porous medium whatever was
    # asked for. They are NOT redundant with `tol` -- for a target below
    # `tol`, a fully solid cube would pass the error test on its own.
    #
    # Collapsed draws are rejected and kept OUT of the genuine residual
    # average: their ~0.9 "residual" is a glitch, not an error measurement,
    # and averaging one in moves phi_fed by up to damping x 0.9 -- measured
    # at epoch 50, that one step lands phi_fed at 0, where the model only
    # produces more collapse and the clip pins it there for the budget. Only
    # when an ENTIRE rung collapses (no genuine signal exists) does the
    # search move on collapse residuals, and then by a capped step
    # (_COLLAPSE_STEP_CAP): a gradual walk toward the collapse's opposite
    # until the model produces porous medium again. On exhaustion the cube
    # keeps the BEST non-collapsed draw seen; if every draw collapsed, the
    # closest collapse (for a near-solid target that is the near-correct
    # solid block, never the permeability-inflating void).
    #
    # WHAT THIS COSTS: |phi_gen - phi_req| is <= tol by construction, so it
    # describes this setting rather than the model. Conditioning fidelity must
    # be claimed from the search-OFF sweep in
    # lpu3dnet/eval/generation/calibrate_phi_conditioning.py.
    # -----------------------------------------------------------------
    def _make_cond(self, phi, i, j, k):
        cond_vec = torch.tensor([phi, i, j, k]).to(self.device)
        return self.expand_cond_single(cond_vec)

    def _collapsed_draw(self, phi_gen):
        """A draw that rendered no porous medium at all (solid or void).

        Collapsed draws are rejected by the guard and excluded from the
        genuine residual average that steers phi_fed: their ~0.9 "error" is a
        glitch, not a measurement of how far off the model is, and one of
        them in the average slams phi_fed toward 0 -- where this model only
        produces more collapse, so the search can never climb back out. They
        steer only when a whole rung collapses, via a capped step (see the
        section comment above).
        """
        r = self.rejection
        return phi_gen < r['solid_max'] or phi_gen > r['void_min']

    def _acceptable(self, phi_req, phi_gen):
        if self._collapsed_draw(phi_gen):
            return False              # not porous medium, whatever was asked
        return abs(phi_gen - phi_req) <= self.rejection['tol']

    def _record_cube(self, key, phi_req, phi_fed, phi_gen,
                     attempts, steps, exhausted):
        d = self.ds_spatial[key]
        d['phi_fed'] = phi_fed
        d['phi_gen'] = phi_gen
        d['n_attempts'] = attempts
        d['n_escalation_steps'] = steps
        d['exhausted'] = exhausted
        s = self.rejection_stats
        s['n_cubes'] += 1
        s['total_attempts'] += attempts
        if attempts > 1:
            s['n_resampled'] += 1
        if steps > 0:
            s['n_escalated'] += 1
        if exhausted:
            s['n_exhausted'] += 1

    # Largest move phi_fed may make on a rung where EVERY draw collapsed.
    # Collapse residuals are ~0.9, so an uncapped damped step would slam
    # phi_fed across the whole porosity axis in one move; capped, the search
    # walks gradually toward the collapse's opposite until it re-enters a
    # region where the model produces porous medium again.
    _COLLAPSE_STEP_CAP = 0.05

    def _next_phi_fed(self, phi_fed, residuals, r, cap=None):
        """Damped secant step toward closing the measured porosity gap.

        `residuals` are (phi_req - phi_gen) for the draws at the current rung.
        Averaging them and damping the correction keeps a single noisy draw
        from throwing the search around. Clipped to a valid porosity.
        """
        step = r['damping'] * (sum(residuals) / len(residuals))
        if cap is not None:
            step = max(-cap, min(cap, step))
        return min(1.0, max(0.0, phi_fed + step))

    def _sample_cube(self, token_input, cond_list, phi_req, ijk,
                     top_k, temperature):
        """Draw one cube, searching for the conditioning value that lands it
        within `tol` of phi_req.

        `cond_list` already ends with this cube's conditioning vector; each
        correction replaces that last entry in place. `token_input` is fixed
        across retries -- this cube's token has not been appended yet.

        Returns (token, z, img, cond_vec, phi_fed, phi_gen, attempts, steps,
        exhausted).
        """
        i, j, k = ijk
        r = self.rejection
        phi_fed = phi_req
        attempts = 0
        steps = 0
        exhausted = False
        residuals = []
        # Best draw seen, kept as the fallback on exhaustion:
        # (|err|, token, z, img, cond, phi_fed, phi_gen). `best` only admits
        # non-collapsed draws; `best_any` admits every draw and matters when
        # ALL draws collapsed (measured on CT 5 at epoch 50 for phi_req below
        # ~0.05): picking the closest collapse keeps the near-correct SOLID
        # block (real rock there has phi ~0.005) instead of whichever of
        # solid/void the 60th draw happened to be -- a void block silently
        # inflates permeability. `exhausted` still flags the cube either way.
        best = None
        best_any = None
        collapsed_residuals = []
        # Sampling width, escalated on all-collapse rungs. With the default
        # top_k=2 a context whose two most likely tokens both encode void
        # yields void on every draw no matter what phi is fed (measured on
        # CT 5 at epoch 50: 60/60 void draws). Widening top_k is the only
        # lever that reaches off-mode tokens; acceptance still enforces the
        # tol and collapse guards, so wider draws only ever help.
        tk = top_k

        while True:
            cond_input = torch.cat(cond_list[-self.patch_num:], dim=1)
            token = self.generate_token(token_input, cond_input,
                                        top_k=tk, temperature=temperature)
            z = self.model_vqgan.tokens_to_z(
                token, total_features_vec_num=self.total_features)
            img = self.gen_img_from_z(z)
            attempts += 1
            phi_gen = img_prc.phi(img)

            if r is None or self._acceptable(phi_req, phi_gen):
                break
            err = abs(phi_gen - phi_req)
            if best_any is None or err < best_any[0]:
                best_any = (err, token, z, img, cond_list[-1],
                            phi_fed, phi_gen)
            if not self._collapsed_draw(phi_gen):
                if best is None or err < best[0]:
                    best = (err, token, z, img, cond_list[-1],
                            phi_fed, phi_gen)
                residuals.append(phi_req - phi_gen)
            else:
                collapsed_residuals.append(phi_req - phi_gen)
            if attempts >= r['max_total_attempts']:
                exhausted = True
                keep = best if best is not None else best_any
                _, token, z, img, best_cond, phi_fed, phi_gen = keep
                cond_list[-1] = best_cond
                break
            if len(residuals) >= r['draws_per_step']:
                phi_fed = self._next_phi_fed(phi_fed, residuals, r)
                residuals, collapsed_residuals = [], []
                steps += 1
                cond_list[-1] = self._make_cond(phi_fed, i, j, k)
            elif (not residuals
                    and len(collapsed_residuals) >= r['draws_per_step']):
                # A whole rung of collapse: no genuine error signal exists,
                # so follow the collapse's opposite direction gently (capped)
                # and widen the sampling until the model re-enters
                # porous-medium territory.
                phi_fed = self._next_phi_fed(phi_fed, collapsed_residuals, r,
                                             cap=self._COLLAPSE_STEP_CAP)
                collapsed_residuals = []
                steps += 1
                tk = min(16, tk * 2)
                cond_list[-1] = self._make_cond(phi_fed, i, j, k)

        return (token, z, img, cond_list[-1], phi_fed, phi_gen,
                attempts, steps, exhausted)


    def init_with_dummy(self,repeat=2,top_k=12,temperature=1):
        '''
        repeat 1 time, no dummy at all
        repeat 2 times, the second generation (conditioned to original) will be the first tokens
        repeat 3 times, the third generation will be the first token
        '''

        # set up constant cond info
        #
        # This is the cold-start corner cube (0,0,0): it is generated from the
        # SOS token with no spatial context, and it seeds every volume. It is
        # the least reliable cube in the whole grid (measured at ~12.5%
        # degenerate at epoch 50), so the same search applies here. A
        # retry re-runs the whole dummy-repeat loop, since the repeats are what
        # produce the kept token.
        phi_req = self.ds_spatial[(0,0,0)]['phi']
        r = self.rejection
        phi_fed = phi_req
        attempts = 0
        steps = 0
        exhausted = False
        residuals = []
        # Same fallback as _sample_cube: best non-collapsed draw on
        # exhaustion, closest collapse if every draw collapsed.
        best = None
        best_any = None
        collapsed_residuals = []

        while True:
            cond_vec = self._make_cond(phi_fed, 0, 0, 0)
            cond_list = []
            token_list = [self.sos_tokens]
            # dummy generation
            for _ in range(repeat):
                cond_list.append(cond_vec)
                cond_input = torch.cat(cond_list,dim=1)
                token_input = torch.cat(token_list,dim=1)
                token_nxt = self.generate_token(token_input,cond_input,top_k=top_k,temperature=temperature)
                token_list.append(token_nxt)

            z_current = self.model_vqgan.tokens_to_z(token_list[-1],total_features_vec_num=self.total_features)
            img_current = self.gen_img_from_z(z_current)
            attempts += 1
            phi_gen = img_prc.phi(img_current)

            if r is None or self._acceptable(phi_req, phi_gen):
                break
            err = abs(phi_gen - phi_req)
            if best_any is None or err < best_any[0]:
                best_any = (err, token_list, cond_list, z_current,
                            img_current, cond_vec, phi_fed, phi_gen)
            if not self._collapsed_draw(phi_gen):
                if best is None or err < best[0]:
                    best = (err, token_list, cond_list, z_current,
                            img_current, cond_vec, phi_fed, phi_gen)
                residuals.append(phi_req - phi_gen)
            else:
                collapsed_residuals.append(phi_req - phi_gen)
            if attempts >= r['max_total_attempts']:
                exhausted = True
                keep = best if best is not None else best_any
                (_, token_list, cond_list, z_current, img_current,
                 cond_vec, phi_fed, phi_gen) = keep
                break
            if len(residuals) >= r['draws_per_step']:
                phi_fed = self._next_phi_fed(phi_fed, residuals, r)
                residuals, collapsed_residuals = [], []
                steps += 1
            elif (not residuals
                    and len(collapsed_residuals) >= r['draws_per_step']):
                # All-collapse rung: capped step toward the collapse's
                # opposite (see _sample_cube).
                phi_fed = self._next_phi_fed(phi_fed, collapsed_residuals, r,
                                             cap=self._COLLAPSE_STEP_CAP)
                collapsed_residuals = []
                steps += 1

        self.ds_spatial[(0,0,0)]['cond'] = cond_vec
        self.ds_spatial[(0,0,0)]['z'] = z_current
        self.ds_spatial[(0,0,0)]['token'] = token_list[-1]
        self.ds_spatial[(0,0,0)]['img'] = img_current
        self._record_cube((0,0,0), phi_req, phi_fed, phi_gen,
                          attempts, steps, exhausted)

        # return accumulative dummy tokens and cond info - ignoring the last one (which is the first token)
        return token_list[:-1],cond_list[:-1]


    def generate_block_per_window(self,slide_window_idx,first_window,temperature=1,top_k=4,repeat=2):

        # input: slide window idx: list of ijk in certain attention window
        # output: updated ds_spatial
        # token and condition list initialization
        if first_window:
            # len(cond_list) + 1 = len(token_list)
            token_list, cond_list = self.init_with_dummy(repeat=repeat)
        else:
            token_list = [self.sos_tokens]
            cond_list = []

        
        flat_idx = 0

        # create normalized ijk condition vector
        for i in range(self.window_size):
            for j in range(self.window_size):
                for k in range(self.window_size):
                    # get absolute
                    abs_ijk = slide_window_idx[flat_idx]
                    

                    if self.ds_spatial[abs_ijk]['token'] is not None:
                        cond_vec = self.ds_spatial[abs_ijk]['cond'].clone()
                        token_current = self.ds_spatial[abs_ijk]['token'].clone()
                        cond_list.append(cond_vec)
                        token_list.append(token_current)
                        flat_idx += 1
                        continue # no need for inference
                    

                    
                    phi_req = self.ds_spatial[abs_ijk]['phi']
                    # generate conditional informatino
                    cond_vec = self._make_cond(phi_req, i, j, k)

                    # add current conditioanl vector
                    cond_list.append(cond_vec)

                    # aggregate previous tokens. This is fixed across retries:
                    # the cube's own token is not appended until it is accepted.
                    token_input = torch.cat(token_list[-self.patch_num:], dim=1)

                    (token_nxt, z_current, img_tmp, cond_vec, phi_fed, phi_gen,
                     attempts, steps, exhausted) = self._sample_cube(
                        token_input, cond_list, phi_req, (i, j, k),
                        top_k=top_k, temperature=temperature)

                    # write into data structure
                    token_list.append(token_nxt)
                    self.ds_spatial[abs_ijk]['token'] = token_nxt
                    self.ds_spatial[abs_ijk]['cond'] = cond_vec
                    self.ds_spatial[abs_ijk]['z'] = z_current
                    self.ds_spatial[abs_ijk]['img'] = img_tmp
                    self._record_cube(abs_ijk, phi_req, phi_fed, phi_gen,
                                      attempts, steps, exhausted)

                    flat_idx += 1
    
    def generate_block(self,temperature=1,top_k=2,repeat=3):
        # temperature and top_k are not designed for dummy sampling
        # only for general transformer generation
        first_window = True
        for idx in range(len(self.windows_idx)):
            slide_window_idx = self.windows_idx[idx]
            self.generate_block_per_window(slide_window_idx,first_window,temperature=temperature,top_k=top_k,repeat=repeat)
            first_window = False