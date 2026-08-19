# vqvae_transformer_newenergy

A VQ-VAE + transformer model that generates 3D porous rock microstructure far beyond
its training scale, conditioned on a spatial porosity field. A VQ-VAE tokenizes
64³ micro-CT sub-volumes into discrete codebook tokens; an autoregressive
transformer then assembles token sets sub-volume by sub-volume under a
per-sub-volume porosity condition, extending pore connectivity across block
boundaries. Trained on 128³ windows (2×2×2 sub-volumes), the model generates
volumes of 192³–576³ voxels and beyond, which are validated for absolute
permeability with pore-network modelling against the real scans.

This repository contains the training pipeline and the evaluation pipeline.
Pretrained weights are on the Hugging Face Hub, the micro-CT data on NETL's Energy
Data eXchange (see below).

## Background

Transport properties such as permeability depend on how pores connect across a
volume, not only on how much pore space there is. The toy experiment below makes
the point: a 2D porous medium at porosity 0.30 is (A) intact, (D) cut into 100
patches and reshuffled, and (C, F) solved patch by patch. The intact domain
percolates and has a finite permeability (B); the reshuffled domain — same
porosity, the very same local tiles — has no spanning path and zero permeability
(E); and three quarters of the isolated patches do not percolate at all (F).
Predicting macroscopic permeability therefore needs a medium whose spatial
continuity is preserved across patch boundaries, evaluated at the full domain
scale.

![Why permeability cannot be predicted from small patches alone](docs/figures/scale_continuity.png)

Micro-CT scans give a faithful pore geometry but only for a few small samples, and
generative models that reconstruct pore structure at the scan's own field of view
inherit that limit. The model here treats a 64³ sub-volume as the unit of
structure and learns how neighbouring units continue into each other, so a
large medium can be assembled from many units while each unit is steered by the
porosity requested at its location:

![Two-stage VQ-VAE / transformer framework](docs/figures/architecture.png)

(a) A 128³ training volume is split into 64³ sub-volumes with grid coordinates
(i, j, k). (b) A 3D CNN encoder compresses each sub-volume into latent vectors that
are quantized to the nearest entries of a learned codebook (3000 × 256); the
sub-volume's porosity is measured alongside. (c) The transformer is trained on
sequences of 2³ token sets with their porosities and predicts each next token
set (64 tokens at once). (d) Predicted token sets are decoded back to 64³
sub-volumes and tiled to the target grid (i_max, j_max, k_max), which is chosen
at inference and may be much larger than the training window.

![VQ-VAE tokenization stage](docs/figures/vqvae_tokenization.png)

The same trained model generates at any grid size; below are orthogonal
cross-sections of generated media at 64³ (one sub-volume), 128³ (the training
window), 512³ and 768³ voxels (1,728 sub-volumes), and a comparison of assembled
volumes with the ground-truth scans whose porosity maps they were conditioned on:

<p align="center"><img src="docs/figures/multiscale_generation.png" width="55%"></p>

![Assembled volumes vs ground truth at 384^3 and 576^3](docs/figures/assembled_vs_ground_truth.png)

The evaluation pipeline compares four generation arms against ground truth by
pore-network permeability at three assembly scales. Conditioning on the real
porosity field (Spatial) or on the volume's mean porosity alone (Global)
reproduces absolute permeability far better than stitching independent VQ-VAE
sub-volumes (Stitched) or assembling with uninformative porosity
(Unconstrained):

<p align="center"><img src="docs/figures/kabs_ablation.png" width="70%"></p>

```
Stage 1 - VQ-VAE (train once, freeze)
  64^3 binary sub-volume -> 3D CNN encoder -> 4^3 x 256 latent -> codebook (3000 x 256)
                         -> 64 tokens -> 3D CNN decoder -> 64^3 reconstruction

Stage 2 - conditional transformer (nanoGPT, 12 layers, 12 heads, width 1080)
  [SOS set | token set 1 | ... ] + porosity per token set -> next token set (64 tokens at once)
  sliding 2x2x2 attention window over a D^3 grid of sub-volumes -> D*64 voxel volume
```

## Repository layout

```
lpu3dnet/
  config/         dataset.yaml, vqgan.yaml, transformer.yaml (+ load_cfg)
  modules/        encoder, decoder, codebook, nanoGPT blocks
  frame/          VQGAN and Transformer models
  data/           crop_patches.py (patch extraction), tokenize.py (VQ-VAE encoding)
  train/          dataset loaders, train_vqgan.py, train_transformer.py
  inference/      block_generation.py: sliding-window assembly + porosity-constraint search
  physics/        pnm.py (OpenPNM pore-network simulation), image.py (Otsu segmentation)
  eval/           config-driven evaluation study
    config.yaml   arms, scales, seeds, search parameters, storage layout
    exp_config.py / metrics.py       path resolution and result extraction
    generation/   build_gt_samples, build_porosity_lookup, generate, calibrate_phi_conditioning
    simulation/   run_simulation (kabs, Euler number, drainage kr/keff)
    two_point/    run_two_pt (S2(r), PoreSpy 2.x environment)
    ck/           Carman-Kozeny benchmark on GT 64^3 cubes
    report_ablation.py, report_run_summary.py
scripts/          download_checkpoints.py, train.sh, run_eval.sh
tests/            test_conditioning_search.py
docs/figures/     figures used in this README
```

## Installation

Two Python 3.9 environments are used because the pore-network code targets
OpenPNM 2.8 / PoreSpy 1.3 while the two-point correlation uses PoreSpy 2.3:

```bash
# environment 1: training, generation, PNM, Carman-Kozeny, reports
python -m venv env1 && . env1/bin/activate
pip install -r requirements.txt && pip install -e .

# environment 2: two-point correlation only
python -m venv env2 && . env2/bin/activate
pip install -r requirements-two-point.txt && pip install -e .
```

Paths are read from environment variables (`DATA_ROOT`, `CKPT_ROOT`,
`RESULTS_ROOT`, plus the two interpreters for the shell scripts). Copy
`.env.example` to `.env`, edit it, and `set -a; . ./.env; set +a` before running
`python -m ...` commands; `scripts/*.sh` source `.env` themselves.

## Data

Micro-CT scans of the Lower Mt. Simon Sandstone / Eau Claire Formation from the
One Earth Energy Well #1 (Illinois Basin), acquired at NETL on a Zeiss Xradia
scanner at **3.7564 µm/voxel**, are public on NETL's Energy Data eXchange
(Crandall et al. 2023, [DOI 10.2172/1963265](https://doi.org/10.2172/1963265)).
The pipeline expects the six segmented scans (636 × 656 × 636 voxels, 8-bit,
255 = pore) as `$DATA_ROOT/main_vol/main_{0..5}.tif`:

| CT index | Depth (ft) | Bulk porosity | Role |
|---|---|---|---|
| 0 | 6344 | 0.15 | held-out test |
| 1 | 6348 | 0.20 | held-out test |
| 2 | 6356.9 | 0.16 | training |
| 3 | 6371.9 | 0.19 | training |
| 4 | 6420 | 0.14 | training |
| 5 | 6481.5 | 0.09 | training |

## Checkpoints

Pretrained weights are hosted on the Hugging Face Hub:
**[topazy/vqvae_transformer_onearthenergy](https://huggingface.co/topazy/vqvae_transformer_onearthenergy)**
(public, MIT — no account or token required).

| File | Model | Size |
|---|---|---|
| `vqvae/vqgan_epoch_25.pth` | VQ-VAE, epoch 25 | 710 MB |
| `transformer/transformer_epoch_50.pth` | Transformer, epoch 50 | 754 MB |

Download both into `$CKPT_ROOT` (needs `pip install -r requirements-download.txt`):

```bash
python scripts/download_checkpoints.py                 # both
python scripts/download_checkpoints.py --model vqvae   # one at a time
python scripts/download_checkpoints.py --verify        # check an existing install
```

The script verifies each file's sha256 and is safe to re-run — an existing,
valid checkpoint is verified rather than fetched again. Afterwards:

```
$CKPT_ROOT/
├── vqvae/vqgan_epoch_25.pth
└── transformer/transformer_epoch_50.pth
```

These are the checkpoints the evaluation pipeline was run with. Epoch 50 is not
the lowest-loss transformer checkpoint — training continued well past it — it is
the checkpoint the evaluation pipeline was run with (`lpu3dnet/eval/config.yaml`
`checkpoints:`).

## Training pipeline

```bash
# 1. crop training patches (20^3 = 8000 per scan at either setting)
python -m lpu3dnet.data.crop_patches --size 64  --stride 28 --out sub_vol        # VQ-VAE
python -m lpu3dnet.data.crop_patches --size 128 --stride 25 --out sub_vol_large  # transformer
# 2. train the VQ-VAE (scans 2-5; batch 20, Adam 5e-4, codebook-loss warm-up) -> $CKPT_ROOT/vqvae
python -m lpu3dnet.train.train_vqgan
# 3. tokenize the 128^3 windows with the epoch-25 VQ-VAE -> $DATA_ROOT/tokens, $DATA_ROOT/cond
python -m lpu3dnet.data.tokenize --epoch 25
# 4. train the transformer (batch 32, AdamW 2e-4, wd 0.01) -> $CKPT_ROOT/transformer
python -m lpu3dnet.train.train_transformer
```
or `bash scripts/train.sh [crop|vqvae|tokenize|transformer]`. Both trainers accept
`--epochs N` and `--max-steps N` for smoke runs. Training was done on a single
NVIDIA RTX A6000.

Each 128³ window yields 8 token sets of 64 tokens (512 positions); the transformer
is trained on the sequence shifted by one token set with a start-of-sequence set
prepended, and the loss is 0.95·CE(all positions) + 0.05·CE(last token set). The
conditioning value of a token set is the porosity of its VQ-VAE reconstruction.

## Inference

`lpu3dnet/inference/block_generation.py` assembles a `D×D×D` grid of 64³
sub-volumes with (D−1)³ overlapping 2×2×2 attention windows: the first window
generates its eight members from the SOS set (the corner cube by sequential
drafting), every later window generates one new sub-volume conditioned on up to
seven generated neighbours. Each step samples all 64 tokens of a set
independently (temperature 1, top-k 2), decodes them, and segments the decoder
output with a two-class Otsu threshold. `Block_generator_compare` conditions each
sub-volume on the porosity map of a reference volume and, when
`rejection=` is given (parameters in `lpu3dnet/eval/config.yaml`), redraws a
sub-volume until its realized porosity is within `tol` of the request, moving the
conditioning value by a damped residual; collapsed draws (near-solid or
near-void) are rejected outright. `Block_generator_stochastic` generates freely
from a caller-supplied porosity field.

## Evaluation pipeline

Four arms are compared against ground truth at 192³, 384³ and 576³ on all six
scans (`lpu3dnet/eval/config.yaml`):

| arm | what it does | manuscript label |
|---|---|---|
| `spatial` | every sub-volume conditioned on its true porosity (ours) | Spatial |
| `stitched` | no transformer: independent VQ-VAE decode of the porosity-nearest token set | Stitched |
| `unconstrained` | per-sub-volume porosity i.i.d. uniform on [0.02, 0.40] | Unconstrained |
| `global` | per-sub-volume porosity i.i.d. Gaussian (σ 0.12) on the volume mean | Global |

```bash
python -m lpu3dnet.eval.generation.build_gt_samples          # GT target volumes from the raw scans
python -m lpu3dnet.eval.generation.build_porosity_lookup     # token lookup for the stitched arm
python -m lpu3dnet.eval.generation.generate --experiment spatial      # and stitched / unconstrained / global
python -m lpu3dnet.eval.simulation.run_simulation --experiment GT     # and each arm: kabs, Euler, kr/keff
python -m lpu3dnet.eval.two_point.run_two_pt --experiment GT          # environment 2; and each arm
python -m lpu3dnet.eval.ck.build_phi_frame && python -m lpu3dnet.eval.ck.simulate_gt_cubes \
  && python -m lpu3dnet.eval.ck.fit_ck && python -m lpu3dnet.eval.ck.predict_ck   # Carman-Kozeny benchmark
python -m lpu3dnet.eval.report_run_summary && python -m lpu3dnet.eval.report_ablation
```
or `bash scripts/run_eval.sh [gt|lookup|generate|simulate|two_point|ck|report]`.
Every step is idempotent (existing outputs are skipped; `--force` redoes them),
and results land under `$RESULTS_ROOT` grouped by the model that produced them
(`GT_data/`, `transformer_50_data/`, `vqvae_25_data/`, `shared/`).

Absolute permeability is computed with OpenPNM (SNOW extraction, Stokes flow
along axis 0) at 3.7564 µm/voxel and reported in millidarcy; the Euler number,
porosity, drainage relative/effective permeability and the two-point
correlation come from the same volumes. `calibrate_phi_conditioning.py`
measures the raw model's conditioning fidelity with the search off; the
Carman–Kozeny scripts fit `k = A φ³/(1−φ)²` once on GT 64³ cubes of the training
scans and predict volume-scale permeability from the same porosity field the
transformer receives. A 576³ PNM simulation takes several minutes and ~13 GB of
RAM; `scripts/run_eval.sh` fans simulations out with `MAX_JOBS`.

## Tests

```bash
python tests/test_conditioning_search.py     # porosity-search logic with the model stubbed out (~1 s)
```

## License and credits

Code and weights are released under the MIT License (see `CITATION.cff` for how
to cite the software). The transformer follows Karpathy's nanoGPT; pore-network
simulation uses OpenPNM and PoreSpy.
