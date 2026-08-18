"""Loader for lpu3dnet/eval/config.yaml -- the single source of truth for every
experiment parameter, arm name and storage path of the evaluation pipeline.

Needs only pyyaml + stdlib, so it works in both environments (PNM and two-point).

Library usage:
    from lpu3dnet.eval import exp_config as ec
    cfg = ec.cfg()                        # full config dict
    ec.experiment_names()                 # every arm, GT included
    ec.generated_experiments()            # arms this pipeline generates (active)
    ec.checkpoints()                      # {'epoch_vqgan', 'epoch_transformer'}
    ec.rejection()                        # porosity-search parameters, or None
    ec.exp('stitched')                    # one arm's config dict
    ec.label('GT')                        # legend label
    ec.phys_path('GT', ct, vol_dim)       # resolved pickle path
    ec.load_phys('stitched', 0, 6)        # loaded physics results
    ec.load_img('stitched', 0, 6)         # loaded generation pickle
    ec.load_two_p('stitched', 0, 6)       # loaded two-point pickle
    ec.has_data('stitched')               # any simulated result at all?

Storage roots (see config.yaml `paths:`), all under RESULTS_ROOT:
    ec.gt_data_dir()                      # .../GT_data
    ec.family_root('stitched')            # .../vqvae_25_data
    ec.transformer_data_dir()             # .../transformer_50_data
    ec.shared_dir()                       # .../shared
    ec.ensure_scaffold()                  # makedirs the roots before writing

CLI usage (for shell scripts):
    python -m lpu3dnet.eval.exp_config --list generated
    python -m lpu3dnet.eval.exp_config --get paths.shared
    python -m lpu3dnet.eval.exp_config --has-data stitched
"""

import argparse
import os
import pickle
import re

import yaml

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CONFIG_PATH = os.path.join(_THIS_DIR, "config.yaml")
_cfg = None

_ENV_DEFAULTS = {"RESULTS_ROOT": os.path.abspath("results")}


def cfg():
    """Load (once) and return the full config dict."""
    global _cfg
    if _cfg is None:
        with open(_CONFIG_PATH) as f:
            _cfg = yaml.safe_load(f)
    return _cfg


# ---------------------------------------------------------------------------
# Experiment accessors
# ---------------------------------------------------------------------------
def experiment_names():
    return list(cfg()["experiments"].keys())


def generated_experiments(include_inactive=False):
    """Names of experiments this pipeline generates data for (`source: generated`).

    Experiments carrying `active: false` are out of scope unless
    include_inactive=True.
    """
    return [n for n, e in cfg()["experiments"].items()
            if e.get("source") == "generated"
            and (include_inactive or e.get("active", True))]


def is_active(name):
    return bool(exp(name).get("active", True))


def exp(name):
    experiments = cfg()["experiments"]
    if name not in experiments:
        raise KeyError(
            f"Unknown experiment '{name}'. Valid: {list(experiments)}")
    return experiments[name]


def label(name, short=False):
    e = exp(name)
    if short:
        return e.get("label_short", e.get("label", name))
    return e.get("label", name)


# ---------------------------------------------------------------------------
# Short keys. Every arm carries a `key` (equal to its name in this config);
# report code refers to arms by key.
# ---------------------------------------------------------------------------
def method_keys():
    """All keys in config declaration order, inactive arms included."""
    return [e["key"] for e in cfg()["experiments"].values() if "key" in e]


def active_keys():
    """GT plus the keys of active generated arms, in config order."""
    in_scope = {key_of_name(n) for n in generated_experiments()}
    return [k for k in method_keys() if k == "GT" or k in in_scope]


def name_of_key(key):
    for n, e in cfg()["experiments"].items():
        if e.get("key") == key:
            return n
    raise KeyError(f"No experiment with key '{key}'. Valid: {method_keys()}")


def key_of_name(name):
    return exp(name)["key"]


def label_of_key(key, short=False):
    return label(name_of_key(key), short=short)


def primary_name():
    """The experiment this study makes its claims about (`primary: true`)."""
    for n, e in cfg()["experiments"].items():
        if e.get("primary"):
            return n
    for n, e in cfg()["experiments"].items():
        if e.get("role") == "ours":
            return n
    raise KeyError("No experiment marked primary or role: ours")


def primary_key():
    return key_of_name(primary_name())


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def _resolve(path):
    """Expand ${VAR} / $VAR from the environment (with defaults) and absolutise."""
    def sub(m):
        var = m.group(1) or m.group(2)
        val = os.environ.get(var, _ENV_DEFAULTS.get(var))
        if val is None:
            raise RuntimeError(
                f"Environment variable {var} is not set (needed by "
                f"lpu3dnet/eval/config.yaml path {path!r}); see .env.example")
        return val
    return os.path.abspath(os.path.expanduser(_ENV_RE.sub(sub, path)))


def _epoch_scoped(path):
    """Substitute {epoch_transformer}/{epoch_vqgan} from `checkpoints:`."""
    return path.format(**cfg()["checkpoints"])


def _path(key):
    # env vars first (their ${...} braces would confuse str.format), then epochs
    return _epoch_scoped(_resolve(cfg()["paths"][key]))


# Storage roots, one per model family. An experiment's `family` field selects
# which of these it reads and writes.
_FAMILY_PATH_KEY = {
    "gt": "gt_data",
    "transformer": "transformer_data",
    "vqvae": "vqvae_data",
}


def family_root(name):
    """Storage root for an experiment, resolved from its `family`."""
    family = exp(name).get("family")
    if family not in _FAMILY_PATH_KEY:
        raise KeyError(
            f"Experiment '{name}' has family {family!r}; expected one of "
            f"{sorted(_FAMILY_PATH_KEY)}")
    return _path(_FAMILY_PATH_KEY[family])


def gt_data_dir():
    return _path("gt_data")


def transformer_data_dir():
    return _path("transformer_data")


def vqvae_data_dir():
    return _path("vqvae_data")


def shared_dir():
    """Cross-arm derived artifacts (CK calibration, conditioning sweep)."""
    return _path("shared")


def ensure_scaffold():
    """Create the storage roots this run writes into."""
    roots = [gt_data_dir(), transformer_data_dir(), vqvae_data_dir(), shared_dir()]
    for d in roots:
        os.makedirs(d, exist_ok=True)
    return roots


def porosity_lookup_path():
    return _path("porosity_lookup")


def ck_calibration_dir():
    """GT 64^3 cube kabs dataset + Carman-Kozeny fit."""
    return _path("ck_calibration")


def calibration_dir():
    """Output of the search-off conditioning sweep."""
    return _path("calibration")


def ck():
    """Carman-Kozeny benchmark scope and sampling; see config.yaml `ck:`."""
    d = dict(cfg().get("ck") or {})
    if "raw_tif_dir" in d:
        d["raw_tif_dir"] = _resolve(d["raw_tif_dir"])
    return d


def _gt_paths(ct_idx, vol_dim):
    base = os.path.join(gt_data_dir(), f"sample_{ct_idx}")
    return {
        "img": os.path.join(base, f"img_gen_vol_{vol_dim}.pkl"),
        "phys": os.path.join(base, f"phys_results_{vol_dim}.pickle"),
        "two_p": os.path.join(base, f"two_p_data_{vol_dim}.pickle"),
    }


def _generated_paths(name, ct_idx, vol_dim):
    e = exp(name)
    prefix = e["file_prefix"]
    base = os.path.join(family_root(name), e["storage"], f"sample_{ct_idx}")
    return {
        "img": os.path.join(base, f"img_gen_{prefix}_vol_{vol_dim}.pkl"),
        "phys": os.path.join(base, f"phys_results_{prefix}_{vol_dim}.pickle"),
        "two_p": os.path.join(base, f"two_p_data_{prefix}_{vol_dim}.pickle"),
        # Conditioning record (phi_req / phi_fed / attempts per cube), written
        # as a sidecar so diagnostics need not unpickle multi-GB volume files.
        "meta": os.path.join(base, f"meta_{prefix}_{vol_dim}.pkl"),
    }


def _paths(name, ct_idx, vol_dim):
    if exp(name)["source"] == "gt":
        return _gt_paths(ct_idx, vol_dim)
    return _generated_paths(name, ct_idx, vol_dim)


def img_path(name, ct_idx, vol_dim):
    return _paths(name, ct_idx, vol_dim)["img"]


def phys_path(name, ct_idx, vol_dim):
    return _paths(name, ct_idx, vol_dim)["phys"]


def two_p_path(name, ct_idx, vol_dim):
    return _paths(name, ct_idx, vol_dim)["two_p"]


def meta_path(name, ct_idx, vol_dim):
    """Conditioning-record sidecar. Only generated experiments have one."""
    if exp(name)["source"] != "generated":
        raise KeyError(f"'{name}' is not a generated arm and has no meta")
    return _generated_paths(name, ct_idx, vol_dim)["meta"]


# ---------------------------------------------------------------------------
# Loaders (raise FileNotFoundError if missing -- callers guard as needed)
# ---------------------------------------------------------------------------
def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_img(name, ct_idx, vol_dim):
    return _load(img_path(name, ct_idx, vol_dim))


def load_phys(name, ct_idx, vol_dim):
    return _load(phys_path(name, ct_idx, vol_dim))


def load_two_p(name, ct_idx, vol_dim):
    return _load(two_p_path(name, ct_idx, vol_dim))


def has_data(name):
    """True when any simulated result exists for an experiment."""
    for ct_idx in ct_indices():
        for vol_dim in vol_dims():
            if os.path.exists(phys_path(name, ct_idx, vol_dim)):
                return True
    return False


# ---------------------------------------------------------------------------
# Scope shortcuts
# ---------------------------------------------------------------------------
def ct_indices():
    return list(cfg()["ct_indices"])


def vol_dims():
    return list(cfg()["vol_dims"])


def sampling(vol_dim):
    """Return (sample_indices, num_realizations) for a vol_dim."""
    s = cfg()["sampling"][vol_dim]
    return list(range(s["samples"])), s["realizations"]


def seed_base():
    return cfg()["seed_base"]


def voxel_size():
    """Micro-CT resolution in metres. Pass to every Pnm_sim call."""
    return float(cfg()["voxel_size_m"])


def checkpoints():
    """{'epoch_vqgan': int, 'epoch_transformer': int}."""
    return dict(cfg()["checkpoints"])


def rejection():
    """Porosity-search parameters, or None when disabled.

    None passes straight through to Block_generator_compare(rejection=...),
    whose default of None is the single-draw code path.
    """
    rej = cfg().get("rejection")
    if not rej or not rej.get("enabled", False):
        return None
    return dict(rej)


def phi_floor(stitched=False):
    """Lowest porosity a cube may be asked for (see config.yaml `generation:`)."""
    gen = cfg().get("generation") or {}
    key = "phi_floor_stitched" if stitched else "phi_floor"
    return float(gen.get(key, 0.05))


def calibration():
    """Scope of the search-off conditioning sweep (config.yaml `calibration:`)."""
    return dict(cfg().get("calibration") or {})


def manuscript():
    """Headline scope used by the summary reports."""
    return dict(cfg()["manuscript"])


# ---------------------------------------------------------------------------
# CLI (used by scripts/*.sh)
# ---------------------------------------------------------------------------
def _get_dotted(key):
    resolved = {
        "paths.gt_data": gt_data_dir,
        "paths.shared": shared_dir,
        "paths.transformer_data": transformer_data_dir,
        "paths.vqvae_data": vqvae_data_dir,
        "paths.porosity_lookup": porosity_lookup_path,
        "paths.ck_calibration": ck_calibration_dir,
        "paths.calibration": calibration_dir,
    }
    if key in resolved:
        return resolved[key]()
    node = cfg()
    for part in key.split("."):
        node = node[part]
    return node


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list",
                        choices=["all", "generated", "generated-inactive"],
                        help="Print experiment names, one per line")
    parser.add_argument("--get", metavar="DOTTED.KEY",
                        help="Print a config value, e.g. paths.shared")
    parser.add_argument("--has-data", metavar="EXPERIMENT",
                        help="Print yes/no: does this arm have simulated data")
    args = parser.parse_args()
    if args.list == "all":
        print("\n".join(experiment_names()))
    elif args.list == "generated":
        print("\n".join(generated_experiments()))
    elif args.list == "generated-inactive":
        print("\n".join(generated_experiments(include_inactive=True)))
    elif args.get:
        print(_get_dotted(args.get))
    elif args.has_data:
        print("yes" if has_data(args.has_data) else "no")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
