"""Download pretrained checkpoints from the Hugging Face Hub.

The Hub stores the weights under `vqvae/` and `transformer/`, the same layout the
pipeline reads, so each file is placed at the same relative path under $CKPT_ROOT:

    Hub                                     ->  local
    vqvae/vqgan_epoch_25.pth                ->  $CKPT_ROOT/vqvae/vqgan_epoch_25.pth
    transformer/transformer_epoch_50.pth    ->  $CKPT_ROOT/transformer/transformer_epoch_50.pth

Usage:
    python scripts/download_checkpoints.py                  # both, into $CKPT_ROOT
    python scripts/download_checkpoints.py --model vqvae    # just the VQVAE
    python scripts/download_checkpoints.py --dest ./ckpt    # explicit destination
    python scripts/download_checkpoints.py --verify         # re-check hashes only

The repo is public; no Hugging Face account or token is required.
"""
import argparse
import hashlib
import os
import shutil
import sys

REPO_ID = "topazy/vqvae_transformer_onearthenergy"

# (path on the Hub, path under $CKPT_ROOT, sha256, size in bytes)
# Hashes were verified at upload time against the local originals.
FILES = {
    "vqvae": (
        "vqvae/vqgan_epoch_25.pth",
        os.path.join("vqvae", "vqgan_epoch_25.pth"),
        "b8f3d1d5279568950df5dac08d572ccffc25c7872800d0ec35b8fa41f6a9c94f",
        709995690,
    ),
    "transformer": (
        "transformer/transformer_epoch_50.pth",
        os.path.join("transformer", "transformer_epoch_50.pth"),
        "465e54d53562cfabeda82d19c6aff2ca20c2a17daf6ee5da307929194b82f420",
        753691186,
    ),
}


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def resolve_dest(dest):
    if dest:
        return os.path.abspath(dest)
    env = os.environ.get("CKPT_ROOT")
    if env:
        return os.path.abspath(os.path.expandvars(os.path.expanduser(env)))
    sys.exit(
        "CKPT_ROOT is not set and --dest was not given.\n"
        "Set it in your .env (see .env.example), export it, or pass --dest PATH."
    )


def human(n):
    return f"{n / 1e6:.0f} MB"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["vqvae", "transformer", "all"], default="all",
                    help="which checkpoint to fetch (default: all)")
    ap.add_argument("--dest", default=None,
                    help="destination root (default: $CKPT_ROOT)")
    ap.add_argument("--verify", action="store_true",
                    help="only verify files already present; download nothing")
    ap.add_argument("--force", action="store_true",
                    help="re-download even if the file is present and valid")
    args = ap.parse_args()

    dest = resolve_dest(args.dest)
    wanted = list(FILES) if args.model == "all" else [args.model]
    total = sum(FILES[k][3] for k in wanted)
    print(f"destination : {dest}")
    print(f"repo        : {REPO_ID}")
    if not args.verify:
        print(f"downloading : {', '.join(wanted)}  (~{human(total)})\n")
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            sys.exit("huggingface_hub is required:  pip install huggingface_hub")

    failed = []
    for key in wanted:
        hub_path, local_rel, want_hash, want_size = FILES[key]
        target = os.path.join(dest, local_rel)

        if os.path.exists(target) and not args.force:
            print(f"[{key}] present, verifying {local_rel} ...")
            if os.path.getsize(target) == want_size and sha256(target) == want_hash:
                print(f"[{key}] OK  {local_rel}")
                continue
            if args.verify:
                print(f"[{key}] FAILED  {local_rel} (hash/size mismatch)")
                failed.append(key)
                continue
            print(f"[{key}] mismatch -- re-downloading")
        elif args.verify:
            print(f"[{key}] MISSING  {local_rel}")
            failed.append(key)
            continue

        print(f"[{key}] downloading {hub_path} ({human(want_size)}) ...")
        cached = hf_hub_download(repo_id=REPO_ID, filename=hub_path)

        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(cached, target)

        if sha256(target) != want_hash:
            print(f"[{key}] FAILED  checksum mismatch after download")
            failed.append(key)
        else:
            print(f"[{key}] OK  {target}")

    if failed:
        sys.exit(f"\n{len(failed)} checkpoint(s) failed: {', '.join(failed)}")
    print("\nAll checkpoints verified.")
    if not args.verify:
        print(f"Set CKPT_ROOT={dest} (or add it to .env) before running the pipeline.")


if __name__ == "__main__":
    main()
