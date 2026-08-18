from setuptools import setup, find_packages

setup(
    name="lpu3dnet",
    version="1.0.0",
    description="VQ-VAE + transformer assembly of porosity-conditioned 3D porous media beyond the training scale",
    author="Zihan Ren",
    author_email="zihanren.ds@gmail.com",
    url="https://github.com/ZihanRen/vqvae_transformer_newenergy",
    license="MIT",
    packages=find_packages(exclude=("tests",)),
    package_data={"lpu3dnet": ["config/*.yaml", "eval/config.yaml"]},
    include_package_data=True,
    python_requires=">=3.9",
    install_requires=[
        "torch",
        "torchinfo",
        "omegaconf",
        "PyYAML",
        "numpy",
        "scipy",
        "scikit-image",
        "tifffile",
        "tqdm",
        "porespy",
        "openpnm",
    ],
)
