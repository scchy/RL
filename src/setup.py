from setuptools import find_namespace_packages, setup


setup(
    name="toyRL",
    version="0.1.0",
    description="Reproducible reinforcement learning algorithms and experiments",
    packages=find_namespace_packages(include=["RLAlgo*", "RLUtils*"]),
    install_requires=[
        "torch>=2.1.1,<3.0",
        "gymnasium>=0.29,<2.0",
        "numpy>=1.23,<2.0",
        "cloudpickle>=2.2.1,<4.0",
        "tqdm>=4.64,<5.0",
    ],
)
