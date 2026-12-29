from setuptools import setup

setup(
    name="reassemblenet",
    packages=["reassemblenet"],
    install_requires=["blobfile>=1.0.5", "torch", "tqdm"],
)
