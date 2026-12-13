#!/usr/bin/env python3

import io
import os
import re
import sys

from setuptools import find_packages, setup

REQUIRED_MAJOR = 3
REQUIRED_MINOR = 10

# Check for python version
if sys.version_info < (REQUIRED_MAJOR, REQUIRED_MINOR):
    error = (
        "Your version of python ({major}.{minor}) is too old. You need python >= {required_major}.{required_minor}."
    ).format(
        major=sys.version_info.major,
        minor=sys.version_info.minor,
        required_minor=REQUIRED_MINOR,
        required_major=REQUIRED_MAJOR,
    )
    sys.exit(error)


# Get version: qpytorch/version.py is its single source
def find_version(*file_paths):
    with io.open(os.path.join(os.path.dirname(__file__), *file_paths), encoding="utf8") as fp:
        version_file = fp.read()
    version_match = re.search(r"^__version__ = version = ['\"]([^'\"]*)['\"]", version_file, re.M)
    if version_match is None:
        raise RuntimeError("Unable to find the version string in " + os.path.join(*file_paths))
    return version_match.group(1)


readme = open("README.md").read()


torch_min = "2.0"
install_requires = [
    "mpmath>=0.19,<=1.3",  # avoid incompatibiltiy with torch+sympy with mpmath 1.4
    "scikit-learn",
    "scipy>=1.6.0",
    "linear_operator>=0.6.1",
    "gpytorch>=1.15.2",
    # PyTorch < 2.3 is built against NumPy 1.x and fails with NumPy 2 (PyTorch >= 2.3 supports both). The cap is
    # applied where pip can only install PyTorch <= 2.2.2: Intel Macs (macOS x86_64), for which PyTorch stopped
    # publishing wheels at 2.2.2. Elsewhere pip installs PyTorch >= 2.3 with any NumPy; an older PyTorch that is
    # already installed together with NumPy 2 is reported when qpytorch is imported (qpytorch/__init__.py).
    'numpy<2; sys_platform == "darwin" and platform_machine == "x86_64"',
]
# if recent dev version of PyTorch is installed, no need to install stable
try:
    import torch

    if torch.__version__ >= torch_min:
        install_requires = [">=".join(["torch", torch_min])] + install_requires
except ImportError:
    pass


# Run the setup
setup(
    name="qpytorch",
    version=find_version("qpytorch", "version.py"),
    description="An implementation of Q-Exponential Processes in Pytorch based on GPyTorch",
    long_description=readme,
    long_description_content_type="text/markdown",
    author="Shiwei Lan",
    url="https://lanzithinking.github.io/qepytorch/",
    author_email="lanzithinking@gmail.com",
    project_urls={
        "Documentation": "https://qepytorch.readthedocs.io",
        "Source": "https://github.com/lanzithinking/qepytorch/",
    },
    license="MIT",
    classifiers=["Development Status :: 5 - Production/Stable", "Programming Language :: Python :: 3"],
    packages=find_packages(exclude=["test", "test.*"]),
    python_requires=f">={REQUIRED_MAJOR}.{REQUIRED_MINOR}",
    install_requires=install_requires,
    extras_require={
        "dev": ["pre-commit", "setuptools_scm", "twine", "ufmt"],
        "docs": [
            "ipykernel<=6.17.1",
            "ipython<=8.6.0",
            "m2r2<=0.3.3.post2",
            "nbclient<=0.7.3",
            "nbformat<=5.8.0",
            "nbsphinx<=0.9.1",
            "lxml_html_clean",
            "pandoc<=3.0.0",
            "platformdirs<=3.2.0",
            "setuptools_scm<=7.1.0",
            "sphinx<=6.2.1",
            "sphinx_autodoc_typehints<=1.23.0",
            "sphinx_rtd_theme<0.5",
        ],
        "examples": ["ipython", "jupyter", "matplotlib", "scipy", "torchvision", "tqdm"],
        "keops": ["pykeops>=1.1.1"],
        "pyro": ["pyro-ppl>=1.8"],
        "test": ["flake8==4.0.1", "flake8-print==4.0.0", "pytest", "nbval"],
    },
    test_suite="test",
)
