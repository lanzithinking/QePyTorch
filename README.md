# Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch <img src="QePyTorch.PNG" alt="Logo" style="height: 1em; vertical-align: middle;">

---
[![Test Suite](https://github.com/lanzithinking/qepytorch/actions/workflows/run_test_suite.yml/badge.svg)](https://github.com/lanzithinking/qepytorch/actions/workflows/run_test_suite.yml)
[![Documentation Status](https://readthedocs.org/projects/qepytorch/badge/?version=latest)](https://qepytorch.readthedocs.io/en/latest/?badge=latest)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Conda](https://img.shields.io/conda/v/conda-forge/qpytorch.svg)](https://anaconda.org/conda-forge/qpytorch)
[![PyPI](https://img.shields.io/pypi/v/qpytorch.svg)](https://pypi.org/project/qpytorch)

Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch is a Python package for Q-exponential process ([QEP](https://papers.nips.cc/paper_files/paper/2023/file/e6bfdd58f1326ff821a1b92743963bdf-Paper-Conference.pdf)) implemented using PyTorch and built upon [GPyTorch](https://gpytorch.ai). Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch is designed to facilitate creating scalable, flexible, and modular QPE models.

Different from GPyTorch for Gaussian process (GP) models, Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch focuses on QEP, which generalizes GP by allowing flexible regularization on function spaces through a parameter $q>0$ and embraces GP as a special case with $q=2$. QEP is proven to be superior than GP in modeling inhomogeneous objects with abrupt changes or sharp contrast for $q<2$ [[Li et al (2023)]](https://papers.nips.cc/paper_files/paper/2023/hash/e6bfdd58f1326ff821a1b92743963bdf-Abstract-Conference.html).
Inherited from GPyTorch, Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch has an efficient and scalable implementation by taking advantage of numerical linear algebra library [LinearOperator](https://github.com/cornellius-gp/linear_operator) and improved GPU utilization.


<!--
Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch features ...
-->

**New in v0.3: the consistent Q-exponential process.** The q-exponential distributions are now defined as Gaussian scale mixtures $\mathbf u=\boldsymbol\mu+\mathbf L\mathbf z/\sqrt{\xi}$, $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I)$, whose mixing law $\xi\sim F_q$ depends only on $q\in(0,2]$ and not on the dimension. Their marginals and conditionals stay in the same family, so QEP is a genuine (Kolmogorov-consistent) stochastic process, and all models, likelihoods, priors and variational objects use it. The QEP of v0.2 (Li et al., 2023), now called the legacy QEP, remains available in `qpytorch.legacy`, which mirrors the layout of `qpytorch` with the same class names (e.g. `qpytorch.legacy.distributions.MultivariateQExponential`, `qpytorch.legacy.likelihoods.QExponentialLikelihood`, `qpytorch.legacy.variational.CholeskyVariationalDistribution`); `qep = qpytorch.legacy if legacy else qpytorch` switches a whole model between the two. Version 0.3 is synchronized with GPyTorch 1.15.2.

Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch is meant as a platform for models built on the consistent QEP. Besides the exact, variational, deep and latent-variable QEP models, it provides the mixing law $F_q$ and its tilts (`QExponentialMixing`: densities, moments, quadrature rules, KL divergences, tables of $`\log M_\nu(\rho)`$), exact samplers of $\xi\sim F_q$ (rejection-free gamma/beta products for rational $q/2$, e.g. $1/\xi\sim\mathrm{Exp}(\text{mean }8)$ for $q=1$), and **local mixing**: one mixing variable per group of basis coefficients (`LocalQExponential`), with cosine and wavelet bases, a gradient frame (mixing of the differences between neighbouring cells, in 1-D and 2-D), the covariance-preserving map $`\theta=\Lambda^{1/2}\mathbf T z`$ that keeps the covariance of the GP, and groupings in the physical domain (windows, wavelet orientations) and in the spectral domain (frequency bands, scales) (`qpytorch.utils.local_mixing`), and linear models fitted by MAP, variational Bayes or Gibbs sampling (`LocalQEPLinearModel`).


## Tutorials, Examples, and Documentation

See [**documentation**](https://qepytorch.readthedocs.io/en/stable/) on how to construct various QEP models in Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch.

## Installation

**Requirements**:
- Python >= 3.10
- PyTorch >= 2.0
- GPyTorch >= 1.15.2
- NumPy < 2 with PyTorch < 2.3 (e.g. on Intel Macs, where PyTorch stops at 2.2.2); NumPy 2 works with PyTorch >= 2.3

#### Stable Version

Install Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch using pip or conda:

```bash
pip install qpytorch
conda install qpytorch
```

(To use packages globally but install Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch as a user-only package, use `pip install --user` above.)

#### Latest Version

To upgrade to the latest version, run

```bash
pip install --upgrade git+https://github.com/lanzithinking/qepytorch.git
```

#### from source (for development)

If you are contributing a pull request, it is best to perform a manual installation:

```sh
git clone https://github.com/lanzithinking/qepytorch.git
cd qepytorch
# either
pip install -e .[dev,docs,examples,keops,pyro,test]  # keops and pyro are optional
# or
conda env create -f env_install.yaml # installed in the environment qpytorch
```

<!--
#### ArchLinux Package
**Note**: Experimental AUR package. For most users, we recommend installation by conda or pip.
-->
<!--
Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch is also available on the [ArchLinux User Repository](https://wiki.archlinux.org/index.php/Arch_User_Repository) (AUR).
You can install it with an [AUR helper](https://wiki.archlinux.org/index.php/AUR_helpers), like [`yay`](https://aur.archlinux.org/packages/yay/), as follows:
-->
<!--
```bash
yay -S python-qpytorch
```
To discuss any issues related to this AUR package refer to the comments section of
[`python-qpytorch`](https://aur.archlinux.org/packages/python-qpytorch/).
-->

## Citing Us

If you use Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch, please cite the following paper:
> [Li, Shuyi, Michael O'Connor, and Shiwei Lan. "Bayesian Learning via Q-Exponential Process." In Advances in Neural Information Processing Systems (2023).](https://papers.nips.cc/paper_files/paper/2023/hash/e6bfdd58f1326ff821a1b92743963bdf-Abstract-Conference.html)
```
@inproceedings{li2023QEP,
  title={Bayesian Learning via Q-Exponential Process},
  author={Li, Shuyi, Michael O'Connor, and Shiwei Lan},
  booktitle={Advances in Neural Information Processing Systems},
  year={2023}
}
```

## Contributing

See the contributing guidelines [CONTRIBUTING.md](https://github.com/lanzithinking/qepytorch/blob/main/CONTRIBUTING.md)
for information on submitting issues and pull requests.


## The Team

Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch is primarily maintained by:
- [Shiwei Lan](https://math.la.asu.edu/~slan) (Arizona State University)

Thanks to the following contributors including (but not limited to)
- Shuyi Li,
Guangting Yu,
Zhi Chang,
Chukwudi Paul Obite,
Keyan Wu,
and many more!

<!--
## Acknowledgements
Development of Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch is supported by.
-->

## License

Q<sup style="font-size: 0.5em;">&#9428;</sup>PyTorch is [MIT licensed](https://github.com/lanzithinking/qepytorch/blob/main/LICENSE).
