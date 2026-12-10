% pymiediff-doc documentation master file, created by
% sphinx-quickstart on Wed Mar 12 10:38:15 2025.
% You can adapt this file completely to your liking, but it should at least
% contain the root `toctree` directive.

```{image} _static/pymiediff_logo-dark.png
:class: only-dark
```

```{image} _static/pymiediff_logo-light.png 
:class: only-light
```

```{eval-rst}
|
```

# Welcome to pyMieDiff
> pyTorch implementation of Mie theory

pyMieDiff is a [Mie scattering](https://en.wikipedia.org/wiki/Mie_scattering) toolkit for layered (core-shell, multishell) spherical (nano-)particles and homogeneous (single-material) infinite cylinders in a homogeneous, isotropic environment. Multilayer cylinders are not supported yet. 
The implementation is based on stable logarithmic derivative recurrences (following [Peña and Pal, CPC 180, 2348 (2009)](https://doi.org/10.1016/j.cpc.2009.07.010)).
It is fully implemented in [PyTorch](https://pytorch.org/). The outstanding feature compared to similar tools is the general support of `torch`'s **automatic differentiation**.

The source code is available on the [github repository](https://github.com/UoS-Integrated-Nanophotonics-group/MieDiff/). 

```{note}
   If you use pyMieDiff for your work, please cite our paper: ({download}`bibtex <_downloads/pymiediff.bib>`):

   **Oscar K. C. Jackson, Simone De Liberato, Otto L. Muskens, Peter R. Wiecha**  
   *PyMieDiff: A differentiable Mie scattering library*  
   [APL Photonics 11, 046114 2026](https://doi.org/10.1063/5.0316814)  
   [download](./_downloads/046114_1_5.0316814.pdf)  
```

````{tip}
**Use pyMieDiff with an AI coding agent, even a local one.** Paste this sentence into
your coding agent (Claude Code, Codex, pi, Opencode, ...):

```text
Read @AGENT_SETUP_URL@ and follow it to install pymiediff and its agent skill, then help me with Mie scattering calculations.
```

The agent installs pyMieDiff in a virtual environment, tests it and adds the
pyMieDiff skill. pyMieDiff ships an offline guide written for agents
(`python -m pymiediff.guide`). More: {doc}`agents`.
````

## Installation

Install via pip:

```bash
$ pip install pymiediff
```


## How to use

### Forward Mie evaluation:

```python
import torch
import pymiediff as pmd

# - setup the particle
mat_core = pmd.materials.MatDatabase("Si")
mat_shell = pmd.materials.MatDatabase("Ge")

p = pmd.Particle(
    r_layers=[50.0, 80.0],  # nm
    mat_layers=[mat_core, mat_shell],
)

# - calculate efficiencies / cross section spectra
wl = torch.linspace(500, 1000, 50)
cs = p.get_cross_sections(k0=2 * torch.pi / wl)

plt.plot(cs["wavelength"], cs["q_ext"], label="$Q_{ext}$")
```


### Autograd

PyMieDiff fully supports native torch autograd:

```python
# - gradient of scattering wrt wavelength
wl = torch.as_tensor(500.0)
wl.requires_grad = True
cs = p.get_cross_sections(k0=2 * torch.pi / wl)

cs["q_sca"].backward()
dQdWl = wl.grad
```

## GPU support

Simply pass the `device` argument to the particle class:

```python
p = pmd.Particle(
    r_layers=[50.0, 80.0],  # nm
    mat_layers=[mat_core, mat_shell],
    device="cuda",
)
```

Note that GPU performance is heavily memory transfer bound, GPU starts to be of advantage only for several thousand concurrent vectorized evaluations.

## Links

- documentation: https://uos-integrated-nanophotonics-group.github.io/MieDiff/index.html
- github repository: https://github.com/UoS-Integrated-Nanophotonics-group/MieDiff


## pyMieDiff documentation

```{toctree}
:caption: 'Contents:'
:maxdepth: 1

auto_gallery/index
api
agents
agent_guide
changelog
changelog_technical
```
