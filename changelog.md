# changelog

Short summary of the most important changes. The complete list with technical details (from
v0.13 on) is in `changelog_technical.md` (documentation page "changelog - technical details").

## [v0.15] - 2026-12-11

### Added

 - **infinite cylinders** (2D Mie theory): `pmd.Cylinder` and `pmd.cylinder`
   (Mie coefficients, cross sections per unit length, angular scattering, near fields) for homogeneous,
   core-shell and multilayer cylinders, both polarizations, differentiable, batched and on GPU.
   New gallery example `ex_12_cylinders`.
 - **cylinders in torchgdm 2D simulations**: `pmd.helper.tg.StructAutodiffMieEffPola2D` (line
   dipoles) and `StructAutodiffMieGPM2D` (all orders) turn a `pmd.Cylinder` into a torchgdm 2D
   structure, for several coupled cylinders, substrates or other structures; differentiable,
   any number of layers, no `treams` needed. New gallery example `ex_13_cylinders_torchgdm`.
 - **cylinders at oblique incidence**: `angle_incidence=` (angle between the wave vector and the
   axis, radians) for all cylinder functions and `pmd.Cylinder` methods, including multilayer
   cylinders, near fields, cross-polarized scattering and gradients with respect to the angle.

 - offline guide for AI coding agents (and humans in a hurry), shipped with the package so it
   matches the installed version: `python -m pymiediff.guide` (overview with a complete
   script, units and the common traps), topic pages, and an API reference built from the
   docstrings; `pmd.guide()` in Python. An agent skill file (`--install-skill`), a
   `python -m pymiediff` summary (version, devices), and one line on stderr when a coding
   agent imports pymiediff (`PYMIEDIFF_QUIET=1` turns it off).
 - documentation: "Using pymiediff with AI agents" page, the guide pages, and a setup page
   for agents (`agent-setup.md`, one sentence to paste into an agent) plus `llms.txt`.

### Fixed

 - core-shell and multilayer spheres: wrong results (all orders, e.g. 70 % in the scattering
   efficiency) when a lossless layer has m·k·r exactly a multiple of π, which round inputs hit
   easily (shell n = 1.5, r = 300 nm, λ = 450 nm in vacuum). Fixed in the default solver.
 - torchgdm bridge: the models follow `tg.set_precision("double")` (they were always built in
   single precision, which a double-precision simulation refuses).
 - Python numbers and lists as inputs (e.g. `eps_env=1.77`, `r_layers=[80.3]`) were converted
   to single precision, which limited results to ~1e-8 relative accuracy. They are now
   double precision.
 - `backend="scipy"` near fields now use scipy's Bessel functions throughout (they were partly
   computed with the torch functions, so they were no independent check).
 - `backend="scipy"`: second derivatives (Hessians, gradients of gradients) were silently
   wrong. They are now exact, like with the other backends.
 - torchgdm bridge: `rotation_x/y/z` are differentiable with respect to the angle; passing a
   cylinder to a sphere function (or the reverse) raises a `TypeError` that names the right
   tool.

### Changed

 - multilayer Mie coefficients and near fields are faster, most on GPU, and the run time
   hardly grows with the number of layers (3 layers: cross sections ~2x faster on CPU and
   ~4x on GPU, near fields ~1.3x on CPU and ~3.7x on GPU; 5 layers: cross sections ~7x on
   GPU). Same results.

## [v0.14] - 2026-12-09

### Fixed

 - wrong Mie coefficients with the default `pena` backend when an explicit `n_max` was smaller
   than the particle's size parameter times its refractive index (also in the torchgdm
   dipole bridge), and at size parameters that are multiples of pi (e.g. r = lambda/2 in air).
 - near fields: wrong far from large particles, NaN (and NaN gradients) at the particle
   centre; `backend="scipy"` near fields work again.
 - batches mixing very small and large particles no longer give NaN for the small ones (in
   single precision, or for extreme size ratios in double precision).
 - `backend="torch"` was inaccurate for large particles; it now uses the same stable
   log-derivative solver as `pena`.
 - GPU: the functional API (`cross_sections`, `nearfields`, ...) works with CUDA tensors and
   the default `eps_env`; `backend="scipy"` and `helper.detach_tensor` accept CUDA tensors.
 - torchgdm 0.64 support: new GPM tools location, and GPM structures stay differentiable.
   `patch_torchgdm_autodiff()` is no longer needed (and does nothing) from torchgdm 0.62 on.
   `copy()` of a `StructAutodiffMieGPM3D` works again (torchgdm >= 0.63).
 - materials: `list_available_materials(verbose=True)`, the plot functions and numpy scalars
   as `Particle` materials work; empty names and unsupported formulas raise a clear error.

### Changed

 - materials are evaluated in double precision, vectorized over wavelengths (~100x faster
   spectra), and without a cache (which broke repeated gradients w.r.t. the wavelength). A
   warning is shown outside the tabulated / validity range. `init_lookup_wavelengths` is
   deprecated (no effect).
 - `get_truncution_criteroin_*` renamed to `get_truncation_criterion_*` (old names
   deprecated); unused experimental functions removed from `pymiediff.special`; a warning
   for ambiguous permittivity array shapes.
 - fewer Mie orders by default (the series no longer includes the recurrence safety margin):
   about 1.8x faster, same accuracy; the returned `n_max` is smaller.
 - near fields about 3-5x faster with much less memory; new `chunk_size` argument bounds the
   memory of large field maps, also with gradients.
 - GPM extraction (torchgdm bridge) about 10-20x faster and with ~10x less memory: one Mie
   evaluation for all wavelengths and illuminations. It also evaluates the fields in double
   precision (float32 positions gave errors up to ~1 % at some probe points), and works on
   CUDA (it failed when building its dummy geometry).
 - `backend="torch"` is about 2x slower for small particles (it runs the `pena` solver).
 - Python 3.9 is no longer supported (requires Python >= 3.10).
 - continuous integration runs the test suite (with and without optional dependencies, and
   against the torchgdm development version).

## [v0.13]
 - fix: GPM structures and `patch_torchgdm_autodiff()` work with torchgdm 0.58 (moved GPM tools
   and solver methods).

## [v0.12]
 - fix: torchGDM effective model extraction using both s- and p- polarization 

## [v0.11]
 - new backend: new, logartihmic derivatives based, stable algorithm. 
 - N-layers support
 - N-layers nearfields based on logarithmic derivatives backend

## [v0.9]
 - bugfix for homogeneous spheres with some functions

## [v0.8] - 2025-11-14
 - multi-scattering simulations through torchGDM interface

## [v0.7] - 2025-10-31
 - nearfield calculations
 - internal refactoring: fully consistent vectorization conventions

## [v0.6] - 2025-09-23
 - full vectorization support
 - full documentation

## [v0.5] - 2025-06-12
 - GPU support for torch-backend

## [v0.4] - 2025-05-25
 - recurrence-based native torch implementation

## [v0.3] - 2025-05-09
 - significant performance optimizations

## [v0.2] - 2025-02-25
 - full refactoring of API

## [v0.1] - 2024-10-09
 - package setup - not fully working yet
