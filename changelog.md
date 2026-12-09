# changelog

## [unreleased]
 - fix (crit): `pena` backend gave wrong Mie coefficients when an explicit `n_max` was smaller
   than |m x| (e.g. a 400 nm sphere with n = 4 and `n_max=3`: a_n off by 0.69). This also
   affected the torchgdm dipole bridge, whose default is `n_max=2`. The D1 downward recurrence
   started at `n_max + 15`; it now starts beyond the turning point, at
   `max(n_max, |z| + 8 |z|^(1/3)) + 15`, which is accurate to ~1e-14 up to |z| ~ 1000.
 - fix: `pena` near fields far from the particle (k r > n_max + 15) were wrong, by up to
   85 % at k r = 63 (same cause). The outer region now uses the stable upward recurrence for
   zeta_n, which needs no deep D1 recurrence.
 - fix: `pena` coefficients at x = k pi (e.g. r = lambda/2 in air) were off by up to 0.65:
   psi_1 = psi_0 (1/z - D1_0) is 0 * inf at zeros of psi_0. psi_n now uses the three-term
   upward recurrence below the turning point and the ratio form above it; D3 uses the
   upward zeta recurrence for weakly absorbing arguments (|Im z| <= 1) and Peña's recurrence
   otherwise. zeta_0 is now -i exp(iz) (sin z - i cos z cancelled to 0 for large Im z).
 - fix: near fields gave NaN at the particle centre, and NaN gradients. Each region now
   evaluates only the radial functions it needs (no zeta_n in the core), at positions inside
   it, and the regions are combined with `torch.where`.
 - fix: near fields carried a ~1e-7 relative phase error: `1j**n` on an integer tensor is
   evaluated in complex64. New `helper.i_pow` gives exact powers of i. `vsh_pena` also no longer
   adds 1e-8 to every radial argument, only at the origin.
 - fix: `backend="torch"` was inaccurate for large particles (x = 20, m = 4: q_ext 15 % off)
   and gave NaN at z = pi. Its external coefficients and near fields now use the pure-torch
   log-derivative solver (as `pena`). The torch Bessel functions (still used for
   `return_internal=True`) no longer cap the recurrence depth, and normalise on the larger of
   j_0, j_1. `sph_jn_torch_via_rec(n_add=<int>)` no longer crashes, and `sph_jn_torch` no
   longer crashes for |z| < 1e-8 with batched inputs (`backend="scipy"` near fields at the
   origin raised a shape mismatch).
 - perf: the `pena` truncation no longer adds the +15 recurrence margin to the series order:
   `n_max = max(N_stop, |m_l x_l|, |m_l x_{l-1}|)`, converged to machine precision (e.g.
   n_max 25 -> 10, about 1.8x faster cross sections). Near fields with automatic `n_max` add
   15 orders (`multishell.NEARFIELD_EXTRA_ORDERS`), because fields close to interfaces
   converge more slowly.
 - fix: torchgdm 0.64 moved the GPM tools to `torchgdm.gpm`; the bridge looks there first.
 - fix: torchgdm 0.64 GPM fits are passive and reciprocal by default, which detaches the GPM
   from the autograd graph. `extract_GPM_sphere_miediff` / `StructAutodiffMieGPM3D` now request
   the unconstrained, differentiable fit unless `passivity` / `reciprocal` are passed.
 - `patch_torchgdm_autodiff()` patches nothing on torchgdm >= 0.64, whose solvers are
   autograd-safe (gradients through coupled simulations checked against finite differences),
   and reports `native_autodiff=True`.

## [v0.13]
 - fix: GPM structures (`StructAutodiffMieGPM3D`, `extract_GPM_sphere_miediff`) failed with
   `ModuleNotFoundError` against torchgdm 0.58. A GPM is the global polarizability matrix: a
   few coupled dipoles that reproduce how a particle scatters. torchgdm moved its GPM tools
   from `torchgdm.struct.eff_model_tools` to `torchgdm.struct.gpm_tools`, and the bridge still
   asked for the old path. The bridge now looks in both places, so torchgdm 0.57 and 0.58 both
   work.
 - fix: `patch_torchgdm_autodiff()` silently did nothing against torchgdm 0.58. It patched
   `LinearSystemBase._get_full_Gdotalpha`, but that method now lives on
   `LinearSystemFullInverse`, so the subclass definition won and the in-place-operation fix
   never applied. The patch now finds the classes that define the method, skips any whose
   signature it cannot replace, and warns when it applies nothing.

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
