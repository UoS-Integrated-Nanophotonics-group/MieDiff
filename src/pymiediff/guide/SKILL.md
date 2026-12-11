---
name: pymiediff
description: Use when asked to compute light scattering by spherical particles or infinitely long cylinders (wires, fibers) with Mie theory - homogeneous spheres, core-shell or multilayer nanoparticles, homogeneous or core-shell / multilayer cylinders, scattering / extinction / absorption spectra and cross sections, multipole (dipole, quadrupole) decomposition, angular scattering patterns, near fields inside and around a sphere or cylinder, Mie coefficients; gradients of any of these (inverse design / optimization of particle radii or materials); or whenever the user mentions pymiediff.
---

# pymiediff

pymiediff is a PyTorch Mie theory library for spherical particles with any number
of concentric layers, and for infinite cylinders (also core-shell / multilayer), in a
homogeneous medium: differentiable, vectorized over
wavelengths and particles, GPU capable. It ships an offline guide that matches the
installed version: read it before writing code, it is faster than reading the
source.

## Steps

1. Check the installation: `python -m pymiediff` (version, devices). If it is
   missing, ask the user before installing (`pip install pymiediff`).
2. Read the overview once: `python -m pymiediff.guide` (mental model, a complete
   script, units, traps). Then the topic you need:
   `python -m pymiediff.guide topics`, e.g. `python -m pymiediff.guide observables`.
3. Look up exact signatures instead of guessing:
   `python -m pymiediff.guide api pmd.multishell` lists a module,
   `python -m pymiediff.guide api pmd.Particle.get_nearfields` prints one docstring.
4. Write a script file, run it, write the requested result (JSON, PNG) as soon as
   you have it. Report what you computed and how.

## The traps that cost most time

- Every function takes the vacuum wavenumber `k0 = 2 * torch.pi / wavelength`
  (rad/nm), not the wavelength. Lengths in **nm**.
- `r_layers` are cumulative **outer radii**, inner to outer (core 60 nm + 30 nm shell
  = `[60, 90]`).
- In `pmd.Particle`, numbers given as materials (`mat_layers=[3.5]`,
  `mat_env=1.33`) are **refractive indices**; `pmd.materials.MatConstant(eps)` and
  the functional API (`pmd.multishell.*`: `eps_layers`, `eps_env`) take
  **permittivities** (n²).
- Absorption = positive imaginary part (exp(-i omega t)). The medium must be
  lossless.
- `Particle` methods squeeze every axis of length 1 (one wavelength, one position);
  the functional API keeps `(N_particles, N_k0, ...)`. Check `.shape`.
- Many particles or parameter sweeps: one batched call of `pmd.multishell.*`
  (`r_layers` of shape `(N_particles, L)`), never a Python loop over particles or
  wavelengths.
- Large near-field maps: pass `chunk_size=` to bound memory.
- Gradients: keep everything in torch tensors from the parameter to the loss;
  optimize real and imaginary parts of permittivities as separate real tensors.
- Cylinders (`pmd.Cylinder`, topic `cylinders`): layers as for spheres (cumulative
  radii), cross sections are per unit
  length, efficiencies relative to the diameter 2r, two polarizations (`_par`: E
  along the axis, `_perp`), orders start at n = 0. Near fields: axis = y, wave
  along +z, keys `E_t_par`, `H_t_perp`, ... Oblique incidence:
  `angle_incidence=zeta` (radians, angle between wave vector and axis; pi/2 =
  normal).
- Several particles, substrates: convert to torchgdm models (topic `torchgdm`);
  cylinders to torchgdm 2D models (`StructAutodiffMieEffPola2D` / `...GPM2D`, same
  topic). Do not superpose single-particle Mie fields.

## Verify before you answer

- Lossless particles: `q_abs` ~ 0; lossy: `q_abs` > 0.
- Results are converged in the Mie order automatically; do not write your own Mie
  code to check them. For homogeneous / core-shell particles `backend="scipy"` is an
  independent reference.
- No display: `plt.savefig("fig.png")`, open the PNG if you can read images, else
  check the numbers.
