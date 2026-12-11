# Several particles, substrates: models for torchgdm

Mie theory describes one sphere in a homogeneous medium. For several particles
(dimers, clusters, arrays), particles on a substrate, or spheres next to other
nano-structures, convert the pymiediff particle into a structure of the
Green's dyadic method code torchgdm (`pip install torchgdm`; its own guide:
`python -m torchgdm.guide`). Both models stay differentiable with respect to the
particle parameters. Infinite cylinders (`pmd.Cylinder`) have the same two
models for torchgdm's 2D simulations: section "Infinite cylinders (2D)" below.

| model | class | cost | accurate when |
|---|---|---|---|
| electric + magnetic dipole | `pmd.helper.tg.StructAutodiffMieEffPola3D` | milliseconds | higher multipoles are small (a warning names wavelengths where the quadrupoles exceed 15 %) |
| global polarizability matrix (GPM), all multipoles | `pmd.helper.tg.StructAutodiffMieGPM3D` | ~1 s per wavelength (CPU) | always, outside the particle's circumscribing sphere |

<!-- requires torchgdm -->
```python
import torch
import torchgdm as tg
import pymiediff as pmd

wl = torch.tensor([600.0, 700.0])                 # the models exist only at these wavelengths
p = pmd.Particle(r_layers=[60.0, 80.0],
                 mat_layers=[pmd.materials.MatDatabase("Si"), 1.45], mat_env=1.0)

dipole = pmd.helper.tg.StructAutodiffMieEffPola3D(p, wavelengths=wl, verbose=False)
dimer = [dipole, dipole.translate(torch.tensor([200.0, 0.0, 0.0]))]   # gap 40 nm

env = tg.env.EnvHomogeneous3D(env_material=1.0)   # torchgdm: PERMITTIVITY
wave = tg.env.freespace_3d.PlaneWave(e0p=1.0, e0s=0.0)
sim = tg.Simulation(structures=dimer, environment=env, illumination_fields=[wave],
                    wavelengths=wl)
sim.run(progress_bar=False, verbose=0)
cs = sim.get_spectra_crosssections(progress_bar=False)
print(cs["ecs"][:, 0])                            # nm^2, compare: 2 x single-sphere cs_ext
```

The full multipole model (slower to build, then as fast as the dipole model in the
simulation):

<!-- requires torchgdm -->
<!-- slow -->
```python
gpm = pmd.helper.tg.StructAutodiffMieGPM3D(p, wavelengths=wl, r_gpm=36,
                                           verbose=False, progress_bar=False)
sim = tg.Simulation(structures=[gpm, gpm.translate(torch.tensor([200.0, 0.0, 0.0]))],
                    environment=env, illumination_fields=[wave], wavelengths=wl)
sim.run(progress_bar=False, verbose=0)
print(sim.get_spectra_crosssections(progress_bar=False)["ecs"][:, 0])
```

## Rules

- The simulation wavelengths must be the wavelengths the model was built for.
- The medium of the torchgdm environment must equal `mat_env` of the particle
  (torchgdm takes the permittivity, `Particle` a number as refractive index).
- Particles must not overlap: centre distance > sum of the outer radii. Fields
  are valid only outside each particle (no internal fields in torchgdm models;
  use `p.get_nearfields` for one particle).
- `r_gpm=36` is the number of dipoles of the GPM; more (e.g. 60) for particles
  larger than about the wavelength in the medium. `r0=[x, y, z]` places a model.
- Place models with `translate` (returns a copy) or `r0`; a `Particle` itself has
  no position.
- Substrates and layer stacks: use the torchgdm environment you need, as for any
  torchgdm structure (`python -m torchgdm.guide environments`).

## Gradients through torchgdm

To differentiate a multi-particle simulation with respect to particle parameters:

- Build each model from a `Particle` whose radii / permittivities require grad.
- Combine the structures with
  `pmd.helper.tg.combine_gpm_structures_autodiff([s1, s2], environment=env)` and pass
  the result with `tg.Simulation(..., copy_structures=False)` (torchgdm's own
  combination is in place and breaks the graph).
- Backward through GPM models is expensive (an SVD per wavelength); the dipole
  model is much cheaper when it is accurate enough.
- Example: gallery example `ex_07_multi_scattering` (end of the script) and
  `ex_08_multi_scattering_autodiff`.

## Infinite cylinders (2D)

A `pmd.Cylinder` (homogeneous or multilayer) becomes a structure of torchgdm's 2D
simulations, where every structure is infinitely long along y, like the
pymiediff cylinder axis:

| model | class | cost | accurate when |
|---|---|---|---|
| electric + magnetic line dipole | `pmd.helper.tg.StructAutodiffMieEffPola2D` | milliseconds | orders n >= 2 are small (a warning names wavelengths where they exceed 15 %) |
| global polarizability matrix (GPM), all orders | `pmd.helper.tg.StructAutodiffMieGPM2D` | ~0.1 s per wavelength (CPU) | always, outside the cylinder |

The GPM is fitted to pymiediff near fields of plane waves from all directions of
the xz plane (36 directions, both polarizations; probes 30 nm outside the
cylinder). Unlike torchgdm's own `tg.struct2d.StructMieCylinderGPM2D` it needs no
`treams`, is about 10x faster to build, and is differentiable.

<!-- requires torchgdm -->
```python
import torch
import torchgdm as tg
import pymiediff as pmd

wl = torch.tensor([600.0, 700.0])
wire = pmd.Cylinder(r_layers=[90.0, 130.0], mat_layers=[pmd.materials.MatDatabase("Au"), 1.45],
                    mat_env=1.0)
gpm = pmd.helper.tg.StructAutodiffMieGPM2D(wire, wavelengths=wl, r_gpm=10,
                                           verbose=False, progress_bar=False)

env = tg.env.EnvHomogeneous2D(env_material=1.0)   # 2D environment, PERMITTIVITY
wave = tg.env.freespace_2d.PlaneWave(e0s=1.0, e0p=0.0)   # e0s: E along the axis ("par")
sim = tg.Simulation(structures=[gpm, gpm.translate([400.0, 0.0, 0.0])],
                    environment=env, illumination_fields=[wave], wavelengths=wl)
sim.run(progress_bar=False, verbose=0)
print(sim.get_spectra_crosssections(progress_bar=False)["ecs"][:, 0])   # nm (per unit length)
```

Conventions:

- Polarizations: torchgdm `e0s` (E along y) is pymiediff `par`, `e0p` (E in the
  xz plane) is `perp`. Cross sections are per unit length (nm), as `cs_*_par` /
  `cs_*_perp`.
- Incidence: pymiediff cylinders are illuminated along +z, which is torchgdm's
  `inc_angle=0`; any other `inc_angle` (wave vector (-sin a, 0, cos a)) works
  with these structures. Oblique incidence *out of* the xz plane (k_y != 0, an
  angle to the cylinder axis) is not supported by these models (pymiediff itself
  has it: `angle_incidence=`, topic `cylinders`).
- `pmd.helper.tg.mie_ab_cylinder_2d_AD` gives the Mie coefficients in torchgdm's
  naming, which is swapped: torchgdm `a_n` = pymiediff `b_n` (`par`), torchgdm
  `b_n` = pymiediff `a_n` (`perp`).
- `r_gpm=10` is the number of line dipoles; more for cylinders larger than
  about the wavelength. The rules above (wavelengths, medium, no overlap,
  placement, gradients) hold the same way; `combine_gpm_structures_autodiff`
  also takes 2D GPMs.
- Accuracy of the fit (checked against pymiediff): cross sections and scattered
  fields within ~1e-3 for r_gpm >= 5 on cylinders of radius 100-150 nm in the
  visible.
- Example: gallery example `ex_13_cylinders_torchgdm` (single wire vs Mie, dimer
  spectra and near field, gradient).
