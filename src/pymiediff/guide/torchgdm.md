# Several particles, substrates: models for torchgdm

Mie theory describes one sphere in a homogeneous medium. For several particles
(dimers, clusters, arrays), particles on a substrate, or spheres next to other
nano-structures, convert the pymiediff particle into a structure of the
Green's dyadic method code torchgdm (`pip install torchgdm`; its own guide:
`python -m torchgdm.guide`). Both models stay differentiable with respect to the
particle parameters.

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
