# pymiediff: overview for a first calculation

pymiediff computes light scattering by spherical particles with Mie theory:
homogeneous spheres, core-shell and multilayer particles (any number of concentric
shells) in a homogeneous, non-absorbing medium, illuminated by a plane wave. It is
written in PyTorch: every result is differentiable (radii, permittivities,
wavelength), vectorized over wavelengths and particles, and runs on GPU.

It gives cross sections and efficiencies (with the electric / magnetic multipole
decomposition), angular scattering (S1, S2, polarized intensities), electric and
magnetic near fields inside and outside the particle, and the Mie coefficients.
Infinitely long cylinders (wires, fibers; 2D Mie theory), homogeneous or multilayer,
are covered too: `pmd.Cylinder`, topic `cylinders`. It does not handle other shapes, substrates or coupling between
several particles: for those, convert a sphere (or a cylinder, in 2D) to a
torchgdm structure (topic `torchgdm`).

## The mental model

```
pmd.Particle(r_layers, mat_layers, mat_env)       one particle: radii + materials + medium
      -> p.get_cross_sections(k0)                 spectra (efficiencies q_*, cross sections cs_*)
      -> p.get_angular_scattering(k0, theta)      far field vs. scattering angle
      -> p.get_nearfields(k0, r_probe)            E and H at positions (N, 3)
      -> p.get_mie_coefficients(k0)               a_n, b_n

pmd.multishell.cross_sections(k0, r_layers, eps_layers, eps_env)   the same for a
      batch of many particles at once (functional API, permittivities)

pmd.Cylinder(r_layers, mat_layers, mat_env)       infinite cylinder, axis along y: the
      same methods; results per unit length, two polarizations (keys *_par, *_perp);
      batches: pmd.cylinder.cross_sections(...) (topic `cylinders`)
```

All functions take the **vacuum wavenumber** `k0 = 2 * pi / wavelength` (rad/nm),
not the wavelength.

## A complete script

```python
import json
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymiediff as pmd

# Si core (radius 60 nm) with a 30 nm SiO2 shell (outer radius 90 nm) in water
p = pmd.Particle(
    r_layers=[60.0, 90.0],                        # OUTER radius of each layer, nm
    mat_layers=[pmd.materials.MatDatabase("Si"),  # inner layer first
                pmd.materials.MatDatabase("SiO2")],
    mat_env=1.33,                                 # a number: REFRACTIVE INDEX
)
print(p)

wl = torch.linspace(450.0, 900.0, 181)            # vacuum wavelengths in nm
k0 = 2 * torch.pi / wl                            # every function takes k0
cs = p.get_cross_sections(k0)                     # dict, tensors of shape (181,)
i = int(cs["q_sca"].argmax())

# fields 20 nm outside the surface, at the peak wavelength
r_probe = torch.tensor([[0.0, 0.0, 110.0]])       # positions (N, 3) in nm
nf = p.get_nearfields(k0[i], r_probe)             # one k0, one position: shape (3,)
enhancement = float((nf["E_t"].abs() ** 2).sum())  # |E|^2 / |E0|^2

result = {"peak_wavelength_nm": float(wl[i]), "q_sca_peak": float(cs["q_sca"][i]),
          "cs_sca_peak_nm2": float(cs["cs_sca"][i]), "field_enhancement": enhancement}
with open("result.json", "w") as f:
    json.dump(result, f, indent=1)

plt.plot(wl, cs["q_ext"], label="extinction")
plt.plot(wl, cs["q_sca"], label="scattering")
plt.plot(wl, cs["q_abs"], label="absorption")
plt.xlabel("wavelength (nm)"); plt.ylabel("efficiency"); plt.legend()
plt.savefig("spectra.png", dpi=120)
print(result)
```

Keys of the cross sections: `q_ext`, `q_sca`, `q_abs` (efficiencies, cross section
divided by the geometric cross section `cs_geo` = pi r_outer²), `cs_ext`, `cs_sca`,
`cs_abs` (nm²), the multipole decomposition `q_sca_multipoles` etc. (shape
`(2, n_max, ...)`: index 0 electric (a_n), 1 magnetic (b_n); orders 1..n_max), and
`wavelength`, `k0`, `n_max`.

## Units and conventions

- Lengths, radii and wavelengths in **nm**; cross sections in nm²; angles in radians.
- Input is `k0 = 2 pi / lambda_0` with the **vacuum** wavelength, also in water or
  glass. The medium is accounted for by `mat_env`.
- `r_layers` are the **outer radii** of the layers, inner to outer, strictly
  increasing: a 60 nm core with a 30 nm shell is `[60, 90]`, not `[60, 30]`.
- Materials in `Particle`: `pmd.materials.MatDatabase("Si")` (tabulated, see
  `pmd.materials.list_available_materials()`), `pmd.materials.MatConstant(eps)`
  (a **permittivity**), or a plain number, which `Particle` reads as a
  **refractive index** (`mat_env=1.33`, `mat_layers=[3.5]`). The functional API
  (`pmd.multishell.*`) takes **permittivities** (`eps_layers`, `eps_env`): n².
- Time dependence exp(-i omega t): absorption is a **positive** imaginary part
  (n = 0.2 + 3.5j, eps = 4 + 0.1j). The medium must be lossless (real).
- Illumination: plane wave along +z, E along x, amplitude 1. Near fields are
  relative to it, so `|E_t|^2` is the intensity enhancement. H is in units where
  the incident H has amplitude n_env (H = n_env E for a plane wave).
- Angular scattering: theta is the scattering angle, 0 = forward. Differential
  scattering cross section: dσ/dΩ = i_unpol / k², k = n_env k0.

## Traps

1. **k0, not wavelength.** `p.get_cross_sections(wl)` takes 500 nm as a wavenumber
   of 500 rad/nm: thousands of Mie orders, very slow, and wrong. Pass
   `2 * torch.pi / wl`.
2. **Index or permittivity.** Numbers in `Particle` are refractive indices,
   `MatConstant` and the functional API take permittivities. Si is n ≈ 3.5 or
   eps ≈ 12.
3. **Radii are cumulative** outer radii, not thicknesses.
4. **Shapes.** `Particle` methods squeeze **every** axis of length 1: the particle
   axis, and also the wavelength axis for one `k0` and the position axis for one
   probe position. The functional API keeps all axes: `(N_particles, N_k0)` for
   spectra, `(N_particles, N_k0, N_positions, 3)` for fields. Check `.shape` before
   indexing.
5. **Many particles**: do not loop over `Particle` objects; pass all of them at once
   to `pmd.multishell.*` (topic `particles`). Tens of thousands of particle x
   wavelength combinations take well under a second.
6. **Near-field memory** grows with orders x wavelengths x positions. For large
   maps pass `chunk_size=` (topic `observables`).
7. **Gradients**: create the tensors with `requires_grad=True` and build the
   `Particle` from them; complex permittivities: optimize real and imaginary parts
   as separate real tensors (topic `autodiff`).
8. Do not write your own Mie code or loops over Mie orders: everything is in
   pymiediff, vectorized.

## Topics

| topic | content |
|---|---|
| `particles` | Particle, layers, materials, environment, devices; batches of many particles with the functional API |
| `observables` | cross sections, multipoles, angular scattering, near fields (memory, chunks), Mie coefficients |
| `autodiff` | gradients w.r.t. radii, materials and wavelength; optimization loops; checks |
| `accuracy` | truncation order, backends, precision, large particles, speed, GPU |
| `cylinders` | infinite (multilayer) cylinders (2D): polarizations, cross sections per unit length, angular scattering, near fields, oblique incidence |
| `torchgdm` | several particles, substrates and other structures: dipole and GPM models for torchgdm (spheres in 3D, cylinders in 2D) |

Read one with `python -m pymiediff.guide <topic>`. Exact signatures and docstrings:
`python -m pymiediff.guide api pmd.multishell` (a module) or
`python -m pymiediff.guide api pmd.Particle.get_nearfields` (one function).
Examples with plots: the gallery of the online documentation (`ex_01_getting_started`,
`ex_04_multilayer_nearfields`, `ex_05_autodiff`, `ex_06_optimisation`,
`ex_07_multi_scattering`).
