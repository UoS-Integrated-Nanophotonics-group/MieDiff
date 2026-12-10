# Particles, materials and batches of many particles

## One particle: `pmd.Particle`

```python
import torch
import pymiediff as pmd

sphere = pmd.Particle(r_layers=[80.0], mat_layers=[3.5])          # n = 3.5 sphere in air
core_shell = pmd.Particle(
    r_layers=[50.0, 70.0],                                          # outer radii, nm
    mat_layers=[pmd.materials.MatDatabase("Au"), 1.45],             # gold core, n = 1.45 shell
    mat_env=1.33,                                                   # water (refractive index)
)
three_layers = pmd.Particle(
    r_layers=[40.0, 60.0, 75.0],
    eps_layers=[12.0, 2.1 + 0.01j, 4.0],                            # PERMITTIVITIES
    mat_env=1.0,
)
print(core_shell)
```

- `r_layers`: outer radius of each layer, inner to outer, strictly increasing (nm).
  One entry is a homogeneous sphere.
- `mat_layers`: one material per layer: `MatDatabase`, `MatConstant` or a number
  (read as **refractive index**). Or `eps_layers`: permittivities, constant
  (shape `(L,)`) or per wavelength (shape `(L, N_k0)`, matching the `k0` you pass).
- `mat_env`: the medium, a number (refractive index) or a material. Lossless only.
- `device="cuda"` puts everything on the GPU (topic `accuracy`, "Speed and GPU").
- Old core-shell keywords `r_core`, `mat_core`, `r_shell`, `mat_shell` still work;
  prefer `r_layers` / `mat_layers`.

A `Particle` describes **one** particle; `r_layers` must be one-dimensional. For
many particles use the functional API below.

## Materials

```python
import torch
import pymiediff as pmd

print(pmd.materials.list_available_materials())   # 'si', 'au', 'ag', 'sio2', 'tio2', ...
si = pmd.materials.MatDatabase("Si")               # name is not case-sensitive
wl = torch.tensor([500.0, 600.0, 700.0])
eps_si = si.get_epsilon(wavelength=wl)             # complex permittivity, shape (3,)
eps_650 = si.get_epsilon(wavelength=torch.tensor([650.0]))   # ONE wavelength: 0-dim tensor
const = pmd.materials.MatConstant(2.1 + 0.01j)     # a PERMITTIVITY (n = 1.45)
```

- Database: Si, aSi, Ge, Au, Ag, Al, SiO2, TiO2, Si3N4, GaAs, GaP, GaN, InP, InAs,
  ZrO2, Al2O3 (ordinary / extraordinary: "Al2O3o", "Al2O3e"). Data from
  refractiveindex.info. Outside the tabulated range (Si: 250 - 1450 nm) the closest
  data point is used, with a warning: check the range for UV or IR work.
- Own data: download a YAML file from refractiveindex.info and use
  `MatDatabase("my_name", yaml_file="path/to/file.yml")` (tabulated n, k or
  Sellmeier formulas).
- Materials are evaluated in double precision and are differentiable with respect
  to the wavelength.

## Many particles at once: the functional API

`pmd.multishell.cross_sections`, `angular_scattering`, `nearfields` and
`mie_coefficients` take batches. Shapes:

| argument | shape |
|---|---|
| `k0` | `(N_k0,)` or scalar |
| `r_layers` | `(N_particles, L)`, or `(L,)` for one particle |
| `eps_layers` | `(N_particles, L, N_k0)`; `(N_particles, L)` constant; `(L, N_k0)` or `(L,)` shared by all particles |
| `eps_env` | scalar or `(N_k0,)`, a **permittivity** |

All particles of a batch have the same number of layers L. For a homogeneous
sphere L = 1. To mix L, describe thinner structures with extra layers of the same
material (two layers with equal permittivity are one layer), or run one batch per L.

```python
import torch
import pymiediff as pmd

wl = torch.linspace(500.0, 800.0, 31)
k0 = 2 * torch.pi / wl
eps_si = pmd.materials.MatDatabase("Si").get_epsilon(wavelength=wl)    # (31,)

# 200 Si cores with radii 40..90 nm, each in a 20 nm SiO2 shell, in air
r_core = torch.linspace(40.0, 90.0, 200)
r_layers = torch.stack([r_core, r_core + 20.0], dim=1)                 # (200, 2)
eps_layers = torch.stack([eps_si, torch.full_like(eps_si, 2.1)])      # (2, 31), shared
cs = pmd.multishell.cross_sections(k0, r_layers=r_layers, eps_layers=eps_layers,
                                   eps_env=1.0)
print(cs["q_sca"].shape)                    # (200, 31): particles x wavelengths
i_best = int(cs["q_sca"][:, 15].argmax())   # largest scattering at 650 nm
print(float(r_core[i_best]))
```

Different materials per particle: build `eps_layers` of shape `(N_particles, L,
N_k0)`, e.g. `torch.stack([...])` over particles. The batch shares one truncation
order (the largest one needed), so very different sizes in one batch cost as much
as the largest particle.

The functional API returns the particle axis even for one particle; `Particle`
methods drop it. Outputs that do not depend on the particle (`wavelength`, `k0`,
`n_max`) have no particle axis.

## Devices and dtypes

- Inputs can be floats, lists, numpy arrays or tensors. Computation is in double
  precision by default (`precision="double"`); results are float64 / complex128.
- GPU: `pmd.Particle(..., device="cuda")`, or pass CUDA tensors to the functional
  API (all inputs on the same device). `p.set_device("cpu")` moves a particle.
