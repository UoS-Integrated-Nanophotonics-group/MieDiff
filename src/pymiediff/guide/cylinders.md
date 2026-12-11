# Infinite cylinders (2D Mie theory)

`pmd.Cylinder` and `pmd.cylinder` compute scattering by an infinitely long
circular cylinder (wire, fiber, nanowire), homogeneous, core-shell or with any
number of concentric layers, axis along y, in a lossless medium. The plane wave
travels along +z, perpendicular to the axis (normal incidence), or at any angle to
the axis with `angle_incidence=` (section "Oblique incidence"). Everything is
differentiable, batched and GPU capable, as for spheres.

Layers work as for spheres: `r_layers` are the **cumulative outer radii** from
the core outwards, one material per layer. Near fields inside and outside:
`get_nearfields`. Several coupled cylinders, cylinders on a substrate or next to
other structures: convert to torchgdm 2D models (topic `torchgdm`, section
"Infinite cylinders (2D)", normal incidence only).

```python
import torch
import pymiediff as pmd

wl = torch.linspace(400.0, 1000.0, 121)
k0 = 2 * torch.pi / wl
c = pmd.Cylinder(r_layers=[100.0],                              # radius, nm
                 mat_layers=[pmd.materials.MatDatabase("Si")],   # one material
                 mat_env=1.0)                                    # number: refractive index
cs = c.get_cross_sections(k0)
print(cs["q_sca_par"].shape)              # (121,)
print(float(wl[cs["q_sca_perp"].argmax()]))

# core-shell: Si core (r = 60 nm) with a 20 nm silica shell (outer radius 80 nm)
cs_cs = pmd.Cylinder(r_layers=[60.0, 80.0],
                     mat_layers=[pmd.materials.MatDatabase("Si"), 1.45]).get_cross_sections(k0)
```

## Two polarizations

Results come for both polarizations of the incident wave and their average:

| suffix | incident E | Bohren & Huffman | coefficients |
|---|---|---|---|
| `_par` | parallel to the cylinder axis (y) | case I (often "TM") | `b_n` |
| `_perp` | perpendicular to the axis (x) | case II (often "TE") | `a_n` |
| (none) | unpolarized: mean of both | | |

"TE" and "TM" are used both ways in the literature: say "E parallel / perpendicular
to the axis" in reports. At oblique incidence `_par` means E in the plane of the
axis and the wave vector (see below).

## Cross sections per unit length

- `cs_ext_par`, `cs_sca_par`, `cs_abs_par`, ... are cross sections **per unit
  length** (unit: nm, i.e. nm² per nm of cylinder), also called cross widths.
- Efficiencies `q_*` are relative to the geometric cross section per unit length,
  `cs_geo` = 2 r (the diameter), not pi r².
- Order-resolved: `q_ext_orders`, `q_sca_orders` of shape `(2, n_max + 1, ...)`:
  axis 0 is `par`, `perp`; axis 1 the order **n = 0 .. n_max**. Unlike spheres the
  order n = 0 exists and contributes (for E parallel it dominates thin wires); the
  factor 2 of orders ±n is included, so summing axis 1 gives the polarized total.

## Angular scattering

```python
theta = torch.linspace(0.0, 2 * torch.pi, 361)    # in the plane perpendicular to the axis
ang = c.get_angular_scattering(k0[60], theta)      # one wavelength: (361,)
dcs = ang["dcs_par"]                               # dC/dtheta per unit length, nm / rad
total = torch.trapezoid(dcs, theta)                # = cs_sca_par at this wavelength
```

Keys: `T_par`, `T_perp` (complex amplitudes, B&H T_1, T_2), `i_par` = |T_par|²,
`i_perp`, `i_unpol`, and `dcs_par`, `dcs_perp`, `dcs_unpol` = 2 i / (pi k), whose
integral over theta from 0 to 2 pi is the scattering cross section per unit length.
theta = 0 is forward.

## Oblique incidence

`angle_incidence` is the angle **zeta between the wave vector and the cylinder
axis**, in radians (Bohren & Huffman's zeta): pi/2 is normal incidence (the
default), small angles are grazing along the axis. The wave vector is
k (0, cos zeta, sin zeta), so the wave still travels towards +z and has a
component along the axis (+y for zeta < pi/2). zeta must be in (0, pi); one scalar
per call (a tensor with `requires_grad` gives d/dzeta).

```python
import torch
import pymiediff as pmd

c = pmd.Cylinder(r_layers=[100.0], mat_layers=[pmd.materials.MatDatabase("Si")])
k0 = 2 * torch.pi / torch.linspace(400.0, 1000.0, 61)
for deg in (90.0, 60.0, 30.0):
    cs = c.get_cross_sections(k0, angle_incidence=torch.deg2rad(torch.tensor(deg)))
    print(deg, float(cs["q_sca_par"].max()), float(cs["q_sca_perp"].max()))

mc = c.get_mie_coefficients(k0[30], angle_incidence=0.5)
print(mc["a_n_cross"].abs().max())        # polarization conversion, 0 at normal incidence
```

- Polarizations: `_par` is E in the plane of the axis and the wave vector,
  (0, sin zeta, -cos zeta); `_perp` is E along x. Both reduce to the normal-incidence
  ones at pi/2.
- Each polarization also scatters into the other one: `a_n_cross` (from `par`,
  B&H a_nI) and `b_n_cross` (from `perp`, B&H b_nII = -a_nI). They add to the
  scattering cross sections (`q_sca_par` includes |a_n_cross|²) but not to
  extinction.
- Cross sections stay **per unit length of the cylinder** and efficiencies relative
  to 2 r at every angle (not to the projected width 2 r sin zeta).
- Angular scattering: the scattered light lies on a cone of half-angle zeta around the
  axis; `theta` is the angle around the axis on that cone (0 = forward). Extra keys
  `T_par_cross`, `T_perp_cross` (cross-polarized amplitudes); `i_par` = |T_par|² +
  |T_par_cross|², and `dcs_*` still integrate to `cs_sca_*`.
- Near fields: all fields vary as exp(i k cos(zeta) y), so the y coordinate of
  `r_probe` matters (a phase only; |E| does not depend on y).
- Inside the layers the transverse argument is k r sqrt(m² - cos² zeta). It may be
  imaginary (evanescent: a layer of lower index than n_env cos zeta, e.g. an air core
  in glass at grazing incidence); this is handled.
- The torchgdm 2D bridge (topic `torchgdm`) covers normal incidence only.

## Near fields

```python
import torch
import pymiediff as pmd

c = pmd.Cylinder(r_layers=[60.0, 80.0], mat_layers=[pmd.materials.MatDatabase("Si"), 1.45])
x = torch.linspace(-200.0, 200.0, 81)
X, Z = torch.meshgrid(x, x, indexing="ij")
r_probe = torch.stack([X.flatten(), torch.zeros_like(X.flatten()), Z.flatten()], dim=-1)
nf = c.get_nearfields(2 * torch.pi / 600.0, r_probe)   # one wavelength
E = nf["E_t_par"]                                       # (6561, 3), Cartesian x, y, z
intensity = (E.abs() ** 2).sum(-1).reshape(81, 81)      # |E|^2 / |E_0|^2 in the xz plane
```

- The axis is the **y axis** through the origin and the wave travels along +z, so
  the fields depend on x and z only; the y coordinate of `r_probe` is ignored
  (except at oblique incidence: phase exp(i k cos(zeta) y), see above).
  Use positions in the xz plane.
- Keys for each polarization (`_par`: incident E along y, `_perp`: along x):
  incident `E_i`, `H_i`, scattered `E_s`, `H_s`, total `E_t`, `H_t`. Inside the
  cylinder `E_s` is the internal field (`E_s` = `E_t` there), as for spheres.
- `H` is `Z_0 H`: the incident wave has |H| = n_env |E|.
- Shape `(N_k0, N_pos, 3)` for one cylinder (dimensions of size 1 are dropped);
  the functional `pmd.cylinder.nearfields` returns `(N_particles, N_k0, N_pos, 3)`.
- Large grids: `chunk_size=` evaluates the positions in blocks (bounded memory,
  also for gradients), as for spheres. `n_max` defaults to the far-field order
  plus 15.

## Many cylinders, gradients

The functional API takes batches with the shapes of the sphere API (L layers):
`r_layers` `(N_particles, L)`, `eps_layers` `(N_particles, L, N_k0)`, `(L, N_k0)`
or `(L,)`, `eps_env` a **permittivity**:

```python
import torch
import pymiediff as pmd

k0 = 2 * torch.pi / torch.tensor([633.0])
r = torch.linspace(20.0, 300.0, 141).unsqueeze(1).requires_grad_(True)   # (141, 1)
cs = pmd.cylinder.cross_sections(k0, r_layers=r, eps_layers=[12.0 + 0.1j],
                                 eps_env=1.0)
print(cs["q_sca_par"].shape)                       # (141, 1)
cs["q_sca_par"].sum().backward()                   # d Q / d r for every radius
print(r.grad.shape)

# core-shell batch: Ag-like shell (eps = -15 + 0.5i) of 10 nm on silica cores
r_cs = torch.stack([r.detach().squeeze(1), r.detach().squeeze(1) + 10.0], dim=1)  # (141, 2)
cs = pmd.cylinder.cross_sections(k0, r_cs, [2.1 + 0j, -15.0 + 0.5j], eps_env=1.0)
```

## Accuracy

The coefficients agree with scipy's complex Bessel functions to ~1e-15 and with
treams to ~1e-8 (treams' own precision). Multilayer coefficients agree with a
high-precision (mpmath) reference to ~1e-15, also for thick metal shells and thin
films; layers of one material give the homogeneous result. Near fields agree with
a direct solution of the boundary conditions to ~1e-13, satisfy Maxwell's equations
and the interface conditions, and their Poynting flux reproduces the cross sections
to ~1e-15. At oblique incidence the cross sections agree with treams to ~1e-8,
coefficients and near fields with a direct solution of the coupled boundary
conditions to ~1e-12, Maxwell's equations (including d/dy), the interface conditions
and the Poynting flux hold as at normal incidence, and lossless cylinders do not
absorb. The truncation `x + 4 x^(1/3) + 2`
(at least |m x|) is automatic; `n_max=` overrides it. Thin and thick cylinders can
be mixed in one batch.
