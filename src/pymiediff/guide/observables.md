# Observables: cross sections, angular scattering, near fields, Mie coefficients

All examples use this particle:

```python
import torch
import pymiediff as pmd

p = pmd.Particle(r_layers=[70.0, 90.0], mat_layers=[pmd.materials.MatDatabase("Si"), 1.45],
                 mat_env=1.0)
wl = torch.linspace(500.0, 900.0, 41)
k0 = 2 * torch.pi / wl
```

## Cross sections and multipoles

```python
cs = p.get_cross_sections(k0)
print(cs["q_ext"].shape, cs["cs_sca"].shape)     # (41,) each
mp = cs["q_sca_multipoles"]                       # (2, n_max, 41)
q_ed = mp[0, 0]                                    # electric dipole (a_1)
q_md = mp[1, 0]                                    # magnetic dipole (b_1)
q_eq = mp[0, 1]                                    # electric quadrupole (a_2)
print(int(cs["n_max"]), float(wl[q_md.argmax()]))
```

- `q_*` efficiencies (cross section / `cs_geo`, `cs_geo` = pi r_outer²), `cs_*` cross
  sections in nm². `ext`, `sca`, `abs`; `abs = ext - sca`.
- `*_multipoles`: axis 0 is the type (0 electric / a_n, 1 magnetic / b_n), axis 1
  the order n = 1 .. n_max (dipole, quadrupole, octupole, ...). Summing both axes
  gives the total.
- Wavelength positions of resonances: find peaks on a fine grid (e.g. 1 nm), or
  refine with a second, narrower scan around the coarse maximum.

## Angular scattering

```python
theta = torch.linspace(0.0, torch.pi, 181)        # scattering angle, 0 = forward
ang = p.get_angular_scattering(k0, theta)
print(ang["i_unpol"].shape)                       # (41, 181): wavelengths x angles
k = 1.0 * k0                                      # k = n_env * k0
dcs = ang["i_unpol"] / k[:, None] ** 2            # differential cross section, nm^2/sr
```

Keys: `S1`, `S2` (complex amplitudes), `i_per` = |S1|² (E perpendicular to the
scattering plane), `i_par` = |S2|² (parallel), `i_unpol` = mean of both,
`pol_degree`, and `theta`, `wavelength`, `k0`. Angles from 0 to 2 pi are accepted
(the pattern is symmetric). Integrated over the sphere,
dσ/dΩ = i_unpol / k² gives `cs_sca`. Forward / backward ratio:
`ang["i_unpol"][:, 0] / ang["i_unpol"][:, -1]` for theta from 0 to pi.

## Near fields

```python
x = torch.linspace(-200.0, 200.0, 81)
X, Z = torch.meshgrid(x, x, indexing="ij")
r_probe = torch.stack([X, torch.zeros_like(X), Z], dim=-1).reshape(-1, 3)   # (6561, 3), xz plane

nf = p.get_nearfields(k0[20], r_probe)            # one wavelength (700 nm)
E_t = nf["E_t"]                                    # (6561, 3) complex, x y z components
intensity = (E_t.abs() ** 2).sum(-1).reshape(X.shape)     # |E|^2 enhancement map
print(float(intensity.max()))
```

- Keys: `E_i`, `H_i` incident, `E_s`, `H_s` scattered, `E_t`, `H_t` total, Cartesian
  components on the last axis. Inside the particle `E_s` is the internal field and
  `E_t = E_s`; outside `E_t = E_s + E_i`.
- Incident wave along +z, E along x, |E0| = 1; H normalized so that the incident H
  has amplitude n_env. Fields at the origin and on interfaces are finite.
- Shapes: `Particle`: `(N_k0, N_positions, 3)`; axes of length 1 are squeezed (one
  `k0`: `(N_positions, 3)`, one position too: `(3,)`). Functional API: always
  `(N_particles, N_k0, N_positions, 3)`.
- `r_probe` must have shape `(N, 3)`: reshape a grid with `.reshape(-1, 3)` and the
  result back with `.reshape(...)`.
- Plot with `plt.imshow(intensity.T, origin="lower", extent=(-200, 200, -200, 200))`
  (transpose: the first grid axis is x).

### Memory and `chunk_size`

Memory grows as n_max x N_particles x N_k0 x N_positions, roughly 250 bytes per
element without gradients and several times that with gradients (n_max ~ 20: 1000
positions x 50 wavelengths ~ 0.25 GB). For large maps or many wavelengths pass
`chunk_size`: positions are evaluated in blocks, the Mie coefficients only once.
With gradients each block is recomputed in the backward pass (checkpointing), so
the memory stays bounded, for about one extra forward evaluation:

```python
nf = p.get_nearfields(k0, r_probe, chunk_size=1000)   # 41 wavelengths, blocks of 1000 positions
print(nf["E_t"].shape)                                 # (41, 6561, 3)
```

Near fields use 15 more orders than the cross sections (fields close to the surface
converge slower); with an explicit `n_max` they use exactly that.

## Mie coefficients

```python
mc = p.get_mie_coefficients(k0)
a_n, b_n = mc["a_n"], mc["b_n"]        # (n_max, 41), orders 1..n_max
print(a_n.shape, int(mc["n_max"]))
```

- Functional API: `pmd.multishell.mie_coefficients(k0, r_layers, eps_layers,
  eps_env)` gives `(n_max, N_particles, N_k0)`.
- Convention of Bohren & Huffman (exp(-i omega t)): `cs_ext = 2 pi / k² sum (2n+1)
  Re(a_n + b_n)`.
- Internal (field) coefficients, homogeneous and core-shell particles only:
  `get_mie_coefficients(k0, return_internal=True, backend="torch")` adds `c_n`,
  `d_n` (core) and `f_n`, `g_n`, `v_n`, `w_n` (shell). Near fields of any number of
  layers do not need them: use `get_nearfields`.
- Dipole polarizabilities for other codes: the torchgdm bridge (topic `torchgdm`)
  converts a_1, b_1 to electric and magnetic polarizabilities.
