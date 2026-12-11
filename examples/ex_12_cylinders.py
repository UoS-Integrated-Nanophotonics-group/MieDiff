# encoding: utf-8
"""
Infinite cylinders (2D Mie theory)
==================================

Scattering by an infinitely long silicon nanowire (axis along y), mostly at
normal incidence (core-shell and multilayer cylinders work the same way, with
several radii and materials):

- efficiency spectra for both polarizations (E parallel / perpendicular to the
  wire axis),
- decomposition into the cylindrical orders n = 0, 1, 2, ...,
- angular scattering patterns,
- the gradient of the scattering with respect to the radius,
- core-shell wires (silica core, gold shell),
- near fields of a core-shell wire at its plasmon resonance,
- oblique incidence: spectra versus the angle to the axis, polarization
  conversion, and the gradient with respect to the angle.

author: P. Wiecha, 12/2026
"""
# %%
# imports
# -------

import matplotlib.pyplot as plt
import torch

import pymiediff as pmd

# %%
# setup
# -----
# A silicon wire of 80 nm radius in air. Numbers in `mat_layers` / `mat_env`
# are refractive indices; tabulated materials come from the database.

wl0 = torch.linspace(400.0, 1000.0, 301)
k0 = 2 * torch.pi / wl0

wire = pmd.Cylinder(
    r_layers=[80.0],
    mat_layers=[pmd.materials.MatDatabase("Si")],
    mat_env=1.0,
)
print(wire)

# %%
# efficiency spectra
# ------------------
# `_par`: incident E parallel to the wire axis, `_perp`: perpendicular. The
# efficiencies are relative to the geometric cross section per unit length,
# the diameter 2 r.

cs = wire.get_cross_sections(k0)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
for i, pol in enumerate(["par", "perp"]):
    ax[i].plot(wl0, cs["q_ext_" + pol], label="$Q_{ext}$")
    ax[i].plot(wl0, cs["q_sca_" + pol], label="$Q_{sca}$")
    ax[i].plot(wl0, cs["q_abs_" + pol], label="$Q_{abs}$")
    ax[i].set_title("E {} to axis".format("parallel" if pol == "par" else "perpendicular"))
    ax[i].set_xlabel("wavelength (nm)")
ax[0].set_ylabel("efficiency")
ax[0].legend()
plt.tight_layout()
plt.show()

# %%
# cylindrical orders
# ------------------
# `q_sca_orders` has the shape (2, n_max + 1, N_wavelengths): polarization,
# order n = 0..n_max (the factor 2 of the orders +n and -n is included).

fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
for i, pol in enumerate(["par", "perp"]):
    for n in range(4):
        ax[i].plot(wl0, cs["q_sca_orders"][i, n], label=f"n = {n}")
    ax[i].plot(wl0, cs["q_sca_" + pol], "k--", lw=1, label="total")
    ax[i].set_title("E {} to axis".format("parallel" if pol == "par" else "perpendicular"))
    ax[i].set_xlabel("wavelength (nm)")
ax[0].set_ylabel("$Q_{sca}$")
ax[1].legend()
plt.tight_layout()
plt.show()

# %%
# angular scattering
# ------------------
# Differential scattering cross section per unit length in the plane
# perpendicular to the axis (theta = 0: forward), at three wavelengths.

theta = torch.linspace(0.0, 2 * torch.pi, 361)
fig = plt.figure(figsize=(9, 3))
for i, wl in enumerate([450.0, 600.0, 800.0]):
    ang = wire.get_angular_scattering(2 * torch.pi / torch.tensor(wl), theta)
    ax = plt.subplot(1, 3, i + 1, polar=True)
    ax.plot(theta, ang["dcs_par"], label="E parallel")
    ax.plot(theta, ang["dcs_perp"], label="E perpendicular")
    ax.set_title(f"{wl:.0f} nm")
    ax.set_yticklabels([])
ax.legend(loc="center left", bbox_to_anchor=(1.2, 0.5))
plt.tight_layout()
plt.show()

# %%
# gradient with respect to the radius
# -----------------------------------
# All results are differentiable. Here: the derivative of the scattering
# efficiency (E parallel) at 600 nm with respect to the wire radius, for many
# radii at once with the functional API.

radii = torch.linspace(20.0, 200.0, 181).unsqueeze(1).requires_grad_(True)
k0_600 = 2 * torch.pi / torch.tensor([600.0])
eps_si = pmd.materials.MatDatabase("Si").get_epsilon(wavelength=torch.tensor([600.0]))
q = pmd.cylinder.cross_sections(k0_600, radii, eps_si.reshape(1, 1), eps_env=1.0)["q_sca_par"]
q.sum().backward()

fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].plot(radii.detach(), q.detach())
ax[0].set_ylabel("$Q_{sca}$ (E parallel), 600 nm")
ax[1].plot(radii.detach(), radii.grad)
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_ylabel("$dQ_{sca} / dr$ (1/nm)")
for a in ax:
    a.set_xlabel("radius (nm)")
plt.tight_layout()
plt.show()

# %%
# core-shell wires
# ----------------
# Layers work as for spheres: `r_layers` are the cumulative outer radii from
# the core outwards. Here: a 50 nm silica core with a gold shell of varying
# thickness. The plasmon of the shell (E perpendicular to the axis) red-shifts
# as the shell gets thinner.

mat_au = pmd.materials.MatDatabase("Au")
fig, ax = plt.subplots(figsize=(5, 3.5))
for t_shell in [5.0, 10.0, 20.0, 40.0]:
    shell_wire = pmd.Cylinder(
        r_layers=[50.0, 50.0 + t_shell],
        mat_layers=[1.45, mat_au],
        mat_env=1.33,
    )
    cs_shell = shell_wire.get_cross_sections(k0)
    ax.plot(wl0, cs_shell["q_ext_perp"], label=f"shell {t_shell:.0f} nm")
ax.set_xlabel("wavelength (nm)")
ax.set_ylabel("$Q_{ext}$ (E perpendicular)")
ax.set_title("silica core (r = 50 nm), gold shell, in water")
ax.legend()
plt.tight_layout()
plt.show()

# %%
# near fields
# -----------
# Fields in the plane perpendicular to the axis (xz plane; the wave travels
# along +z) for the 10 nm gold shell at the peak of its extinction (E
# perpendicular). Keys carry the polarization: `E_t_par` (incident E along
# the axis, y), `E_t_perp` (incident E along x). For E perpendicular, the
# shell plasmon concentrates the field at the poles along x and inside the
# shell; for E parallel, the metal shell screens the core.

shell_wire = pmd.Cylinder(r_layers=[50.0, 60.0], mat_layers=[1.45, mat_au], mat_env=1.33)
wl_res = wl0[shell_wire.get_cross_sections(k0)["q_ext_perp"].argmax()]
x = torch.linspace(-150.0, 150.0, 151)
X, Z = torch.meshgrid(x, x, indexing="xy")
r_probe = torch.stack([X.flatten(), torch.zeros_like(X.flatten()), Z.flatten()], dim=-1)
nf = shell_wire.get_nearfields(2 * torch.pi / wl_res, r_probe)

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, pol in zip(ax, ["par", "perp"]):
    intensity = (nf["E_t_" + pol].abs() ** 2).sum(-1).reshape(X.shape)
    im = a.imshow(intensity, extent=(-150, 150, -150, 150), origin="lower", cmap="magma")
    for r_l in (50.0, 60.0):
        a.add_patch(plt.Circle((0, 0), r_l, fill=False, color="w", lw=0.5, ls="--"))
    a.set_title(f"$|E|^2 / |E_0|^2$, E {'parallel' if pol == 'par' else 'perpendicular'}")
    a.set_xlabel("x (nm)")
    a.set_ylabel("z (nm)")
    plt.colorbar(im, ax=a, shrink=0.8)
fig.suptitle(f"silica / 10 nm gold shell, wavelength {float(wl_res):.0f} nm")
plt.tight_layout()
plt.show()

# %%
# oblique incidence
# -----------------
# `angle_incidence` is the angle zeta between the wave vector and the wire
# axis (radians; pi/2 = normal incidence, the default). The wave vector is
# k (0, cos zeta, sin zeta). `_par` is now E in the plane of the axis and the
# wave vector, `_perp` E along x. Each polarization also scatters into the
# other one (`a_n_cross`, `b_n_cross`); this cross-polarized part is
# included in `q_sca`. Efficiencies stay relative to 2 r per unit length of
# the wire. Towards grazing incidence the strong E-parallel resonance
# weakens, broadens and moves to longer wavelengths.

fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
for deg in [90.0, 70.0, 50.0, 30.0]:
    zeta = torch.deg2rad(torch.tensor(deg))
    cs_obl = wire.get_cross_sections(k0, angle_incidence=zeta)
    ax[0].plot(wl0, cs_obl["q_sca_par"], label=f"{deg:.0f} deg")
    ax[1].plot(wl0, cs_obl["q_sca_perp"])
ax[0].set_title("E in the plane of axis and k")
ax[1].set_title("E perpendicular (along x)")
ax[0].set_ylabel("$Q_{sca}$")
ax[0].legend(title="angle to the axis")
for a in ax:
    a.set_xlabel("wavelength (nm)")
plt.tight_layout()
plt.show()

# %%
# The cross-polarized share of the scattering versus the angle, at 600 nm,
# and its derivative with respect to the angle (autograd).

zeta = torch.linspace(0.1, torch.pi / 2, 60, dtype=torch.float64)
share, d_share = [], []
k0_600 = 2 * torch.pi / torch.tensor([600.0])
for z in zeta:
    z = z.clone().requires_grad_(True)
    mc = wire.get_mie_coefficients(k0_600, angle_incidence=z)
    w = torch.ones_like(mc["n"], dtype=torch.float64) * 2
    w[0] = 1
    sca_cross = (w * mc["a_n_cross"].abs() ** 2).sum()
    sca_total = sca_cross + (w * mc["b_n"].abs() ** 2).sum()
    frac = sca_cross / sca_total
    frac.backward()
    share.append(float(frac))
    d_share.append(float(z.grad))

fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].plot(torch.rad2deg(zeta), share)
ax[0].set_ylabel("cross-polarized share of $C_{sca}$ (E par)")
ax[1].plot(torch.rad2deg(zeta), d_share)
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_ylabel("d share / d zeta (1/rad)")
for a in ax:
    a.set_xlabel("angle to the axis (deg)")
plt.tight_layout()
plt.show()
