# encoding: utf-8
"""
PyMieDiff + TorchGDM: coupled cylinders (2D)
============================================

Several infinitely long cylinders (nanowires) coupled by multiple scattering:
pymiediff cylinders converted to torchgdm 2D structures.

This script demonstrates how to:
  • Turn a core-shell `pmd.Cylinder` into torchgdm 2D models: line dipoles
    (`StructAutodiffMieEffPola2D`) and a global polarizability matrix with all
    orders (`StructAutodiffMieGPM2D`).
  • Check the single-wire models against 2D Mie theory.
  • Simulate a wire dimer with torchgdm and map its near field.
  • Differentiate the dimer extinction with respect to the core radius.

Notes
------------
* requires torchgdm: https://gitlab.com/wiechapeter/torchgdm
* TorchGDM paper:
  S. Ponomareva et al. SciPost Physics Codebases 60 (2025)
  doi: 10.21468/SciPostPhysCodeb.60

author: P. Wiecha, 12/2026
"""
# %%
# imports
# -------
import time
import warnings

import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

import torchgdm as tg
import pymiediff as pmd

warnings.filterwarnings("ignore", message=".*quadrupole.*")  # expected for the dipole model
tg.set_precision("double")

# %%
# the wire: silicon core with a silica shell, axis along y
# ---------------------------------------------------------
# torchgdm 2D structures are infinite along y, like pymiediff cylinders.
wl = torch.linspace(450.0, 900.0, 46, dtype=torch.float64)
k0 = 2 * torch.pi / wl
r_core, r_shell = 75.0, 95.0


def make_wire(r_core):
    return pmd.Cylinder(
        r_layers=torch.stack([torch.as_tensor(r_core, dtype=torch.float64), torch.tensor(r_shell, dtype=torch.float64)]),
        mat_layers=[pmd.materials.MatDatabase("Si"), 1.45],
        mat_env=1.0,
    )


wire = make_wire(r_core)

t0 = time.time()
line_dipole = pmd.helper.tg.StructAutodiffMieEffPola2D(wire, wl, verbose=False)
t1 = time.time()
gpm = pmd.helper.tg.StructAutodiffMieGPM2D(wire, wl, r_gpm=10, verbose=False, progress_bar=False)
t2 = time.time()
print(f"line-dipole model: {t1 - t0:.2f} s, GPM model: {t2 - t1:.2f} s ({len(wl)} wavelengths)")

# %%
# single wire: torchgdm models vs 2D Mie theory
# ----------------------------------------------
# torchgdm `e0s` (E along the axis) is pymiediff "par", `e0p` is "perp".
env = tg.env.EnvHomogeneous2D(env_material=1.0)
waves = dict(
    par=tg.env.freespace_2d.PlaneWave(e0s=1.0, e0p=0.0),
    perp=tg.env.freespace_2d.PlaneWave(e0s=0.0, e0p=1.0),
)


def extinction(structures, wave):
    sim = tg.Simulation(
        structures=structures, environment=env, illumination_fields=[wave], wavelengths=wl
    )
    sim.run(progress_bar=False, verbose=0)
    return sim.get_spectra_crosssections(progress_bar=False)["ecs"][:, 0]


cs_mie = wire.get_cross_sections(k0)

fig, axs = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
for ax, pol in zip(axs, ("par", "perp")):
    ax.plot(wl, cs_mie["cs_ext_" + pol], "k-", lw=3, alpha=0.3, label="Mie (pymiediff)")
    ax.plot(wl, extinction([gpm], waves[pol]), "C0--", label="torchgdm GPM")
    ax.plot(wl, extinction([line_dipole], waves[pol]), "C1:", label="torchgdm line dipoles")
    ax.set_title(f"single wire, {pol}")
    ax.set_xlabel("wavelength (nm)")
axs[0].set_ylabel("extinction cross section (nm)")
axs[0].legend()
plt.tight_layout()
plt.show()

# %%
# a wire dimer
# ------------
# Copies of a model are placed with `translate`. In 2D, coupling decays slowly
# (line sources), so even well separated wires change each other's spectra.
gap = 60.0
shift = torch.tensor([2 * r_shell + gap, 0.0, 0.0])
dimer = [gpm.translate(-shift / 2), gpm.translate(shift / 2)]

fig, axs = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
for ax, pol in zip(axs, ("par", "perp")):
    ax.plot(wl, 2 * cs_mie["cs_ext_" + pol], "k-", lw=3, alpha=0.3, label="2 x single wire")
    ax.plot(wl, extinction(dimer, waves[pol]), "C0-", label="dimer (GPM)")
    ax.set_title(f"dimer, gap {gap:.0f} nm, {pol}")
    ax.set_xlabel("wavelength (nm)")
axs[0].set_ylabel("extinction cross section (nm)")
axs[0].legend()
plt.tight_layout()
plt.show()

# %%
# near field of the dimer
# -----------------------
# torchgdm models give the fields outside the wires (no internal fields).
wl_nf = wl[torch.argmin(abs(wl - 700.0))]
sim = tg.Simulation(
    structures=dimer, environment=env, illumination_fields=[waves["par"]], wavelengths=wl
)
sim.run(progress_bar=False, verbose=0)
x = torch.linspace(-350, 350, 141)
z = torch.linspace(-250, 250, 101)
X, Z = torch.meshgrid(x, z, indexing="xy")
r_probe = torch.stack([X.flatten(), torch.zeros_like(X.flatten()), Z.flatten()], -1)
nf = sim.get_nearfield(wl_nf, r_probe, progress_bar=False)
e2 = (nf["tot"].efield[0].abs() ** 2).sum(-1).reshape(X.shape)
# mask the wires (the model is valid outside them only)
for c in (-shift[0] / 2, shift[0] / 2):
    e2[(X - c) ** 2 + Z**2 < r_shell**2] = float("nan")

plt.figure(figsize=(6, 4))
plt.pcolormesh(X, Z, e2, shading="auto", cmap="magma")
plt.colorbar(label="|E|² / |E0|²")
for c in (-shift[0] / 2, shift[0] / 2):
    plt.gca().add_patch(Circle((float(c), 0), r_shell, fill=False, color="w", lw=0.8))
    plt.gca().add_patch(Circle((float(c), 0), r_core, fill=False, color="w", lw=0.8, ls="--"))
plt.gca().set_aspect("equal")
plt.xlabel("x (nm)")
plt.ylabel("z (nm)")
plt.title(f"dimer, E along the axis, {float(wl_nf):.0f} nm (wave along +z)")
plt.tight_layout()
plt.show()

# %%
# gradient of the dimer extinction with respect to the core radius
# -----------------------------------------------------------------
# The models carry the pymiediff autograd graph into the torchgdm simulation.
wl_g = torch.tensor([700.0], dtype=torch.float64)


def dimer_extinction(r_core):
    m = pmd.helper.tg.StructAutodiffMieGPM2D(
        make_wire(r_core), wl_g, r_gpm=10, verbose=False, progress_bar=False
    )
    sim = tg.Simulation(
        structures=[m.translate(-shift / 2), m.translate(shift / 2)],
        environment=env,
        illumination_fields=[waves["par"]],
        wavelengths=wl_g,
    )
    sim.run(progress_bar=False, verbose=0)
    return sim.get_spectra_crosssections(progress_bar=False)["ecs"][0, 0]


r = torch.tensor(r_core, dtype=torch.float64, requires_grad=True)
(grad,) = torch.autograd.grad(dimer_extinction(r), r)
h = 0.05
fd = (dimer_extinction(r_core + h) - dimer_extinction(r_core - h)) / (2 * h)
print(f"d(ecs)/d(r_core) at 700 nm: autodiff {float(grad):.4f}, finite differences {float(fd):.4f}")
