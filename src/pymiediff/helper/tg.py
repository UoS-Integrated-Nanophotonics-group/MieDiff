# -*- coding: utf-8 -*-
"""
pymiediff.helper.tg
===================

Utility module that bridges **pymiediff** with the optional **torchgdm** package.
It provides:

* Thin wrappers around the TorchGDM API for Mie‑theory based structures,
  exposing auto‑differentiable point‑polarizability (`StructAutodiffMieEffPola3D`)
  and global‑polarizability‑matrix (`StructAutodiffMieGPM3D`) classes.
* Functions to compute Mie scattering coefficients (`mie_ab_sphere_3d_AD`) and to
  extract a full GPM model from a `pymiediff.Particle` (`extract_GPM_sphere_miediff`).
* Helper routines for rotation matrices, plane‑wave configuration generation,
  and evaluation of near‑fields via `pymiediff` (`_eval_mie_all_configs`).

The module lazily imports ``torchgdm``; if the package is missing the public
classes raise a clear ``RuntimeError`` with installation instructions.  All
functions are written to be fully **torch‑autograd** compatible, enabling gradient‑based
optimisation of particle parameters (radii, refractive indices, etc.) in downstream
simulations.

TorchGDM compatibility
----------------------
The GPM extraction helpers live in ``torchgdm.gpm`` from torchgdm 0.64 on, in
``torchgdm.struct.gpm_tools`` for torchgdm 0.58 - 0.63, and in
``torchgdm.struct.eff_model_tools`` up to torchgdm 0.57. They are resolved
through :func:`_import_gpm_tool`, so all layouts work.
:func:`patch_torchgdm_autodiff` is not needed from torchgdm 0.62 on (its solvers
are autograd-safe); for older versions it discovers the solver classes that
define the interaction matrix, and warns when it cannot patch them.

Typical usage
-------------
```python
import pymiediff as pmd
from pymiediff.helper.tg import StructAutodiffMieEffPola3D

# define a core‑shell particle
particle = pmd.Particle(...)
# create an auto‑diff point polarizability structure
struct = StructAutodiffMieEffPola3D(particle, wavelengths=torch.linspace(500, 800, 5))
```

If torchgdm is not installed, importing this module will still succeed,
but any attempt to instantiate the classes will raise the informative
_MissingDependency error.

"""

# %%
import importlib
import inspect
import time
import warnings

import numpy as np
import pymiediff as pmd
import torch

_tg_available = importlib.util.find_spec("torchgdm")


if _tg_available is None:

    class _MissingDependency(RuntimeError):
        def __init__(self, *args, **kwargs):
            super().__init__(
                "The optional dependency 'torchgdm' is required for "
                "'pymiediff.helper.tg' Install it via `pip install torchgdm`."
            )

    StructAutodiffMieEffPola3D = _MissingDependency
    StructAutodiffMieGPM3D = _MissingDependency

else:
    from torchgdm.constants import DTYPE_COMPLEX, DTYPE_FLOAT
    import torchgdm as tg


# --- torchgdm compatibility -------------------------------------------------
# torchgdm 0.58 split `struct/eff_model_tools.py` into the new `struct.gpm_tools`
# subpackage (`extract_gpms.py` + `optimize_gpms.py`). Released torchgdm (<= 0.57)
# still only provides the old module. The GPM extraction helpers are looked up in
# both layouts, so one pymiediff install works against either torchgdm version.
_TG_GPM_TOOL_PATHS = (
    "torchgdm.gpm",  # torchgdm >= 0.64
    "torchgdm.struct.gpm_tools.extract_gpms",  # torchgdm 0.58 - 0.63
    "torchgdm.struct.gpm_tools",  # torchgdm >= 0.58 (re-export)
    "torchgdm.struct.eff_model_tools",  # torchgdm <= 0.57
)


def _torchgdm_version():
    """Return the installed torchgdm version, or "unknown" if unavailable."""
    return getattr(importlib.import_module("torchgdm"), "__version__", "unknown")


#: first torchgdm version whose linear solvers are autograd-safe without patches
_TG_NATIVE_AUTODIFF_VERSION = (0, 62)


def _torchgdm_version_tuple():
    """Installed torchgdm version as ``(major, minor)``; ``(0, 0)`` if unknown."""
    parts = []
    for tok in str(_torchgdm_version()).split(".")[:2]:
        digits = "".join(c for c in tok if c.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    while len(parts) < 2:
        parts.append(0)
    return tuple(parts) if parts[0] or parts[1] else (0, 0)


def _import_gpm_tool(name):
    """Import a GPM-extraction helper from torchgdm, tolerating the 0.58 rename.

    Parameters
    ----------
    name : str
        Attribute name, e.g. ``"extract_gpm_from_fields"``.

    Returns
    -------
    callable
        The requested torchgdm function.

    Raises
    ------
    ImportError
        If no candidate module provides ``name``. The message lists every path
        tried and why each was rejected.
    """
    failures = []
    for module_name in _TG_GPM_TOOL_PATHS:
        try:
            module = importlib.import_module(module_name)
        except ImportError as err:
            failures.append(f"{module_name}: {type(err).__name__}: {err}")
            continue
        obj = getattr(module, name, None)
        if callable(obj):
            return obj
        failures.append(
            f"{module_name}: no callable attribute '{name}'"
        )

    raise ImportError(
        "Could not find GPM extraction helper '{}' in any known torchgdm "
        "location (torchgdm {}). The GPM tools moved from "
        "`torchgdm.struct.eff_model_tools` to `torchgdm.struct.gpm_tools` in "
        "torchgdm 0.58, and to `torchgdm.gpm` in 0.64. Tried:\n  ".format(name, _torchgdm_version())
        + "\n  ".join(failures)
        + "\nPlease install a supported torchgdm version (`pip install "
        "--upgrade torchgdm`)."
    )


def _gpm_fit_defaults_autodiff(extract_func, kwargs):
    """Default GPM fits to torchgdm's unconstrained (differentiable) variant.

    torchgdm 0.64 made GPM extraction passive and reciprocal by default. Both
    projections detach the result from the autograd graph, which would
    silently break gradients through :class:`StructAutodiffMieGPM3D`. Keep
    the differentiable fit unless the caller chose otherwise.
    """
    try:
        params = inspect.signature(extract_func).parameters
    except (TypeError, ValueError):
        return kwargs
    kwargs = dict(kwargs)
    if "passivity" in params:
        kwargs.setdefault("passivity", "none")
    if "reciprocal" in params:
        kwargs.setdefault("reciprocal", False)
    return kwargs


def _resolve_mie_backend(mie_particle, backend):
    """Pick a compatible Mie backend from particle configuration.

    Parameters
    ----------
    mie_particle : pymiediff.Particle
        Particle instance.
    backend : str or None
        Explicit backend override.

    Returns
    -------
    str
        Backend name.
    """
    if backend is not None:
        return backend
    if getattr(mie_particle, "_use_layers", False):
        n_layers = int(mie_particle.r_layers.numel())
        if n_layers > 2:
            return "pena"
    return "torch"


def _get_env_eps(mie_particle, wavelengths, device):
    """Evaluate environment permittivity at given wavelengths.

    Parameters
    ----------
    mie_particle : pymiediff.Particle
        Particle with environment material definition.
    wavelengths : torch.Tensor
        Wavelengths in nm.
    device : str or torch.device
        Target device.

    Returns
    -------
    torch.Tensor
        Environment permittivity values.
    """
    eps_env = mie_particle.mat_env.get_epsilon(wavelength=wavelengths)
    return torch.atleast_1d(torch.as_tensor(eps_env, device=device))


def _get_enclosing_radius(mie_particle):
    """Return outermost particle radius in both API modes.

    Parameters
    ----------
    mie_particle : pymiediff.Particle
        Particle definition.

    Returns
    -------
    torch.Tensor
        Enclosing radius.
    """
    if getattr(mie_particle, "_use_layers", False):
        return mie_particle.r_layers[-1]
    if mie_particle.r_s is None:
        return mie_particle.r_c
    return mie_particle.r_s


# ------ eff. dipole pair extraction from pymiediff particle -------
def mie_ab_sphere_3d_AD(
    mie_particle,
    wavelengths: torch.Tensor,
    n_env=None,
    n_max=2,
    as_dict=False,
    backend=None,
):
    """Return Mie coefficients for a particle in torchgdm-ready layout.

    Parameters
    ----------
    mie_particle : pymiediff.Particle
        Particle definition.
    wavelengths : torch.Tensor
        Wavelengths in nm.
    n_env : float, optional
        Environment refractive index override.
    n_max : int, default=2
        Maximum Mie order.
    as_dict : bool, default=False
        If ``True``, return metadata in addition to coefficients.
    backend : str, optional
        Solver backend (``"torch"``, ``"scipy"``, ``"pena"``). If ``None``,
        selected automatically.

    Returns
    -------
    tuple or dict
        ``(a_n, b_n)`` or dictionary with coefficients and metadata.
    """
    from torchgdm.env import EnvHomogeneous3D

    # --- preparation, tensor conversion
    assert type(mie_particle) == pmd.Particle, "Requires pymiediff particle"
    device = mie_particle.device

    wavelengths = torch.as_tensor(wavelengths, dtype=DTYPE_FLOAT, device=device)
    wavelengths = torch.atleast_1d(wavelengths)
    k0 = 2 * torch.pi / wavelengths

    backend = _resolve_mie_backend(mie_particle, backend)
    eps_env = _get_env_eps(mie_particle, wavelengths, device)
    assert torch.all(eps_env == eps_env[0]), "dispersive environment not supported yet"
    if n_env is not None:
        assert eps_env[0] == n_env**2
        eps_env = n_env**2
    env_3d = EnvHomogeneous3D(env_material=float(eps_env[0].real), device=device)

    # --- get Mie coefficients from pymiediff particle
    miecoeff = mie_particle.get_mie_coefficients(k0=k0, n_max=n_max, backend=backend)

    a_n = miecoeff["a_n"]
    b_n = miecoeff["b_n"]

    if a_n.ndim == 1:  # single wl
        a_n = a_n.unsqueeze(1)  # add empty wavelength dimension
    if b_n.ndim == 1:
        b_n = b_n.unsqueeze(1)

    a_n = a_n.moveaxis(0, 1)
    b_n = b_n.moveaxis(0, 1)  # move Mie-order last

    # full radius
    r_enclosing = _get_enclosing_radius(mie_particle)

    if as_dict:
        return dict(
            a_n=a_n,
            b_n=b_n,
            environment=env_3d,
            n_env=eps_env**0.5,
            device=device,
            r_enclosing=r_enclosing,
            wavelengths=wavelengths,
        )
    else:
        return a_n, b_n


# ------------- GPM extraction from pymiediff particle -------------
def rotation_x(alpha, device="cpu", DTYPE_FLOAT=torch.float32):
    """Return clockwise 3D rotation matrix around x-axis.

    Parameters
    ----------
    alpha : float or torch.Tensor
        Rotation angle in radians.
    device : str or torch.device, default="cpu"
        Target tensor device.
    DTYPE_FLOAT : torch.dtype, default=torch.float32
        Output dtype.

    Returns
    -------
    torch.Tensor
        Rotation matrix of shape ``(3, 3)``.
    """
    alpha = torch.as_tensor(alpha, dtype=DTYPE_FLOAT, device=device)
    s = torch.sin(alpha)
    c = torch.cos(alpha)
    rot_x = torch.as_tensor(
        [[1, 0, 0], [0, c, -s], [0, s, c]],
        dtype=DTYPE_FLOAT,
        device=device,
    )
    return rot_x


def rotation_y(alpha, device="cpu", DTYPE_FLOAT=torch.float32):
    """Return clockwise 3D rotation matrix around y-axis.

    Parameters
    ----------
    alpha : float or torch.Tensor
        Rotation angle in radians.
    device : str or torch.device, default="cpu"
        Target tensor device.
    DTYPE_FLOAT : torch.dtype, default=torch.float32
        Output dtype.

    Returns
    -------
    torch.Tensor
        Rotation matrix of shape ``(3, 3)``.
    """
    alpha = torch.as_tensor(alpha, dtype=DTYPE_FLOAT, device=device)
    s = torch.sin(alpha)
    c = torch.cos(alpha)
    rot_y = torch.as_tensor(
        [[c, 0, s], [0, 1, 0], [-s, 0, c]],
        dtype=DTYPE_FLOAT,
        device=device,
    )
    return rot_y


def rotation_z(alpha, device="cpu", DTYPE_FLOAT=torch.float32):
    """Return clockwise 3D rotation matrix around z-axis.

    Parameters
    ----------
    alpha : float or torch.Tensor
        Rotation angle in radians.
    device : str or torch.device, default="cpu"
        Target tensor device.
    DTYPE_FLOAT : torch.dtype, default=torch.float32
        Output dtype.

    Returns
    -------
    torch.Tensor
        Rotation matrix of shape ``(3, 3)``.
    """
    alpha = torch.as_tensor(alpha, dtype=DTYPE_FLOAT, device=device)
    s = torch.sin(alpha)
    c = torch.cos(alpha)
    rot_z = torch.as_tensor(
        [[c, -s, 0], [s, c, 0], [0, 0, 1]],
        dtype=DTYPE_FLOAT,
        device=device,
    )
    return rot_z


def setup_plane_waves_configs(n_angles, inc_planes=["xz", "xy"]):
    """Create illumination configuration dictionaries for plane waves.

    Parameters
    ----------
    n_angles : int
        Number of in-plane incidence angles.
    inc_planes : list of str, default=["xz", "xy"]
        Incidence planes.

    Returns
    -------
    list of dict
        Illumination definitions with keys ``angle``, ``inc_plane``,
        and ``polarization``.
    """
    inc_fields_conf = []
    for angle in torch.linspace(0, 2 * torch.pi, n_angles + 1)[:-1]:
        for inc in inc_planes:
            for pol in ["s", "p"]:
                inc_fields_conf.append(
                    dict(angle=angle, inc_plane=inc, polarization=pol)
                )
    return inc_fields_conf

def _plane_wave_rotation(inc_angle, inc_plane, polarization, device):
    """Return the rotation from the native pymiediff source to a target wave.

    The native near-field backend corresponds to a +z-propagating plane wave
    with electric field along +x, i.e. a ``yz``-plane ``s`` polarization.
    """
    angle = torch.as_tensor(inc_angle, dtype=DTYPE_FLOAT, device=device)
    sin_a = torch.sin(angle)
    cos_a = torch.cos(angle)
    zero = torch.zeros((), dtype=DTYPE_FLOAT, device=device)
    one = torch.ones((), dtype=DTYPE_FLOAT, device=device)

    if inc_plane == "yz":
        k_dir = torch.stack([zero, sin_a, cos_a])
        if polarization == "s":
            e_dir = torch.stack([one, zero, zero])
        elif polarization == "p":
            e_dir = torch.stack([zero, -cos_a, sin_a])
        else:
            raise ValueError(f"unsupported polarization: {polarization}")
    elif inc_plane == "xz":
        k_dir = torch.stack([sin_a, zero, cos_a])
        if polarization == "s":
            e_dir = torch.stack([zero, one, zero])
        elif polarization == "p":
            e_dir = torch.stack([-cos_a, zero, sin_a])
        else:
            raise ValueError(f"unsupported polarization: {polarization}")
    elif inc_plane == "xy":
        k_dir = torch.stack([sin_a, cos_a, zero])
        if polarization == "s":
            e_dir = torch.stack([zero, zero, one])
        elif polarization == "p":
            e_dir = torch.stack([-cos_a, sin_a, zero])
        else:
            raise ValueError(f"unsupported polarization: {polarization}")
    else:
        raise ValueError(f"unsupported incidence plane: {inc_plane}")

    e_dir = e_dir / torch.linalg.norm(e_dir)
    k_dir = k_dir / torch.linalg.norm(k_dir)
    h_dir = -torch.linalg.cross(e_dir, k_dir)
    h_dir = h_dir / torch.linalg.norm(h_dir)
    frame = torch.stack([e_dir, h_dir, k_dir], dim=0)
    return frame.T


def _gpm_chunk_size(mie_particle, k0, n_env, n_max, budget=2**20):
    """Positions per near-field block for the GPM extraction.

    Bounds ``n_max * N_k0 * chunk`` (the size of the radial function
    tensors) by ``budget`` elements, i.e. 16 MB per tensor in double precision.
    """
    if n_max is None:
        r_enc = float(_get_enclosing_radius(mie_particle).detach())
        x = float(torch.max(k0).detach()) * abs(complex(n_env)) * r_enc
        n_max = int(x + 4.05 * x ** (1 / 3) + 2) + pmd.multishell.NEARFIELD_EXTRA_ORDERS
    return max(64, int(budget // (int(n_max) * len(k0))))


def _eval_mie_all_configs(
    mie_particle, inc_confs, k0, r_probe, r_gpm, n_max=None, backend=None, chunk_size=None
):
    """Evaluate scattered and incident fields for all illuminations at once.

    Rotating the probe positions is equivalent to rotating the source: the
    probe sets of all illumination configurations are stacked into one
    position axis, so the Mie solver is evaluated once for all wavelengths
    and configurations. The incident plane waves are evaluated analytically.

    Parameters
    ----------
    mie_particle : pymiediff.Particle
        Particle model.
    inc_confs : list of dict
        Illumination configs with keys ``angle``, ``inc_plane``, and
        ``polarization``.
    k0 : torch.Tensor
        Vacuum wavevectors, shape ``(N_k0,)``.
    r_probe : torch.Tensor
        Probe coordinates for scattered fields, shape ``(N_probe, 3)``.
    r_gpm : torch.Tensor
        Probe coordinates for incident fields, shape ``(N_gpm, 3)``.
    n_max : int, optional
        Mie truncation order.
    backend : str, optional
        Backend override.
    chunk_size : int, optional
        Positions per near-field block (see :func:`pymiediff.multishell.nearfields`).

    Returns
    -------
    tuple of torch.Tensor
        ``(E_sca, H_sca, E_inc, H_inc)``; scattered fields of shape
        ``(N_k0, N_conf, N_probe, 3)``, incident ones ``(N_k0, N_conf, N_gpm, 3)``.
    """
    from pymiediff.multishell import nearfields

    device = mie_particle.device
    backend = _resolve_mie_backend(mie_particle, backend)

    # rotations from the native source (+z, E along x) to each illumination,
    # columns: e, h, k directions; shape (N_conf, 3, 3)
    rots = torch.stack(
        [
            _plane_wave_rotation(
                inc_angle=c["angle"],
                inc_plane=c["inc_plane"],
                polarization=c["polarization"],
                device=device,
            )
            for c in inc_confs
        ]
    )
    n_conf, n_probe = len(inc_confs), len(r_probe)

    # Work in double precision: with float32 positions, probes that the
    # rotation maps onto the z axis (theta = 0 or pi) give field errors of
    # ~1e-2. The GPM fit inputs are cast to DTYPE_COMPLEX afterwards.
    rots = rots.to(torch.float64)
    k0 = k0.to(torch.float64)
    r_probe = r_probe.to(torch.float64)
    r_gpm = r_gpm.to(torch.float64)

    # scattered fields: all rotated probe sets in one call
    r_probe_rot = torch.einsum("pi,cij->cpj", r_probe, rots).reshape(-1, 3)
    eps_layers, eps_env = mie_particle.get_material_permittivities(k0)
    if chunk_size is None:
        chunk_size = _gpm_chunk_size(
            mie_particle, k0, torch.as_tensor(eps_env).flatten()[0] ** 0.5, n_max
        )
    nf = nearfields(
        k0=k0,
        r_probe=r_probe_rot,
        r_layers=mie_particle.r_layers,
        eps_layers=eps_layers,
        eps_env=eps_env,
        n_max=n_max,
        backend=backend,
        chunk_size=chunk_size,
    )
    assert nf["E_s"].shape[0] == 1, "GPM extraction supports a single particle"

    # reverse the grid rotation on the fields: f @ rot.T
    rot_c = rots.to(dtype=nf["E_s"].dtype)
    e_sca = nf["E_s"][0].reshape(len(k0), n_conf, n_probe, 3)
    h_sca = nf["H_s"][0].reshape(len(k0), n_conf, n_probe, 3)
    e_sca = torch.einsum("kcpi,cji->kcpj", e_sca, rot_c)
    h_sca = torch.einsum("kcpi,cji->kcpj", h_sca, rot_c)

    # incident plane waves at r_gpm: E = e exp(i k k_dir.r), H = n_env h exp(...)
    n_env = torch.as_tensor(eps_env, device=device).to(dtype=rot_c.dtype) ** 0.5
    n_env = torch.broadcast_to(n_env.flatten(), (len(k0),))
    k = k0.to(dtype=rot_c.dtype) * n_env
    kr = torch.einsum("gi,ci->cg", r_gpm, rots[..., 2])
    phase = torch.exp(1j * k.view(-1, 1, 1) * kr.unsqueeze(0)).unsqueeze(-1)  # (Nk, C, G, 1)
    e_inc = phase * rot_c[:, :, 0].view(1, n_conf, 1, 3)
    h_inc = n_env.view(-1, 1, 1, 1) * phase * rot_c[:, :, 1].view(1, n_conf, 1, 3)

    return e_sca, h_sca, e_inc, h_inc


def extract_GPM_sphere_miediff(
    mie_particle,
    wavelengths,
    r_gpm,
    r_probe=None,
    n_src_pw_angles=12,
    r_probe_add=20,  # nm
    n_env=None,
    n_max=None,
    backend=None,
    chunk_size=None,
    verbose=True,
    progress_bar=True,
    **kwargs,
):
    """Extract a GPM model from ``pymiediff`` near fields.

    Parameters
    ----------
    mie_particle : pymiediff.Particle
        Source particle.
    wavelengths : torch.Tensor
        Wavelengths in nm.
    r_gpm : int, float, or torch.Tensor
        GPM support points or number of quasi-random support points to generate.
    r_probe : torch.Tensor, optional
        Probe coordinates for scattered fields.
    n_src_pw_angles : int, default=12
        Number of incidence angles per plane.
    r_probe_add : float, default=20
        Offset from enclosing radius for autogenerated ``r_probe``.
    n_env : float, optional
        Environment refractive index override.
    n_max : int, optional
        Mie truncation order.
    backend : str, optional
        Backend override.
    chunk_size : int, optional
        Positions per near-field block. All wavelengths and illuminations are
        evaluated in one near-field call; blocks bound its memory. Default:
        chosen from the number of wavelengths and the estimated ``n_max``.
    verbose : bool, default=True
        Print progress messages.
    progress_bar : bool, default=True
        Enable tqdm progress bar.
    **kwargs
        Forwarded to torchgdm's ``extract_gpm_from_fields`` (in
        ``torchgdm.gpm`` since 0.64, ``torchgdm.struct.gpm_tools`` in
        0.58 - 0.63, ``torchgdm.struct.eff_model_tools`` before).

    Returns
    -------
    dict
        GPM dictionary compatible with torchgdm structures.

    Notes
    -----
    torchgdm >= 0.64 constrains GPM fits to be passive and reciprocal by
    default. That constrained fit is not differentiable (the GPM loses its
    autograd graph), so this function requests the unconstrained fit
    (``passivity="none", reciprocal=False``) unless these arguments are given
    explicitly. Passing them enables the constraint at the cost of autodiff.
    """
    DEFAULT_R_GPM = 36
    DEFAULT_R_PROBE_PHI = 36
    DEFAULT_R_PROBE_TETA = 18

    from torchgdm.env import EnvHomogeneous3D

    extract_gpm_from_fields = _import_gpm_tool("extract_gpm_from_fields")
    kwargs = _gpm_fit_defaults_autodiff(extract_gpm_from_fields, kwargs)

    # --- preparation, tensor conversion
    assert type(mie_particle) == pmd.Particle, "Requires pymiediff particle"
    device = mie_particle.device

    wavelengths = torch.as_tensor(wavelengths, dtype=DTYPE_FLOAT, device=device)
    wavelengths = torch.atleast_1d(wavelengths)
    k0 = 2 * torch.pi / wavelengths

    backend = _resolve_mie_backend(mie_particle, backend)
    eps_env = _get_env_eps(mie_particle, wavelengths, device)
    assert torch.all(eps_env == eps_env[0]), "dispersive environment not supported yet"
    if n_env is not None:
        assert eps_env[0] == n_env**2
        eps_env = n_env**2
    env_3d = EnvHomogeneous3D(env_material=float(eps_env[0].real), device=device)

    # full radius
    r_enclosing = _get_enclosing_radius(mie_particle)


    # --- gpm locations and extraction probe points
    if verbose:
        t0 = time.time()
        print("Extracting GPM model via pymiediff near-field eval...")

    if r_gpm is None:
        r_gpm = DEFAULT_R_GPM

    if type(r_gpm) in (int, float):
        from scipy.stats import qmc

        r_gpm = int(r_gpm)
        sampler = qmc.Halton(d=3, scramble=False)
        r_gpm = sampler.random(n=r_gpm)
        r_gpm /= np.max(np.linalg.norm(r_gpm, axis=1)) + 0.0001
        r_gpm -= np.mean(r_gpm, axis=0)
        r_gpm *= 0.65 * (float(r_enclosing.detach()) * 2.0)

    if r_probe is None:
        r_probe = tg.tools.geometry.coordinate_map_2d_spherical(
            r=r_enclosing + r_probe_add,
            n_phi=DEFAULT_R_PROBE_PHI,
            n_teta=DEFAULT_R_PROBE_TETA,
            device=mie_particle.device,
        )["r_probe"]

    r_probe = torch.as_tensor(r_probe, dtype=DTYPE_FLOAT, device=device)
    r_gpm = torch.as_tensor(r_gpm, dtype=DTYPE_FLOAT, device=device)

    # --- setup illumination sources (plane waves)
    if verbose:
        print("   setup illuminations...")

    inc_field_configs = setup_plane_waves_configs(
        n_src_pw_angles,
        inc_planes=["xz", "yz", "xy"],
    )

    # --- calc fields: scattering at r_probe; illuminations at r_gpm
    # one Mie evaluation for all wavelengths and illuminations
    e_sca, h_sca, e_inc, h_inc = _eval_mie_all_configs(
        mie_particle,
        inc_field_configs,
        k0,
        r_probe,
        r_gpm,
        n_max=n_max,
        backend=backend,
        chunk_size=chunk_size,
    )

    # normalize each (wavelength, illumination) by its largest field value
    def _amax(f):
        return f.detach().abs().amax(dim=(-2, -1))

    norm = torch.stack([_amax(f) for f in (e_sca, h_sca, e_inc, h_inc)]).amax(0)
    norm = norm.clamp_min(1e-30).unsqueeze(-1).unsqueeze(-1)
    e_sca, h_sca = e_sca / norm, h_sca / norm
    e_inc, h_inc = e_inc / norm, h_inc / norm

    results = []
    for i_wl in tg.tqdm(range(len(k0)), progress_bar=progress_bar, title="GPM extraction"):
        # - optimize GPM
        gpm_dict = extract_gpm_from_fields(
            wavelength=wavelengths[i_wl],
            efields_sca=e_sca[i_wl].to(dtype=DTYPE_COMPLEX).contiguous(),
            hfields_sca=h_sca[i_wl].to(dtype=DTYPE_COMPLEX).contiguous(),
            efields_inc=e_inc[i_wl].to(dtype=DTYPE_COMPLEX).contiguous(),
            hfields_inc=h_inc[i_wl].to(dtype=DTYPE_COMPLEX).contiguous(),
            r_probe=r_probe,
            r_gpm=r_gpm,
            environment=env_3d,
            device=device,
            verbose=False,
            return_all_results=True,
            **kwargs,
        )
        results.append(gpm_dict["GPM"])

    # --- gather and return results
    GPM_N6xN6 = torch.stack(results, dim=0).to(dtype=DTYPE_COMPLEX, device=device)

    # dummy sphere geometry
    from torchgdm.struct.struct3d import sphere
    from torchgdm.struct.struct3d import discretizer_cubic

    _step_dummy_sphere = float(r_enclosing.detach()) / 7  # metadata only: plain floats (device-safe)
    _geo_dummy = discretizer_cubic(
        *sphere(r=float(r_enclosing.detach()) / _step_dummy_sphere),
        step=_step_dummy_sphere,
        z_offset=0,
    )
    _geo_dummy = torch.as_tensor(_geo_dummy, dtype=DTYPE_FLOAT, device=device)

    env_3d.set_device(device)

    dict_gpm = dict(
        r_gpm=r_gpm,
        GPM_N6xN6=GPM_N6xN6,
        wavelengths=wavelengths,
        # additional metadata
        full_geometry=_geo_dummy,
        n_gpm_dp=len(r_gpm),
        r0=torch.as_tensor([0, 0, 0], dtype=DTYPE_FLOAT, device=device),
        enclosing_radius=r_enclosing,
        k0_spectrum=2 * torch.pi / wavelengths,
        environment=env_3d,
        extraction_r_probe=r_probe,
        mie_particle=mie_particle,
    )
    if verbose:
        print("Done in {:.2}s.".format(time.time() - t0))

    return dict_gpm


def combine_gpm_structures_autodiff(structures, environment=None, device=None):
    """Combine autodiff-capable GPM structures without in-place modification.

    This avoids inplace concatenation in torchgdm's `combine`, which can break
    autograd when structure parameters require gradients.
    """
    from torchgdm.struct.struct3d.gpm3d import StructGPM3D

    if not structures:
        raise ValueError("`structures` must contain at least one structure.")

    positions = torch.stack([s.r0 for s in structures], dim=0)
    gpm_dicts = []
    for s in structures:
        if isinstance(s.gpm_dict, list):
            if len(s.gpm_dict) != 1:
                raise ValueError("Expected single-entry gpm_dict for each structure.")
            gpm_dicts.append(s.gpm_dict[0])
        else:
            gpm_dicts.append(s.gpm_dict)

    if environment is None:
        environment = structures[0].environment
    if device is None:
        device = structures[0].device

    return StructGPM3D(
        positions=positions,
        gpm_dicts=gpm_dicts,
        environment=environment,
        device=device,
    )


def _resolve_reduce_block_dims(ls):
    """Return torchgdm's block-dimension reducer, new name first.

    ``torchgdm.linearsystem._reduce_dimensions`` is a deprecated alias of
    ``torchgdm.tools.misc.reduce_block_dims``; prefer the public helper and fall
    back to the alias for older torchgdm releases.
    """
    try:
        from torchgdm.tools.misc import reduce_block_dims

        return reduce_block_dims
    except ImportError:
        pass
    reducer = getattr(ls, "_reduce_dimensions", None)
    if callable(reducer):
        return reducer
    raise ImportError(
        "Could not find torchgdm block-dimension reducer "
        "('torchgdm.tools.misc.reduce_block_dims' or "
        "'torchgdm.linearsystem._reduce_dimensions')."
    )


def _gdotalpha_patchable(cls):
    """Check ``cls`` defines a ``_get_full_Gdotalpha`` this patch can replace.

    The replacement assumes the ``(self, sim, G_func, wavelength)`` signature and
    relies on ``_get_full_interaction_matrix_G_tensors``. torchgdm also ships a
    deprecated ``_LinearSystemFullInverse`` whose same-named method takes
    positions/polarizabilities/self_terms instead, so gating on the signature
    keeps that class untouched.
    """
    func = cls.__dict__.get("_get_full_Gdotalpha")
    if func is None:
        return False
    try:
        params = set(inspect.signature(func).parameters)
    except (TypeError, ValueError):
        return False
    if not {"sim", "G_func", "wavelength"} <= params:
        return False
    return callable(getattr(cls, "_get_full_interaction_matrix_G_tensors", None))


def patch_torchgdm_autodiff():
    """Patch torchgdm linear system to avoid inplace ops that break autograd.

    Returns
    -------
    dict
        Audit report with the keys ``"_get_full_Gdotalpha"``,
        ``"_zero_fill_nonpolarizable_fields"`` and ``"solve"``, each mapping to
        the list of torchgdm class names that were actually patched. A target
        that could not be applied is reported via :class:`UserWarning` rather
        than skipped silently, so a torchgdm rename fails visibly.
        ``"native_autodiff"`` is ``True`` for torchgdm >= 0.62, which needs no
        patch; nothing is patched then.
    """
    report = {
        "_get_full_Gdotalpha": [],
        "_zero_fill_nonpolarizable_fields": [],
        "solve": [],
        "native_autodiff": False,
    }

    if _torchgdm_version_tuple() >= _TG_NATIVE_AUTODIFF_VERSION:
        # torchgdm >= 0.62 (rewritten linear systems) gives correct gradients
        # through all solvers without patches (checked against finite
        # differences for 0.63 and 0.64). The patches below replace methods of
        # the old internals and must not be applied there.
        report["native_autodiff"] = True
        return report

    try:
        import torchgdm.linearsystem as ls
    except Exception as err:
        warnings.warn(
            "patch_torchgdm_autodiff(): could not import "
            "'torchgdm.linearsystem' ({}: {}); no autograd patches applied.".format(
                type(err).__name__, err
            )
        )
        return report

    try:
        reduce_dims = _resolve_reduce_block_dims(ls)
    except ImportError as err:
        warnings.warn("patch_torchgdm_autodiff(): {}".format(err))
        return report

    def _get_full_Gdotalpha_no_inplace(self, sim, G_func, wavelength):
        all_alpha = []
        for s in sim.structures:
            all_alpha += list(
                s.get_polarizability_6x6(wavelength, sim.environment).unbind()
            )
        block_pola = torch.block_diag(*all_alpha)

        all_selfterms = []
        for s in sim.structures:
            all_selfterms += list(
                s.get_selfterm_6x6(wavelength, sim.environment).unbind()
            )
        block_selfterms = torch.block_diag(*all_selfterms)

        ones_gpm = torch.block_diag(
            *[torch.ones_like(s.real).to(torch.int) for s in all_alpha]
        )

        interact_NxNx6x6 = self._get_full_interaction_matrix_G_tensors(
            sim.get_all_positions(), G_func, wavelength
        )
        interact_NxN = reduce_dims(interact_NxNx6x6)
        interact_NxN = interact_NxN.masked_fill(ones_gpm == 1, 0)
        interact_NxN = interact_NxN + block_selfterms

        return torch.matmul(interact_NxN, block_pola)

    # torchgdm moved this method off `LinearSystemBase` onto the concrete solver
    # classes. Patch every class that defines it with the expected signature;
    # subclasses pick the fix up through the MRO.
    for cls_name in dir(ls):
        cls = getattr(ls, cls_name, None)
        if not isinstance(cls, type) or not _gdotalpha_patchable(cls):
            continue
        cls._get_full_Gdotalpha = _get_full_Gdotalpha_no_inplace
        report["_get_full_Gdotalpha"].append(cls_name)

    def _zero_fill_nonpolarizable_fields_no_inplace(self, sim, field_at_polarizable):
        from torchgdm.constants import DTYPE_COMPLEX

        fields_full = torch.zeros(
            (len(sim.illumination_fields), len(sim.get_all_positions()), 6),
            dtype=DTYPE_COMPLEX,
            device=self.device,
        )

        mask_fields = sim._get_polarizable_mask_full_fields().view(-1)
        mask_idx = torch.nonzero(mask_fields, as_tuple=False).squeeze(-1)

        flat_full = fields_full.view(-1)
        flat_vals = field_at_polarizable.view(-1)
        flat_full = flat_full.scatter(0, mask_idx, flat_vals)
        return flat_full.view_as(fields_full)

    for cls_name in ("LinearSystemFullMemEff", "LinearSystemFullInverse"):
        cls = getattr(ls, cls_name, None)
        if cls is None or "_zero_fill_nonpolarizable_fields" not in cls.__dict__:
            continue
        cls._zero_fill_nonpolarizable_fields = (
            _zero_fill_nonpolarizable_fields_no_inplace
        )
        report["_zero_fill_nonpolarizable_fields"].append(cls_name)

    def _solve_no_inplace(self, sim, wavelength, batch_size=32, verbose=1):
        interact = self.get_interact(sim, wavelength, verbose=verbose)
        LU, pivots = torch.linalg.lu_factor(interact.clone())
        f0 = sim._get_polarizablefields_e0_h0(wavelength)
        f0 = f0.view(len(f0), -1, 1)
        f_masked = ls._batched_lu_solve(LU, pivots, f0=f0, batch_size=batch_size)
        eh_inside = self._zero_fill_nonpolarizable_fields(sim, f_masked[..., 0])
        e_inside, h_inside = torch.chunk(eh_inside, 2, dim=2)
        return e_inside, h_inside

    cls = getattr(ls, "LinearSystemFullMemEff", None)
    if cls is not None and "solve" in cls.__dict__:
        cls.solve = _solve_no_inplace
        report["solve"].append("LinearSystemFullMemEff")

    if not report["_get_full_Gdotalpha"]:
        warnings.warn(
            "patch_torchgdm_autodiff(): no torchgdm class defining "
            "_get_full_Gdotalpha(sim, G_func, wavelength) was found in "
            "'torchgdm.linearsystem', so the in-place-operation fix was NOT "
            "applied (torchgdm {}). Gradients through coupled-structure "
            "simulations may be wrong or raise. This usually means torchgdm "
            "renamed or re-homed the method; check the torchgdm changelog. "
            "Available classes: {}".format(
                _torchgdm_version(),
                [n for n in dir(ls) if not n.startswith("__")],
            )
        )

    return report


# ---  torchgdm structure classes based on pymiediff Mie solver
if _tg_available is not None:

    class StructAutodiffMieEffPola3D(tg.struct.StructEffPola3D):
        """TorchGDM Mie-theory based 3D point polarizability with auto-diff support

        Requires `torchGDM` (pip install torchgdm)

        Defines a point polarizability representing a sphere using
        first order (dipolar) Mie coefficients
        """

        __name__ = "Mie-theory sphere dipolar polarizability (3D) structure class"

        def __init__(
            self,
            mie_particle,
            wavelengths: torch.Tensor,
            n_env=None,
            backend=None,
            r0: torch.Tensor = None,
            quadrupol_tol=0.15,
            verbose=True,
        ):
            """Build a dipolar 3D effective-polarizability structure.

            Parameters
            ----------
            mie_particle : :class:`pymiediff.Particle`
                The Mie particle to build a GPM model for.
            wavelengths : torch.Tensor
                Wavelengths (in nm) at which the polarizability is evaluated.
            n_env : float, optional
                Refractive index of the surrounding medium.
                If not provided, use the environment defined in the particle.
            r0 : torch.Tensor, optional
                Position of the point polarizability (x, y, z).  If ``None``,
                the origin ``[0, 0, 0]`` is used.
            quadrupol_tol : float, optional
                Tolerance for the ratio of residual quadrupole terms relative to
                the dipole term.  Wavelengths where the quadrupole contribution
                exceeds this ratio raise a warning (default is ``0.15``).
            verbose : bool, default True
                Print progress information during GPM extraction.

            Returns
            -------
            None
                Initializes the structure in-place.

            Raises
            ------
            ValueError
                If the supplied parameters are inconsistent or insufficient for
                the Mie calculation.

            Notes
            -----
            * The electric and magnetic dipole Mie coefficients are converted to volume‑scaled
            polarizabilities following García‑Etxarri *et al.*, Opt. Express **19**,
            4815 (2011).
            * The torch device for all output tensors is the
              ``mie_particle`` device.
            """
            # prep and imports
            from torchgdm.tools.misc import to_np
            from torchgdm.tools.misc import get_default_device

            # --- preparation, tensor conversion
            assert type(mie_particle) == pmd.Particle, "Requires pymiediff particle"
            self.device = mie_particle.device

            if verbose:
                t0 = time.time()
                print("Extracting eff. dipole model from pymiediff...")

            # tensor conversion
            wavelengths = torch.as_tensor(
                wavelengths, dtype=DTYPE_FLOAT, device=self.device
            )
            wavelengths = torch.atleast_1d(wavelengths)
            k0 = 2 * torch.pi / wavelengths

            # mie coefficients
            mie_results = mie_ab_sphere_3d_AD(
                mie_particle=mie_particle,
                wavelengths=wavelengths,
                n_env=n_env,
                as_dict=True,
                backend=backend,
            )
            a_n = mie_results["a_n"]
            b_n = mie_results["b_n"]
            env = mie_results["environment"]
            n_env = mie_results["n_env"]
            r_enclosing = mie_results["r_enclosing"]

            # check if dipole approximation is good
            a_quadrupol_res = a_n[:, 1].abs()
            wls_violation_a = to_np(
                wavelengths[a_quadrupol_res.to("cpu") > quadrupol_tol]
            )
            if len(wls_violation_a) > 0:
                warnings.warn(
                    "Mie series: {} wavelengths with ".format(len(wls_violation_a))
                    + "significant residual electric quadrupole contribution: "
                    + "{} nm".format([round(r, 1) for r in wls_violation_a])
                )

            b_quadrupol_res = b_n[:, 1].abs()
            wls_violation_b = to_np(
                wavelengths[b_quadrupol_res.to("cpu") > quadrupol_tol]
            )
            if len(wls_violation_b) > 0:
                warnings.warn(
                    "Mie series: {} wavelengths with ".format(len(wls_violation_b))
                    + "significant residual magnetic quadrupole contribution: "
                    + "{} nm".format([round(r, 1) for r in wls_violation_b])
                )

            # convert to polarizabilities (units of volume)
            # see: García-Etxarri, A. et al. Optics Express 19, 4815 (2011)
            a_pE = 1j * 3 / 2 * a_n[:, 0] / k0**3 / n_env**1
            a_mH = 1j * 3 / 2 * b_n[:, 0] / k0**3 / n_env**3

            # populate 6x6 polarizabilities for all wavelengths
            alpha_6x6 = torch.zeros(
                (len(wavelengths), 6, 6), dtype=DTYPE_COMPLEX, device=self.device
            )
            alpha_6x6[:, torch.arange(3), torch.arange(3)] += a_pE.unsqueeze(1)
            alpha_6x6[:, torch.arange(3, 6), torch.arange(3, 6)] += a_mH.unsqueeze(1)

            # set center of mass
            if r0 is None:
                r0 = torch.as_tensor(
                    [0.0, 0.0, 0.0], dtype=DTYPE_FLOAT, device=self.device
                )
            else:
                r0 = torch.as_tensor(r0, dtype=DTYPE_FLOAT, device=self.device)
                r0 = r0.squeeze()
                assert len(r0) == 3

            # wrap up in a dictionary compatible with the point dipole structure class
            alpha_dict = dict(
                r0=r0,
                r0_MD=r0,
                r0_ED=r0,
                alpha_6x6=alpha_6x6,
                wavelengths=wavelengths,
                enclosing_radius=r_enclosing,
                k0_spectrum=k0,
                environment=env,
            )

            # - point polarizability structure with Mie dipolar response
            super().__init__(
                positions=r0,
                alpha_dicts=[alpha_dict],
                device=self.device,
            )

            if verbose:
                print("Done in {:.2}s.".format(time.time() - t0))

    class StructAutodiffMieGPM3D(tg.struct.StructGPM3D):
        """Autodiff-capable TorchGDM GPM structure from a `pymiediff.Particle`."""

        __name__ = "Autodiff-Mie based GPM (3D) structure class"

        def __init__(
            self,
            mie_particle,
            wavelengths: torch.Tensor = None,
            r_gpm: torch.Tensor = None,
            r_probe: torch.Tensor = None,
            n_src_pw_angles: int = 12,
            r_probe_add: float = 20,  # nm
            n_env: float = None,
            n_max: int = None,
            backend=None,
            r0: torch.Tensor = None,
            device: torch.device = None,
            verbose=True,
            progress_bar=True,
            **kwargs,
        ):
            """Build a GPM structure from a single ``pymiediff.Particle``.

            Parameters
            ----------
            mie_particle : pymiediff.Particle
                Particle model used for field generation.
            wavelengths : torch.Tensor
                Wavelengths in nm.
            r_gpm : torch.Tensor
                GPM support coordinates.
            r_probe : torch.Tensor, optional
                Probe coordinates for extraction.
            n_src_pw_angles : int, default=12
                Number of plane-wave incidence angles.
            r_probe_add : float, default=20
                Offset for autogenerated probe sphere.
            n_env : float, optional
                Environment refractive index override.
            n_max : int, optional
                Mie truncation order.
            backend : str, optional
                Backend override.
            r0 : torch.Tensor, optional
                Center position of the structure.
            device : torch.device, optional
                Target device.
            verbose : bool, default=True
                Print progress messages.
            progress_bar : bool, default=True
                Enable progress bar.
            **kwargs
                Forwarded to GPM extraction backend.

            Notes
            -----
            torchgdm re-creates GPM structures through the constructor
            signature of ``StructGPM3D`` (``positions, gpm_dicts, ...``), e.g.
            in ``copy(positions)``. If the first argument is not a
            ``pymiediff.Particle``, the arguments are passed on to
            ``StructGPM3D`` unchanged: the GPMs are already extracted then.
            """
            if not isinstance(mie_particle, pmd.Particle):
                base_kwargs = dict(kwargs)
                if device is not None:
                    base_kwargs["device"] = device
                base_params = inspect.signature(tg.struct.StructGPM3D.__init__).parameters
                if "progress_bar" in base_params:
                    base_kwargs["progress_bar"] = progress_bar
                tg.struct.StructGPM3D.__init__(
                    self, mie_particle, wavelengths, **base_kwargs
                )
                return
            if wavelengths is None or r_gpm is None:
                raise TypeError(
                    "StructAutodiffMieGPM3D requires `wavelengths` and `r_gpm`."
                )

            # --- preparation, tensor conversion
            if device is not None:
                mie_particle.set_device(device)
            device = mie_particle.device
            self.device = device

            gpm_dict = extract_GPM_sphere_miediff(
                mie_particle=mie_particle,
                wavelengths=wavelengths,
                r_gpm=r_gpm,
                r_probe=r_probe,
                n_src_pw_angles=n_src_pw_angles,
                r_probe_add=r_probe_add,
                n_env=n_env,
                n_max=n_max,
                backend=backend,
                verbose=verbose,
                progress_bar=progress_bar,
                **kwargs,
            )

            # set center of mass
            if r0 is None:
                r0 = torch.as_tensor(
                    [0.0, 0.0, 0.0], dtype=DTYPE_FLOAT, device=self.device
                )
            else:
                r0 = torch.as_tensor(r0, dtype=DTYPE_FLOAT, device=self.device)
                r0 = r0.squeeze()
                assert len(r0) == 3

            super().__init__(positions=r0, gpm_dicts=[gpm_dict], device=self.device)


# %%
# test setup
# ----------
if __name__ == "__main__":

    # - config
    # wl0 = torch.linspace(500, 1000, 5)
    import time
    import numpy as np
    import matplotlib.pyplot as plt

    wl0 = torch.as_tensor([600, 700])
    k0 = 2 * torch.pi / wl0

    r_core = 150.0
    r_shell = r_core + 100.0
    n_core = 4.0
    n_shell = 3.0
    n_env = 1.0

    mat_core = pmd.materials.MatConstant(n_core**2)
    mat_shell = pmd.materials.MatConstant(n_shell**2)

    # - setup the particle
    part = pmd.Particle(
        mat_env=n_env,
        r_core=r_core,
        mat_core=mat_core,
        r_shell=r_shell,
        mat_shell=mat_shell,
    )
    print(part)

    # structMieGPM = StructAutodiffMieEffPola3D(part, wavelengths=wl0)
    structMieGPM = StructAutodiffMieGPM3D(part, r_gpm=36, wavelengths=wl0)

    # - illumination field(s)
    e_inc_list = [tg.env.freespace_3d.PlaneWave(e0p=1, e0s=0, inc_angle=0)]

    env = tg.env.freespace_3d.EnvHomogeneous3D(env_material=n_env**2)
    sim = tg.simulation.Simulation(
        structures=[structMieGPM],
        environment=env,
        illumination_fields=e_inc_list,
        wavelengths=wl0,
    )
    sim.run()
    cs = sim.get_spectra_crosssections()
    cs_mie = part.get_cross_sections(k0=k0, backend="torch")
    print(cs_mie["cs_ext"])
    print(cs["ecs"])
    print(cs_mie["cs_ext"] / cs["ecs"])

    projection = "xz"
    idx_wl = 0

    r_probe = tg.tools.geometry.coordinate_map_2d_square(
        2000, 51, r3=500, projection=projection
    )["r_probe"]
    nf_sim = sim.get_nearfield(wl0[idx_wl], r_probe=r_probe)
    nf_mie = part.get_nearfields(k0=k0[idx_wl], r_probe=r_probe, backend="torch")

    # multiple particles + AD
    r_core_ad = torch.tensor(r_core, dtype=DTYPE_FLOAT)
    r_core_ad.requires_grad = True

    p_ad = pmd.Particle(
        mat_env=n_env,
        r_core=r_core_ad,
        mat_core=mat_core,
        r_shell=r_shell,
        mat_shell=mat_shell,
    )

    gpm_dict = extract_GPM_sphere_miediff(p_ad, wavelengths=wl0, r_gpm=36)

    pos_multi = tg.tools.geometry.coordinate_map_1d_circular(r=800, n_phi=6)["r_probe"]
    struct_multi = tg.struct3d.StructGPM3D(pos_multi, len(pos_multi) * [gpm_dict])

    sim_multi = tg.simulation.Simulation(
        structures=struct_multi,
        environment=env,
        illumination_fields=e_inc_list,
        wavelengths=wl0,
    )
    sim_multi.run()

    nf_sim_multi = sim_multi.get_nearfield(wl0[idx_wl], r_probe=r_probe)

    cs_multi = sim_multi.get_spectra_crosssections()
    cs_multi["ecs"][0].backward()
    print(cs_multi["ecs"][0])
    print(r_core_ad.grad)

    #
    # T-matrix multi-particle
    # -----------------
    import treams

    t0 = time.time()

    k0_treams = k0[idx_wl].cpu().numpy()

    materials = [
        treams.Material(n_core**2),
        treams.Material(n_shell**2),
        treams.Material(n_env**2),
    ]
    lmax = 5
    spheres = [
        treams.TMatrix.sphere(lmax, k0_treams, [r_core, r_shell], materials)
        for i in range(len(pos_multi))
    ]
    tm = treams.TMatrix.cluster(spheres, pos_multi.cpu().numpy()).interaction.solve()

    e0_pol = [1, 0, 0]
    inc = treams.plane_wave(
        [0, 0, k0_treams], pol=e0_pol, k0=tm.k0, material=tm.material
    )
    sca = tm @ inc.expand(tm.basis)

    # calc nearfield
    grid = r_probe.cpu().numpy()
    e_sca_treams = sca.efield(grid)
    e_inc_treams = inc.efield(grid)
    e_tot_treams = e_sca_treams + e_inc_treams
    intensity = np.sum(np.abs(e_sca_treams) ** 2, -1)

    print("total time treams: {:.2f}s".format(time.time() - t0))

    #

    plt.figure(figsize=(10, 7))

    # --- single sphere
    plt.subplot(221, title="GPM")
    im = tg.visu2d.scalarfield(
        nf_sim["sca"].get_efield_intensity()[0],
        positions=r_probe,
        projection=projection,
    )
    plt.colorbar(im)
    clim = im.get_clim()
    plt.subplot(222, title="Mie")
    im = tg.visu2d.scalarfield(
        (torch.abs(nf_mie["E_s"]) ** 2).sum(-1),
        positions=r_probe,
        projection=projection,
    )
    plt.colorbar(im)
    im.set_clim(clim)

    # --- multiple spheres
    plt.subplot(223, title="multi-GPM")
    im = tg.visu2d.scalarfield(
        nf_sim_multi["sca"].get_efield_intensity()[0],
        positions=r_probe,
        projection=projection,
    )
    sim_multi.plot_contour(projection=projection)
    plt.colorbar(im)
    clim = im.get_clim()

    plt.subplot(224, title="multi-treams")
    im = tg.visu2d.scalarfield(
        intensity,
        positions=r_probe,
        projection=projection,
    )
    sim_multi.plot_contour(projection=projection)
    plt.colorbar(im)
    im.set_clim(clim)

    plt.tight_layout()
    plt.show()
