# -*- coding: utf-8 -*-
"""Mie theory of infinitely long circular cylinders (2D), pure torch.

Scattering by a homogeneous, core-shell or multilayer circular cylinder
(axis along y, outer radius ``r``) in a lossless medium, illuminated by a
plane wave at normal incidence (propagation along +z, perpendicular to the
axis; default) or at oblique incidence (``angle_incidence``: angle ``zeta``
between the wave vector and the axis, wave vector ``k (0, cos zeta, sin
zeta)``). Everything is differentiable with torch autograd (also with respect
to the angle), vectorized over particles and wavelengths, and runs on GPU.

Two polarizations (Bohren & Huffman, "Absorption and Scattering of Light by
Small Particles", Sec. 8.4):

- ``par``: incident E in the plane of the axis and the wave vector, i.e.
  **parallel** to the axis at normal incidence (B&H case I, often called
  TM), coefficients ``b_n``;
- ``perp``: incident E **perpendicular** to that plane, along x (B&H case
  II, often called TE), coefficients ``a_n``.

At oblique incidence each polarization also scatters into the other one
(cross-polarized coefficients ``a_n_cross``, ``b_n_cross``).

Cross sections are per unit length (in nm for nm inputs), efficiencies are
relative to the geometric cross section per unit length ``2 r``. Unlike
spheres, the orders run from ``n = 0``: ``n = 0`` and ``n >= 1`` contribute,
and orders ``+n`` and ``-n`` are equal at normal incidence (factor 2 for
``n >= 1``).

Layers are given as for spheres: ``r_layers`` holds the cumulative outer
radii from the core outwards, ``eps_layers`` the permittivities. Multilayer
cylinders use a layer recursion of log-derivatives and ratios of ``J_n`` and
``H_n`` of complex argument (the cylindrical analogue of Peña and Pal's
algorithm), stable for thick lossy and metallic shells and free of poles at
zeros of ``J_n``. Near fields (:func:`nearfields`) inside and outside, for
both polarizations.

Shapes follow the sphere solver (:mod:`pymiediff.multishell`): dimension 0 is
the order, 1 the particle, 2 the wavelength, 3 angles.

.. currentmodule:: pymiediff.cylinder

.. autosummary::
   :toctree: generated/

   mie_coefficients
   cross_sections
   angular_scattering
   nearfields
"""
import math

import numpy as np

import torch

from pymiediff import special
from pymiediff.multishell import _broadcast_mie_layers

__all__ = [
    "angular_scattering",
    "cross_sections",
    "mie_coefficients",
    "nearfields",
]

#: Orders added to the far-field truncation for near fields (as for spheres).
NEARFIELD_EXTRA_ORDERS = 15


def _truncation_order(x, mx):
    """Wiscombe-type order ``x + 4 x^(1/3) + 2``, at least ``|m x|``."""
    x_max = float(x.detach().abs().max())
    n_stop = x_max + 4.05 * x_max ** (1.0 / 3.0) + 2.0
    mx_max = float(mx.detach().abs().max())
    return max(int(round(n_stop)), int(math.ceil(mx_max)), 1)


def _dtypes(precision):
    if precision.lower() == "single":
        return torch.float32, torch.complex64
    if precision.lower() == "double":
        return torch.float64, torch.complex128
    raise ValueError("`precision` must be 'single' or 'double'.")


def _incidence(angle_incidence, m, eps_layers, eps_env_r, dtype_r, dtype_c):
    """``cos`` and ``sin`` of the angle to the axis, and ``mu = sqrt(m^2 - cos^2)``.

    ``mu`` (``(N_part, L, N_k0)``) is the transverse wavenumber of each layer
    in units of the medium's ``k``, with ``Im mu >= 0``. Normal incidence
    (``None``) gives exactly ``cos = 0``, ``sin = 1``, ``mu = m``.
    """
    device = m.device
    if angle_incidence is None:
        return (torch.zeros((), dtype=dtype_r, device=device),
                torch.ones((), dtype=dtype_r, device=device), m, False)
    if torch.is_tensor(angle_incidence):
        zeta = angle_incidence.to(device=device, dtype=dtype_r)
    else:  # python numbers in the solver precision (no float32 round trip)
        zeta = torch.as_tensor(np.asarray(angle_incidence, dtype=np.float64), device=device)
        zeta = zeta.to(dtype_r)
    if zeta.ndim != 0:
        raise ValueError("`angle_incidence` must be a scalar (radians).")
    if not 0.0 < float(zeta.detach()) < math.pi:
        raise ValueError(
            "`angle_incidence` (angle between the wave vector and the cylinder "
            "axis, radians) must be in (0, pi); pi/2 is normal incidence."
        )
    cos_z, sin_z = torch.cos(zeta), torch.sin(zeta)
    m2 = eps_layers.to(dtype_c) / eps_env_r.to(dtype_c).unsqueeze(1)
    mu = torch.sqrt(m2 - cos_z.to(dtype_c) ** 2).broadcast_to(m.shape)
    mu = torch.where(mu.imag < 0, -mu, mu)  # outgoing H_n: Im >= 0
    return cos_z, sin_z, mu, True


def mie_coefficients(
    k0,
    r_layers,
    eps_layers,
    eps_env=1.0,
    n_max=None,
    precision="double",
    angle_incidence=None,
) -> dict:
    """Mie coefficients of (multilayer) infinite circular cylinders.

    Parameters
    ----------
    k0 : tensor-like
        Vacuum wavenumber(s) ``2 pi / wavelength`` (rad/nm), shape ``(N_k0,)``.
    r_layers : tensor-like
        Outer radii (nm) of the layers, cumulative from the core outwards:
        shape ``(L,)`` or ``(N_part, L)``; ``L = 1`` for homogeneous cylinders.
    eps_layers : tensor-like
        Permittivities of the layers: ``(L,)``, ``(N_part, L)``, ``(L, N_k0)``
        or ``(N_part, L, N_k0)``.
    eps_env : tensor-like, default=1.0
        Permittivity of the (lossless) medium, scalar or ``(N_k0,)``.
    n_max : int, optional
        Maximum order. Default: ``x + 4 x^(1/3) + 2`` and at least ``|m x|``,
        with the largest size parameter of the batch.
    precision : {"double", "single"}, default="double"
        Floating point precision.
    angle_incidence : float or torch.Tensor, optional
        Angle (radians) between the incident wave vector and the cylinder
        axis (Bohren & Huffman's ``zeta``), in ``(0, pi)``: the wave vector
        is ``k (0, cos zeta, sin zeta)``. Default: normal incidence,
        ``pi / 2`` (propagation along +z). A scalar; differentiable.

    Returns
    -------
    dict
        ``b_n`` (incident E in the plane of the axis and the wave vector,
        ``par``) and ``a_n`` (E perpendicular to that plane, ``perp``), and
        the cross-polarized ``a_n_cross`` (scattered by ``par`` light into
        the other polarization, B&H ``a_nI``) and ``b_n_cross`` (``perp``
        into ``par``, B&H ``b_nII``; ``b_n_cross = -a_n_cross``), each of
        shape ``(n_max + 1, N_part, N_k0)`` for orders ``n = 0..n_max``; the
        cross-polarized coefficients are zero at normal incidence. Also
        ``n``, ``n_max``, ``k0``, ``k`` (wavenumber in the medium), ``x``
        (outer size parameter ``k r``, ``(N_part, N_k0)``), ``x_layers`` and
        ``m`` (size parameters and relative refractive indices of the layers,
        ``(N_part, L, N_k0)``), ``r_layers``, ``eps_layers``, ``eps_env``,
        ``n_env``, ``angle_incidence``.

    Notes
    -----
    With ``D_n(z) = J_n'(z) / J_n(z)`` and ``H_n = J_n + i Y_n`` (time
    dependence exp(-i omega t)), Bohren & Huffman Eq. (8.38) divided by
    ``J_n(m x)`` reads for a homogeneous cylinder at normal incidence::

        b_n = [J_n'(x) - m D_n(mx) J_n(x)] / [H_n'(x) - m D_n(mx) H_n(x)]
        a_n = [m J_n'(x) - D_n(mx) J_n(x)] / [m H_n'(x) - D_n(mx) H_n(x)]

    For several layers, ``m D_n(mx)`` and ``D_n(mx) / m`` are replaced by
    the log-derivatives (admittances) of the field at the outer surface,
    carried outwards layer by layer (see :func:`_layer_recursion`, and
    :func:`pymiediff.special.cyl_jh_ratio_n` for the ``J_n / H_n`` ratios).

    Oblique incidence: the fields vary as ``exp(i k cos(zeta) y)``; the
    arguments become ``xi = x sin(zeta)`` outside and ``mu_l x_l`` with
    ``mu_l = sqrt(m_l^2 - cos^2 zeta)`` in layer ``l``. The axial fields
    ``E_y`` and ``H_y`` couple at every interface (terms
    ``n cos(zeta) / (mu^2 x)``, zero for ``n = 0``), so the admittances
    become 2x2 matrices per order; the recursion keeps the same form with
    matrix functions of the admittance (no eigen-decomposition). The
    coefficients are normalized to the axial component ``E_0 sin(zeta)`` of
    the incident field, as in B&H Sec. 8.4.

    ``D_n`` of complex arguments comes from a downward recurrence, ``J_n``
    and ``Y_n`` of the real external argument from
    :func:`pymiediff.special.bessel_jy_real`. Where ``|Y_n(x)|`` is too large
    for the floating point range (orders ``n >> x``: thin cylinders in a
    batch with thick ones, or ``n_max ~ |m x|`` for high-index and metallic
    cylinders) the coefficients are below the precision and set to 0.
    """
    return _mie_full(k0, r_layers, eps_layers, eps_env, n_max, precision,
                     angle_incidence=angle_incidence)


# 2x2 matrices per order as tuples (a, b, c, d) = [[a, b], [c, d]]
def _mat_mul(A, B):
    a, b, c, d = A
    e, f, g, h = B
    return (a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h)


def _mat_inv(A):
    a, b, c, d = A
    det = a * d - b * c
    return (d / det, -b / det, -c / det, a / det)


def _mie_full(k0, r_layers, eps_layers, eps_env=1.0, n_max=None, precision="double",
              n_max_extra=0, internal=False, angle_incidence=None):
    """:func:`mie_coefficients`; with ``internal``, also boundary and layer data."""
    dtype_r, dtype_c = _dtypes(precision)
    k0, r_layers, eps_layers, eps_env, _, n_env = _broadcast_mie_layers(
        k0, r_layers, eps_layers, eps_env
    )
    if torch.is_complex(eps_env) and bool((eps_env.imag != 0).any()):
        raise ValueError("The medium must be lossless (real `eps_env`).")
    if bool((r_layers <= 0).any()):
        raise ValueError("Cylinder radii must be positive.")
    if r_layers.shape[1] > 1 and bool((r_layers.diff(dim=1) < 0).any()):
        raise ValueError(
            "`r_layers` are the outer radii of the layers (cumulative): they "
            "must increase from the core outwards."
        )

    eps_env_r = (eps_env.real if torch.is_complex(eps_env) else eps_env).to(dtype_r)
    n_env_r = torch.sqrt(eps_env_r)  # (1, N_k0)
    k = k0.to(dtype_r) * n_env_r  # (1, N_k0)
    x_layers = k.unsqueeze(1) * r_layers.to(dtype_r).unsqueeze(-1)  # (N_part, L, N_k0)
    x = x_layers[:, -1]  # outer size parameter (N_part, N_k0), real
    m = torch.sqrt(eps_layers.to(dtype_c)) / n_env_r.to(dtype_c).unsqueeze(1)
    m = m.broadcast_to(x_layers.shape)  # (N_part, L, N_k0)
    cos_z, sin_z, mu, oblique = _incidence(
        angle_incidence, m, eps_layers, eps_env_r, dtype_r, dtype_c
    )
    xi = x * sin_z  # external argument
    z_layers = mu * x_layers.to(dtype_c)

    if n_max is None:
        n_max = _truncation_order(xi, z_layers) + int(n_max_extra)
    n_max = int(n_max)

    # external argument: J_n, Y_n and derivatives C_n' = C_{n-1} - (n/xi) C_n
    J, Y = special.bessel_jy_real(max(n_max, 1), xi)
    J, Y = J[: max(n_max, 1) + 1], Y[: max(n_max, 1) + 1]
    nn = torch.arange(1, n_max + 1, device=x.device, dtype=dtype_r).view(-1, 1, 1)
    J_der = torch.cat([-J[1:2], J[:n_max] - (nn / xi) * J[1 : n_max + 1]], dim=0)
    Y_der = torch.cat([-Y[1:2], Y[:n_max] - (nn / xi) * Y[1 : n_max + 1]], dim=0)
    J, Y = J[: n_max + 1], Y[: n_max + 1]

    # |Y_n| is huge for n >> xi (capped at max**0.45 by bessel_jy_real, so
    # that no inf enters the graph): freeze it (finite values for autograd)
    # and set the coefficients to zero there, they are ~J_n/Y_n < 1/big
    big = torch.finfo(dtype_r).max ** 0.4
    huge = (Y.detach().abs() > big) | (Y_der.detach().abs() > big)
    huge = torch.cummax(huge.to(torch.int8), dim=0).values.bool()
    one = torch.ones((), dtype=dtype_r, device=x.device)
    Y = torch.where(huge, one, Y)
    Y_der = torch.where(huge, one, Y_der)

    H = torch.complex(J, Y)
    H_der = torch.complex(J_der, Y_der)
    J_c, J_der_c = J.to(dtype_c), J_der.to(dtype_c)

    Z, layers = _layer_recursion(n_max, m, mu, x_layers, cos_z)

    # outer surface: K s = s' / sin(zeta) for the field s = (E_y, Z0 H_y / n_env)
    # outside; incident J e_j, scattered -H S e_j  ->  S = A^-1 B (per order)
    n_all = torch.arange(n_max + 1, device=x.device, dtype=dtype_r).view(-1, 1, 1)
    g_env = cos_z * n_all / (sin_z**2 * x)
    K = (Z[0], Z[1] - g_env, Z[2] - g_env, Z[3])
    hd, jh, jdh = H_der / H, J_c / H, J_der_c / H
    s = sin_z.to(dtype_c)
    A = (hd - s * K[0], -s * K[1], -s * K[2], hd - s * K[3])
    B = (jdh - s * jh * K[0], -s * jh * K[1], -s * jh * K[2], jdh - s * jh * K[3])
    one_c, zero = one.to(dtype_c), torch.zeros((), dtype=dtype_c, device=x.device)
    A = tuple(torch.where(huge, v, a) for v, a in zip((one_c, zero, zero, one_c), A))
    B = tuple(torch.where(huge, zero, b) for b in B)
    S = _mat_mul(_mat_inv(A), B)

    res = dict(
        a_n=S[3],
        b_n=S[0],
        a_n_cross=S[2],
        b_n_cross=-S[1],
        n=torch.arange(n_max + 1, device=x.device),
        n_max=torch.as_tensor(n_max, device=x.device),
        k0=k0.squeeze(0),
        k=k.squeeze(0),
        x=x,
        x_layers=x_layers,
        m=m,
        r_layers=r_layers,
        eps_layers=eps_layers,
        eps_env=eps_env.squeeze(0),
        n_env=n_env_r.squeeze(0),
        angle_incidence=torch.atan2(sin_z, cos_z),
    )
    if not internal:
        return res
    # boundary values at the outer surface and per-layer data (near fields)
    ext = dict(J=J, J_der=J_der, H=H, H_der=H_der, huge=huge, S=S, mu=mu,
               cos_z=cos_z, sin_z=sin_z, oblique=oblique)
    return res, ext, layers


def _layer_recursion(n_max, m, mu, x_layers, cos_z):
    """Surface admittance matrix ``Z`` at the outer surface, and per-layer data.

    The field of order ``n`` is described by ``s = (E_y, Z_0 H_y / n_env)``
    (``E_y ~ cos(n phi)``, ``H_y ~ sin(n phi)`` for ``par`` incidence; the
    ``perp`` case follows by symmetry, see :func:`_mie_full`). Inside layer
    ``l`` each component is a Bessel function of ``w = mu_l k rho``; with
    ``s' = ds/dw = Y s`` (``Y``: 2x2 log-derivative matrix), the tangential
    fields ``E_phi``, ``H_phi`` are proportional to ``Lam_l s' + g_l X s``
    with ``Lam_l = diag(m_l^2 / mu_l, 1 / mu_l)``, ``X = [[0, 1], [1, 0]]``
    and ``g_l = n cos(zeta) / (mu_l^2 x)`` (``x = k rho``). Continuity of
    ``s`` and of ``E_phi``, ``H_phi`` gives at an interface::

        Y_out = Lam_out^-1 (Lam_in Y_in + (g_in - g_out) X)

    Across layer ``l`` (``z1 = mu_l x_{l-1}`` to ``z2 = mu_l x_l``), with
    ``J_n = M e^lam``, ``J_n' = Md e^lam`` (:func:`pymiediff.special.cyl_j_data`)::

        Theta = (D^H_n(z1) I - Y)^-1 (M_1 Y - Md_1 I)
        U     = Theta exp(lam_1 - lam_2) H_n(z2) / H_n(z1)
        Y(z2) = (Md_2 I + D^H_n(z2) U) (M_2 I + U)^-1

    (Yang's / Peña's recursion with cylindrical functions; all matrices
    commute.) At normal incidence the matrices are diagonal, with the
    admittances ``m f'/f`` (``par``) and ``f'/(m f)`` (``perp``). All terms
    are bounded for thick lossy shells, and no ``J_n'/J_n`` (poles at the
    zeros of ``J_n`` of lossless layers) is formed except in the core.

    Returns ``Z = Lam_L Y + g_L X`` at the outer surface (4-tuple, each
    ``(n_max + 1, N_part, N_k0)``) and per layer the data for the fields
    inside it (:func:`nearfields`).
    """
    nn = torch.arange(n_max + 1, device=m.device, dtype=x_layers.dtype).view(-1, 1, 1)

    def lam(i):
        return (m[:, i] ** 2 / mu[:, i]).unsqueeze(0), (1.0 / mu[:, i]).unsqueeze(0)

    def gam(i, x_r):
        return cos_z * nn / (mu[:, i] ** 2 * x_r).unsqueeze(0)

    z0 = mu[:, 0] * x_layers[:, 0]
    D = special.cyl_D1_n(n_max, z0)
    zero = torch.zeros_like(D)
    Y = (D, zero, zero, D)
    l_e, l_g = lam(0)
    layers = [dict(z2=z0)]
    for i_l in range(1, m.shape[1]):
        x_r = x_layers[:, i_l - 1]
        le_o, lg_o = lam(i_l)
        dg = gam(i_l - 1, x_r) - gam(i_l, x_r)
        Y = (l_e * Y[0] / le_o, (l_e * Y[1] + dg) / le_o,
             (l_g * Y[2] + dg) / lg_o, l_g * Y[3] / lg_o)
        mu_l = mu[:, i_l]
        z1 = mu_l * x_layers[:, i_l - 1]
        z2 = mu_l * x_layers[:, i_l]
        dat = special.cyl_j_data(n_max, torch.stack([z1, z2], dim=0))
        M, Md, lam_, DH = dat["M"], dat["Md"], dat["lam"], dat["DH"]
        jh0 = tuple(t[0] for t in dat["jh0"][:3]) + (dat["jh0"][3][0],)
        jh0_2 = tuple(t[1] for t in dat["jh0"][:3]) + (dat["jh0"][3][1],)
        PH21 = special.cyl_h_ratio_n(
            n_max, z2, z1, DH_1=DH[:, 1], DH_2=DH[:, 0], jh0_1=jh0_2, jh0_2=jh0
        )
        e12 = special._exp_small(lam_[:, 0] - lam_[:, 1])
        M1, Md1, DH1 = M[:, 0], Md[:, 0], DH[:, 0]
        M2, Md2, DH2 = M[:, 1], Md[:, 1], DH[:, 1]
        theta = _mat_mul(
            _mat_inv((DH1 - Y[0], -Y[1], -Y[2], DH1 - Y[3])),
            (M1 * Y[0] - Md1, M1 * Y[1], M1 * Y[2], M1 * Y[3] - Md1),
        )
        U = tuple(t * (e12 * PH21) for t in theta)
        Y = _mat_mul(
            (Md2 + DH2 * U[0], DH2 * U[1], DH2 * U[2], Md2 + DH2 * U[3]),
            _mat_inv((M2 + U[0], U[1], U[2], M2 + U[3])),
        )
        l_e, l_g = le_o, lg_o
        layers.append(dict(z1=z1, z2=z2, M1=M1, Md1=Md1, M2=M2, Md2=Md2, DH1=DH1,
                           DH2=DH2, e12=e12, lam2=lam_[:, 1], jh0_1=jh0, theta=theta, U=U))
    g_L = gam(m.shape[1] - 1, x_layers[:, -1])
    Z = (l_e * Y[0], l_e * Y[1] + g_L, l_g * Y[2] + g_L, l_g * Y[3])
    return Z, layers


def _order_weights(n_max, device, dtype):
    """1 for n = 0, 2 for n >= 1 (orders +n and -n)."""
    w = torch.full((n_max + 1,), 2.0, device=device, dtype=dtype)
    w[0] = 1.0
    return w.view(-1, 1, 1)


def cross_sections(
    k0,
    r_layers,
    eps_layers,
    eps_env=1.0,
    n_max=None,
    precision="double",
    angle_incidence=None,
) -> dict:
    """Extinction, scattering and absorption per unit length of cylinders.

    Parameters
    ----------
    k0, r_layers, eps_layers, eps_env, n_max, precision, angle_incidence
        See :func:`mie_coefficients`.

    Returns
    -------
    dict
        For each polarization (``par``: incident E in the plane of the axis
        and the wave vector, i.e. parallel to the axis at normal incidence;
        ``perp``: perpendicular to that plane) and their average (no suffix,
        unpolarized light): efficiencies ``q_ext``, ``q_sca``, ``q_abs``
        (relative to ``cs_geo = 2 r``, at every angle of incidence) and
        cross sections per unit length of the cylinder ``cs_ext``,
        ``cs_sca``, ``cs_abs`` (nm), all of shape ``(N_part, N_k0)``, e.g.
        ``q_sca_par``. Order-resolved efficiencies ``q_ext_orders``,
        ``q_sca_orders`` (shape ``(2, n_max + 1, N_part, N_k0)``: axis 0 is
        ``par``, ``perp``; axis 1 the order ``n = 0..n_max``, with the
        factor 2 of ``n >= 1`` and the cross-polarized scattering included,
        so the sum over axis 1 gives the polarized total). Also
        ``wavelength``, ``k0``, ``n``, ``n_max``, ``cs_geo``.

    Notes
    -----
    Bohren & Huffman Eqs. (8.36), (8.41) at normal incidence::

        Q_ext = (2/x) Re(b_0 + 2 sum_n b_n),  Q_sca = (2/x) (|b_0|^2 + 2 sum_n |b_n|^2)

    for ``par``, with ``a_n`` for ``perp``. At oblique incidence the
    cross-polarized coefficients add to the scattering, e.g.
    ``Q_sca = (2/x) sum_n w_n (|b_n|^2 + |a_n_cross|^2)`` for ``par``
    (``w_0 = 1``, ``w_n = 2``), with ``x = k r`` (the cross sections are
    per unit length of the cylinder and the coefficients are normalized to
    the axial incident field, so no ``sin(zeta)`` appears).
    """
    mc = mie_coefficients(k0, r_layers, eps_layers, eps_env, n_max, precision,
                          angle_incidence=angle_incidence)
    a_n, b_n, x = mc["a_n"], mc["b_n"], mc["x"]
    n_max = int(mc["n_max"])
    w = _order_weights(n_max, x.device, x.dtype)

    coef = torch.stack([b_n, a_n], dim=0)  # (2, n, Np, Nk): par, perp
    cross = torch.stack([mc["a_n_cross"], mc["b_n_cross"]], dim=0)
    q_ext_orders = (2.0 / x) * w * coef.real
    q_sca_orders = (2.0 / x) * w * (coef.abs() ** 2 + cross.abs() ** 2)
    cs_geo = 2.0 * mc["r_layers"][:, -1:].to(x.dtype).broadcast_to(x.shape)

    out = dict(
        wavelength=2 * torch.pi / mc["k0"],
        k0=mc["k0"],
        n=mc["n"],
        n_max=mc["n_max"],
        cs_geo=cs_geo,
        q_ext_orders=q_ext_orders,
        q_sca_orders=q_sca_orders,
    )
    q_ext = q_ext_orders.sum(1)
    q_sca = q_sca_orders.sum(1)
    q_abs = q_ext - q_sca
    for name, q in (("ext", q_ext), ("sca", q_sca), ("abs", q_abs)):
        out["q_" + name + "_par"] = q[0]
        out["q_" + name + "_perp"] = q[1]
        out["q_" + name] = 0.5 * (q[0] + q[1])
        out["cs_" + name + "_par"] = q[0] * cs_geo
        out["cs_" + name + "_perp"] = q[1] * cs_geo
        out["cs_" + name] = 0.5 * (q[0] + q[1]) * cs_geo
    return out


def angular_scattering(
    k0,
    theta,
    r_layers,
    eps_layers,
    eps_env=1.0,
    n_max=None,
    precision="double",
    angle_incidence=None,
) -> dict:
    """Angular scattering of cylinders around the axis.

    Parameters
    ----------
    k0, r_layers, eps_layers, eps_env, n_max, precision, angle_incidence
        See :func:`mie_coefficients`.
    theta : tensor-like
        Scattering angles (rad) around the cylinder axis, 0 = forward. At
        normal incidence the scattering is in the plane perpendicular to
        the axis; at oblique incidence on the cone of half-angle ``zeta``
        around the axis (direction ``(sin(zeta) sin(theta), cos(zeta),
        sin(zeta) cos(theta))``). Shape ``(N_theta,)``.

    Returns
    -------
    dict
        Complex amplitudes ``T_par = b_0 + 2 sum_n b_n cos(n theta)`` (B&H
        ``T_1``) and ``T_perp`` with ``a_n`` (B&H ``T_2``), and the
        cross-polarized ``T_par_cross = 2 sum_n a_n_cross sin(n theta)``,
        ``T_perp_cross = 2 sum_n b_n_cross sin(n theta)`` (zero at normal
        incidence and in the forward direction). The scattered far field is
        ``E_s ~ -E_0 sqrt(2 / (pi k rho sin zeta)) exp(i k (rho sin zeta +
        y cos zeta) - i pi/4) [e_m (T_par E_par + T_perp_cross E_perp) +
        e_phi (T_par_cross E_par + T_perp E_perp)]``, with ``e_m`` the unit
        vector in the plane of the axis and the scattered direction (``+y``
        at normal incidence) and ``e_phi`` the azimuthal one. Intensities
        ``i_par = |T_par|^2 + |T_par_cross|^2``, ``i_perp``, ``i_unpol``
        (mean), and the differential scattering cross sections per unit
        length ``dcs_par = 2 i_par / (pi k)`` (nm / rad), ``dcs_perp``,
        ``dcs_unpol``, whose integral over theta from 0 to 2 pi is
        ``cs_sca``. Shapes ``(N_part, N_k0, N_theta)``. Also ``theta``,
        ``wavelength``, ``k0``.
    """
    mc = mie_coefficients(k0, r_layers, eps_layers, eps_env, n_max, precision,
                          angle_incidence=angle_incidence)
    a_n, b_n, x = mc["a_n"], mc["b_n"], mc["x"]
    n_max = int(mc["n_max"])
    theta = torch.atleast_1d(torch.as_tensor(theta, device=x.device)).to(x.dtype)
    if theta.ndim != 1:
        raise ValueError("`theta` must be a scalar or 1D.")
    w = _order_weights(n_max, x.device, x.dtype).squeeze(-1)  # (n, 1)
    n = torch.arange(n_max + 1, device=x.device, dtype=x.dtype).view(-1, 1)
    cos_nt = (w * torch.cos(n * theta.view(1, -1))).to(a_n.dtype)  # (n, N_theta)
    sin_nt = (w * torch.sin(n * theta.view(1, -1))).to(a_n.dtype)
    T_par = torch.einsum("npk,nt->pkt", b_n, cos_nt)
    T_perp = torch.einsum("npk,nt->pkt", a_n, cos_nt)
    T_par_cross = torch.einsum("npk,nt->pkt", mc["a_n_cross"], sin_nt)
    T_perp_cross = torch.einsum("npk,nt->pkt", mc["b_n_cross"], sin_nt)
    i_par = T_par.abs() ** 2 + T_par_cross.abs() ** 2
    i_perp = T_perp.abs() ** 2 + T_perp_cross.abs() ** 2
    k = mc["k"].view(1, -1, 1)
    pref = 2.0 / (torch.pi * k)
    return dict(
        theta=theta,
        wavelength=2 * torch.pi / mc["k0"],
        k0=mc["k0"],
        T_par=T_par,
        T_perp=T_perp,
        T_par_cross=T_par_cross,
        T_perp_cross=T_perp_cross,
        i_par=i_par,
        i_perp=i_perp,
        i_unpol=0.5 * (i_par + i_perp),
        dcs_par=pref * i_par,
        dcs_perp=pref * i_perp,
        dcs_unpol=pref * 0.5 * (i_par + i_perp),
    )


# =============================================================================
# near fields
# =============================================================================
def _ls_amplitude(F, Fd, V, Vd):
    """Amplitude ``A`` with ``A V = F`` and ``A Vd = Fd`` (consistent data), least squares.

    Value and derivative never vanish together, so ``A`` is well conditioned
    also at a node of the field at the interface.
    """
    den = (V * V.conj()).real + (Vd * Vd.conj()).real
    return (F * V.conj() + Fd * Vd.conj()) / den


def _ls_amplitude_mat(F, Fd, P, Q):
    """2x2 amplitude ``A`` with ``P A = F`` and ``Q A = Fd`` (consistent data), least squares."""
    Ph = (P[0].conj(), P[2].conj(), P[1].conj(), P[3].conj())
    Qh = (Q[0].conj(), Q[2].conj(), Q[1].conj(), Q[3].conj())
    N = tuple(a + b for a, b in zip(_mat_mul(Ph, P), _mat_mul(Qh, Q)))
    rhs = tuple(a + b for a, b in zip(_mat_mul(Ph, F), _mat_mul(Qh, Fd)))
    return _mat_mul(_mat_inv(N), rhs)


def _layer_amplitudes(mc, ext, layers):
    """Amplitudes of the radial functions in every layer, for both incidences.

    With ``s = (E_y, Z_0 H_y / n_env)`` per order (without the factor
    ``E_0 sin(zeta) i^n (2 - delta_n0)``) as 2x2 matrices whose columns are
    the two sources of :func:`_mie_full` (``par``, and ``perp`` in the
    representation of ``par``): ``J_n I - H_n S`` outside,
    ``J_n(w) / exp(lam_core) A_0`` in the core and
    ``[J_n(w) / exp(lam_2) I + exp(lam_1 - lam_2) H_n(w) / H_n(z1) Theta] A_l``
    in layer ``l`` (see :func:`_layer_recursion`). Value and derivative are
    carried inwards from the outer surface: across an interface ``s`` and
    ``Lam s' + g X s`` are continuous.
    """
    J, J_der, H, H_der, S = ext["J"], ext["J_der"], ext["H"], ext["H_der"], ext["S"]
    m, mu, cos_z, sin_z = mc["m"], ext["mu"], ext["cos_z"], ext["sin_z"]
    x_layers = mc["x_layers"]
    n_max = int(mc["n_max"])
    nn = torch.arange(n_max + 1, device=m.device, dtype=x_layers.dtype).view(-1, 1, 1)
    J, J_der = J.to(H.dtype), J_der.to(H.dtype)
    F = (J - H * S[0], -H * S[1], -H * S[2], J - H * S[3])
    Fd = (J_der - H_der * S[0], -H_der * S[1], -H_der * S[2], J_der - H_der * S[3])

    L = m.shape[1]
    core = special.cyl_j_data(n_max, layers[0]["z2"])
    l_e_out = l_g_out = 1.0 / sin_z
    mu_out = sin_z
    amps = [None] * L
    for li in range(L - 1, -1, -1):
        x_r = x_layers[:, li]
        mu_l = mu[:, li]
        l_e = (m[:, li] ** 2 / mu_l).unsqueeze(0)
        l_g = (1.0 / mu_l).unsqueeze(0)
        dg = cos_z * nn / (mu_out**2 * x_r).unsqueeze(0) - cos_z * nn / (mu_l**2 * x_r).unsqueeze(0)
        Fd = ((l_e_out * Fd[0] + dg * F[2]) / l_e, (l_e_out * Fd[1] + dg * F[3]) / l_e,
              (l_g_out * Fd[2] + dg * F[0]) / l_g, (l_g_out * Fd[3] + dg * F[1]) / l_g)
        if li == 0:
            amps[0] = tuple(_ls_amplitude(f, fd, core["M"], core["Md"]) for f, fd in zip(F, Fd))
            break
        lay = layers[li]
        U, theta, DH2 = lay["U"], lay["theta"], lay["DH2"]
        P = (lay["M2"] + U[0], U[1], U[2], lay["M2"] + U[3])
        Q = (lay["Md2"] + DH2 * U[0], DH2 * U[1], DH2 * U[2], lay["Md2"] + DH2 * U[3])
        A = _ls_amplitude_mat(F, Fd, P, Q)
        TA = _mat_mul(theta, A)
        amps[li] = (A, TA)
        # value and derivative at the inner interface
        F = tuple(lay["e12"] * (lay["M1"] * a + t) for a, t in zip(A, TA))
        Fd = tuple(lay["e12"] * (lay["Md1"] * a + lay["DH1"] * t) for a, t in zip(A, TA))
        l_e_out, l_g_out, mu_out = l_e, l_g, mu_l
    return amps, core


def _nearfields_eval(r_probe, mc, ext, layers, amps, core, E_0):
    """Fields of both polarizations at the positions ``r_probe`` (``(Npos, 3)``)."""
    S = ext["S"]
    dtype_c = S[0].dtype
    dtype_r = mc["x"].dtype
    device = S[0].device
    n_max = int(mc["n_max"])
    k0, k, n_env = mc["k0"].to(dtype_r), mc["k"], mc["n_env"]  # (N_k0,)
    cos_z, sin_z, oblique = ext["cos_z"], ext["sin_z"], ext["oblique"]
    mu, m = ext["mu"], mc["m"]
    r_layers = mc["r_layers"].to(dtype_r)
    n_p, n_k0 = S[0].shape[1], S[0].shape[2]
    L = r_layers.shape[1]

    r_probe = r_probe.to(dtype_r)
    xx, yy, zz = r_probe[:, 0], r_probe[:, 1], r_probe[:, 2]
    # tiny offset inside the root only: no 0/0 at the axis, positions unchanged
    rho = torch.sqrt(xx**2 + zz**2 + 1e-16)
    phi = torch.atan2(xx, zz)
    n_pos = rho.shape[0]

    nn = torch.arange(n_max + 1, device=device, dtype=dtype_r).view(-1, 1)
    cos_n, sin_n = torch.cos(nn * phi), torch.sin(nn * phi)  # (n, Npos)
    w_n = torch.full((n_max + 1, 1, 1), 2.0, dtype=dtype_r, device=device)
    w_n[0] = 1.0
    i_pow = torch.tensor([1, 1j, -1, -1j], dtype=dtype_c, device=device)
    i_pow = i_pow[torch.arange(n_max + 1, device=device) % 4].view(-1, 1, 1)
    c_n = (w_n * sin_z * E_0 * i_pow).unsqueeze(-1)  # (n, 1, 1, 1)
    nn4 = nn.view(-1, 1, 1, 1).to(dtype_c)

    def osum(coef, ang):  # (n, Np, Nk, Npos) x (n, Npos) -> (Np, Nk, Npos)
        return torch.einsum("npkq,nq->pkq", coef, ang.to(dtype_c))

    # regions: masks (Np, Npos) and one radius inside each region
    r_det = r_layers.detach()
    rho_row = rho.view(1, n_pos)
    masks, r_ref = [], []
    for li in range(L):
        r_hi = r_det[:, li : li + 1]
        if li == 0:
            masks.append(rho_row <= r_hi)
            r_ref.append(0.5 * r_hi)
        else:
            r_lo = r_det[:, li - 1 : li]
            masks.append((rho_row > r_lo) & (rho_row <= r_hi))
            r_ref.append(0.5 * (r_lo + r_hi))
    masks.append(rho_row > r_det[:, -1:])
    r_ref.append(1.5 * r_det[:, -1:])

    ne = n_env.view(1, -1, 1).to(dtype_c)  # (1, Nk, 1)
    ne_c = ne * cos_z  # h / k0
    shape = (n_p, n_k0, n_pos)
    zero = torch.zeros(shape, dtype=dtype_c, device=device)
    out = {key: [zero] * 3 for key in ("E_par", "H_par", "E_perp", "H_perp")}
    for li in range(L + 1):
        # positions outside the region are replaced by one inside it: the
        # radial functions of a region are singular or overflow elsewhere,
        # and NaN in an unused branch would still poison gradients
        rho_reg = torch.where(masks[li], rho_row, r_ref[li])  # (Np, Npos)
        if li < L:
            nu = (n_env.view(1, -1) * mu[:, li]).unsqueeze(-1)  # transverse index (Np, Nk, 1)
            eps = ((n_env.view(1, -1) * m[:, li]) ** 2).unsqueeze(-1)
            w = (k0.view(1, -1, 1) * nu) * rho_reg.unsqueeze(1).to(dtype_c)
            dat = special.cyl_j_data(n_max, w)
            if li == 0:
                scale = special._exp_small(dat["lam"] - core["lam"].unsqueeze(-1))
                s_J, sd_J = dat["M"] * scale, dat["Md"] * scale
                f = [a.unsqueeze(-1) * s_J for a in amps[0]]
                fd = [a.unsqueeze(-1) * sd_J for a in amps[0]]
            else:
                lay = layers[li]
                scale = special._exp_small(dat["lam"] - lay["lam2"].unsqueeze(-1))
                jh0_1 = tuple(t.unsqueeze(-1) for t in lay["jh0_1"])
                PH = special.cyl_h_ratio_n(
                    n_max, w, lay["z1"].unsqueeze(-1), DH_1=dat["DH"],
                    DH_2=lay["DH1"].unsqueeze(-1), jh0_1=dat["jh0"], jh0_2=jh0_1,
                )
                s_J, sd_J = dat["M"] * scale, dat["Md"] * scale
                s_H = lay["e12"].unsqueeze(-1) * PH
                sd_H = s_H * dat["DH"]
                A, TA = amps[li]
                f = [a.unsqueeze(-1) * s_J + t.unsqueeze(-1) * s_H for a, t in zip(A, TA)]
                fd = [a.unsqueeze(-1) * sd_J + t.unsqueeze(-1) * sd_H for a, t in zip(A, TA)]
        else:
            nu = ne * sin_z
            eps = ne**2
            w_r = (k * sin_z).view(1, -1, 1) * rho_reg.unsqueeze(1)  # real (Np, Nk, Npos)
            J, Y = special.bessel_jy_real(n_max + 1, w_r)
            nr = nn[1:].view(-1, 1, 1, 1)
            J_der = torch.cat([-J[1:2], J[:n_max] - (nr / w_r) * J[1 : n_max + 1]], dim=0)
            Y_der = torch.cat([-Y[1:2], Y[:n_max] - (nr / w_r) * Y[1 : n_max + 1]], dim=0)
            Hw = torch.complex(J[: n_max + 1], Y[: n_max + 1])
            Hw_der = torch.complex(J_der, Y_der)
            w = w_r.to(dtype_c)
            f = [-s_.unsqueeze(-1) * Hw for s_ in S]
            fd = [-s_.unsqueeze(-1) * Hw_der for s_ in S]

        pre = 1j / nu
        # par: E_y ~ cos, H_y ~ sin (columns 0); perp: E_y ~ sin, H_y ~ cos,
        # radial functions -s_e, s_g of the second column (see _mie_full)
        fields = {}
        for pol, (e, ed, g, gd), (ang_e, ang_g, sg) in (
            ("par", (f[0], fd[0], f[2], fd[2]), (cos_n, sin_n, 1.0)),
            ("perp", (-f[1], -fd[1], f[3], fd[3]), (sin_n, cos_n, -1.0)),
        ):
            # E_y, dE_y/dw, dE_y/dphi; Z0 H_y, its derivatives
            if pol == "par" or oblique:
                Ey, dEy = osum(c_n * e, ang_e), osum(c_n * ed, ang_e)
                pEy = -sg * osum(c_n * nn4 * e, ang_g)
            else:
                Ey = dEy = pEy = zero
            if pol == "perp" or oblique:
                Hy, dHy = ne * osum(c_n * g, ang_g), ne * osum(c_n * gd, ang_g)
                pHy = sg * ne * osum(c_n * nn4 * g, ang_e)
            else:
                Hy = dHy = pHy = zero
            E_rho = pre * (ne_c * dEy + pHy / w)
            E_phi = pre * (ne_c * pEy / w - dHy)
            H_rho = pre * (ne_c * dHy - eps * pEy / w)
            H_phi = pre * (ne_c * pHy / w + eps * dEy)
            fields["E_" + pol] = (E_rho, Ey, E_phi)
            fields["H_" + pol] = (H_rho, Hy, H_phi)

        msk = masks[li].unsqueeze(1)  # (Np, 1, Npos)
        for key, val in fields.items():
            out[key] = [torch.where(msk, c, acc) for c, acc in zip(val, out[key])]

    # cylindrical (rho, y, phi) -> Cartesian; z = rho cos(phi), x = rho sin(phi)
    sp_, cp_ = torch.sin(phi).to(dtype_c), torch.cos(phi).to(dtype_c)
    res = {}
    for key, (v_r, v_y, v_p) in out.items():
        res[key] = torch.stack([v_r * sp_ + v_p * cp_, v_y, v_r * cp_ - v_p * sp_], dim=-1)
    if oblique:  # all fields vary as exp(i k cos(zeta) y)
        ph_y = torch.exp(1j * (k * cos_z).view(1, -1, 1, 1) * yy.view(1, 1, -1, 1))
        res = {key: v * ph_y for key, v in res.items()}

    # incident plane wave, k (0, cos zeta, sin zeta)
    kz = k.view(1, -1, 1) * (sin_z * zz.view(1, 1, -1))
    if oblique:
        kz = kz + k.view(1, -1, 1) * (cos_z * yy.view(1, 1, -1))
    phase = (E_0 * torch.exp(1j * kz)).to(dtype_c).expand(shape)
    z0 = torch.zeros_like(phase)
    sz, cz = sin_z.to(dtype_c), cos_z.to(dtype_c)
    inc = dict(
        par=(torch.stack([z0, sz * phase, -cz * phase], -1),
             torch.stack([-ne * phase, z0, z0], -1)),
        perp=(torch.stack([phase, z0, z0], -1),
              torch.stack([z0, ne * sz * phase, -ne * cz * phase], -1)),
    )
    outside = masks[-1].unsqueeze(1).unsqueeze(-1)
    fields = {}
    for pol in ("par", "perp"):
        Ei, Hi = inc[pol]
        Es, Hs = res["E_" + pol], res["H_" + pol]
        fields.update({
            "E_i_" + pol: Ei, "H_i_" + pol: Hi, "E_s_" + pol: Es, "H_s_" + pol: Hs,
            "E_t_" + pol: Es + torch.where(outside, Ei, torch.zeros_like(Ei)),
            "H_t_" + pol: Hs + torch.where(outside, Hi, torch.zeros_like(Hi)),
        })
    return fields


def nearfields(
    k0,
    r_probe,
    r_layers,
    eps_layers,
    eps_env=1.0,
    E_0=1.0,
    n_max=None,
    precision="double",
    chunk_size=None,
    angle_incidence=None,
) -> dict:
    """Near fields of (multilayer) infinite cylinders.

    The cylinder axis is the y axis through the origin. The plane wave
    propagates along +z (normal incidence, default; fields do not depend
    on y) or along ``(0, cos zeta, sin zeta)`` with ``angle_incidence =
    zeta`` (all fields vary as ``exp(i k cos(zeta) y)``).

    Parameters
    ----------
    k0 : tensor-like
        Vacuum wavenumber(s) ``2 pi / wavelength`` (rad/nm), shape ``(N_k0,)``.
    r_probe : tensor-like
        Cartesian positions (nm), shape ``(N_pos, 3)``; the y coordinate
        enters only at oblique incidence (phase ``exp(i k cos(zeta) y)``).
    r_layers, eps_layers, eps_env
        See :func:`mie_coefficients`.
    E_0 : complex or float, default=1.0
        Amplitude of the incident electric field.
    n_max : int, optional
        Maximum order. Default: the far-field truncation of
        :func:`mie_coefficients` plus ``NEARFIELD_EXTRA_ORDERS`` (15).
    precision : {"double", "single"}, default="double"
        Floating point precision.
    chunk_size : int, optional
        Evaluate the positions in blocks of at most ``chunk_size``, to bound
        the peak memory (``~ n_max * N_part * N_k0 * chunk_size``). With
        autograd, each block is recomputed in the backward pass (activation
        checkpointing). Default: all positions at once.
    angle_incidence : float or torch.Tensor, optional
        Angle (radians) between the incident wave vector and the axis, see
        :func:`mie_coefficients`. Default: normal incidence.

    Returns
    -------
    dict
        For each polarization (suffix ``_par``: incident E in the plane of
        the axis and the wave vector, ``(0, sin zeta, -cos zeta)``, along y
        at normal incidence; ``_perp``: E along x): incident
        ``E_i``, ``H_i``, scattered ``E_s``, ``H_s`` and total ``E_t``,
        ``H_t`` fields, each of shape ``(N_part, N_k0, N_pos, 3)``
        (Cartesian x, y, z), e.g. ``E_t_par``. Inside the cylinder, ``E_s``
        is the internal field and equals ``E_t``. ``H`` is given as ``Z_0 H``
        (the incident wave has ``|H| = n_env |E|``), as for spheres
        (:func:`pymiediff.multishell.nearfields`).

    Notes
    -----
    With ``z = r cos(phi)``, ``x = r sin(phi)`` (``phi = 0``: forward, as
    the scattering angle of :func:`angular_scattering`), time dependence
    ``exp(-i omega t)`` and ``c_n = E_0 i^n (2 - delta_n0)``, outside at
    normal incidence::

        E_y (par)  = E_0 e^{ikz} - sum_n c_n b_n H_n(kr) cos(n phi)
        H_y (perp) = n_env [E_0 e^{ikz} - sum_n c_n a_n H_n(kr) cos(n phi)]

    and the other components follow from Maxwell's equations,
    ``Z_0 H = curl E / (i k_0)`` and ``E = i curl (Z_0 H) / (k_0 eps)``.
    At oblique incidence ``c_n`` has the factor ``sin(zeta)``, the argument
    is ``k sin(zeta) r``, the cross-polarized terms ``- c_n a_n_cross
    H_n sin(n phi)`` (``Z_0 H_y / n_env``, ``par``) and ``+ c_n b_n_cross
    H_n sin(n phi)`` (``E_y``, ``perp``) appear, and the transverse
    components follow from ``E_y``, ``H_y`` with the axial wavenumber
    ``h = k cos(zeta)``.
    Inside, the radial functions of every layer are formed from ratios of
    ``J_n`` and ``H_n`` (:func:`pymiediff.special.cyl_j_data`,
    :func:`pymiediff.special.cyl_h_ratio_n`) without over- or underflow,
    their amplitudes from the value and the derivative at the outer
    interface of the layer, carried inwards.
    """
    mc, ext, layers = _mie_full(
        k0, r_layers, eps_layers, eps_env, n_max, precision,
        n_max_extra=NEARFIELD_EXTRA_ORDERS, internal=True, angle_incidence=angle_incidence,
    )
    m = mc["m"]
    amps, core = _layer_amplitudes(mc, ext, layers)

    r_probe = torch.as_tensor(r_probe, device=m.device)
    if r_probe.ndim != 2 or r_probe.shape[-1] != 3:
        raise ValueError("`r_probe` must have shape (N_pos, 3).")
    n_pos = r_probe.shape[0]
    if chunk_size is None or int(chunk_size) >= n_pos:
        chunks = [r_probe]
    else:
        chunks = torch.split(r_probe, int(chunk_size), dim=0)
    kw = dict(mc=mc, ext=ext, layers=layers, amps=amps, core=core, E_0=E_0)
    use_ckpt = len(chunks) > 1 and torch.is_grad_enabled()
    results = []
    for r_c in chunks:
        if use_ckpt:
            results.append(torch.utils.checkpoint.checkpoint(
                _nearfields_eval, r_c, use_reentrant=False, **kw))
        else:
            results.append(_nearfields_eval(r_c, **kw))
    if len(results) == 1:
        return results[0]
    return {key: torch.cat([r[key] for r in results], dim=-2) for key in results[0]}
