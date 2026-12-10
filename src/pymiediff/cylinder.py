# -*- coding: utf-8 -*-
"""Mie theory of infinitely long circular cylinders (2D), pure torch.

Scattering by a homogeneous, core-shell or multilayer circular cylinder
(axis along y, outer radius ``r``) in a lossless medium, illuminated by a plane wave at normal incidence (propagation
along +z, perpendicular to the axis). Everything is differentiable with torch
autograd, vectorized over particles and wavelengths, and runs on GPU.

Two polarizations (Bohren & Huffman, "Absorption and Scattering of Light by
Small Particles", Sec. 8.4):

- ``par``: incident E **parallel** to the cylinder axis (B&H case I, often
  called TM), coefficients ``b_n``;
- ``perp``: incident E **perpendicular** to the axis (B&H case II, often
  called TE), coefficients ``a_n``.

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
both polarizations. Not available yet: oblique incidence.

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


def mie_coefficients(
    k0,
    r_layers,
    eps_layers,
    eps_env=1.0,
    n_max=None,
    precision="double",
) -> dict:
    """Mie coefficients of (multilayer) infinite circular cylinders, normal incidence.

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

    Returns
    -------
    dict
        ``a_n`` (E perpendicular to the axis) and ``b_n`` (E parallel), shape
        ``(n_max + 1, N_part, N_k0)`` for orders ``n = 0..n_max``; ``n``,
        ``n_max``, ``k0``, ``k`` (wavenumber in the medium), ``x`` (outer
        size parameter ``k r``, ``(N_part, N_k0)``), ``x_layers`` and ``m``
        (size parameters and relative refractive indices of the layers,
        ``(N_part, L, N_k0)``), ``r_layers``, ``eps_layers``, ``eps_env``,
        ``n_env``.

    Notes
    -----
    With ``D_n(z) = J_n'(z) / J_n(z)`` and ``H_n = J_n + i Y_n`` (time
    dependence exp(-i omega t)), Bohren & Huffman Eq. (8.38) divided by
    ``J_n(m x)`` reads for a homogeneous cylinder::

        b_n = [J_n'(x) - m D_n(mx) J_n(x)] / [H_n'(x) - m D_n(mx) H_n(x)]
        a_n = [m J_n'(x) - D_n(mx) J_n(x)] / [m H_n'(x) - D_n(mx) H_n(x)]

    For several layers, ``m D_n(mx)`` and ``D_n(mx) / m`` are replaced by
    the log-derivatives (admittances) of the field at the outer surface,
    carried outwards layer by layer (see :func:`_layer_recursion`, and
    :func:`pymiediff.special.cyl_jh_ratio_n` for the ``J_n / H_n`` ratios).
    ``D_n`` of complex arguments comes from a downward recurrence, ``J_n``
    and ``Y_n`` of the real external argument from
    :func:`pymiediff.special.bessel_jy_real`. Where ``|Y_n(x)|`` is too large
    for the floating point range (orders ``n >> x``: thin cylinders in a
    batch with thick ones, or ``n_max ~ |m x|`` for high-index and metallic
    cylinders) the coefficients are below the precision and set to 0.
    """
    return _mie_full(k0, r_layers, eps_layers, eps_env, n_max, precision)


def _mie_full(k0, r_layers, eps_layers, eps_env=1.0, n_max=None, precision="double",
              n_max_extra=0, internal=False):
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
    n_layers = r_layers.shape[1]

    eps_env_r = (eps_env.real if torch.is_complex(eps_env) else eps_env).to(dtype_r)
    n_env_r = torch.sqrt(eps_env_r)  # (1, N_k0)
    k = k0.to(dtype_r) * n_env_r  # (1, N_k0)
    x_layers = k.unsqueeze(1) * r_layers.to(dtype_r).unsqueeze(-1)  # (N_part, L, N_k0)
    x = x_layers[:, -1]  # outer size parameter (N_part, N_k0), real
    m = torch.sqrt(eps_layers.to(dtype_c)) / n_env_r.to(dtype_c).unsqueeze(1)
    m = m.broadcast_to(x_layers.shape)  # (N_part, L, N_k0)
    mx = m * x_layers.to(dtype_c)

    if n_max is None:
        n_max = _truncation_order(x, mx) + int(n_max_extra)
    n_max = int(n_max)

    # external argument: J_n, Y_n and derivatives C_n' = C_{n-1} - (n/x) C_n
    J, Y = special.bessel_jy_real(max(n_max, 1), x)
    J, Y = J[: max(n_max, 1) + 1], Y[: max(n_max, 1) + 1]
    nn = torch.arange(1, n_max + 1, device=x.device, dtype=dtype_r).view(-1, 1, 1)
    J_der = torch.cat([-J[1:2], J[:n_max] - (nn / x) * J[1 : n_max + 1]], dim=0)
    Y_der = torch.cat([-Y[1:2], Y[:n_max] - (nn / x) * Y[1 : n_max + 1]], dim=0)
    J, Y = J[: n_max + 1], Y[: n_max + 1]

    # |Y_n| is huge for n >> x (capped at max**0.45 by bessel_jy_real, so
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

    G_par, G_perp, layers = _layer_recursion(n_max, m, x_layers, return_layers=True)

    b_num = J_der_c - G_par * J_c
    b_den = H_der - G_par * H
    a_num = J_der_c - G_perp * J_c
    a_den = H_der - G_perp * H
    zero = torch.zeros((), dtype=dtype_c, device=x.device)
    b_den = torch.where(huge, one.to(dtype_c), b_den)
    a_den = torch.where(huge, one.to(dtype_c), a_den)
    b_n = torch.where(huge, zero, b_num / b_den)
    a_n = torch.where(huge, zero, a_num / a_den)

    res = dict(
        a_n=a_n,
        b_n=b_n,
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
    )
    if not internal:
        return res
    # boundary values at the outer surface and per-layer data (near fields)
    ext = dict(J=J, J_der=J_der, H=H, H_der=H_der, huge=huge)
    return res, ext, layers


def _layer_recursion(n_max, m, x_layers, return_layers=False):
    """Admittances at the outer surface, for both polarizations.

    Returns ``G_par = m_L f'/f`` and ``G_perp = f'/(m_L f)`` at ``m_L x_L``,
    where ``f`` is the radial function (E_y for ``par``, H_y for ``perp``) in
    the outer layer ``L``: both are continuous across the interfaces (E_y and
    H_phi, or H_y and E_phi). In the core ``f = J_n``; in layer ``l`` it is
    ``f = J_n + Q H_n``, with ``Q`` fixed by the target log-derivative ``h``
    at the inner interface ``z1 = m_l x_{l-1}``. With ``J_n = M e^lam``,
    ``J_n' = Md e^lam`` at ``z1`` and ``z2 = m_l x_l``
    (:func:`pymiediff.special.cyl_j_data`)::

        Theta = -(Md_1 - h M_1) / (D^H_n(z1) - h)
        u     = Theta exp(lam_1 - lam_2) H_n(z2) / H_n(z1)
        f'/f (z2) = (Md_2 + u D^H_n(z2)) / (M_2 + u)

    (Yang's / Peña's recursion for spheres, with cylindrical functions). All
    terms are bounded for thick lossy shells, and no ``J_n'/J_n`` (poles at
    the zeros of ``J_n`` of lossless layers) is formed.

    With ``return_layers``, also returns per layer the data for the fields
    inside it (:func:`nearfields`).
    """
    m0 = m[:, 0].unsqueeze(0)
    z0 = m[:, 0] * x_layers[:, 0]
    D = special.cyl_D1_n(n_max, z0)
    G_par, G_perp = m0 * D, D / m0
    layers = [dict(z2=z0)]
    for i_l in range(1, m.shape[1]):
        m_l = m[:, i_l]
        z1 = m_l * x_layers[:, i_l - 1]
        z2 = m_l * x_layers[:, i_l]
        dat = special.cyl_j_data(n_max, torch.stack([z1, z2], dim=0))
        M, Md, lam, DH = dat["M"], dat["Md"], dat["lam"], dat["DH"]
        jh0 = tuple(t[0] for t in dat["jh0"][:3]) + (dat["jh0"][3][0],)
        jh0_2 = tuple(t[1] for t in dat["jh0"][:3]) + (dat["jh0"][3][1],)
        PH21 = special.cyl_h_ratio_n(
            n_max, z2, z1, DH_1=DH[:, 1], DH_2=DH[:, 0], jh0_1=jh0_2, jh0_2=jh0
        )
        e12 = special._exp_small(lam[:, 0] - lam[:, 1])
        m_l = m_l.unsqueeze(0)
        lay = dict(z1=z1, z2=z2, M1=M[:, 0], Md1=Md[:, 0], M2=M[:, 1], Md2=Md[:, 1],
                   DH1=DH[:, 0], DH2=DH[:, 1], e12=e12, lam2=lam[:, 1], jh0_1=jh0)
        f_out = []
        for pol, h in (("par", G_par / m_l), ("perp", G_perp * m_l)):
            theta = -(Md[:, 0] - h * M[:, 0]) / (DH[:, 0] - h)
            u = theta * e12 * PH21
            f_out.append((Md[:, 1] + u * DH[:, 1]) / (M[:, 1] + u))
            lay["theta_" + pol] = theta
            lay["u_" + pol] = u
        G_par, G_perp = m_l * f_out[0], f_out[1] / m_l
        layers.append(lay)
    if return_layers:
        return G_par, G_perp, layers
    return G_par, G_perp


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
) -> dict:
    """Extinction, scattering and absorption per unit length of cylinders.

    Parameters
    ----------
    k0, r_layers, eps_layers, eps_env, n_max, precision
        See :func:`mie_coefficients`.

    Returns
    -------
    dict
        For each polarization (``par``: incident E parallel to the axis,
        ``perp``: perpendicular) and their average (no suffix, unpolarized
        light): efficiencies ``q_ext``, ``q_sca``, ``q_abs`` (relative to
        ``cs_geo = 2 r``) and cross sections per unit length ``cs_ext``,
        ``cs_sca``, ``cs_abs`` (nm), all of shape ``(N_part, N_k0)``, e.g.
        ``q_sca_par``. Order-resolved efficiencies ``q_ext_orders``,
        ``q_sca_orders`` (shape ``(2, n_max + 1, N_part, N_k0)``: axis 0 is
        ``par``, ``perp``; axis 1 the order ``n = 0..n_max``, with the
        factor 2 of ``n >= 1`` included, so the sum over axis 1 gives the
        polarized total). Also ``wavelength``, ``k0``, ``n``, ``n_max``,
        ``cs_geo``.

    Notes
    -----
    Bohren & Huffman Eqs. (8.36), (8.41)::

        Q_ext = (2/x) Re(b_0 + 2 sum_n b_n),  Q_sca = (2/x) (|b_0|^2 + 2 sum_n |b_n|^2)

    for E parallel to the axis, with ``a_n`` for E perpendicular.
    """
    mc = mie_coefficients(k0, r_layers, eps_layers, eps_env, n_max, precision)
    a_n, b_n, x = mc["a_n"], mc["b_n"], mc["x"]
    n_max = int(mc["n_max"])
    w = _order_weights(n_max, x.device, x.dtype)

    coef = torch.stack([b_n, a_n], dim=0)  # (2, n, Np, Nk): par, perp
    q_ext_orders = (2.0 / x) * w * coef.real
    q_sca_orders = (2.0 / x) * w * coef.abs() ** 2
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
) -> dict:
    """Angular scattering of cylinders in the plane perpendicular to the axis.

    Parameters
    ----------
    k0, r_layers, eps_layers, eps_env, n_max, precision
        See :func:`mie_coefficients`.
    theta : tensor-like
        Scattering angles (rad) in the plane perpendicular to the axis,
        0 = forward. Shape ``(N_theta,)``.

    Returns
    -------
    dict
        ``T_par``, ``T_perp``: complex amplitudes
        ``T_par = b_0 + 2 sum_n b_n cos(n theta)`` (E parallel to the axis,
        B&H ``T_1``) and ``T_perp`` with ``a_n`` (B&H ``T_2``);
        ``i_par = |T_par|^2``, ``i_perp``, ``i_unpol`` (mean), and the
        differential scattering cross sections per unit length
        ``dcs_par = 2 |T_par|^2 / (pi k)`` (nm / rad), ``dcs_perp``,
        ``dcs_unpol``, whose integral over theta from 0 to 2 pi is ``cs_sca``.
        Shapes ``(N_part, N_k0, N_theta)``. Also ``theta``, ``wavelength``,
        ``k0``.
    """
    mc = mie_coefficients(k0, r_layers, eps_layers, eps_env, n_max, precision)
    a_n, b_n, x = mc["a_n"], mc["b_n"], mc["x"]
    n_max = int(mc["n_max"])
    theta = torch.atleast_1d(torch.as_tensor(theta, device=x.device)).to(x.dtype)
    if theta.ndim != 1:
        raise ValueError("`theta` must be a scalar or 1D.")
    w = _order_weights(n_max, x.device, x.dtype).squeeze(-1)  # (n, 1)
    n = torch.arange(n_max + 1, device=x.device, dtype=x.dtype).view(-1, 1)
    cos_nt = (w * torch.cos(n * theta.view(1, -1))).to(a_n.dtype)  # (n, N_theta)
    T_par = torch.einsum("npk,nt->pkt", b_n, cos_nt)
    T_perp = torch.einsum("npk,nt->pkt", a_n, cos_nt)
    i_par = T_par.abs() ** 2
    i_perp = T_perp.abs() ** 2
    k = mc["k"].view(1, -1, 1)
    pref = 2.0 / (torch.pi * k)
    return dict(
        theta=theta,
        wavelength=2 * torch.pi / mc["k0"],
        k0=mc["k0"],
        T_par=T_par,
        T_perp=T_perp,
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


def _layer_amplitudes(mc, ext, layers, m, n_env):
    """Amplitudes of the radial functions in every layer, both polarizations.

    The field (E_y for ``par``, H_y for ``perp``, order ``n``, without the
    factor ``E_0 i^n``) is ``J_n - c_n H_n`` outside (``c = b`` or ``a``,
    times ``n_env`` for ``perp``), ``A_0 J_n(w) / exp(lam_core)`` in the core
    and ``A_l [J_n(w) / exp(lam_2) + Theta exp(lam_1 - lam_2) H_n(w) / H_n(z1)]``
    in layer ``l`` (see :func:`_layer_recursion`). Value and derivative are
    carried inwards from the outer surface: across an interface ``f`` is
    continuous, and so is ``m f'`` (``par``) or ``f' / m`` (``perp``), with
    ``f'`` the derivative with respect to the layer's own argument ``m k r``.
    """
    J, J_der, H, H_der = ext["J"], ext["J_der"], ext["H"], ext["H_der"]
    n_env_c = n_env.to(H.dtype)
    data = dict(
        par=(J - mc["b_n"] * H, J_der - mc["b_n"] * H_der),
        perp=(n_env_c * (J - mc["a_n"] * H), n_env_c * (J_der - mc["a_n"] * H_der)),
    )
    L = m.shape[1]
    core = special.cyl_j_data(int(mc["n_max"]), layers[0]["z2"])
    amps = {}
    for pol, (F, Fd) in data.items():
        A = [None] * L
        m_out = torch.ones_like(m[:, 0])
        for li in range(L - 1, -1, -1):
            m_l = m[:, li]
            ratio = (m_out / m_l) if pol == "par" else (m_l / m_out)
            Fd = Fd * ratio.unsqueeze(0)
            if li == 0:
                A[0] = _ls_amplitude(F, Fd, core["M"], core["Md"])
                break
            lay = layers[li]
            u, theta = lay["u_" + pol], lay["theta_" + pol]
            A[li] = _ls_amplitude(F, Fd, lay["M2"] + u, lay["Md2"] + u * lay["DH2"])
            # value and derivative at the inner interface
            F = A[li] * lay["e12"] * (lay["M1"] + theta)
            Fd = A[li] * lay["e12"] * (lay["Md1"] + theta * lay["DH1"])
            m_out = m_l
        amps[pol] = A
    return amps, core


def _nearfields_eval(r_probe, mc, layers, amps, core, n_layers_abs, E_0):
    """Fields of all polarizations at the positions ``r_probe`` (``(Npos, 3)``)."""
    a_n, b_n = mc["a_n"], mc["b_n"]
    dtype_c = a_n.dtype
    dtype_r = mc["x"].dtype
    device = a_n.device
    n_max = int(mc["n_max"])
    k0, k, n_env = mc["k0"].to(dtype_r), mc["k"], mc["n_env"]  # (N_k0,)
    r_layers = mc["r_layers"].to(dtype_r)
    n_p, n_k0 = a_n.shape[1], a_n.shape[2]
    L = r_layers.shape[1]

    r_probe = r_probe.to(dtype_r)
    xx, zz = r_probe[:, 0], r_probe[:, 2]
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
    c_n = (w_n * E_0 * i_pow).unsqueeze(-1)  # (n, 1, 1, 1)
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

    shape = (n_p, n_k0, n_pos)
    zero = torch.zeros(shape, dtype=dtype_c, device=device)
    out = {key: [zero] * 3 for key in ("E_par", "H_par", "E_perp", "H_perp")}
    for li in range(L + 1):
        # positions outside the region are replaced by one inside it: the
        # radial functions of a region are singular or overflow elsewhere,
        # and NaN in an unused branch would still poison gradients
        rho_reg = torch.where(masks[li], rho_row, r_ref[li])  # (Np, Npos)
        if li < L:
            n_reg = n_layers_abs[:, li]  # (Np, Nk)
            w = (k0.view(1, -1, 1) * n_reg.unsqueeze(-1)) * rho_reg.unsqueeze(1).to(dtype_c)
            dat = special.cyl_j_data(n_max, w)
            if li == 0:
                scale = special._exp_small(dat["lam"] - core["lam"].unsqueeze(-1))
                s_J, sd_J = dat["M"] * scale, dat["Md"] * scale
                shapes = dict(par=(s_J, sd_J), perp=(s_J, sd_J))
            else:
                lay = layers[li]
                scale = special._exp_small(dat["lam"] - lay["lam2"].unsqueeze(-1))
                jh0_1 = tuple(t.unsqueeze(-1) for t in lay["jh0_1"])
                PH = special.cyl_h_ratio_n(
                    n_max, w, lay["z1"].unsqueeze(-1), DH_1=dat["DH"],
                    DH_2=lay["DH1"].unsqueeze(-1), jh0_1=dat["jh0"], jh0_2=jh0_1,
                )
                shapes = {}
                for pol in ("par", "perp"):
                    te = (lay["theta_" + pol] * lay["e12"]).unsqueeze(-1)
                    shapes[pol] = (dat["M"] * scale + te * PH,
                                   dat["Md"] * scale + te * dat["DH"] * PH)
            f = {pol: (amps[pol][li].unsqueeze(-1) * shapes[pol][0],
                       amps[pol][li].unsqueeze(-1) * shapes[pol][1]) for pol in shapes}
        else:
            n_reg = n_env.view(1, -1).to(dtype_c).expand(n_p, n_k0)
            w_r = k.view(1, -1, 1) * rho_reg.unsqueeze(1)  # real (Np, Nk, Npos)
            J, Y = special.bessel_jy_real(n_max + 1, w_r)
            nr = nn[1:].view(-1, 1, 1, 1)
            J_der = torch.cat([-J[1:2], J[:n_max] - (nr / w_r) * J[1 : n_max + 1]], dim=0)
            Y_der = torch.cat([-Y[1:2], Y[:n_max] - (nr / w_r) * Y[1 : n_max + 1]], dim=0)
            Hw = torch.complex(J[: n_max + 1], Y[: n_max + 1])
            Hw_der = torch.complex(J_der, Y_der)
            w = w_r.to(dtype_c)
            ne = n_env.view(1, -1, 1).to(dtype_c)
            bb, aa = b_n.unsqueeze(-1), a_n.unsqueeze(-1)
            f = dict(par=(-bb * Hw, -bb * Hw_der), perp=(-ne * aa * Hw, -ne * aa * Hw_der))

        n3 = n_reg.unsqueeze(-1)  # (Np, Nk, 1)
        # E_y (par) / H_y (perp) and the transverse components (rho, phi)
        g, gd = c_n * f["par"][0], c_n * f["par"][1]
        E_par = (zero, osum(g, cos_n), zero)  # (rho, y, phi)
        H_par = ((1j * n3 / w) * osum(nn4 * g, sin_n), zero, 1j * n3 * osum(gd, cos_n))
        v, vd = c_n * f["perp"][0], c_n * f["perp"][1]
        H_perp = (zero, osum(v, cos_n), zero)
        E_perp = ((-1j / (n3 * w)) * osum(nn4 * v, sin_n), zero, (-1j / n3) * osum(vd, cos_n))

        msk = masks[li].unsqueeze(1)  # (Np, 1, Npos)
        for key, val in (("E_par", E_par), ("H_par", H_par), ("E_perp", E_perp), ("H_perp", H_perp)):
            out[key] = [torch.where(msk, c, acc) for c, acc in zip(val, out[key])]

    # cylindrical (rho, y, phi) -> Cartesian; z = rho cos(phi), x = rho sin(phi)
    sp_, cp_ = torch.sin(phi).to(dtype_c), torch.cos(phi).to(dtype_c)
    res = {}
    for key, (v_r, v_y, v_p) in out.items():
        res[key] = torch.stack([v_r * sp_ + v_p * cp_, v_y, v_r * cp_ - v_p * sp_], dim=-1)

    # incident plane wave along +z in the medium
    phase = (E_0 * torch.exp(1j * k.view(1, -1, 1) * zz.view(1, 1, -1))).to(dtype_c)
    phase = phase.expand(shape)
    z0 = torch.zeros_like(phase)
    ne = n_env.view(1, -1, 1).to(dtype_c)
    inc = dict(
        par=(torch.stack([z0, phase, z0], -1), torch.stack([-ne * phase, z0, z0], -1)),
        perp=(torch.stack([phase, z0, z0], -1), torch.stack([z0, ne * phase, z0], -1)),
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
) -> dict:
    """Near fields of (multilayer) infinite cylinders, normal incidence.

    The cylinder axis is the y axis through the origin, the plane wave
    propagates along +z. Fields do not depend on y.

    Parameters
    ----------
    k0 : tensor-like
        Vacuum wavenumber(s) ``2 pi / wavelength`` (rad/nm), shape ``(N_k0,)``.
    r_probe : tensor-like
        Cartesian positions (nm), shape ``(N_pos, 3)``; the y coordinate is
        ignored.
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

    Returns
    -------
    dict
        For each polarization (suffix ``_par``: incident E parallel to the
        axis, along y; ``_perp``: E perpendicular, along x): incident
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
    ``exp(-i omega t)`` and ``c_n = E_0 i^n (2 - delta_n0)``, outside::

        E_y (par)  = E_0 e^{ikz} - sum_n c_n b_n H_n(kr) cos(n phi)
        H_y (perp) = n_env [E_0 e^{ikz} - sum_n c_n a_n H_n(kr) cos(n phi)]

    and the other components follow from Maxwell's equations,
    ``Z_0 H = curl E / (i k_0)`` and ``E = i curl (Z_0 H) / (k_0 eps)``.
    Inside, the radial functions of every layer are formed from ratios of
    ``J_n`` and ``H_n`` (:func:`pymiediff.special.cyl_j_data`,
    :func:`pymiediff.special.cyl_h_ratio_n`) without over- or underflow,
    their amplitudes from the value and the derivative at the outer
    interface of the layer, carried inwards.
    """
    mc, ext, layers = _mie_full(
        k0, r_layers, eps_layers, eps_env, n_max, precision,
        n_max_extra=NEARFIELD_EXTRA_ORDERS, internal=True,
    )
    m = mc["m"]
    n_env = mc["n_env"]
    amps, core = _layer_amplitudes(mc, ext, layers, m, n_env.view(1, 1, -1))
    n_layers_abs = m * n_env.view(1, 1, -1).to(m.dtype)  # absolute indices (Np, L, Nk)

    r_probe = torch.as_tensor(r_probe, device=m.device)
    if r_probe.ndim != 2 or r_probe.shape[-1] != 3:
        raise ValueError("`r_probe` must have shape (N_pos, 3).")
    n_pos = r_probe.shape[0]
    if chunk_size is None or int(chunk_size) >= n_pos:
        chunks = [r_probe]
    else:
        chunks = torch.split(r_probe, int(chunk_size), dim=0)
    kw = dict(mc=mc, layers=layers, amps=amps, core=core, n_layers_abs=n_layers_abs, E_0=E_0)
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
