# -*- coding: utf-8 -*-
"""Mie theory of infinitely long circular cylinders (2D), pure torch.

Scattering by a homogeneous cylinder of radius ``r`` (axis along y) in a
lossless medium, illuminated by a plane wave at normal incidence (propagation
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

Limitations: only **homogeneous** cylinders (one material, one radius) are
supported. Core-shell and multilayer cylinders are not implemented yet
(``r_layers`` with more than one layer raises ``NotImplementedError``); the
layer axis of ``r_layers`` / ``eps_layers`` is kept only for consistency with
the sphere API. Near fields and oblique incidence are not available either.

Shapes follow the sphere solver (:mod:`pymiediff.multishell`): dimension 0 is
the order, 1 the particle, 2 the wavelength, 3 angles.

.. currentmodule:: pymiediff.cylinder

.. autosummary::
   :toctree: generated/

   mie_coefficients
   cross_sections
   angular_scattering
"""
import math

import torch

from pymiediff import special
from pymiediff.multishell import _broadcast_mie_layers

__all__ = [
    "angular_scattering",
    "cross_sections",
    "mie_coefficients",
]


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
    """Mie coefficients of homogeneous infinite circular cylinders, normal incidence.

    Parameters
    ----------
    k0 : tensor-like
        Vacuum wavenumber(s) ``2 pi / wavelength`` (rad/nm), shape ``(N_k0,)``.
    r_layers : tensor-like
        Cylinder radius (nm): shape ``(1,)`` or ``(N_part, 1)``. Homogeneous
        cylinders only: the layer axis must have length 1 (more layers raise
        ``NotImplementedError``; it is kept for consistency with spheres).
    eps_layers : tensor-like
        Permittivity of the (single) cylinder material: ``(1,)``, ``(N_part, 1)``, ``(1, N_k0)``
        or ``(N_part, 1, N_k0)``.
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
        ``n_max``, ``k0``, ``k`` (wavenumber in the medium), ``x`` (size
        parameter ``k r``), ``m`` (relative refractive index), ``r_layers``,
        ``eps_layers``, ``eps_env``, ``n_env``.

    Notes
    -----
    With ``D_n(z) = J_n'(z) / J_n(z)`` and ``H_n = J_n + i Y_n`` (time
    dependence exp(-i omega t)), Bohren & Huffman Eq. (8.38) divided by
    ``J_n(m x)``::

        b_n = [J_n'(x) - m D_n(mx) J_n(x)] / [H_n'(x) - m D_n(mx) H_n(x)]
        a_n = [m J_n'(x) - D_n(mx) J_n(x)] / [m H_n'(x) - D_n(mx) H_n(x)]

    ``D_n`` of the complex internal argument comes from a downward
    recurrence, ``J_n`` and ``Y_n`` of the real external argument from
    :func:`pymiediff.special.bessel_jy_real`. Where ``|Y_n(x)|`` is too large
    for the floating point range (orders ``n >> x``: thin cylinders in a
    batch with thick ones, or ``n_max ~ |m x|`` for high-index and metallic
    cylinders) the coefficients are below the precision and set to 0.
    """
    dtype_r, dtype_c = _dtypes(precision)
    k0, r_layers, eps_layers, eps_env, _, n_env = _broadcast_mie_layers(
        k0, r_layers, eps_layers, eps_env
    )
    if r_layers.shape[1] != 1:
        raise NotImplementedError(
            "Only homogeneous cylinders (one layer) are implemented so far."
        )
    if torch.is_complex(eps_env) and bool((eps_env.imag != 0).any()):
        raise ValueError("The medium must be lossless (real `eps_env`).")
    if bool((r_layers <= 0).any()):
        raise ValueError("Cylinder radii must be positive.")

    eps_env_r = (eps_env.real if torch.is_complex(eps_env) else eps_env).to(dtype_r)
    n_env_r = torch.sqrt(eps_env_r)  # (1, N_k0)
    k = k0.to(dtype_r) * n_env_r  # (1, N_k0)
    r = r_layers[:, 0:1].to(dtype_r)  # (N_part, 1)
    x = k * r  # (N_part, N_k0), real
    m = torch.sqrt(eps_layers[:, 0, :].to(dtype_c)) / n_env_r.to(dtype_c)
    mx = m * x.to(dtype_c)

    if n_max is None:
        n_max = _truncation_order(x, mx)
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

    D = special.cyl_D1_n(n_max, mx)  # (n_max+1, N_part, N_k0)
    mD = m.unsqueeze(0) * D

    b_num = J_der_c - mD * J_c
    b_den = H_der - mD * H
    a_num = m.unsqueeze(0) * J_der_c - D * J_c
    a_den = m.unsqueeze(0) * H_der - D * H
    zero = torch.zeros((), dtype=dtype_c, device=x.device)
    b_den = torch.where(huge, one.to(dtype_c), b_den)
    a_den = torch.where(huge, one.to(dtype_c), a_den)
    b_n = torch.where(huge, zero, b_num / b_den)
    a_n = torch.where(huge, zero, a_num / a_den)

    return dict(
        a_n=a_n,
        b_n=b_n,
        n=torch.arange(n_max + 1, device=x.device),
        n_max=torch.as_tensor(n_max, device=x.device),
        k0=k0.squeeze(0),
        k=k.squeeze(0),
        x=x,
        m=m,
        r_layers=r_layers,
        eps_layers=eps_layers,
        eps_env=eps_env.squeeze(0),
        n_env=n_env_r.squeeze(0),
    )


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
    """Extinction, scattering and absorption per unit length of homogeneous cylinders.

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
    cs_geo = 2.0 * mc["r_layers"][:, 0:1].to(x.dtype).broadcast_to(x.shape)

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
    """Angular scattering of homogeneous cylinders, plane perpendicular to the axis.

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
