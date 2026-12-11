# -*- coding: utf-8 -*-
"""Special functions used by :mod:`pymiediff`.

This module provides autograd-friendly spherical Bessel/Hankel functions and
their derivatives, together with Riccati-Bessel forms and vector spherical
harmonic (VSH) helpers used by Mie coefficient and near-field solvers.

Both SciPy-backed and torch-native recurrence implementations are available.
The Peña/Yang log-derivative recurrences are also implemented for stable
multilayer computations. Cylindrical Bessel functions of real argument
(:func:`bessel_jy_real`), the cylindrical log-derivatives of complex argument
(:func:`cyl_D1_n` for ``J_n``, :func:`cyl_DH_n` for ``H_n``) and the
``J_n / H_n`` ratios of the layer recursion (:func:`cyl_jh_ratio_n`) are used
by :mod:`pymiediff.cylinder`.
"""
# %%
import math
import warnings
from typing import Union

import torch
from scipy.special import spherical_jn, spherical_yn
import numpy as np


def _expand_n_z(n, z, **kwargs):
    """Broadcast order and argument tensors for order-wise recurrences.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Evaluation points.

    Returns
    -------
    tuple of torch.Tensor
        ``(_n_range, _z)`` where ``_n_range`` is ``0..n`` and ``_z`` has a
        leading singleton order axis.
    """
    _z = torch.atleast_1d(z)
    # add order dimension (first dim.)
    _z = _z.unsqueeze(0)

    # order
    _n = torch.as_tensor(n, dtype=torch.int, device=z.device).squeeze()
    assert _n.nelement() == 1, "Mie order needs to be integer single element"
    _n_range = torch.arange(_n + 1, device=z.device)
    _n_range = _n_range[(...,) + (None,) * (_z.ndim - _n_range.ndim)]
    return _n_range, _z


def bessel2ndDer(n: torch.Tensor, z: torch.Tensor, bessel, **kwargs):
    """Evaluate second derivative of a spherical Bessel function.

    Parameters
    ----------
    n : torch.Tensor
        Integer order.
    z : torch.Tensor
        Complex argument.
    bessel : callable
        Function implementing ``bessel(n, z)``.

    Returns
    -------
    torch.Tensor
        Second derivative with respect to ``z``.
    """
    # copy: never write into `z`, which shares memory with the caller's tensor
    z = np.where(z == 0, 1e-10, z)
    return (1 / z**2) * ((n**2 - n - z**2) * bessel(n, z) + 2 * z * bessel(n + 1, z))


def _sph_second_derivative(n, z, f, df):
    """f''(z) of a spherical Bessel function from f and f' (torch ops, differentiable)."""
    z = torch.where(z == 0, torch.full_like(z, 1e-10), z)
    return -(2 / z) * df - (1 - n * (n + 1) / z**2) * f


class _AutoDiffJn(torch.autograd.Function):
    @staticmethod
    def forward(n, z):
        n_np, z_np = n.detach().cpu().numpy(), z.detach().cpu().numpy()
        result = torch.from_numpy(spherical_jn(n_np, z_np)).to(z.device)
        return result

    @staticmethod
    def setup_context(ctx, inputs, output):
        n, z = inputs
        result = output
        ctx.save_for_backward(n, z, result)

    @staticmethod
    def backward(ctx, grad_result):
        n, z, _ = ctx.saved_tensors
        # derivative through the autograd Function of f', so that
        # higher derivatives (Hessians, double backward) are exact
        # torch convention for complex inputs: multiply by the conjugate
        return None, grad_result * _AutoDiffdJn.apply(n, z).conj()


# public API
def sph_jn(n: torch.Tensor, z: torch.Tensor, **kwargs):
    """Spherical Bessel function of the first kind.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).

    Returns
    -------
    torch.Tensor
        Values ``j_n(z)`` for orders ``0..n``.
    """
    _n, _z = _expand_n_z(n, z)

    result = _AutoDiffJn.apply(_n, _z)
    return result


class _AutoDiffdJn(torch.autograd.Function):
    @staticmethod
    def forward(n, z):
        n_np, z_np = n.detach().cpu().numpy(), z.detach().cpu().numpy()
        result = torch.from_numpy(spherical_jn(n_np, z_np, derivative=True)).to(z.device)
        return result

    @staticmethod
    def setup_context(ctx, inputs, output):
        n, z = inputs
        result = output
        ctx.save_for_backward(n, z, result)

    @staticmethod
    def backward(ctx, grad_result):
        n, z, d_result = ctx.saved_tensors
        # second derivative from the spherical Bessel equation,
        # f'' = -(2/z) f' - (1 - n(n+1)/z^2) f, with differentiable f and f'
        f = _AutoDiffJn.apply(n, z)
        return None, grad_result * _sph_second_derivative(n, z, f, d_result).conj()


# public API
def sph_jn_der(n: torch.Tensor, z: torch.Tensor, **kwargs):
    """Derivative of spherical Bessel function of the first kind.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).

    Returns
    -------
    torch.Tensor
        Values ``d j_n(z) / dz`` for orders ``0..n``.
    """
    _n, _z = _expand_n_z(n, z)

    result = _AutoDiffdJn.apply(_n, _z)
    return result


class _AutoDiffYn(torch.autograd.Function):
    @staticmethod
    def forward(n, z):
        n_np, z_np = n.detach().cpu().numpy(), z.detach().cpu().numpy()
        result = torch.from_numpy(spherical_yn(n_np, z_np)).to(z.device)
        return result

    @staticmethod
    def setup_context(ctx, inputs, output):
        n, z = inputs
        result = output
        ctx.save_for_backward(n, z, result)

    @staticmethod
    def backward(ctx, grad_result):
        n, z, _ = ctx.saved_tensors
        # derivative through the autograd Function of f', so that
        # higher derivatives (Hessians, double backward) are exact
        # torch convention for complex inputs: multiply by the conjugate
        return None, grad_result * _AutoDiffdYn.apply(n, z).conj()


# public API
def sph_yn(n: torch.Tensor, z: torch.Tensor, **kwargs):
    """Spherical Bessel function of the second kind.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).

    Returns
    -------
    torch.Tensor
        Values ``y_n(z)`` for orders ``0..n``.
    """
    _n, _z = _expand_n_z(n, z)

    result = _AutoDiffYn.apply(_n, _z)
    return result


class _AutoDiffdYn(torch.autograd.Function):
    @staticmethod
    def forward(n, z):
        n_np, z_np = n.detach().cpu().numpy(), z.detach().cpu().numpy()
        result = torch.from_numpy(spherical_yn(n_np, z_np, derivative=True)).to(z.device)
        return result

    @staticmethod
    def setup_context(ctx, inputs, output):
        n, z = inputs
        result = output
        ctx.save_for_backward(n, z, result)

    @staticmethod
    def backward(ctx, grad_result):
        n, z, d_result = ctx.saved_tensors
        # second derivative from the spherical Bessel equation,
        # f'' = -(2/z) f' - (1 - n(n+1)/z^2) f, with differentiable f and f'
        f = _AutoDiffYn.apply(n, z)
        return None, grad_result * _sph_second_derivative(n, z, f, d_result).conj()


# public API
def sph_yn_der(n: torch.Tensor, z: torch.Tensor, **kwargs):
    """Derivative of spherical Bessel function of the second kind.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).

    Returns
    -------
    torch.Tensor
        Values ``d y_n(z) / dz`` for orders ``0..n``.
    """
    _n, _z = _expand_n_z(n, z)

    result = _AutoDiffdYn.apply(_n, _z)
    return result


def sph_h1n(n: torch.Tensor, z: torch.Tensor, **kwargs):
    """Spherical Hankel function of the first kind.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).

    Returns
    -------
    torch.Tensor
        Values ``h_n^{(1)}(z)`` for orders ``0..n``.
    """
    # expanding n and z is done internally in `jn` and `yn`
    return sph_jn(n, z) + 1j * sph_yn(n, z)


def sph_h1n_der(n: torch.Tensor, z: torch.Tensor, **kwargs):
    """Derivative of spherical Hankel function of the first kind.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).

    Returns
    -------
    torch.Tensor
        Values ``d h_n^{(1)}(z) / dz`` for orders ``0..n``.
    """
    # expanding n and z is done internally in `jn` and `yn`
    return sph_jn_der(n, z) + 1j * sph_yn_der(n, z)


def riccati_bessel_scipy(n_max: int, z: torch.Tensor):
    """Riccati-Bessel functions and log-derivatives from scipy (reference).

    Same quantities and layout as the Pena recurrences (``pena_D1_n``,
    ``pena_D3_n``, ``pena_psi_zeta_n``), but from scipy's spherical Bessel
    functions: an independent reference, CPU evaluation (results are moved
    back to the device of ``z``), differentiable to any order. Without the
    scaling of the recurrences, so it can overflow for large ``|Im z|``.

    Parameters
    ----------
    n_max : int
        Maximum order.
    z : torch.Tensor
        Complex argument(s), nonzero.

    Returns
    -------
    tuple of torch.Tensor
        ``(D1, D3, psi, zeta)``, each of shape ``(n_max + 1, *z.shape)``:
        ``psi_n = z j_n(z)``, ``zeta_n = z h_n^(1)(z)``, ``D1 = psi'/psi``,
        ``D3 = zeta'/zeta``.
    """
    jn, djn = sph_jn(n_max, z), sph_jn_der(n_max, z)
    hn, dhn = jn + 1j * sph_yn(n_max, z), djn + 1j * sph_yn_der(n_max, z)
    jn, djn, hn, dhn = (f.to(z.dtype) for f in (jn, djn, hn, dhn))
    zz = z.unsqueeze(0)
    # psi'/psi = 1/z + j_n'/j_n, zeta'/zeta = 1/z + h_n'/h_n
    return 1 / zz + djn / jn, 1 / zz + dhn / hn, zz * jn, zz * hn


# generic derivatives
def f_der(n: torch.Tensor, z: torch.Tensor, f_n: torch.Tensor, **kwargs):
    """Differentiate order-indexed spherical Bessel-like sequences.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Argument values.
    f_n : torch.Tensor
        Sequence values for orders ``0..n`` along axis 0.

    Returns
    -------
    torch.Tensor
        Derivative values with same shape as ``f_n``.
    """
    _n, _z = _expand_n_z(n, z)  # expand _z for broadcasting

    df = torch.zeros_like(f_n)

    df[0, ...] = -f_n[1, ...]
    df[1:, ...] = f_n[:-1, ...] - ((_n[1:, ...] + 1) / _z) * f_n[1:, ...]
    return df


# Ricatti-Bessel via scipy API
def psi(n: torch.Tensor, z: torch.Tensor, **kwargs):
    """Riccati-Bessel function ``psi_n(z)`` and derivative.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).

    Returns
    -------
    tuple of torch.Tensor
        ``(psi_n, dpsi_n_dz)`` for orders ``0..n``.
    """
    # expanding n and z is done internally in `jn` and `yn`
    jn = sph_jn(n, z)
    jn_der = f_der(n, z, jn)

    _n, _z = _expand_n_z(n, z)  # expand _z for broadcasting
    psi = _z * jn
    psi_der = jn + _z * jn_der

    return psi, psi_der


def chi(n: torch.Tensor, z: torch.Tensor, **kwargs):
    """Riccati-Bessel function ``chi_n(z)`` and derivative.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).

    Returns
    -------
    tuple of torch.Tensor
        ``(chi_n, dchi_n_dz)`` for orders ``0..n``.
    """
    # expanding n and z is done internally in `jn` and `yn`
    yn = sph_yn(n, z)
    yn_der = f_der(n, z, yn)

    _n, _z = _expand_n_z(n, z)  # expand _z for broadcasting
    chi = -_z * yn
    chi_der = -yn - _z * yn_der

    return chi, chi_der


def xi(n: torch.Tensor, z: torch.Tensor, **kwargs):
    """Riccati-Bessel function ``xi_n(z)`` and derivative.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).

    Returns
    -------
    tuple of torch.Tensor
        ``(xi_n, dxi_n_dz)`` for orders ``0..n``.
    """
    # expanding n and z is done internally in `jn` and `yn`
    h1n = sph_h1n(n, z)
    h1n_der = f_der(n, z, h1n)

    _n, _z = _expand_n_z(n, z)  # expand _z for broadcasting
    xin = _z * h1n
    xin_der = h1n + _z * h1n_der

    return xin, xin_der


# --- Peña/Yang log-derivative recurrences (multilayer backend)
def _pena_nmax(n):
    """Convert order input to scalar Python ``int`` maximum order."""
    if isinstance(n, torch.Tensor):
        return int(torch.as_tensor(n).max().item())
    return int(n)


def _pena_turning_order(z):
    """Lowest safe start order of the ``D1`` downward recurrence for ``z``.

    Returns ``ceil(max|z| + 8 max|z|^(1/3))`` as Python ``int``.
    """
    z_abs = z.detach().abs()
    z_abs = z_abs[torch.isfinite(z_abs)]  # non-finite inputs just propagate
    if z_abs.numel() == 0:
        return 0
    z_abs_max = float(z_abs.max())
    return int(math.ceil(z_abs_max + 8.0 * z_abs_max ** (1.0 / 3.0)))


def pena_D1_n(
    n: Union[torch.Tensor, int],
    z: torch.Tensor,
    n_add: int = 15,
    eps: float = 1e-30,
    precision: str = "double",
):
    """Compute ``D_n^(1)(z) = psi'_n(z) / psi_n(z)`` by downward recurrence.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).
    n_add : int, default=15
        Extra recurrence depth for stable seeding. The recurrence starts at
        ``max(n, |z| + 8 |z|^(1/3)) + n_add``, with ``|z|`` maximised over
        all arguments.
    eps : float, default=1e-30
        Small denominator safeguard.
    precision : {"single", "double"}, default="double"
        Complex dtype selection.

    Returns
    -------
    torch.Tensor
        Log-derivative values for orders ``0..n``.

    Notes
    -----
    The downward recurrence damps the error of its (zero) seed only for orders
    ``n >~ |z|``. Seeding below ``|z|`` propagates the seed error into all
    lower orders, so the start index must not depend on ``n`` alone (Peña &
    Pal 2009, Wiscombe 1980). The seed error is damped only slowly across the
    turning point ``n ~ |z|`` (width ``~|z|^(1/3)``), hence the extra
    ``8 |z|^(1/3)`` term. It keeps the relative error near machine precision
    up to ``|z| ~ 1000``.
    """
    n_max = _pena_nmax(n)
    if n_max < 0:
        raise ValueError("`n` must be >= 0.")

    _z = torch.atleast_1d(torch.as_tensor(z))
    if precision.lower() == "single":
        dtype_c = torch.complex64
    else:
        dtype_c = torch.complex128
    _z = _z.to(dtype=dtype_c)

    # build entries without in-place tensor writes (autograd-safe)
    D_list = [None] * (n_max + 1)

    n_start = max(n_max, _pena_turning_order(_z)) + int(n_add)
    D_next = torch.zeros_like(_z, dtype=dtype_c)
    z_safe = torch.where(_z.abs() < eps, _z + eps, _z)

    for nn in range(n_start, 0, -1):
        num = nn / z_safe
        den = D_next + num
        den = torch.where(den == 0, eps, den)
        D_curr = num - 1.0 / den  # this is D_{nn-1}
        if nn - 1 <= n_max:
            D_list[nn - 1] = D_curr
        D_next = D_curr

    return torch.stack(D_list, dim=0)


def pena_D3_n(
    n: Union[torch.Tensor, int],
    z: torch.Tensor,
    D1: torch.Tensor = None,
    eps: float = 1e-30,
    precision: str = "double",
):
    """Compute ``D_n^(3)(z) = zeta'_n(z) / zeta_n(z)`` recurrence.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).
    D1 : torch.Tensor, optional
        Precomputed ``D1`` values.
    eps : float, default=1e-30
        Small denominator safeguard.
    precision : {"single", "double"}, default="double"
        Complex dtype selection.

    Returns
    -------
    torch.Tensor
        Log-derivative values for orders ``0..n``.

    Notes
    -----
    Evaluated as ``D3_n = zeta_{n-1}/zeta_n - n/z`` from
    :func:`pena_zeta_ratio_n`, which never forms ``zeta_n`` itself (no
    overflow for small ``|z|``).
    """
    n_max = _pena_nmax(n)
    rho = pena_zeta_ratio_n(n_max, z, D1=D1, eps=eps, precision=precision)
    _z = torch.atleast_1d(torch.as_tensor(z)).to(dtype=rho.dtype)
    z_safe = torch.where(_z.abs() < eps, _z + eps, _z)
    n_arr = torch.arange(n_max + 1, device=rho.device, dtype=rho.real.dtype)
    n_arr = n_arr.view((-1,) + (1,) * _z.ndim)
    return rho - n_arr / z_safe.unsqueeze(0)


def pena_zeta_ratio_n(
    n: Union[torch.Tensor, int],
    z: torch.Tensor,
    D1: torch.Tensor = None,
    eps: float = 1e-30,
    precision: str = "double",
):
    """Ratios ``rho_n(z) = zeta_{n-1}(z) / zeta_n(z)`` for orders ``0..n``.

    ``zeta_n = z h_n^(1)(z)`` is the Riccati-Hankel function, and
    ``rho_0 = zeta_{-1}/zeta_0 = i``.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).
    D1 : torch.Tensor, optional
        Precomputed ``D1`` values (used only for strongly absorbing ``z``).
    eps : float, default=1e-30
        Small denominator safeguard.
    precision : {"single", "double"}, default="double"
        Complex dtype selection.

    Returns
    -------
    torch.Tensor
        Ratios for orders ``0..n``.

    Notes
    -----
    For real and weakly absorbing ``z`` (``|Im z| <= 1``) the ratio form of
    the stable upward recurrence ``1/rho_n = (2n-1)/z - rho_{n-1}`` is used.
    It is equivalent to the three-term upward recurrence for ``zeta_n`` but
    stays bounded (``rho_n ~ z/(2n-1)`` for ``n >> |z|``), so it does not
    overflow for small ``|z|``. Strongly absorbing arguments use the Peña &
    Pal (2009) ``D3`` recurrence (``rho_n = D3_n + n/z``), since the upward
    recurrence amplifies rounding errors by ``~exp(2 Im z)`` there.
    """
    n_max = _pena_nmax(n)
    if n_max < 0:
        raise ValueError("`n` must be >= 0.")

    _z = torch.atleast_1d(torch.as_tensor(z))
    if precision.lower() == "single":
        dtype_c = torch.complex64
    else:
        dtype_c = torch.complex128
    _z = _z.to(dtype=dtype_c)

    weak = _z.detach().imag.abs() <= _ZETA_UPWARD_MAX_IMAG
    if bool(weak.all()):
        return _zeta_ratio_upward(n_max, _z, eps=eps)

    mixed = bool(weak.any())
    if mixed:
        # sanitise the unused branch of each element (finite values and grads)
        _z_up = torch.where(weak, _z, torch.ones_like(_z))
        rho_up = _zeta_ratio_upward(n_max, _z_up, eps=eps)
        _z = torch.where(weak, 2.0 + 2.0j * _ZETA_UPWARD_MAX_IMAG, _z)
        D1 = None  # D1 must match the sanitised arguments

    if D1 is None:
        D1 = pena_D1_n(n_max, _z, precision=precision)
    D1 = D1.to(dtype=dtype_c)
    D3_pena = _pena_D3_absorbing(n_max, _z, D1, eps)
    # |z| > 1 here, so adding n/z back does not cancel badly
    n_arr = torch.arange(n_max + 1, device=_z.device, dtype=_z.real.dtype)
    n_arr = n_arr.view((-1,) + (1,) * _z.ndim)
    rho_pena = D3_pena + n_arr / _z.unsqueeze(0)
    if mixed:
        return torch.where(weak, rho_up, rho_pena)
    return rho_pena


#: |Im z| up to which zeta_n / D3_n use the upward recurrence (error ~e^(2 Im z) eps)
_ZETA_UPWARD_MAX_IMAG = 1.0


def _pena_D3_absorbing(n_max, _z, D1, eps):
    """Peña & Pal (2009) ``D3`` recurrence via the ``psi_n zeta_n`` product."""
    dtype_c = _z.dtype
    # psi0(z) * zeta0(z) = 0.5 * (1 - exp(2 i z))
    psi_zeta_prev = 0.5 * (1.0 - torch.exp(2j * _z))
    D3_prev = 1j * torch.ones_like(_z, dtype=dtype_c)
    D3_list = [D3_prev]

    z_safe = torch.where(_z.abs() < eps, _z + eps, _z)
    for nn in range(1, n_max + 1):
        t1 = (nn / z_safe) - D1[nn - 1, ...]
        t2 = (nn / z_safe) - D3_prev
        psi_zeta_curr = psi_zeta_prev * t1 * t2
        denom = torch.where(psi_zeta_curr == 0, eps, psi_zeta_curr)
        D3_curr = D1[nn, ...] + 1j / denom
        D3_list.append(D3_curr)
        psi_zeta_prev = psi_zeta_curr
        D3_prev = D3_curr

    return torch.stack(D3_list, dim=0)




def pena_Q_n(
    n: Union[torch.Tensor, int],
    z1: torch.Tensor,
    z2: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    D1_z1: torch.Tensor,
    D1_z2: torch.Tensor,
    D3_z1: torch.Tensor,
    D3_z2: torch.Tensor,
    eps: float = 1e-30,
    precision: str = "double",
):
    """Evaluate Peña/Pal interface ratio recurrence ``Q_n``.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z1, z2, x1, x2 : torch.Tensor
        Interface recurrence arguments.
    D1_z1, D1_z2, D3_z1, D3_z2 : torch.Tensor
        Precomputed logarithmic derivatives.
    eps : float, default=1e-30
        Small denominator safeguard.
    precision : {"single", "double"}, default="double"
        Complex dtype selection.

    Returns
    -------
    torch.Tensor
        Ratio sequence for orders ``0..n``.
    """
    n_max = _pena_nmax(n)
    _z1 = torch.atleast_1d(torch.as_tensor(z1))
    _z2 = torch.atleast_1d(torch.as_tensor(z2))
    _x1 = torch.atleast_1d(torch.as_tensor(x1))
    _x2 = torch.atleast_1d(torch.as_tensor(x2))

    if precision.lower() == "single":
        dtype_c = torch.complex64
    else:
        dtype_c = torch.complex128
    _z1 = _z1.to(dtype=dtype_c)
    _z2 = _z2.to(dtype=dtype_c)
    _x1 = _x1.to(dtype=dtype_c)
    _x2 = _x2.to(dtype=dtype_c)

    # Eq. (19a): Q_0^(l)
    a1 = _z1.real
    b1 = _z1.imag
    a2 = _z2.real
    b2 = _z2.imag
    num0 = torch.exp(-2j * a1) - torch.exp(-2.0 * b1)
    den0 = torch.exp(-2j * a2) - torch.exp(-2.0 * b2)
    den0 = torch.where(den0.abs() < eps, den0 + eps, den0)
    Q_prev = (num0 / den0) * torch.exp(-2.0 * (b2 - b1))
    Q_list = [Q_prev]

    x2_safe = torch.where(_x2.abs() < eps, _x2 + eps, _x2)
    x_ratio_sq = (_x1 / x2_safe) ** 2
    if n_max >= 1:
        # Q_1 in closed form. Q_0 ~ sin(z1) / sin(z2) is infinite (or 0/0) when
        # z2 (or z1) is a multiple of pi, e.g. a lossless shell with m x = 4 pi,
        # and Eq. (19b) multiplies it by z D1_1(z) + 1 = z sin(z) / psi_1(z) = 0:
        # every order was then wrong. Here the sin(z) factors cancel
        # analytically (Q_0 is only used for order 0, which is not needed).
        # e^{-b} psi_1(z) is bounded for Im z >= 0.
        def _psi1_scaled(a, b, z):
            e_p, e_m = torch.exp(1j * a - 2.0 * b), torch.exp(-1j * a)
            return (e_p - e_m) / (2j * z) - (e_p + e_m) / 2

        Q_curr = (
            (_z2 / _z1)
            * torch.exp(-1j * (a1 - a2) - 2.0 * (b2 - b1))
            * _psi1_scaled(a1, b1, _z1)
            / _psi1_scaled(a2, b2, _z2)
            * x_ratio_sq
            * (1 - _z2 * D3_z2[0, ...])
            / (1 - _z1 * D3_z1[0, ...])
        )
        Q_list.append(Q_curr)
        Q_prev = Q_curr

    # Eq. (19b): Q_n^(l), n >= 2
    for nn in range(2, n_max + 1):
        num = (_z2 * D1_z2[nn, ...] + nn) * (nn - _z2 * D3_z2[nn - 1, ...])
        den = (_z1 * D1_z1[nn, ...] + nn) * (nn - _z1 * D3_z1[nn - 1, ...])
        den = torch.where(den == 0, eps, den)
        Q_curr = Q_prev * x_ratio_sq * (num / den)
        Q_list.append(Q_curr)
        Q_prev = Q_curr

    return torch.stack(Q_list, dim=0)


def pena_psi_zeta_n(
    n: Union[torch.Tensor, int],
    z: torch.Tensor,
    D1: torch.Tensor,
    D3: torch.Tensor,
    eps: float = 1e-30,
    precision: str = "double",
):
    """Build ``psi_n`` and ``zeta_n`` sequences from Peña derivatives.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).
    D1, D3 : torch.Tensor
        Log-derivative sequences.
    eps : float, default=1e-30
        Small denominator safeguard.
    precision : {"single", "double"}, default="double"
        Complex dtype selection.

    Returns
    -------
    tuple of torch.Tensor
        ``(psi_n, zeta_n)`` for orders ``0..n``.
    """
    n_max = _pena_nmax(n)
    _z = torch.atleast_1d(torch.as_tensor(z))

    if precision.lower() == "single":
        dtype_c = torch.complex64
    else:
        dtype_c = torch.complex128
    _z = _z.to(dtype=dtype_c)

    psi = _pena_psi_n(n_max, _z, D1.to(dtype=dtype_c), eps=eps)
    zeta = _pena_zeta_n(n_max, _z, D3.to(dtype=dtype_c), eps=eps)
    return psi, zeta


def _pena_zeta_n(n_max, z, D3, eps=1e-30):
    """``zeta_n = zeta_{n-1} (n/z - D3_{n-1})`` from ``zeta_0 = sin z - i cos z``.

    ``D3_{n-1} ~ -(n-1)/z`` for small ``z``, so this form does not cancel, and
    ``zeta_n`` has no zeros for ``Im z >= 0``.
    """
    zeta_prev = -1j * torch.exp(1j * z)  # = sin z - i cos z, without cancellation
    zeta_list = [zeta_prev]
    z_safe = torch.where(z.abs() < eps, z + eps, z)
    for nn in range(1, n_max + 1):
        zeta_prev = zeta_prev * ((nn / z_safe) - D3[nn - 1, ...])
        zeta_list.append(zeta_prev)
    return torch.stack(zeta_list, dim=0)


def _pena_psi_n(n_max, z, D1, eps=1e-30):
    """``psi_n(z)`` for orders ``0..n_max`` (Riccati-Bessel, first kind).

    For orders ``n <= |z|`` the three-term upward recurrence
    ``psi_n = (2n-1)/z psi_{n-1} - psi_{n-2}`` from the exact ``psi_0``,
    ``psi_1`` is used (stable in the oscillatory regime and, unlike
    ``psi_n = psi_{n-1} (n/z - D1_{n-1})``, not broken at zeros of
    ``psi_{n-1}``, e.g. ``psi_1(pi)``). For ``n > |z|`` it continues with
    ``psi_n = psi_{n-1} / (D1_n + n/z)``, which has neither cancellation nor
    zero denominators there.
    """
    z_safe = torch.where(z.abs() < eps, z + eps, z)
    z_abs = z.detach().abs()
    one = torch.ones((), dtype=z.dtype, device=z.device)
    sin_z = torch.sin(z)
    psi_list = [sin_z]
    for nn in range(1, n_max + 1):
        below = z_abs < nn
        if nn == 1:
            up = sin_z / z_safe - torch.cos(z)  # cancels for |z| < 1: unused
        else:
            up = ((2 * nn - 1) / z_safe) * psi_list[-1] - psi_list[-2]
        den = D1[nn, ...] + nn / z_safe
        den = torch.where(below, den, one)  # keep unused branch finite (grads)
        psi_list.append(torch.where(below, psi_list[-1] / den, up))
    return torch.stack(psi_list, dim=0)


def _zeta_ratio_upward(n_max, z, eps=1e-30):
    """``rho_n = zeta_{n-1}/zeta_n`` for orders ``0..n_max`` by upward recurrence.

    Ratio form of ``zeta_n = (2n-1)/z zeta_{n-1} - zeta_{n-2}``:
    ``1/rho_n = (2n-1)/z - rho_{n-1}``, with ``rho_0 = zeta_{-1}/zeta_0 = i``.
    ``zeta_n`` grows with ``n`` above the turning point, so the recurrence is
    stable for real and weakly absorbing arguments, and needs no ``D1`` (hence
    no recurrence depth ``~|z|``). Rounding errors excite the regular solution
    by ``~exp(2 Im z)``, so use it only for ``|Im z|`` of order 1 or below.
    """
    z_safe = torch.where(z.abs() < eps, z + eps, z)
    rho = 1j * torch.ones_like(z)
    rho_list = [rho]
    for nn in range(1, n_max + 1):
        inv = ((2 * nn - 1) / z_safe) - rho
        inv = torch.where(inv == 0, eps, inv)
        rho = 1.0 / inv
        rho_list.append(rho)
    return torch.stack(rho_list, dim=0)


def _pena_psi_zeta_ratio(n_max, z, D1, rho, eps=1e-30):
    """``R_n = psi_n(z) / zeta_n(z)`` for orders ``0..n_max``, overflow-free.

    ``zeta_n`` overflows for ``n >> |z|`` (``~(2n-1)!!/z^(n+1)``) while
    ``psi_n`` underflows. Where ``|zeta_n|`` exceeds ``finfo.max**0.4``,
    ``|R_n| <~ |z| / |zeta_n|^2`` is far below the precision of all
    contributing orders and is set to zero. ``zeta_n`` is frozen from there on,
    so all intermediate values (and gradients) stay finite.
    """
    psi = _pena_psi_n(n_max, z, D1, eps=eps)
    big = torch.finfo(z.real.dtype).max ** 0.4
    one = torch.ones((), dtype=z.dtype, device=z.device)

    zeta = -1j * torch.exp(1j * z)  # zeta_0 = sin z - i cos z
    R_list = [psi[0] / zeta]
    for nn in range(1, n_max + 1):
        frozen = zeta.detach().abs() > big
        rho_n = rho[nn, ...]
        rho_n = torch.where(rho_n == 0, eps, rho_n)
        zeta = torch.where(frozen, zeta, zeta / rho_n)
        huge = zeta.detach().abs() > big
        zeta_safe = torch.where(huge, one, zeta)
        R_list.append(torch.where(huge, torch.zeros_like(zeta), psi[nn] / zeta_safe))
    return torch.stack(R_list, dim=0)


# --- torch-native spherical Bessel functions via recurrences
def sph_jn_torch_via_rec(
    n: torch.Tensor,
    z: torch.Tensor,
    n_add="auto",
    n_add_min=10,
    n_add_max=35,
    eps=1e-10,
    precision="double",
    **kwargs,
):
    """Torch-native ``j_n`` via downward recurrence. 

    The unnormalised downward recurrence is scaled to the exact ``j_0`` or
    ``j_1``, whichever is larger, so zeros of ``j_0`` (``z = k pi``) are safe.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).
    n_add : {"auto"} or int, default="auto"
        Extra starting depth beyond ``max(n, |z| + 8 |z|^(1/3))``
        (``"auto"``: 15).
    n_add_min, n_add_max : int
        Unused, kept for backwards compatibility (the depth is no longer
        capped: a cap gives wrong results for large ``|z|``).
    eps : float, default=1e-10
        Small-argument safeguard.
    precision : {"single", "double"}, default="double"
        Complex dtype selection.

    Returns
    -------
    torch.Tensor
        ``j_n(z)`` for orders ``0..n``.
    """
    _n, _z = _expand_n_z(n, z)
    n_max = _n.max().item()
    assert n_max >= 0

    # dtypes
    if precision.lower() == "single":
        dtype_f = torch.float32
        dtype_c = torch.complex64
    else:
        dtype_f = torch.float64
        dtype_c = torch.complex128

    _z = _z.to(dtype=dtype_c)

    # add epsilon to small values for numerical stability
    _z = torch.where(_z.abs() < eps, eps * torch.ones_like(_z), _z)

    # starting order: beyond the turning point |z| (no cap, see pena_D1_n)
    if isinstance(n_add, str):
        if n_add.lower() != "auto":
            raise ValueError("`n_add` must be 'auto' or an int.")
        n_add = 15
    n_hi = max(n_max, 1)  # j_1 is needed for the normalisation
    n_start = max(n_hi, _pena_turning_order(_z)) + int(n_add)

    # allocate tensors
    jns = []  # use python list for Bessel orders to avoid in-place modif.

    j_n = torch.ones_like(_z, dtype=dtype_c) * 0.0
    j_np1 = torch.ones_like(_z, dtype=dtype_c) * 1e-25
    j_nm1 = torch.zeros_like(_z, dtype=dtype_c)

    for _n in range(n_start, 0, -1):
        j_nm1 = ((2.0 * _n + 1.0) / _z) * j_n - j_np1
        j_np1 = j_n
        j_n = j_nm1
        if _n <= n_hi + 1:
            jns.append(j_n[-1, ...])

    # inverse order and convert to tensor
    jns = torch.stack(jns[::-1], dim=0)  # first dim: order n

    # normalize on the larger of j_0, j_1 (they never vanish together;
    # j_0 alone fails at its zeros z = k*pi)
    zz = _z[-1, ...]
    j0_exact = torch.sin(zz) / zz
    j1_exact = torch.sin(zz) / zz**2 - torch.cos(zz) / zz
    use_j1 = j1_exact.detach().abs() > j0_exact.detach().abs()
    one = torch.ones((), dtype=dtype_c, device=_z.device)
    scale = torch.where(
        use_j1,
        j1_exact / torch.where(use_j1, jns[1, ...], one),
        j0_exact / torch.where(use_j1, one, jns[0, ...]),
    )
    jns = jns * scale.unsqueeze(0)  # scale: expand order dim.

    return jns[: n_max + 1]


def sph_jn_torch(
    n: Union[torch.Tensor, int],
    z: torch.Tensor,
    n_add: Union[str, int] = "auto",
    max_n_add: int = 50,
    small_z: float = 1e-8,
    precision="double",
    **kwargs,
):
    """Torch-native ``j_n`` via continued-fraction ratios.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).
    n_add : {"auto"} or int, default="auto"
        Extra continued-fraction depth. ``"auto"`` starts at
        ``max(n, |z| + 8 |z|^(1/3)) + 20``.
    max_n_add : int, default=50
        Unused, kept for backwards compatibility (the automatic depth is no
        longer capped: a cap gives wrong results for large ``|z|``).
    small_z : float, default=1e-8
        Threshold using small-argument series.
    precision : {"single", "double"}, default="double"
        Complex dtype selection.

    Returns
    -------
    torch.Tensor
        ``j_n(z)`` for orders ``0..n``.
    """
    _n, _z = _expand_n_z(n, z)
    n_max = _n.max().item()
    assert n_max >= 0

    # dtypes
    if precision.lower() == "single":
        dtype_f = torch.float32
        dtype_c = torch.complex64
    else:
        dtype_f = torch.float64
        dtype_c = torch.complex128

    # convert z to requested precision and flatten
    _z = _z.to(dtype=dtype_c)
    orig_shape = _z.shape
    if _z.dim() > 1:
        orig_shape = orig_shape[1:]  # first axis is order n
    z_flat = _z.reshape(-1)

    # prepare output (flattened)
    jns_flat = torch.zeros((n_max + 1, z_flat.shape[0]), dtype=dtype_c, device=z.device)

    # -- small z: use series j_n(z) ~ z^n / (2n+1)!!  to avoid CF/div-by-zero issues
    abs_z_flat = torch.abs(z_flat)
    mask_small = abs_z_flat < small_z
    if mask_small.any():
        idx_small = mask_small.nonzero(as_tuple=True)[0]
        z_small = z_flat[idx_small]  # shape (S_small,)

        # double-factorial: log((2n+1)!!) = lgamma(2n+2) - n*log(2) - lgamma(n+1)
        n_arr = torch.arange(n_max + 1, dtype=dtype_f, device=z_flat.device)
        log_dd = (
            torch.lgamma(2.0 * n_arr + 2.0)
            - n_arr * math.log(2.0)
            - torch.lgamma(n_arr + 1.0)
        )
        dd = torch.exp(log_dd)

        # leading-term series (very small z), shape (n_max+1, S_small)
        zpow = z_small.unsqueeze(0) ** n_arr.to(dtype_c).unsqueeze(1)
        jn_small = zpow / dd.to(dtype_c).unsqueeze(1)

        # for n==0, j0 = 1 (z^0 / 1 ), correct; for exact z==0, higher orders are zero
        jns_flat[:, idx_small] = jn_small

    # -- large z: continued-fraction for ratios
    idx_big = (~mask_small).nonzero(as_tuple=True)[0]
    if idx_big.numel() > 0:
        z_big = z_flat[idx_big]  # shape (Q,)
        n_z_big = z_big.shape[0]

        # - choose truncation depth: the continued fraction converges only
        #   beyond the turning point |z| (no cap, see pena_D1_n)
        if isinstance(n_add, str) and n_add == "auto":
            N = max(n_max, _pena_turning_order(z_big)) + 20
        else:
            N = n_max + int(n_add)

        # - allocate tensors
        r_storage = torch.zeros((n_max, n_z_big), dtype=dtype_c, device=z.device)
        r_next = torch.zeros((n_z_big,), dtype=dtype_c, device=z.device)
        jns_big = torch.zeros((n_max + 1, n_z_big), dtype=dtype_c, device=z.device)
        eps = torch.tensor(1e-50, dtype=dtype_c, device=z.device)  # avoid 1/0

        # - downward iteration: seed r_{N+1} = 0 (works if N large enough)
        # iterate from k = N down to 1
        # note: loop length ~ N (scalar loop) but operations inside are vectorized across Q
        for k in range(N, 0, -1):
            Ak = (2.0 * k + 1.0) / z_big  # shape (Q,)
            denom = Ak - r_next
            # avoid exact zeros in denominator
            denom = torch.where(denom.abs() == 0.0, denom + eps, denom)
            r_k = 1.0 / denom
            if k <= n_max:
                # store at index k-1 (r_1 .. r_n_max)
                r_storage[k - 1, :] = r_k
            r_next = r_k

        # - reconstruct j_n from exact j_0 or j_1 and the ratios r_k = j_k/j_{k-1}.
        #   Anchor on the larger of |j_0|, |j_1| (never both zero): anchoring
        #   on j_0 alone loses all digits at its zeros z = k*pi.
        j0_big = torch.where(
            z_big == 0.0, torch.ones_like(z_big), torch.sin(z_big) / z_big
        )  # compute j0 safely

        # fill spherical bessel output
        jns_big[0, :] = j0_big
        if n_max >= 1:
            j1_big = torch.sin(z_big) / z_big**2 - torch.cos(z_big) / z_big
            use_j1 = j1_big.abs() > j0_big.abs()
            # anchor j_0: j_n = j_0 * r_1 * ... * r_n
            from_j0 = j0_big.unsqueeze(0) * torch.cumprod(r_storage, dim=0)
            # anchor j_1: j_n = j_1 * r_2 * ... * r_n
            r_from2 = torch.cat(
                (torch.ones_like(r_storage[:1]), r_storage[1:]), dim=0
            )
            from_j1 = j1_big.unsqueeze(0) * torch.cumprod(r_from2, dim=0)
            jns_big[1:, :] = torch.where(use_j1.unsqueeze(0), from_j1, from_j0)
        jns_flat[:, idx_big] = jns_big

    # reshape jns_flat into original z shape plus orders axis
    jns = jns_flat.reshape(n_max + 1, *orig_shape)

    # for z == 0, enforce exact known limits:
    # j_0(0)=1, j_n(0)=0 for n>0
    mask0 = _z[0] == 0
    if mask0.any():
        jns[0, mask0] = 1.0
        jns[1:, mask0] = 0.0

    return jns


def sph_yn_torch(n: torch.Tensor, z: torch.Tensor, eps=1e-10, **kwargs):
    """Torch-native ``y_n`` via upward recurrence.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).
    eps : float, default=1e-10
        Small-argument safeguard.

    Returns
    -------
    torch.Tensor
        ``y_n(z)`` for orders ``0..n``.
    """
    _n, _z = _expand_n_z(n, z)
    n_max = _n.max().item()
    assert n_max >= 0

    # add epsilon to small values for numerical stability
    _z = torch.where(_z.abs() < eps, eps * torch.ones_like(_z), _z)

    # allocate tensors
    yns = []  # use python list for Bessel orders to avoid in-place modif.

    # zero order
    yns.append(-1 * (torch.cos(_z[-1, ...]) / _z[-1, ...]))

    # first order
    if n_max > 0:
        yns.append(
            -1
            * (
                (torch.cos(_z[-1, ...]) / _z[-1, ...] ** 2)
                + (torch.sin(_z[-1, ...]) / _z[-1, ...])
            )
        )

    # recurrence for higher orders
    if n_max > 1:
        for n_iter in range(2, n_max + 1):
            yns.append(
                ((2 * n_iter - 1) / _z[-1, ...]) * (yns[n_iter - 1]) - yns[n_iter - 2]
            )

    # convert to tensor
    yns = torch.stack(yns, dim=0)  # first dim: order n

    return yns


def sph_h1n_torch(n: torch.Tensor, z: torch.Tensor, **kwargs):
    """Torch-native spherical Hankel function ``h_n^(1)``.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).

    Returns
    -------
    torch.Tensor
        ``h_n^(1)(z)`` for orders ``0..n``.
    """
    return sph_jn_torch(n, z, **kwargs) + 1j * sph_yn_torch(n, z, **kwargs)


# Ricatti-Bessel
def psi_torch(n: torch.Tensor, z: torch.Tensor, **kwargs):
    """Torch-native Riccati-Bessel ``psi_n`` and derivative.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).

    Returns
    -------
    tuple of torch.Tensor
        ``(psi_n, dpsi_n_dz)`` for orders ``0..n``.
    """
    jn = sph_jn_torch(n, z, **kwargs)
    jn_der = f_der(n, z, jn)

    _n, _z = _expand_n_z(n, z)  # expand _z for broadcasting
    psi = _z * jn
    psi_der = jn + _z * jn_der

    return psi, psi_der


def chi_torch(n: torch.Tensor, z: torch.Tensor, **kwargs):
    """Torch-native Riccati-Bessel ``chi_n`` and derivative.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).

    Returns
    -------
    tuple of torch.Tensor
        ``(chi_n, dchi_n_dz)`` for orders ``0..n``.
    """
    yn = sph_yn_torch(n, z, **kwargs)
    yn_der = f_der(n, z, yn)

    _n, _z = _expand_n_z(n, z)  # expand _z for broadcasting
    chi = -_z * yn
    chi_der = -yn - _z * yn_der

    return chi, chi_der


def xi_torch(n: torch.Tensor, z: torch.Tensor, **kwargs):
    """Torch-native Riccati-Bessel ``xi_n`` and derivative.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    z : torch.Tensor
        Complex argument(s).

    Returns
    -------
    tuple of torch.Tensor
        ``(xi_n, dxi_n_dz)`` for orders ``0..n``.
    """
    h1n = sph_h1n_torch(n, z, **kwargs)
    h1n_der = f_der(n, z, h1n)

    _n, _z = _expand_n_z(n, z)  # expand _z for broadcasting
    xin = _z * h1n
    xin_der = h1n + _z * h1n_der

    return xin, xin_der


# angular functions
def pi_tau(n: int, mu: torch.Tensor, **kwargs):
    """Compute angular functions ``pi_n`` and ``tau_n`` up to order ``n``.

    Parameters
    ----------
    n : int or torch.Tensor
        Maximum order.
    mu : torch.Tensor
        Cosine of polar angle.

    Returns
    -------
    tuple of torch.Tensor
        ``(pi, tau)`` with order axis first (including order 0).
    """
    # canonicalize n_max
    if isinstance(n, torch.Tensor):
        n_max = int(n.max().item())
    else:
        n_max = int(n)
    assert n_max >= 1

    # keep original shape to reshape later
    orig_shape = mu.shape
    mu_flat = mu.reshape(-1)  # 1D for iteration
    L = mu_flat.shape[0]

    # build pi/tau without in-place writes (autograd-safe)
    zero = torch.zeros_like(mu_flat)
    one = torch.ones_like(mu_flat)

    pi_list = [zero, one]
    for nn in range(1, n_max):
        pi_next = (
            (2 * nn + 1) * mu_flat * pi_list[nn]
            - (nn + 1) * pi_list[nn - 1]
        ) / nn
        pi_list.append(pi_next)

    tau_list = [zero]
    for nn in range(1, n_max + 1):
        tau_next = nn * mu_flat * pi_list[nn] - (nn + 1) * pi_list[nn - 1]
        tau_list.append(tau_next)

    # return shapes with order dim first and without the n=0 slot
    pi = torch.stack(pi_list, dim=0).reshape((n_max + 1,) + orig_shape)
    tau = torch.stack(tau_list, dim=0).reshape((n_max + 1,) + orig_shape)
    return pi, tau


def vsh(n_max, k0, n_medium, r, theta, phi, kind, epsilon=1e-8):
    """Compute vector spherical harmonics with standard radial kernels.

    Parameters
    ----------
    n_max : int
        Maximum multipole order.
    k0 : torch.Tensor
        Vacuum wavevector.
    n_medium : torch.Tensor
        Medium refractive index.
    r, theta, phi : torch.Tensor
        Spherical coordinates.
    kind : int
        Radial kernel selector: ``1`` for ``j_n``, ``2`` for ``y_n``,
        ``3`` for ``h_n^(1)``.
    epsilon : float, default=1e-8
        Small origin safeguard.

    Returns
    -------
    tuple of torch.Tensor
        ``(M_o1n, M_e1n, N_o1n, N_e1n)``.
    """
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    cos_p = torch.cos(phi)
    sin_p = torch.sin(phi)
    rho = k0 * n_medium * r + epsilon

    # angular function evaluation
    pi_n, tau_n = pi_tau(n_max, cos_t[0])  # pass `cos_t` without order dim. (dim 0)
    # Mie orders n = 1, ..., n_max (remove zero order)
    pi_n = pi_n[1:]
    tau_n = tau_n[1:]

    # - inner or outer fields (j_n or h1_n)
    if kind == 1:
        # using j_n
        rho_zn, rho_zn_der = psi_torch(n_max, rho[0])
    elif kind == 2:
        # using y_n
        rho_zn, rho_zn_der = chi_torch(n_max, rho[0])
    elif kind == 3:
        # using h1_n
        rho_zn, rho_zn_der = xi_torch(n_max, rho[0])
    else:
        raise ValueError("`kind` parameter must be either 1, 2 or 3.")

    # Mie orders n = 1, ..., n_max (remove zero order)
    rho_zn = rho_zn[1:]
    rho_zn_der = rho_zn_der[1:]
    rho_zn_der_over_rho = rho_zn_der / rho
    zn = rho_zn / rho

    # define spherical coord. unit vector convention (shape broadcastable to r, theta and phi)
    e_r = torch.as_tensor([1, 0, 0], device=k0.device).view((r.ndim - 1) * (1,) + (-1,))
    e_tet = torch.as_tensor([0, 1, 0], device=k0.device).view(
        (r.ndim - 1) * (1,) + (-1,)
    )
    e_phi = torch.as_tensor([0, 0, 1], device=k0.device).view(
        (r.ndim - 1) * (1,) + (-1,)
    )

    # all mie orders (broadcastable to spherical positions)
    n = torch.arange(1, n_max + 1, device=k0.device)
    n = n.view((-1,) + (r.ndim - 1) * (1,))

    # odd
    M_o1n = cos_p * pi_n * zn * e_tet - sin_p * tau_n * zn * e_phi
    N_o1n = (sin_p * n * (n + 1) * sin_t * pi_n * (zn / rho) * e_r) + (
        (sin_p * tau_n * rho_zn_der_over_rho * e_tet)
        + (cos_p * pi_n * rho_zn_der_over_rho * e_phi)
    )

    # even
    M_e1n = -sin_p * pi_n * zn * e_tet - cos_p * tau_n * zn * e_phi
    N_e1n = (cos_p * n * (n + 1) * sin_t * pi_n * (zn / rho) * e_r) + (
        (cos_p * tau_n * rho_zn_der_over_rho * e_tet)
        - (sin_p * pi_n * rho_zn_der_over_rho * e_phi)
    )

    return M_o1n, M_e1n, N_o1n, N_e1n


def vsh_pena(
    n_max,
    k0,
    n_medium,
    r,
    theta,
    phi,
    kind,
    precision="double",
    epsilon=1e-8,
):
    """Compute VSH terms using Peña log-derivative recurrences.

    Parameters
    ----------
    n_max : int
        Maximum multipole order.
    k0 : torch.Tensor
        Vacuum wavevector.
    n_medium : torch.Tensor
        Medium refractive index.
    r, theta, phi : torch.Tensor
        Spherical coordinates.
    kind : int
        Radial kernel selector: ``1`` for ``psi_n`` and ``3`` for ``zeta_n``.
    precision : {"single", "double"}, default="double"
        Complex dtype selection.
    epsilon : float, default=1e-8
        Small origin safeguard.

    Returns
    -------
    tuple of torch.Tensor
        ``(M_o1n, M_e1n, N_o1n, N_e1n)``.
    """
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    cos_p = torch.cos(phi)
    sin_p = torch.sin(phi)
    rho = k0 * n_medium * r
    # guard only the origin (psi_n / rho is 0/0 there); adding epsilon to all
    # positions shifted every field phase by ~epsilon
    rho = torch.where(rho.abs() < epsilon, rho + epsilon, rho)

    # angular functions
    pi_n, tau_n = pi_tau(n_max, cos_t[0])
    pi_n = pi_n[1:]
    tau_n = tau_n[1:]

    # radial Riccati-Bessel functions and log-derivatives. Only the requested
    # kind is evaluated: the other one is singular (zeta at the origin) or
    # needs a deep recurrence (psi far from the particle).
    dtype_c = torch.complex64 if precision.lower() == "single" else torch.complex128
    rho0 = rho[0].to(dtype=dtype_c)
    if kind == 1:
        D1 = pena_D1_n(n_max, rho0, precision=precision)
        rho_zn = _pena_psi_n(n_max, rho0, D1)[1:]
        D_kind = D1[1:]
    elif kind == 3:
        # weakly absorbing media (e.g. the host): upward recurrence, no D1
        D3 = pena_D3_n(n_max, rho0, precision=precision)
        rho_zn = _pena_zeta_n(n_max, rho0, D3)[1:]
        D_kind = D3[1:]
    else:
        raise ValueError("`kind` parameter must be either 1 or 3 for `vsh_pena`.")

    zn = rho_zn / rho
    rho_zn_der_over_rho = D_kind * zn

    # spherical coordinate basis vectors
    e_r = torch.as_tensor([1, 0, 0], device=k0.device).view((r.ndim - 1) * (1,) + (-1,))
    e_tet = torch.as_tensor([0, 1, 0], device=k0.device).view(
        (r.ndim - 1) * (1,) + (-1,)
    )
    e_phi = torch.as_tensor([0, 0, 1], device=k0.device).view(
        (r.ndim - 1) * (1,) + (-1,)
    )

    n = torch.arange(1, n_max + 1, device=k0.device)
    n = n.view((-1,) + (r.ndim - 1) * (1,))

    # odd
    M_o1n = cos_p * pi_n * zn * e_tet - sin_p * tau_n * zn * e_phi
    N_o1n = (sin_p * n * (n + 1) * sin_t * pi_n * (zn / rho) * e_r) + (
        (sin_p * tau_n * rho_zn_der_over_rho * e_tet)
        + (cos_p * pi_n * rho_zn_der_over_rho * e_phi)
    )

    # even
    M_e1n = -sin_p * pi_n * zn * e_tet - cos_p * tau_n * zn * e_phi
    N_e1n = (cos_p * n * (n + 1) * sin_t * pi_n * (zn / rho) * e_r) + (
        (cos_p * tau_n * rho_zn_der_over_rho * e_tet)
        - (sin_p * pi_n * rho_zn_der_over_rho * e_phi)
    )

    return M_o1n, M_e1n, N_o1n, N_e1n


# =============================================================================
# cylindrical (integer order) Bessel functions for 2D Mie theory
# =============================================================================
_EULER_GAMMA = 0.5772156649015329


def _exp_small(x):
    """``exp(x)`` with ``x`` clamped from below, so that no denormal number is produced.

    Values below ``~ finfo.tiny * e^40`` (1e-290 in double, 4e-21 in single
    precision) are negligible wherever this is used (ratios of Bessel
    functions that multiply bounded terms), but denormals slow down every
    later CPU operation on them by orders of magnitude. Zero gradient where
    clamped.
    """
    lo = math.log(torch.finfo(x.dtype).tiny) + 40.0
    return torch.exp(torch.clamp(x, min=lo))


def _miller_rescale(vals, counts, count_final, big):
    """Bring Miller values to the common scale; drop orders ``>= big^3`` below (no denormals)."""
    out = []
    for v, c in zip(vals, counts):
        k = count_final - c
        fac = torch.where(k >= 3, 0.0, torch.pow(big, -torch.clamp(k, max=2.0)))
        out.append(v * fac)
    return out


def _cyl_turning_order(x):
    """Start order of downward recurrences beyond the turning point ``n ~ |x|``."""
    x_abs = x.detach().abs()
    x_abs = x_abs[torch.isfinite(x_abs)]
    if x_abs.numel() == 0:
        return 0
    x_max = float(x_abs.max())
    return int(math.ceil(x_max + 8.0 * x_max ** (1.0 / 3.0)))


def bessel_jy_real(n_max: int, x: torch.Tensor):
    """Cylindrical Bessel functions ``J_n(x)``, ``Y_n(x)`` of real argument.

    Pure torch (autograd and GPU), for orders ``n = 0..n_max`` and real
    ``x > 0`` of any shape. Accurate to ~1e-15 absolute in double precision
    (``torch.special.bessel_j0`` etc. are only accurate to ~1e-7 and have no
    autograd).

    Parameters
    ----------
    n_max : int
        Maximum order.
    x : torch.Tensor
        Real, positive arguments.

    Returns
    -------
    J, Y : torch.Tensor
        Shape ``(n_max + 1, *x.shape)``.

    Notes
    -----
    ``J_n`` by Miller's algorithm: downward recurrence
    ``J_{n-1} = (2n/x) J_n - J_{n+1}`` from beyond the turning point,
    normalised with ``J_0 + 2 sum_k J_2k = 1``, with per-element rescaling
    against overflow. It is stable for all orders and divides by no Bessel
    value, so values and gradients are finite also at zeros of ``J_n``. ``Y_0`` and ``Y_1`` from the Neumann series

    ``Y_0 = (2/pi) (ln(x/2) + gamma) J_0 - (4/pi) sum_k (-1)^k J_2k / k``,
    ``Y_1 = -Y_0' = (2/pi) [(ln(x/2) + gamma) J_1 - J_0 / x]
    + (2/pi) sum_k (-1)^k (J_2k-1 - J_2k+1) / k``,

    then ``Y_n`` by the (stable) upward recurrence. ``|Y_n|`` grows without
    bound for ``n >> x``: where it exceeds ``finfo.max ** 0.45`` it is set to
    ``-finfo.max ** 0.45`` (``Y_n < 0`` there), with zero gradient, instead of
    overflowing to ``-inf`` (an infinite value gives NaN gradients even where
    the caller masks it out). Callers must treat such values as overflow (see
    :func:`pymiediff.cylinder.mie_coefficients`, which drops these orders
    above ``finfo.max ** 0.4``).
    """
    n_max = int(n_max)
    x = torch.as_tensor(x)
    if not x.is_floating_point() or x.is_complex():
        raise ValueError("`x` must be a real floating point tensor.")
    n_start = max(n_max + 1, _cyl_turning_order(x)) + 20
    n_start += n_start % 2  # even: the normalisation sum ends on an even order

    # Miller: downward recurrence J_{n-1} = (2n/x) J_n - J_{n+1} on values
    # (no division by values: finite gradients also at zeros of J_n). Against
    # overflow, an element is divided by `big` when it exceeds it, and the
    # number of rescalings is counted per element; values stored earlier are
    # brought to the common scale at the end (they underflow to 0 if needed).
    big = torch.finfo(x.dtype).max ** 0.25
    j_next = torch.zeros_like(x)
    j_curr = torch.full_like(x, 1.0 / big)  # seed at n_start
    scale_count = torch.zeros_like(x)
    vals = [None] * (n_start + 1)
    counts = [None] * (n_start + 1)
    vals[n_start], counts[n_start] = j_curr, scale_count
    for n in range(n_start, 0, -1):
        j_prev = (2.0 * n / x) * j_curr - j_next
        over = j_prev.detach().abs() > big
        j_prev = torch.where(over, j_prev / big, j_prev)
        j_curr = torch.where(over, j_curr / big, j_curr)
        scale_count = scale_count + over.to(x.dtype)
        vals[n - 1], counts[n - 1] = j_prev, scale_count
        j_next, j_curr = j_curr, j_prev
    # common scale: the one of order 0 (the last, largest count)
    k_final = scale_count
    p = _miller_rescale(vals, counts, k_final, torch.full_like(x, big))
    norm = p[0] + 2.0 * torch.stack(p[2::2], dim=0).sum(dim=0)
    J = [p_n / norm for p_n in p]

    log_term = torch.log(x / 2.0) + _EULER_GAMMA
    k_max = n_start // 2
    sign = torch.tensor(
        [(-1.0) ** k / k for k in range(1, k_max + 1)], dtype=x.dtype, device=x.device
    ).view((-1,) + (1,) * x.ndim)
    J_even = torch.stack(J[2::2], dim=0)  # J_2k, k = 1..k_max
    y0 = (2.0 / math.pi) * log_term * J[0] - (4.0 / math.pi) * (sign * J_even).sum(0)
    J_odd_lo = torch.stack(J[1:-1:2], dim=0)  # J_2k-1, k = 1..k_max
    J_odd_hi = torch.stack(J[3::2] + [torch.zeros_like(x)], dim=0)  # J_2k+1
    y1 = (2.0 / math.pi) * (log_term * J[1] - J[0] / x) + (2.0 / math.pi) * (
        sign * (J_odd_lo - J_odd_hi)
    ).sum(0)

    Y = [y0, y1]
    y_cap = torch.finfo(x.dtype).max ** 0.45
    for n in range(1, n_max):
        y_new = (2.0 * n / x) * Y[-1] - Y[-2]
        y_new = torch.where(y_new.detach().abs() > y_cap, -y_cap, y_new)
        Y.append(y_new)
    return torch.stack(J[: n_max + 1], dim=0), torch.stack(Y[: n_max + 1], dim=0)


def cyl_D1_n(n_max: int, z: torch.Tensor, n_add: int = 15, eps: float = 1e-30):
    """Log-derivative ``D_n(z) = J_n'(z) / J_n(z)`` of cylindrical Bessel functions.

    Downward recurrence ``D_{n-1} = (n-1)/z - 1 / (D_n + n/z)``, seeded with 0
    at ``max(n_max, |z| + 8 |z|^(1/3)) + n_add`` (beyond the turning point,
    as for the spherical ``D1``). Complex ``z`` of any shape; pure torch.

    Parameters
    ----------
    n_max : int
        Maximum order.
    z : torch.Tensor
        Complex arguments.
    n_add : int, default=15
        Extra recurrence depth.
    eps : float, default=1e-30
        Replaces exact zeros of denominators.

    Returns
    -------
    torch.Tensor
        Shape ``(n_max + 1, *z.shape)``, orders ``0..n_max``.
    """
    n_max = int(n_max)
    n_start = max(n_max, _cyl_turning_order(z)) + int(n_add)
    D_list = [None] * (n_max + 1)
    D_next = torch.zeros_like(z)
    for n in range(n_start, 0, -1):
        den = D_next + n / z
        den = torch.where(den == 0, eps, den)
        D_curr = (n - 1) / z - 1.0 / den  # D_{n-1}
        if n - 1 <= n_max:
            D_list[n - 1] = D_curr
        D_next = D_curr
    return torch.stack(D_list, dim=0)


# --- complex arguments (multilayer cylinders) --------------------------------
_CYL_SERIES_RADIUS = 2.0  # |z| below: Neumann series for H_0, above: Steed's CF
_CYL_CF_DEPTH = 60  # continued fraction depth, converged to ~1e-15 for |z| >= 2


def _miller_j_complex(z, n_start):
    """Miller's algorithm for complex ``z``, values scaled by ``exp(i s z)``.

    ``s = sign(Im z)`` (+1 for real ``z``), so that ``|exp(i s z)| =
    exp(-|Im z|)`` and the scaled values are O(1). Normalisation with the
    Jacobi-Anger sum ``exp(-i s z) = J_0 + 2 sum_n (-i s)^n J_n``, which
    has no cancellation for real, imaginary and any complex ``z``.

    Returns a dict with

    - ``p``: list of ``J_n(z) exp(i s z)``, ``n = 0..n_start`` (high orders
      may underflow to 0);
    - ``mant``, ``lam``: lists with ``J_n(z) = mant_n exp(lam_n)`` for every
      order, without underflow: ``lam_n`` is real (the envelope, piecewise
      constant in ``n``, ``|Im z|`` plus the rescaling exponent of the
      recurrence) and ``mant_n`` is moderate, so that ratios of ``J_n`` of
      two arguments are formed order by order;
    - ``s``.
    """
    dtype_r = z.real.dtype
    big = torch.finfo(dtype_r).max ** 0.25
    s = torch.where(z.imag.detach() < 0, -1.0, 1.0).to(dtype_r)
    j_next = torch.zeros_like(z)
    j_curr = torch.full_like(z, 1.0 / big)
    count = torch.zeros_like(s)
    vals = [None] * (n_start + 1)
    counts = [None] * (n_start + 1)
    vals[n_start], counts[n_start] = j_curr, count
    for n in range(n_start, 0, -1):
        j_prev = (2.0 * n / z) * j_curr - j_next
        over = j_prev.detach().abs() > big
        j_prev = torch.where(over, j_prev / big, j_prev)
        j_curr = torch.where(over, j_curr / big, j_curr)
        count = count + over.to(dtype_r)
        vals[n - 1], counts[n - 1] = j_prev, count
        j_next, j_curr = j_curr, j_prev
    big_t = torch.full_like(s, big)
    p = _miller_rescale(vals, counts, count, big_t)
    minus_i_s = torch.complex(torch.zeros_like(s), -s)
    norm = p[0]
    phase = torch.ones_like(z)
    for n in range(1, n_start + 1):
        phase = phase * minus_i_s
        norm = norm + 2.0 * phase * p[n]
    # J_n = vals_n / norm * big^(c_n - c_final) * exp(-i s Re z) * exp(|Im z|)
    phase_re = torch.exp(torch.complex(torch.zeros_like(s), -s * z.real))
    abs_im = s * z.imag
    log_big = math.log(big)
    tiny = torch.finfo(dtype_r).tiny ** 0.5
    mant, lam = [], []
    for v, c in zip(vals, counts):
        m_n = v / norm * phase_re
        # detached shift: |mant| ~ 1 (smaller only near zeros of J_n), lam = log|J_n|
        shift = torch.log(torch.clamp(m_n.detach().abs(), min=tiny))
        mant.append(m_n * torch.exp(-shift))
        lam.append((c - count) * log_big + abs_im + shift)
    return dict(p=[p_n / norm for p_n in p], mant=mant, lam=lam, s=s)


def _miller_j_complex_scaled(z, n_start):
    """``[J_n(z) exp(i s z) for n = 0..n_start]`` and ``s``, see :func:`_miller_j_complex`."""
    res = _miller_j_complex(z, n_start)
    return res["p"], res["s"]


def _cyl_jh0_complex(z, n_add=20, miller=None):
    """Scaled ``J_0``, ``J_1`` and ``D^H_0 = H_0'/H_0`` of complex ``z``.

    Returns ``J0s, J1s, DH0, s`` with ``J_ns = J_n(z) exp(i s z)``,
    ``s = sign(Im z)``. ``D^H_0 = -H_1/H_0`` (``H = H^(1)``) from Steed's
    continued fraction for ``|z| >= 2`` and from ``J + i Y`` with the
    Neumann series of ``Y_0``, ``Y_1`` below (where ``|Im z| < 2`` keeps the
    cancellation in ``J + i Y`` harmless).
    """
    if miller is None:
        n_start = _cyl_turning_order(z) + int(n_add)
        n_start += n_start % 2
        miller = _miller_j_complex(z, n_start)
    p, s = miller["p"], miller["s"]
    n_start = len(p) - 1

    small = z.detach().abs() < _CYL_SERIES_RADIUS
    one = torch.ones((), dtype=z.dtype, device=z.device)

    # small |z|: H = J + i Y, Neumann series (linear in J: same scaling)
    z_s = torch.where(small, z, one)
    log_term = torch.log(z_s / 2.0) + _EULER_GAMMA
    k_max = n_start // 2
    y0 = (2.0 / math.pi) * log_term * p[0]
    y1 = (2.0 / math.pi) * (log_term * p[1] - p[0] / z_s)
    for k in range(1, k_max + 1):
        c = (-1.0) ** k / k
        y0 = y0 - (4.0 / math.pi) * c * p[2 * k]
        p_hi = p[2 * k + 1] if 2 * k + 1 <= n_start else 0.0
        y1 = y1 + (2.0 / math.pi) * c * (p[2 * k - 1] - p_hi)
    h0 = p[0] + 1j * y0
    h1 = p[1] + 1j * y1
    h0 = torch.where(small, h0, one)
    dh0_series = -h1 / h0

    # |z| >= 2: Steed's CF2, H_0'/H_0 = -1/(2z) + i + (i/z) a_1/(b_1 + a_2/(b_2 + ...)),
    # a_k = (k - 1/2)^2, b_k = 2 (z + i k)  (Numerical Recipes Eq. 6.7.13 for nu = 0)
    z_c = torch.where(small, 2.0 * one, z)
    f = torch.zeros_like(z)
    for k in range(_CYL_CF_DEPTH, 0, -1):
        f = (k - 0.5) ** 2 / (2.0 * (z_c + 1j * k) + f)
    dh0_cf = -0.5 / z_c + 1j + (1j / z_c) * f

    DH0 = torch.where(small, dh0_series, dh0_cf)
    return p[0], p[1], DH0, s


def cyl_DH_n(n_max: int, z: torch.Tensor, DH0=None):
    """Log-derivative ``D^H_n(z) = H_n'(z) / H_n(z)`` of Hankel functions ``H^(1)_n``.

    Upward recurrence ``D^H_{n+1} = 1 / (n/z - D^H_n) - (n+1)/z`` (stable:
    ``H_n`` is dominant for increasing ``n``) from ``D^H_0 = -H_1/H_0`` of
    Steed's continued fraction (``|z| >= 2``) or the Neumann series. Complex
    ``z`` of any shape; pure torch.

    Parameters
    ----------
    n_max : int
        Maximum order.
    z : torch.Tensor
        Complex arguments (``Im z >= 0`` for passive media).
    DH0 : torch.Tensor, optional
        Precomputed ``D^H_0(z)``.

    Returns
    -------
    torch.Tensor
        Shape ``(n_max + 1, *z.shape)``, orders ``0..n_max``.
    """
    if DH0 is None:
        DH0 = _cyl_jh0_complex(z)[2]
    D = [DH0]
    for n in range(int(n_max)):
        D.append(1.0 / (n / z - D[-1]) - (n + 1) / z)
    return torch.stack(D, dim=0)


def _cyl_miller_start(n_max, *zs):
    """Start order of Miller's recurrence for accurate ``J_n``, ``n <= n_max + 1``."""
    z_abs = max(float(z.detach().abs().max()) if z.numel() else 0.0 for z in zs)
    n_start = max(
        int(n_max) + 21 + int(math.ceil(4.0 * z_abs ** (1.0 / 3.0))),
        max(_cyl_turning_order(z) for z in zs) + 20,
    )
    return n_start + n_start % 2


def cyl_j_data(n_max: int, z: torch.Tensor):
    """``J_n``, ``J_n'`` (mantissa and exponent) and ``D^H_n`` of complex ``z``, one Miller run.

    Returns a dict with ``M``, ``Md``, ``lam`` (``J_n(z) = M_n exp(lam_n)``,
    ``J_n'(z) = Md_n exp(lam_n)``, ``lam`` real, ``|M_n| <= ~1``), ``DH``
    (:func:`cyl_DH_n`) and ``jh0`` (:func:`_cyl_jh0_complex`), each order
    axis of length ``n_max + 1``. The exponents make ratios of ``J_n`` and
    ``J_n'`` at two arguments free of over- and underflow and of poles
    (``D_n = J_n'/J_n`` is never formed).
    """
    n_max = int(n_max)
    miller = _miller_j_complex(z, _cyl_miller_start(n_max, z))
    mant = torch.stack(miller["mant"][: n_max + 2], dim=0)
    lam = torch.stack(miller["lam"][: n_max + 2], dim=0)
    n = torch.arange(1, n_max + 1, device=z.device, dtype=z.real.dtype)
    n = n.view((-1,) + (1,) * z.ndim)
    # J_n' = J_{n-1} - (n/z) J_n, J_0' = -J_1, in units of exp(lam_n)
    up = mant[:n_max] * _exp_small(lam[:n_max] - lam[1 : n_max + 1])
    Md = torch.cat(
        [-mant[1:2] * _exp_small(lam[1:2] - lam[0:1]), up - (n / z) * mant[1 : n_max + 1]],
        dim=0,
    )
    jh0 = _cyl_jh0_complex(z, miller=miller)
    return dict(
        M=mant[: n_max + 1],
        Md=Md,
        lam=lam[: n_max + 1],
        DH=cyl_DH_n(n_max, z, DH0=jh0[2]),
        jh0=jh0,
        z=z,
    )


def cyl_j_ratio_n(n_max: int, z1: torch.Tensor, z2: torch.Tensor, derivative: bool = False):
    """Ratio ``J_n(z1) / J_n(z2)`` (and ``J_n'(z1) / J_n(z2)``), orders ``0..n_max``.

    Each order is formed separately from Miller's algorithm (mantissa and
    exponent of ``J_n``, :func:`cyl_j_data`), so a zero of ``J_k`` at one
    argument affects order ``k`` only, unlike a product of order-to-order
    ratios. Complex ``z1``, ``z2`` of broadcastable shapes; pure torch.

    Parameters
    ----------
    n_max : int
        Maximum order.
    z1, z2 : torch.Tensor
        Complex arguments.
    derivative : bool, default=False
        Also return ``J_n'(z1) / J_n(z2)``.

    Returns
    -------
    torch.Tensor or tuple of torch.Tensor
        Shape ``(n_max + 1, *broadcast(z1, z2).shape)``.
    """
    d1, d2 = cyl_j_data(n_max, z1), cyl_j_data(n_max, z2)
    scale = _exp_small(d1["lam"] - d2["lam"]) / d2["M"]
    if not derivative:
        return d1["M"] * scale
    return d1["M"] * scale, d1["Md"] * scale


def _cyl_inv_h0(jh0, z):
    """``1 / H_0(z) = pi z exp(-i s z) (D^H_0 J0s + J1s) / (2i)``, without ``exp(-i s z)``.

    Returns the prefactor ``z (D^H_0 J0s + J1s)`` (the common ``pi / 2i``
    cancels in ratios) from the output of :func:`_cyl_jh0_complex`.
    """
    J0s, J1s, DH0, _ = jh0
    return z * (DH0 * J0s + J1s)


def cyl_h_ratio_n(n_max: int, z1: torch.Tensor, z2: torch.Tensor, DH_1=None, DH_2=None, jh0_1=None, jh0_2=None):
    """Ratio ``H_n(z1) / H_n(z2)`` of Hankel functions ``H^(1)_n``, orders ``0..n_max``.

    ``H_0`` from the Wronskian (:func:`_cyl_inv_h0`), then the upward product
    of ``H_n / H_{n-1} = (n - 1 - z D^H_{n-1}) / z``; ``H_n`` has no zeros for
    ``Im z >= 0``, so the product is safe. Bounded (no overflow) for
    ``|z1| >= |z2|`` along one ray, e.g. ``z1`` outside ``z2`` in one layer.

    Parameters
    ----------
    n_max : int
        Maximum order.
    z1, z2 : torch.Tensor
        Complex arguments of broadcastable shapes.
    DH_1, DH_2 : torch.Tensor, optional
        Precomputed :func:`cyl_DH_n` of ``z1``, ``z2``.
    jh0_1, jh0_2 : tuple, optional
        Precomputed :func:`_cyl_jh0_complex` of ``z1``, ``z2``.

    Returns
    -------
    torch.Tensor
        Shape ``(n_max + 1, *broadcast(z1, z2).shape)``.
    """
    n_max = int(n_max)
    jh0_1 = _cyl_jh0_complex(z1) if jh0_1 is None else jh0_1
    jh0_2 = _cyl_jh0_complex(z2) if jh0_2 is None else jh0_2
    s1, s2 = jh0_1[3], jh0_2[3]
    # H_0(z1) / H_0(z2) = [1/H_0(z2)] / [1/H_0(z1)]
    P0 = (_cyl_inv_h0(jh0_2, z2) / _cyl_inv_h0(jh0_1, z1)) * torch.exp(
        1j * (s1 * z1 - s2 * z2)
    )
    if n_max == 0:
        return P0.unsqueeze(0)
    DH_1 = cyl_DH_n(n_max, z1, DH0=jh0_1[2]) if DH_1 is None else DH_1
    DH_2 = cyl_DH_n(n_max, z2, DH0=jh0_2[2]) if DH_2 is None else DH_2
    n = torch.arange(1, n_max + 1, device=P0.device, dtype=P0.real.dtype)
    n = n.view((-1,) + (1,) * P0.ndim)
    steps = (z2 / z1) * (n - 1 - z1 * DH_1[:-1]) / (n - 1 - z2 * DH_2[:-1])
    return torch.cat([P0.unsqueeze(0), P0.unsqueeze(0) * torch.cumprod(steps, dim=0)], dim=0)


def cyl_jh_ratio_n(n_max: int, z1: torch.Tensor, z2: torch.Tensor):
    """Ratio ``R_n = [J_n(z1) / H_n(z1)] / [J_n(z2) / H_n(z2)]``, ``H = H^(1)``.

    ``J_n / H_n`` itself over- and underflows (exponentially in ``Im z`` and
    in ``n``); the ratio of two arguments of one layer does not.
    ``R_n = [J_n(z1) / J_n(z2)] [H_n(z2) / H_n(z1)]``, with
    :func:`cyl_j_ratio_n` (order by order from Miller's algorithm: a zero of
    ``J_k(z2)`` of a lossless layer affects order ``k`` only) and
    :func:`cyl_h_ratio_n`. The layer recursion of
    :mod:`pymiediff.cylinder` uses the same building blocks
    (:func:`cyl_j_data`) in a form without poles.

    Parameters
    ----------
    n_max : int
        Maximum order.
    z1, z2 : torch.Tensor
        Complex arguments of equal shape, typically ``m x_inner`` and
        ``m x_outer`` of one layer.

    Returns
    -------
    R, D1_z1, D1_z2, DH_z1, DH_z2 : torch.Tensor
        The ratio and the log-derivatives ``D_n = J_n'/J_n``
        (:func:`cyl_D1_n`) and ``D^H_n = H_n'/H_n`` (:func:`cyl_DH_n`), each of
        shape ``(n_max + 1, *z1.shape)``.
    """
    n_max = int(n_max)
    d1, d2 = cyl_j_data(n_max, z1), cyl_j_data(n_max, z2)
    PJ = d1["M"] / d2["M"] * _exp_small(d1["lam"] - d2["lam"])
    PH = cyl_h_ratio_n(
        n_max, z2, z1, DH_1=d2["DH"], DH_2=d1["DH"], jh0_1=d2["jh0"], jh0_2=d1["jh0"]
    )
    return PJ * PH, cyl_D1_n(n_max, z1), cyl_D1_n(n_max, z2), d1["DH"], d2["DH"]


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import pymiediff

    # z resolution
    N_pt_test = 50
    # n
    n = torch.tensor(1)
    # Jn
    z1 = torch.linspace(1, 20, N_pt_test) + 1j * torch.linspace(0.5, 3, N_pt_test)
    z1.requires_grad = True
    # dJn
    z2 = torch.linspace(1, 20, N_pt_test) + 1j * torch.linspace(0.5, 3, N_pt_test)
    z2.requires_grad = True
    # Yn
    z3 = torch.linspace(1, 2, N_pt_test) + 1j * torch.linspace(0.5, 3, N_pt_test)
    z3.requires_grad = True
    # dYn
    z4 = torch.linspace(1, 2, N_pt_test) + 1j * torch.linspace(0.5, 3, N_pt_test)
    z4.requires_grad = True

    fig, ax = plt.subplots(4, 2, figsize=(16, 9), dpi=100, constrained_layout=True)

    Jn_check = torch.autograd.gradcheck(sph_jn, (n, z1), eps=0.01)
    dJn_check = torch.autograd.gradcheck(sph_jn_der, (n, z2), eps=0.01)

    Yn_check = torch.autograd.gradcheck(sph_yn, (n, z3), eps=0.01)
    dYn_check = torch.autograd.gradcheck(sph_yn_der, (n, z4), eps=0.01)

    torch.autograd.set_detect_anomaly(True)

    pymiediff.helper.funct_grad_checker(
        z1, sph_jn, (n, z1), ax=(ax[0, 0], ax[0, 1]), check=Jn_check
    )
    pymiediff.helper.funct_grad_checker(
        z2, sph_jn_der, (n, z2), ax=(ax[1, 0], ax[1, 1]), check=dJn_check
    )
    pymiediff.helper.funct_grad_checker(
        z3, sph_yn, (n, z3), ax=(ax[2, 0], ax[2, 1]), check=Yn_check
    )
    pymiediff.helper.funct_grad_checker(
        z4, sph_yn_der, (n, z4), ax=(ax[3, 0], ax[3, 1]), check=dYn_check
    )

    plt.show()
