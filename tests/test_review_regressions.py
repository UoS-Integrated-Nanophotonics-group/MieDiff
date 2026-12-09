"""Regression tests for numerical issues found in the 2026-12 code review.

T1  pena: explicit n_max < |m x| gave wrong coefficients (D1 seeded too low)
T2  pena near fields wrong far from the particle (same cause, rho >> n_max)
T4  torch backend: j_n wrong for large |z| (capped depth) and at z = k*pi
T5  pena near fields: NaN at the origin and NaN gradients
P1  pena truncation added the +15 recurrence margin to the series order
--  psi_1 / zeta at zeros of psi_0 (x = pi) and zeta_0 cancellation at large Im z
"""

import numpy as np
import pytest
import torch
from scipy.special import hankel1, spherical_jn

import pymiediff as pmd
from pymiediff import special


def _riccati_ref(n_max, z):
    n = np.arange(n_max + 1)
    psi = z * spherical_jn(n, z)
    zeta = z * np.sqrt(np.pi / (2 * z)) * hankel1(n + 0.5, z)
    return psi, zeta


@pytest.mark.parametrize("n_max", [3, 8])
def test_pena_explicit_small_nmax_high_index(n_max):
    """T1: |m x| ~ 20 >> n_max must still give converged low orders."""
    k0 = torch.tensor([2 * np.pi / 500.0], dtype=torch.float64)
    r = torch.tensor([400.0], dtype=torch.float64)
    eps = torch.tensor([4.0**2 + 0.01j], dtype=torch.complex128)
    cp = pmd.multishell.mie_coefficients(k0, r_c=r, eps_c=eps, backend="pena", n_max=n_max)
    cs = pmd.multishell.mie_coefficients(k0, r_c=r, eps_c=eps, backend="scipy", n_max=n_max)
    torch.testing.assert_close(cp["a_n"], cs["a_n"], rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(cp["b_n"], cs["b_n"], rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize(
    "z",
    [1e-8, 1e-3, 0.5, np.pi, 2 * np.pi, 25.0, 63.0, 150.0, 300.0,
     3 + 0.5j, 30 + 0.8j, 1e-3 + 1e-3j, 0.5 + 3j, 5 + 20j, 2 + 40j],
)
def test_pena_riccati_functions_vs_scipy(z):
    """T2 and x = pi: psi_n, zeta_n accurate for tiny, large and absorbing z."""
    n_max = 21
    zt = torch.tensor([z], dtype=torch.complex128)
    D1 = special.pena_D1_n(n_max, zt)
    D3 = special.pena_D3_n(n_max, zt, D1=D1)
    psi, zeta = special.pena_psi_zeta_n(n_max, zt, D1, D3)
    psi_ref, zeta_ref = _riccati_ref(n_max, z)
    err_psi = np.abs(psi[:, 0].numpy() - psi_ref).max() / np.abs(psi_ref).max()
    err_zeta = np.max(np.abs(zeta[:, 0].numpy() - zeta_ref) / np.abs(zeta_ref))
    assert err_psi < 1e-10
    assert err_zeta < 1e-10


def test_pena_D3_mixed_batch_equals_single():
    """D3 is chosen per element (upward vs Peña); batching must not matter."""
    z = torch.tensor([np.pi, 2 + 40j, 1e-6, 3 + 3j], dtype=torch.complex128)
    D3 = special.pena_D3_n(15, z)
    for i in range(len(z)):
        torch.testing.assert_close(D3[:, i], special.pena_D3_n(15, z[i : i + 1])[:, 0])


@pytest.mark.parametrize("x", [np.pi, 2 * np.pi])
def test_pena_coefficients_at_zeros_of_psi0(x):
    """x = k*pi (e.g. r = lambda/2 in air) gave a_n errors of order 0.3."""
    k0 = torch.tensor([1.0], dtype=torch.float64)
    r = torch.tensor([x], dtype=torch.float64)
    eps = torch.tensor([2.25 + 0j], dtype=torch.complex128)
    cp = pmd.multishell.mie_coefficients(k0, r_c=r, eps_c=eps, backend="pena", n_max=8)
    cs = pmd.multishell.mie_coefficients(k0, r_c=r, eps_c=eps, backend="scipy", n_max=8)
    torch.testing.assert_close(cp["a_n"], cs["a_n"], rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(cp["b_n"], cs["b_n"], rtol=1e-10, atol=1e-12)


def test_pena_truncation_without_recurrence_margin():
    """P1: series order is max(N_stop, |m x|), without the +15 margin."""
    k0 = torch.tensor([[2 * np.pi / 500.0]], dtype=torch.float64)
    r = torch.tensor([[200.0]], dtype=torch.float64)
    eps = torch.tensor([[[16.0 + 0.1j]]], dtype=torch.complex128)
    n_max = pmd.helper.get_truncution_criteroin_pena2009(k0, r, eps, torch.ones_like(k0))
    assert n_max == int(np.ceil(4.0 * 2 * np.pi / 500.0 * 200.0 + 1e-12))  # |m x| dominates
    # and the result is converged
    wl = torch.linspace(400, 1200, 201, dtype=torch.float64)
    cs = pmd.multishell.cross_sections(2 * np.pi / wl, r_c=r[0], eps_c=eps[0, 0])
    cs_ref = pmd.multishell.cross_sections(2 * np.pi / wl, r_c=r[0], eps_c=eps[0, 0], n_max=60)
    torch.testing.assert_close(cs["q_ext"], cs_ref["q_ext"], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("z", [np.pi, np.pi + 1e-9, 2 * np.pi, 3 * np.pi, 150.0 + 0.1j, 300.0])
@pytest.mark.parametrize("func", [special.sph_jn_torch, special.sph_jn_torch_via_rec])
def test_torch_jn_zeros_and_large_argument(func, z):
    """T4: torch j_n at zeros of j_0 and at large |z| (depth was capped)."""
    n_max = 60
    zt = torch.tensor([z], dtype=torch.complex128)
    ref = np.stack([spherical_jn(n, z) for n in range(n_max + 1)])
    out = func(n_max, zt).numpy()[:, 0]
    assert np.abs(out - ref).max() / np.abs(ref).max() < 1e-10


def test_torch_jn_via_rec_accepts_int_n_add():
    out = special.sph_jn_torch_via_rec(3, torch.tensor([2.0 + 0j]), n_add=20)
    ref = np.stack([spherical_jn(n, 2.0) for n in range(4)])
    np.testing.assert_allclose(out.numpy()[:, 0], ref, atol=1e-13)


@pytest.mark.parametrize("which_jn", ["recurrence", "ratios"])
def test_torch_backend_large_high_index_sphere(which_jn):
    """T4: x = 20, m = 4 must agree with scipy/pena (torch gave 15 % off)."""
    k0 = torch.tensor([1.0], dtype=torch.float64)
    r = torch.tensor([20.0], dtype=torch.float64)
    eps = torch.tensor([16.0 + 0j], dtype=torch.complex128)
    q = {}
    for be in ["pena", "scipy", "torch"]:
        q[be] = pmd.multishell.cross_sections(
            k0, r_c=r, eps_c=eps, backend=be, which_jn=which_jn
        )["q_ext"]
    torch.testing.assert_close(q["torch"], q["scipy"], rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(q["pena"], q["scipy"], rtol=1e-10, atol=1e-12)
    # legacy torch path (internal coefficients)
    ci = pmd.multishell.mie_coefficients(
        k0, r_c=r, eps_c=eps, backend="torch", return_internal=True, which_jn=which_jn
    )
    cs = pmd.multishell.mie_coefficients(
        k0, r_c=r, eps_c=eps, backend="scipy", return_internal=True
    )
    torch.testing.assert_close(ci["a_n"], cs["a_n"], rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("backend", ["pena", "torch", "scipy"])
def test_nearfields_origin_finite_with_finite_gradients(backend):
    """T5: probe at the origin gave NaN fields and NaN gradients."""
    r_l = torch.tensor([60.0, 100.0], dtype=torch.float64, requires_grad=True)
    eps_l = torch.tensor([12.0 + 0.1j, 2.25], dtype=torch.complex128)
    probe = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 30.0], [0.0, 0.0, 80.0], [0.0, 0.0, 150.0]],
        dtype=torch.float64,
    )
    k0 = torch.tensor([2 * np.pi / 600.0], dtype=torch.float64)
    nf = pmd.multishell.nearfields(k0, probe, r_layers=r_l, eps_layers=eps_l, backend=backend)
    for key in ("E_t", "H_t", "E_s", "H_s"):
        assert torch.isfinite(nf[key]).all(), key
    (g,) = torch.autograd.grad((nf["E_t"].abs() ** 2).sum(), r_l)
    assert torch.isfinite(g).all()

    # the field at the origin is the limit of the field next to it
    probe_near = torch.tensor([[0.0, 0.0, 1e-6]], dtype=torch.float64)
    nf_near = pmd.multishell.nearfields(
        k0, probe_near, r_layers=r_l.detach(), eps_layers=eps_l, backend=backend
    )
    torch.testing.assert_close(
        nf["E_t"][..., 0, :].detach(), nf_near["E_t"][..., 0, :], rtol=1e-6, atol=1e-8
    )


def test_nearfields_far_from_particle_match_farfield_series():
    """T2: scattered field at k r >> n_max + 15 vs an independent scipy series."""
    from scipy.special import spherical_yn

    r_sph = 100.0
    eps = torch.tensor([2.25 + 0.0j], dtype=torch.complex128)
    k0 = torch.tensor([2 * np.pi / 500.0], dtype=torch.float64)
    dist = torch.tensor([3000.0, 12000.0], dtype=torch.float64)  # k r = 38, 151
    th = 0.7
    probe = torch.stack(
        [dist * np.sin(th), torch.zeros_like(dist), dist * np.cos(th)], dim=-1
    )
    nf = pmd.multishell.nearfields(
        k0, probe, r_c=torch.tensor([r_sph], dtype=torch.float64), eps_c=eps
    )
    mie = pmd.multishell.mie_coefficients(
        k0, r_c=torch.tensor([r_sph], dtype=torch.float64), eps_c=eps, n_max=30
    )
    a_n = mie["a_n"][:, 0, 0].numpy()
    b_n = mie["b_n"][:, 0, 0].numpy()
    n = np.arange(1, 31)
    k = float(k0)
    # E_s at phi = 0: only E_theta survives for x-polarisation (B&H 4.45)
    mu = np.cos(th)
    pi_n = np.zeros(31)
    tau_n = np.zeros(31)
    pi_n[1] = 1.0
    for nn in range(2, 31):
        pi_n[nn] = ((2 * nn - 1) * mu * pi_n[nn - 1] - nn * pi_n[nn - 2]) / (nn - 1)
    for nn in range(1, 31):
        tau_n[nn] = nn * mu * pi_n[nn] - (nn + 1) * pi_n[nn - 1]
    pi_n, tau_n = pi_n[1:], tau_n[1:]
    for i, rr in enumerate(dist.numpy()):
        rho = k * rr
        h = spherical_jn(n, rho) + 1j * spherical_yn(n, rho)
        hm1 = spherical_jn(n - 1, rho) + 1j * spherical_yn(n - 1, rho)
        dxi_over_rho = hm1 - n * h / rho  # (rho h_n)' / rho
        En = 1j**n * (2 * n + 1) / (n * (n + 1))
        E_th = np.sum(En * (1j * a_n * tau_n * dxi_over_rho - b_n * pi_n * h))
        E_xyz = nf["E_s"][0, 0, i].numpy()
        E_th_pmd = E_xyz[0] * np.cos(th) - E_xyz[2] * np.sin(th)
        assert abs(E_th_pmd - E_th) / abs(E_th) < 1e-8
