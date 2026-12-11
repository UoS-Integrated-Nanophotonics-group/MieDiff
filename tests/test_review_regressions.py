"""Regression tests for numerical issues found in the 2026-12 code review.

T1  pena: explicit n_max < |m x| gave wrong coefficients (D1 seeded too low)
T2  pena near fields wrong far from the particle (same cause, rho >> n_max)
T4  torch backend: j_n wrong for large |z| (capped depth) and at z = k*pi
T5  pena near fields: NaN at the origin and NaN gradients
P1  pena truncation added the +15 recurrence margin to the series order
T6-T15, P4  see the sections below
--  Q_n interface ratio at m x = j pi (lossless layer, round inputs)
--  psi_1 / zeta at zeros of psi_0 (x = pi) and zeta_0 cancellation at large Im z
"""

import warnings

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
    n_max = pmd.helper.get_truncation_criterion_pena2009(k0, r, eps, torch.ones_like(k0))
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


# --- second batch: T6, T7, T8, P4 and the legacy (scipy) near fields --------


def _mpmath_or_skip():
    return pytest.importorskip("mpmath")


@pytest.mark.parametrize(
    "r_layers, eps_layers, precision",
    [
        ([[0.5], [600.0]], [[16 + 0.1j], [16 + 0.1j]], "single"),
        ([[0.001], [3000.0]], [[16 + 0.1j], [16 + 0.1j]], "double"),
        ([[0.3, 0.5], [300.0, 600.0]], [[16 + 0.1j, 2.0], [16 + 0.1j, 2.0]], "single"),
        ([[0.001, 0.002], [1500.0, 3000.0]], [[16 + 0.1j, 2.0], [16 + 0.1j, 2.0]], "double"),
    ],
)
def test_tiny_and_large_particle_batch_finite(r_layers, eps_layers, precision):
    """T6: a shared n_max made zeta_n overflow for the tiny particle (inf/inf)."""
    k0 = 2 * np.pi / torch.linspace(400, 800, 3, dtype=torch.float64)
    r = torch.tensor(r_layers, dtype=torch.float64, requires_grad=True)
    eps = torch.tensor(eps_layers, dtype=torch.complex128)
    q = pmd.multishell.cross_sections(
        k0, r_layers=r, eps_layers=eps, precision=precision
    )["q_ext"]
    q.sum().backward()
    assert torch.isfinite(q).all()
    assert torch.isfinite(r.grad).all()

    # tiny particle in the batch equals the tiny particle alone
    q_alone = pmd.multishell.cross_sections(
        k0, r_layers=r.detach()[:1], eps_layers=eps[:1], precision=precision
    )["q_ext"][0]
    rtol = 1e-4 if precision == "single" else 1e-9
    torch.testing.assert_close(q.detach()[0], q_alone, rtol=rtol, atol=0)


def test_tiny_particle_batched_coefficients_vs_mpmath():
    """T6: batched (n_max = 189) tiny-sphere a_n agree with a 60-digit reference."""
    mp = _mpmath_or_skip()
    mp.mp.dps = 50
    r_tiny, wl, eps = 0.001, 500.0, 16.0 + 0.1j

    def psi(n, z):
        return z * mp.sqrt(mp.pi / (2 * z)) * mp.besselj(n + mp.mpf(1) / 2, z)

    def xi(n, z):
        h = mp.besselj(n + mp.mpf(1) / 2, z) + 1j * mp.bessely(n + mp.mpf(1) / 2, z)
        return z * mp.sqrt(mp.pi / (2 * z)) * h

    def a_ref(n):
        x = 2 * mp.pi * mp.mpf(r_tiny) / mp.mpf(wl)
        m = mp.sqrt(mp.mpc(eps))
        dpsi = lambda f, z: mp.diff(lambda t: f(n, t), z)  # noqa: E731
        num = m * psi(n, m * x) * dpsi(psi, x) - psi(n, x) * dpsi(psi, m * x)
        den = m * psi(n, m * x) * dpsi(xi, x) - xi(n, x) * dpsi(psi, m * x)
        return complex(num / den)

    k0 = torch.tensor([2 * np.pi / wl], dtype=torch.float64)
    mc = pmd.multishell.mie_coefficients(
        k0,
        r_layers=torch.tensor([[r_tiny], [3000.0]], dtype=torch.float64),
        eps_layers=torch.tensor([[eps], [eps]], dtype=torch.complex128),
    )
    assert int(mc["n_max"]) > 100
    for n in (1, 2, 3):
        ref = a_ref(n)
        val = complex(mc["a_n"][n - 1, 0, 0])
        assert abs(val - ref) <= 1e-12 * abs(ref)


def test_zeta_ratio_matches_scipy_and_has_no_overflow():
    """T6: rho_n = zeta_{n-1}/zeta_n stays finite where zeta_n overflows."""
    z = torch.tensor([1e-4, 0.5, np.pi, 7.3, 25.0], dtype=torch.complex128)
    n_max = 60
    rho = special.pena_zeta_ratio_n(n_max, z)
    assert torch.isfinite(rho).all()
    for i, zi in enumerate(z.real.tolist()):
        if zi < 0.1:  # scipy's zeta overflows here; check asymptotics instead
            n = torch.arange(1, n_max + 1, dtype=torch.float64)
            torch.testing.assert_close(rho[1:, i].real, zi / (2 * n - 1), rtol=1e-6, atol=0)
            continue
        _, zeta = _riccati_ref(n_max, zi)
        ref = np.concatenate([[1j], zeta[:-1] / zeta[1:]])
        ok = np.isfinite(ref)
        torch.testing.assert_close(
            rho[ok, i], torch.as_tensor(ref[ok]), rtol=1e-12, atol=1e-300
        )


def test_scipy_backend_nearfields_match_pena():
    """Legacy (scipy) near-field branch had broken broadcasting (always crashed)."""
    k0 = 2 * np.pi / torch.linspace(400, 800, 4, dtype=torch.float64)
    eps_env = torch.linspace(1.0, 1.8, 4, dtype=torch.float64)
    r = torch.tensor([[60.0, 100.0], [30.0, 90.0]], dtype=torch.float64)
    eps = torch.tensor([4.0 + 0.1j, 2.0 + 0j], dtype=torch.complex128)
    pos = torch.tensor(
        [[10, 0, 20.0], [0, 30, 80.0], [50, 0, 300], [0, 0, 1000.0], [20, -40, -70], [5, 5, 5.0]],
        dtype=torch.float64,
    )
    kw = dict(r_layers=r, eps_layers=eps, eps_env=eps_env)
    nf_s = pmd.multishell.nearfields(k0, pos, backend="scipy", **kw)
    nf_p = pmd.multishell.nearfields(k0, pos, backend="pena", **kw)
    for key in ("E_i", "H_i", "E_s", "H_s", "E_t", "H_t"):
        scale = nf_p[key].abs().max()
        torch.testing.assert_close(nf_s[key], nf_p[key], rtol=0, atol=1e-11 * scale)


# --- T13: scipy near fields = multilayer assembly with scipy Bessel functions --
def test_riccati_bessel_scipy_matches_pena():
    z = torch.tensor([0.3 + 0j, 2.5 + 0.1j, 9.0 + 0.5j, 25.0 + 0.02j], dtype=torch.complex128)
    D1, D3, psi, zeta = special.riccati_bessel_scipy(20, z)
    D1_p = special.pena_D1_n(20, z)
    D3_p = special.pena_D3_n(20, z, D1=D1_p)
    psi_p, zeta_p = special.pena_psi_zeta_n(20, z, D1=D1_p, D3=D3_p)
    for x, ref in ((D1, D1_p), (D3, D3_p), (psi, psi_p), (zeta, zeta_p)):
        torch.testing.assert_close(x[1:], ref[1:], rtol=1e-10, atol=1e-300)


def test_scipy_nearfields_origin_multilayer_input_and_gradients():
    k0 = 2 * np.pi / torch.tensor([500.0, 700.0], dtype=torch.float64)
    eps = torch.tensor([[[-10 + 1j], [2.25 + 0j]]], dtype=torch.complex128)
    pos = torch.tensor(
        [[0, 0, 0.0], [0, 0, 50.0], [110.0, 0, 0], [30, -20, 80.0], [0, 200, 100.0]],
        dtype=torch.float64,
    )
    nf, grads = {}, {}
    for backend in ("pena", "scipy"):
        r = torch.tensor([[50.0, 110.0]], dtype=torch.float64, requires_grad=True)
        nf[backend] = pmd.multishell.nearfields(
            k0, pos, r_layers=r, eps_layers=eps, eps_env=1.33, backend=backend
        )
        loss = nf[backend]["E_t"].abs().pow(2).sum()
        (grads[backend],) = torch.autograd.grad(loss, r)
    for key in nf["pena"]:
        assert torch.isfinite(nf["scipy"][key]).all()
        scale = nf["pena"][key].abs().max().item()
        torch.testing.assert_close(nf["scipy"][key], nf["pena"][key], rtol=0, atol=1e-12 * scale)
    torch.testing.assert_close(grads["scipy"], grads["pena"], rtol=1e-10, atol=0)


# --- interface ratio Q_n: lossless layer with m x a multiple of pi -------------
@pytest.mark.parametrize("precision", ["double", "single"])
def test_coreshell_shell_argument_multiple_of_pi(precision):
    # n_shell / n_env * k * r = 4 pi (inner) and 6 pi (outer) at 800 nm, and 5 pi
    # (inner) at 640 nm: Q_0 ~ sin(z1) / sin(z2) was 0/0 or inf and all orders were
    # wrong (Qsca 1.54 instead of 0.906). Reference: 100-digit mpmath solution of
    # the boundary conditions (800 nm) and the scipy backend (640 nm).
    dtype_r = torch.float64 if precision == "double" else torch.float32
    k0 = 2 * np.pi / torch.tensor([800.0, 640.0], dtype=dtype_r)
    kw = dict(
        r_layers=torch.tensor([[400.0, 600.0]], dtype=dtype_r),
        eps_layers=torch.tensor([[[4 + 0.5j], [16 + 0j]]], dtype=torch.complex128),
        eps_env=1.33,
    )
    rtol = 1e-9 if precision == "double" else 1e-4
    for backend in ("pena", "torch"):
        cs = pmd.multishell.cross_sections(k0, backend=backend, precision=precision, **kw)
        q_sca, q_ext = cs["q_sca"].flatten(), cs["q_ext"].flatten()
        assert abs(q_sca[0].item() - 0.9061789462) < rtol * 0.906
        assert abs(q_ext[0].item() - 1.812088873) < rtol * 1.812
    ref = pmd.multishell.cross_sections(k0.double(), backend="scipy", **kw)
    torch.testing.assert_close(q_ext.double()[1], ref["q_ext"].flatten()[1], rtol=rtol, atol=0)


# --- T7: device handling


def test_detach_tensor_handles_tuples():
    t = (torch.ones(2), torch.zeros(1, requires_grad=True))
    out = pmd.helper.detach_tensor(t)
    assert all(isinstance(o, np.ndarray) for o in out)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


@cuda
@pytest.mark.parametrize("backend", ["pena", "torch", "scipy"])
def test_cuda_functional_api_default_eps_env(backend):
    """T7: the default eps_env=1.0 (python float) must follow the inputs' device."""
    kw_cpu = dict(
        k0=2 * np.pi / torch.linspace(400, 800, 5, dtype=torch.float64),
        r_layers=torch.tensor([60.0, 100.0], dtype=torch.float64),
        eps_layers=torch.tensor([4.0 + 0.1j, 2.0 + 0j], dtype=torch.complex128),
    )
    kw_gpu = {k: v.cuda() for k, v in kw_cpu.items()}
    cs_cpu = pmd.multishell.cross_sections(backend=backend, **kw_cpu)
    cs_gpu = pmd.multishell.cross_sections(backend=backend, **kw_gpu)
    assert cs_gpu["q_ext"].is_cuda
    torch.testing.assert_close(cs_gpu["q_ext"].cpu(), cs_cpu["q_ext"])

    theta = torch.linspace(0, 3.1, 7, dtype=torch.float64)
    an = pmd.multishell.angular_scattering(theta=theta.cuda(), backend=backend, **kw_gpu)
    assert an["i_unpol"].is_cuda

    pos = torch.tensor([[0, 0, 0.0], [0, 0, 80.0], [0, 0, 300]], dtype=torch.float64)
    nf_cpu = pmd.multishell.nearfields(r_probe=pos, backend=backend, **kw_cpu)
    nf_gpu = pmd.multishell.nearfields(r_probe=pos.cuda(), backend=backend, **kw_gpu)
    torch.testing.assert_close(nf_gpu["E_t"].cpu(), nf_cpu["E_t"])
    q_np = pmd.helper.detach_tensor(cs_gpu["q_ext"])
    assert isinstance(q_np, np.ndarray) and q_np.size == 5


@cuda
def test_cuda_particle_with_database_materials():
    from pymiediff.materials import MatDatabase

    p = pmd.Particle(
        r_core=60.0,
        r_shell=100.0,
        mat_core=MatDatabase("Si"),
        mat_shell=MatDatabase("SiO2"),
        device="cuda",
    )
    cs = p.get_cross_sections(2 * np.pi / torch.linspace(500, 800, 4, device="cuda"))
    assert cs["q_ext"].is_cuda and torch.isfinite(cs["q_ext"]).all()


# --- T8 / P4: materials


@pytest.mark.parametrize("name", ["Si", "SiO2", "Au", "TiO2"])
def test_material_vectorized_double_precision(name):
    from pymiediff.materials import MatDatabase

    mat = MatDatabase(name)
    wl = torch.linspace(500, 1000, 37, dtype=torch.float64)
    eps = mat.get_epsilon(wl)
    assert eps.dtype == torch.complex128 and eps.shape == wl.shape
    # vectorized evaluation equals point-wise evaluation
    eps_pt = torch.stack([mat.get_epsilon(float(w)) for w in wl])
    torch.testing.assert_close(eps, eps_pt, rtol=0, atol=0)
    assert mat.get_epsilon(633.0).shape == ()


def test_material_repeated_wavelength_gradients():
    """T8: memoised eps kept a stale autograd graph across calls."""
    from pymiediff.materials import MatDatabase

    mat = MatDatabase("Si")
    grads = []
    for _ in range(2):
        wl = torch.tensor([600.0, 700.0], dtype=torch.float64, requires_grad=True)
        mat.get_epsilon(wl).real.sum().backward()
        grads.append(wl.grad.clone())
    torch.testing.assert_close(grads[0], grads[1])
    wl = torch.tensor(600.0, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda w: MatDatabase("SiO2").get_epsilon(w).real, (wl,))


def test_material_out_of_range_warns_once():
    from pymiediff.materials import MatDatabase

    mat = MatDatabase("Au")
    with pytest.warns(UserWarning, match="outside the available range"):
        mat.get_epsilon(torch.tensor([150.0, 600.0]))
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mat.get_epsilon(3000.0)  # warned already for this instance
        MatDatabase("Au").get_epsilon(600.0)  # inside the range


def test_material_constant_dtype():
    from pymiediff.materials import MatConstant

    wl = torch.linspace(400, 800, 5)
    assert MatConstant(2.0 + 0.1j).get_epsilon(wl).dtype == torch.complex128


# --- torchgdm bridge: copies of GPM structures


def test_gpm_structure_copy_matches_separate_structures():
    """`StructGPM3D.copy(positions)` re-creates the class via the base signature."""
    tg = pytest.importorskip("torchgdm")
    wl = torch.tensor([600.0])

    def particle():
        return pmd.Particle(
            mat_env=1.0, r_core=torch.tensor(60.0), mat_core=pmd.materials.MatConstant(3.5**2)
        )

    kw = dict(wavelengths=wl, r_gpm=6, verbose=False, progress_bar=False)
    pos = torch.tensor([[-200.0, 0, 0], [200.0, 0, 0]])

    def ecs(structures):
        sim = tg.simulation.Simulation(
            structures=structures,
            environment=tg.env.freespace_3d.EnvHomogeneous3D(env_material=1.0),
            illumination_fields=[tg.env.freespace_3d.PlaneWave(e0p=1.0, e0s=0.0, inc_angle=0.0)],
            wavelengths=wl,
        )
        sim.run(verbose=False, progress_bar=False)
        return sim.get_spectra_crosssections(progress_bar=False)["ecs"]

    s = pmd.helper.tg.StructAutodiffMieGPM3D(particle(), **kw)
    copies = s.copy(pos)
    assert isinstance(copies, pmd.helper.tg.StructAutodiffMieGPM3D)
    separate = [
        pmd.helper.tg.StructAutodiffMieGPM3D(particle(), r0=p, **kw) for p in pos
    ]
    torch.testing.assert_close(ecs([copies]), ecs(separate), rtol=1e-4, atol=0)

    with pytest.raises(TypeError, match="r_gpm"):
        pmd.helper.tg.StructAutodiffMieGPM3D(particle(), wavelengths=wl)


# --- T9: materials small bugs ------------------------------------------------
def test_list_available_materials_verbose(capsys):
    names = pmd.materials.list_available_materials(verbose=True)
    out = capsys.readouterr().out
    assert "si" in names
    assert ".yml" in out


def test_material_plot_helpers_run():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mat = pmd.materials.MatDatabase("Si")
    wl = torch.linspace(500, 1000, 20)
    mat.plot_epsilon(wl)
    mat.plot_refractive_index(wl)
    plt.close("all")


def test_material_database_empty_name_raises():
    with pytest.raises(ValueError, match="No material specified"):
        pmd.materials.MatDatabase("")


def _write_formula_yaml(path, formula, with_range=True):
    rng = "\n    wavelength_range: 0.3 2.0" if with_range else ""
    path.write_text(
        "DATA:\n  - type: formula {}{}\n    coefficients: 0 1.0 0.1\n".format(
            formula, rng
        )
    )


def test_material_formula_validation(tmp_path):
    f_unsupported = tmp_path / "unsupported.yml"
    _write_formula_yaml(f_unsupported, 2)
    with pytest.raises(ValueError, match="formula 2 not supported"):
        pmd.materials.MatDatabase(yaml_file=str(f_unsupported))

    # Sellmeier without validity range: valid everywhere, no KeyError/warning
    f_norange = tmp_path / "norange.yml"
    _write_formula_yaml(f_norange, 1, with_range=False)
    mat = pmd.materials.MatDatabase(yaml_file=str(f_norange))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        eps = mat.get_epsilon(torch.tensor([500.0, 5000.0]))
    wl_mu_sq = torch.tensor([0.5, 5.0], dtype=torch.float64) ** 2
    torch.testing.assert_close(eps.real, 1 + 1.0 * wl_mu_sq / (wl_mu_sq - 0.01))


@pytest.mark.parametrize(
    "mat",
    [np.complex128(2.0 + 0.1j), np.float16(2.0), np.array(2.0), np.array(2.0 + 0.1j)],
)
def test_particle_accepts_numpy_scalar_materials(mat):
    p = pmd.Particle(r_layers=[60.0], mat_layers=[mat], mat_env=np.float64(1.0))
    cs = p.get_cross_sections(torch.tensor([2 * np.pi / 600.0], dtype=torch.float64))
    ref = pmd.Particle(r_layers=[60.0], mat_layers=[complex(mat)], mat_env=1.0)
    cs_ref = ref.get_cross_sections(torch.tensor([2 * np.pi / 600.0], dtype=torch.float64))
    torch.testing.assert_close(cs["q_ext"], cs_ref["q_ext"])


# --- T10: bessel2ndDer must not write into the caller's tensor ----------------
@pytest.mark.parametrize("fn", [special.sph_jn_der, special.sph_yn_der])
def test_bessel_second_derivative_does_not_mutate_input(fn):
    z = torch.tensor([0.0, 1.5, 3.0], dtype=torch.float64, requires_grad=True)
    z_before = z.detach().clone()
    out = fn(torch.tensor(2), z)
    out = torch.where(torch.isfinite(out), out, torch.zeros_like(out))
    out.real.sum().backward()
    torch.testing.assert_close(z.detach(), z_before)


# --- T12: API robustness ------------------------------------------------------
def test_pi_tau_non_contiguous_input():
    theta = torch.linspace(0.1, 3.0, 12, dtype=torch.float64).reshape(3, 4).T
    assert not theta.is_contiguous()
    pi, tau = special.pi_tau(5, torch.cos(theta))
    pi_ref, tau_ref = special.pi_tau(5, torch.cos(theta.contiguous()))
    torch.testing.assert_close(pi, pi_ref)
    torch.testing.assert_close(tau, tau_ref)


def test_angular_scattering_list_theta_and_zero_intensity():
    k0 = torch.tensor([2 * np.pi / 600.0], dtype=torch.float64)
    theta = [0.0, 1.0, 2.0, np.pi]
    # particle index equals the environment: no scattering at all
    res = pmd.multishell.angular_scattering(
        k0, theta, r_layers=[80.0], eps_layers=[2.25], eps_env=2.25
    )
    assert torch.all(torch.isfinite(res["pol_degree"]))
    assert torch.all(res["pol_degree"] == 0)

    res = pmd.multishell.angular_scattering(
        k0, theta, r_layers=[80.0], eps_layers=[4.0]
    )
    assert res["theta"].dtype == torch.float64
    assert torch.all(torch.isfinite(res["pol_degree"]))


def test_ambiguous_eps_layers_shape_warns():
    k0 = torch.tensor([0.010, 0.011], dtype=torch.float64)
    r = torch.tensor([[40.0, 60.0], [50.0, 70.0]], dtype=torch.float64)
    eps = torch.tensor([[4.0, 2.0], [3.0, 2.5]], dtype=torch.complex128)
    with pytest.warns(UserWarning, match="Ambiguous 2D `eps_layers`"):
        pmd.multishell.cross_sections(k0, r_layers=r, eps_layers=eps)

    # unambiguous: no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pmd.multishell.cross_sections(k0[:1], r_layers=r, eps_layers=eps)


def test_ambiguous_legacy_eps_c_warns():
    k0 = torch.tensor([0.010, 0.011], dtype=torch.float64)
    r_c = torch.tensor([40.0, 50.0], dtype=torch.float64)
    eps_c = torch.tensor([4.0, 3.0], dtype=torch.complex128)
    with pytest.warns(UserWarning, match="Ambiguous 1D `eps_c`"):
        pmd.multishell.cross_sections(k0, r_c=r_c, eps_c=eps_c)


# --- T15: correctly spelled truncation helpers --------------------------------
def test_truncation_criterion_aliases():
    ka = torch.tensor([3.0])
    with pytest.warns(DeprecationWarning, match="get_truncation_criterion_wiscombe"):
        old = pmd.helper.get_truncution_criteroin_wiscombe(ka)
    assert old == pmd.helper.get_truncation_criterion_wiscombe(ka)

    args = (
        torch.tensor([[0.01]], dtype=torch.float64),  # (1, N_k0)
        torch.tensor([[50.0]], dtype=torch.float64),  # (N_part, L)
        torch.tensor([[[4.0]]], dtype=torch.complex128),  # (N_part, L, N_k0)
        torch.tensor([[1.0]], dtype=torch.float64),  # (1, N_k0)
    )
    with pytest.warns(DeprecationWarning):
        old = pmd.helper.get_truncution_criteroin_pena2009(*args)
    assert old == pmd.helper.get_truncation_criterion_pena2009(*args)


# --- T15: scipy backend supports second derivatives -----------------------------
@pytest.mark.parametrize(
    "func", [special.sph_jn, special.sph_yn, special.sph_jn_der, special.sph_yn_der]
)
def test_scipy_bessel_double_backward(func):
    z = torch.tensor(
        [0.7 + 0.2j, 3.1 - 0.05j, 12.0 + 0.5j], dtype=torch.complex128, requires_grad=True
    )
    assert torch.autograd.gradgradcheck(lambda z_: func(4, z_), (z,))


def test_scipy_backend_hessian_equals_pena():
    # once_differentiable dropped the second derivative of the Bessel functions
    # without an error: the scipy Hessian was wrong (e.g. 8.2e-5 instead of 3.0e-4)
    k0 = torch.tensor([2 * torch.pi / 600.0], dtype=torch.float64)
    eps = torch.tensor([[[4.0 + 0.1j], [2.25 + 0j]]], dtype=torch.complex128)

    def hessian_row(backend):
        r = torch.tensor([[80.0, 120.0]], dtype=torch.float64, requires_grad=True)
        q = pmd.multishell.cross_sections(k0, r_layers=r, eps_layers=eps, backend=backend)
        (g,) = torch.autograd.grad(q["q_sca"].sum(), r, create_graph=True)
        return torch.autograd.grad(g[0, 0], r)[0]

    torch.testing.assert_close(hessian_row("scipy"), hessian_row("pena"), rtol=1e-8, atol=0)


# --- T14: torchgdm bridge rotations and type checks ----------------------------
def test_tg_rotations_differentiable_and_unchanged():
    from pymiediff.helper import tg as pmd_tg

    a = torch.tensor(0.3, dtype=torch.float64)
    c, s = torch.cos(a), torch.sin(a)
    expected = {
        pmd_tg.rotation_x: [[1, 0, 0], [0, c, -s], [0, s, c]],
        pmd_tg.rotation_y: [[c, 0, s], [0, 1, 0], [-s, 0, c]],
        pmd_tg.rotation_z: [[c, -s, 0], [s, c, 0], [0, 0, 1]],
    }
    for rot, ref in expected.items():
        ref = torch.tensor([[float(v) for v in row] for row in ref], dtype=torch.float64)
        torch.testing.assert_close(rot(a, DTYPE_FLOAT=torch.float64), ref)
        assert rot(0.3).dtype == torch.float32  # default unchanged
        a_req = a.clone().requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda x: rot(x, DTYPE_FLOAT=torch.float64), (a_req,)
        )


def test_tg_particle_type_checks():
    from pymiediff.helper import tg as pmd_tg

    sphere = pmd.Particle(r_layers=[50.0], mat_layers=[4.0])
    cyl = pmd.Cylinder(r_layers=[50.0], mat_layers=[4.0])
    pmd_tg._require_sphere(sphere)
    pmd_tg._require_cylinder(cyl)
    with pytest.raises(TypeError, match="2D tools"):
        pmd_tg._require_sphere(cyl)  # Cylinder subclasses Particle
    with pytest.raises(TypeError, match="pymiediff.Cylinder"):
        pmd_tg._require_cylinder(sphere)
    with pytest.raises(TypeError):
        pmd_tg._require_sphere("not a particle")


# --- P2: memory-light, chunked near fields ------------------------------------
def _nf_setup():
    k0 = 2 * torch.pi / torch.linspace(450.0, 800.0, 4, dtype=torch.float64)
    r_layers = torch.tensor(
        [[50.0, 80.0, 110.0], [30.0, 70.0, 90.0]], dtype=torch.float64
    ).requires_grad_(True)
    eps = torch.tensor([12.0 + 0.3j, 2.25 + 0j, -6.0 + 1.0j], dtype=torch.complex128)
    eps_layers = eps.view(1, 3, 1).expand(2, 3, len(k0))
    x = torch.linspace(-160.0, 160.0, 9, dtype=torch.float64)
    X, Z = torch.meshgrid(x, x, indexing="ij")
    r_probe = torch.stack([X.flatten(), 0.4 * X.flatten() + 3.0, Z.flatten()], -1)
    return k0, r_layers, eps_layers, r_probe


def test_nearfields_chunked_equals_single_block_with_gradients():
    k0, r_layers, eps_layers, r_probe = _nf_setup()
    kw = dict(k0=k0, r_probe=r_probe, eps_layers=eps_layers, eps_env=1.33**2)

    def run(chunk_size):
        r = r_layers.detach().clone().requires_grad_(True)
        res = pmd.multishell.nearfields(r_layers=r, chunk_size=chunk_size, **kw)
        loss = sum(res[key].abs().pow(2).sum() for key in ("E_t", "H_t"))
        loss.backward()
        return res, r.grad

    ref, g_ref = run(None)
    res, g = run(13)  # uneven blocks
    assert ref["E_t"].shape == (2, len(k0), len(r_probe), 3)
    for key in ref:
        torch.testing.assert_close(res[key], ref[key], rtol=1e-12, atol=1e-12)
    assert torch.all(torch.isfinite(g_ref))
    torch.testing.assert_close(g, g_ref, rtol=1e-10, atol=1e-12)


def test_nearfields_matches_vsh_pena_assembly():
    """New per-component order sum vs. explicit VSH sums (one region)."""
    k0, r_layers, eps_layers, _ = _nf_setup()
    r_layers = r_layers.detach()[:1, :1]
    eps_layers = eps_layers[:1, :1]
    # positions outside: E_s = sum_n En (i a_n N3e - b_n M3o)
    r_probe = torch.tensor(
        [[150.0, 20.0, -40.0], [0.0, 130.0, 90.0], [-60.0, -70.0, 120.0]],
        dtype=torch.float64,
    )
    res = pmd.multishell.nearfields(
        k0=k0, r_probe=r_probe, r_layers=r_layers, eps_layers=eps_layers, n_max=12
    )
    mc = pmd.multishell.mie_coefficients(
        k0=k0, r_layers=r_layers, eps_layers=eps_layers, n_max=12
    )
    r, theta, phi = pmd.helper.transform_xyz_to_spherical(*r_probe.T)
    sh = lambda t: t.view(1, 1, 1, -1, 1)
    M3o, M3e, N3o, N3e = special.vsh_pena(
        12, k0.view(1, 1, -1, 1, 1), torch.ones(1, 1, 1, 1, 1, dtype=torch.complex128),
        sh(r), sh(theta), sh(phi), kind=3,
    )
    n = torch.arange(1, 13).view(-1, 1, 1, 1, 1)
    En = pmd.helper.helper.i_pow(n) * (2 * n + 1) / (n * (n + 1))
    a = mc["a_n"].unsqueeze(-1).unsqueeze(-1)
    b = mc["b_n"].unsqueeze(-1).unsqueeze(-1)
    Es = (En * (1j * a * N3e - b * M3o)).sum(0)
    Es = torch.stack(
        pmd.helper.transform_fields_spherical_to_cartesian(
            Es[..., 0], Es[..., 1], Es[..., 2], r, theta, phi
        ),
        dim=-1,
    )
    torch.testing.assert_close(res["E_s"], Es, rtol=1e-10, atol=1e-12)


def test_nearfields_scipy_backend_chunked():
    k0 = torch.tensor([0.010, 0.012], dtype=torch.float64)
    r_probe = torch.tensor(
        [[0.0, 0.0, 20.0], [0.0, 60.0, 10.0], [90.0, 0.0, 30.0], [10.0, 150.0, -40.0]],
        dtype=torch.float64,
    )
    kw = dict(k0=k0, r_probe=r_probe, r_c=40.0, eps_c=4.0, r_s=70.0, eps_s=2.25, backend="scipy")
    ref = pmd.multishell.nearfields(**kw)
    res = pmd.multishell.nearfields(chunk_size=3, **kw)
    for key in ref:
        torch.testing.assert_close(res[key], ref[key])


# --- P3: batched GPM field evaluation -----------------------------------------
def test_gpm_batched_fields_match_per_illumination_eval():
    pytest.importorskip("torchgdm")
    from pymiediff.helper import tg as tgh

    p = pmd.Particle(mat_env=1.33, r_core=60.0, mat_core=12.0, r_shell=90.0, mat_shell=4.0)
    k0 = 2 * torch.pi / torch.tensor([500.0, 750.0])
    # probes on a sphere incl. the poles (critical in float32 after rotation)
    th = torch.linspace(0, torch.pi, 7)
    ph = torch.linspace(0, 2 * torch.pi, 7)[:-1]
    T, P = torch.meshgrid(th, ph, indexing="ij")
    r_probe = 110.0 * torch.stack(
        [torch.sin(T) * torch.cos(P), torch.sin(T) * torch.sin(P), torch.cos(T)], -1
    ).reshape(-1, 3)
    r_gpm = torch.tensor([[0.0, 0.0, 0.0], [20.0, -10.0, 30.0]])
    confs = tgh.setup_plane_waves_configs(4, inc_planes=["xz", "yz", "xy"])
    e_s, h_s, e_i, h_i = tgh._eval_mie_all_configs(
        p, confs, k0, r_probe, r_gpm, backend="torch", chunk_size=50
    )
    assert e_s.shape == (2, len(confs), len(r_probe), 3)
    assert e_i.shape == (2, len(confs), len(r_gpm), 3)
    n_env = 1.33
    for i, c in enumerate(confs):
        rot = tgh._plane_wave_rotation(c["angle"], c["inc_plane"], c["polarization"], "cpu")
        rot = rot.double()
        for ik in range(2):
            nf = p.get_nearfields(k0[ik].double(), r_probe.double() @ rot, backend="torch")
            rot_c = rot.T.to(nf["E_s"].dtype)
            torch.testing.assert_close(e_s[ik, i], nf["E_s"] @ rot_c, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(h_s[ik, i], nf["H_s"] @ rot_c, rtol=1e-6, atol=1e-6)
            # analytic incident wave: E = e exp(i k k.r), H = n_env (k x e) exp(...)
            phase = torch.exp(1j * k0[ik].double() * n_env * (r_gpm.double() @ rot[:, 2]))
            torch.testing.assert_close(e_i[ik, i], phase[:, None] * rot[:, 0].to(phase.dtype))
            torch.testing.assert_close(
                h_i[ik, i], n_env * phase[:, None] * rot[:, 1].to(phase.dtype)
            )


# --- P5: recurrences batched over layers and regions


@pytest.mark.parametrize("backend", ["pena", "torch"])
def test_batched_particles_equal_single_particle_evaluations(backend):
    """Recurrence depth and branches are shared by the whole batch (P5).

    Very different particles (strongly absorbing, lossless, tiny, large) must
    give the same coefficients, near fields and gradients in one batch as
    alone.
    """
    k0 = 2 * torch.pi / torch.tensor([450.0, 700.0], dtype=torch.float64)
    r = torch.tensor([[40.0, 70.0], [5.0, 8.0], [150.0, 260.0]], dtype=torch.float64)
    eps = torch.tensor(
        [[(0.2 + 4.0j) ** 2, 2.25], [12.0 + 0.0j, (1.5 + 0.1j) ** 2], [4.0 + 0.0j, 16.0 + 0.5j]],
        dtype=torch.complex128,
    )
    pos = torch.tensor(
        [[0, 0, 3.0], [20, 0, 30], [0, 50, 50], [100, 0, 150], [0, 0, 400.0]],
        dtype=torch.float64,
    )
    eps_env = 1.44

    def run(r_, eps_):
        r_ = r_.clone().requires_grad_(True)
        coef = pmd.multishell.mie_coefficients(
            k0, r_layers=r_, eps_layers=eps_, eps_env=eps_env, backend=backend, n_max=25
        )
        nf = pmd.multishell.nearfields(
            k0, pos, r_layers=r_, eps_layers=eps_, eps_env=eps_env, backend=backend,
            n_max=25,
        )
        loss = coef["a_n"].abs().sum() + nf["E_t"].abs().pow(2).sum()
        (grad,) = torch.autograd.grad(loss, r_)
        return coef["a_n"].detach(), coef["b_n"].detach(), nf["E_t"].detach(), grad

    batch = run(r, eps)
    for i in range(r.shape[0]):
        single = run(r[i : i + 1], eps[i : i + 1])
        for name, x_b, x_s in zip(("a_n", "b_n", "E_t"), batch[:3], single[:3]):
            x_b = x_b[i : i + 1] if name == "E_t" else x_b[:, i : i + 1]
            scale = x_s.abs().max()
            torch.testing.assert_close(x_b, x_s, rtol=0, atol=1e-10 * scale)
        torch.testing.assert_close(
            batch[3][i : i + 1], single[3], rtol=1e-8, atol=1e-12 * single[3].abs().max()
        )
