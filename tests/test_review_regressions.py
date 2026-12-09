"""Regression tests for numerical issues found in the 2026-12 code review.

T1  pena: explicit n_max < |m x| gave wrong coefficients (D1 seeded too low)
T2  pena near fields wrong far from the particle (same cause, rho >> n_max)
T4  torch backend: j_n wrong for large |z| (capped depth) and at z = k*pi
T5  pena near fields: NaN at the origin and NaN gradients
P1  pena truncation added the +15 recurrence margin to the series order
T6-T15, P4  see the sections below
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
        torch.testing.assert_close(nf_s[key], nf_p[key], rtol=0, atol=1e-7 * scale)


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
