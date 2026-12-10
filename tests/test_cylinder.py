# encoding=utf-8
"""2D Mie theory of infinite circular cylinders (`pymiediff.cylinder`)."""
import numpy as np
import pytest
import scipy.special as sp
import torch

import pymiediff as pmd
from pymiediff import cylinder as cyl
from pymiediff.special import bessel_jy_real, cyl_D1_n, cyl_DH_n, cyl_jh_ratio_n

F64 = dict(dtype=torch.float64)
C128 = dict(dtype=torch.complex128)

# (radius nm, permittivity, medium permittivity): dielectric, absorbing high
# index, metal in a medium, large lossy, thin glass
CASES = [
    (80.0, 12.0 + 0.3j, 1.0),
    (150.0, -10.0 + 1.2j, 1.77),
    (400.0, 16.0 + 0.05j, 1.0),
    (20.0, 2.25 + 0j, 1.0),
    (2500.0, 2.25 + 0.001j, 1.33),
]
WL = np.array([450.0, 600.0, 900.0])


def _ref_coefficients(x, m, n_max):
    """Bohren & Huffman Eq. (8.38) at normal incidence with scipy (complex Bessel)."""
    n = np.arange(n_max + 1)[:, None]
    mx = m * x
    Jx, Jpx = sp.jv(n, x), sp.jvp(n, x)
    Hx, Hpx = sp.hankel1(n, x), sp.h1vp(n, x)
    Jm, Jpm = sp.jv(n, mx), sp.jvp(n, mx)
    b = (Jm * Jpx - m * Jpm * Jx) / (Jm * Hpx - m * Jpm * Hx)
    a = (m * Jpx * Jm - Jx * Jpm) / (m * Jm * Hpx - Jpm * Hx)
    return a, b


def test_bessel_jy_real_vs_scipy():
    x = torch.cat([torch.logspace(-4, 0, 40, **F64), torch.linspace(1.0, 800.0, 2000, **F64),
                   torch.tensor([2.404825557695773, 3.831705970207512], **F64)])
    J, Y = bessel_jy_real(50, x)
    xs = x.numpy()
    for n in (0, 1, 2, 9, 30, 50):
        np.testing.assert_allclose(J[n].numpy(), sp.jv(n, xs), rtol=0, atol=5e-14)
        y_ref = sp.yv(n, xs)
        ok = np.abs(y_ref) < 1e100
        err = np.abs(Y[n].numpy()[ok] - y_ref[ok]) / np.maximum(1.0, np.abs(y_ref[ok]))
        assert err.max() < 1e-12, (n, err.max())


def test_bessel_jy_real_gradient():
    x = torch.tensor([0.3, 2.404825557695773, 7.0, 55.0], **F64, requires_grad=True)
    J, Y = bessel_jy_real(6, x)
    (g,) = torch.autograd.grad((J[0] + J[4] + Y[1] + Y[6]).sum(), x)
    xs = x.detach().numpy()
    ref = sp.jvp(0, xs) + sp.jvp(4, xs) + sp.yvp(1, xs) + sp.yvp(6, xs)
    np.testing.assert_allclose(g.numpy(), ref, rtol=1e-12, atol=1e-12)


def test_cyl_log_derivative_vs_scipy():
    z = torch.linspace(0.05, 120.0, 400, **F64).to(torch.complex128) * (3.5 + 0.4j)
    D = cyl_D1_n(40, z)
    zs = z.numpy()
    for n in (0, 1, 7, 40):
        ref = sp.jvp(n, zs) / sp.jv(n, zs)
        np.testing.assert_allclose(D[n].numpy(), ref, rtol=1e-12)


@pytest.mark.parametrize("r, eps, eps_env", CASES)
def test_coefficients_vs_scipy(r, eps, eps_env):
    k0 = 2 * np.pi / WL
    out = cyl.mie_coefficients(torch.tensor(k0), [r], [eps], eps_env)
    n_max = int(out["n_max"])
    x = k0 * np.sqrt(eps_env) * r
    m = np.sqrt(complex(eps)) / np.sqrt(eps_env)
    a_ref, b_ref = _ref_coefficients(x[None, :], m, n_max)
    np.testing.assert_allclose(out["a_n"][:, 0].numpy(), a_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(out["b_n"][:, 0].numpy(), b_ref, rtol=0, atol=1e-12)
    assert out["a_n"].shape == (n_max + 1, 1, len(WL))


@pytest.mark.parametrize("r, eps, eps_env", CASES[:4])
def test_cross_sections_vs_treams(r, eps, eps_env):
    treams = pytest.importorskip("treams")
    for wl in WL:
        k0 = 2 * np.pi / wl
        cs = cyl.cross_sections(torch.tensor([k0]), [r], [eps], eps_env)
        tm = treams.TMatrixC.cylinder(
            [0.0], int(cs["n_max"]) + 5, k0, [r], [treams.Material(eps), treams.Material(eps_env)]
        )
        np.testing.assert_allclose(cs["cs_ext"].item(), tm.xw_ext_avg, rtol=1e-6)
        np.testing.assert_allclose(cs["cs_sca"].item(), tm.xw_sca_avg, rtol=1e-6)


def test_energy_balance_and_absorption_sign():
    k0 = torch.tensor(2 * np.pi / WL)
    r = torch.tensor([[30.0], [200.0], [900.0]], **F64)
    lossless = cyl.cross_sections(k0, r, [4.0 + 0j], 1.44)
    for pol in ("par", "perp"):
        q_abs = lossless["q_abs_" + pol]
        assert (q_abs.abs() < 1e-12 * lossless["q_ext_" + pol]).all()
    lossy = cyl.cross_sections(k0, r, [4.0 + 0.2j], 1.44)
    assert (lossy["q_abs_par"] > 0).all() and (lossy["q_abs_perp"] > 0).all()
    # orders sum to the totals
    torch.testing.assert_close(lossy["q_sca_orders"].sum(1)[0], lossy["q_sca_par"])
    torch.testing.assert_close(lossy["cs_sca"], 0.5 * (lossy["cs_sca_par"] + lossy["cs_sca_perp"]))


def test_angular_integral_and_optical_theorem():
    k0 = 2 * torch.pi / torch.tensor([500.0, 700.0], **F64)
    r = torch.tensor([[60.0], [150.0]], **F64)
    eps = torch.tensor([[12 + 0.2j], [4.0 + 0j]], **C128)
    theta = torch.linspace(0, 2 * torch.pi, 4001, **F64)
    ang = cyl.angular_scattering(k0, theta, r, eps, 1.44)
    cs = cyl.cross_sections(k0, r, eps, 1.44)
    for pol in ("par", "perp", "unpol"):
        key = "cs_sca" if pol == "unpol" else "cs_sca_" + pol
        integ = torch.trapezoid(ang["dcs_" + pol], theta, dim=-1)
        torch.testing.assert_close(integ, cs[key], rtol=1e-12, atol=0)
    x = k0.view(1, -1) * 1.2 * r  # n_env = 1.2
    for pol in ("par", "perp"):
        q_ext = (2.0 / x) * ang["T_" + pol][..., 0].real
        torch.testing.assert_close(q_ext, cs["q_ext_" + pol], rtol=1e-12, atol=1e-14)


def test_thin_cylinder_quasistatic_limit():
    k0 = 2 * np.pi / 600.0
    r, eps = 1.0, 3.0 + 0.5j
    cs = cyl.cross_sections(torch.tensor([k0]), [r], [eps], 1.0)
    alpha_par = (eps - 1) * np.pi * r**2  # 2D polarizabilities per unit length
    alpha_perp = 2 * (eps - 1) / (eps + 1) * np.pi * r**2
    np.testing.assert_allclose(cs["cs_abs_par"].item(), k0 * alpha_par.imag, rtol=5e-3)
    np.testing.assert_allclose(cs["cs_abs_perp"].item(), k0 * alpha_perp.imag, rtol=5e-3)


@pytest.mark.parametrize("precision, rtol", [("double", 1e-13), ("single", 1e-4)])
def test_thin_and_thick_in_one_batch(precision, rtol):
    """High orders of a thin cylinder overflow Y_n: they must vanish, not give NaN."""
    k0 = torch.tensor([2 * np.pi / 500.0])
    r = torch.tensor([[0.5], [3000.0]])
    eps = torch.tensor([12.0 + 0.1j])
    batch = cyl.cross_sections(k0, r, eps, 1.0, precision=precision)
    assert int(batch["n_max"]) > 100
    for key in ("q_ext_par", "q_ext_perp", "q_sca_par", "q_sca_perp"):
        assert torch.isfinite(batch[key]).all()
    alone = cyl.cross_sections(k0, r[:1], eps, 1.0, precision=precision)
    torch.testing.assert_close(batch["q_ext"][:1], alone["q_ext"], rtol=rtol, atol=0)


@pytest.mark.parametrize("precision", ["double", "single"])
def test_gradients_finite_where_y_n_overflows(precision):
    """Orders with n >> x (Y_n beyond the float range) must not give NaN gradients.

    They occur for high-index and metallic cylinders (n_max ~ |m x|, here forced
    by n_max = 4 x) and for thin cylinders in a batch with thick ones.
    """
    J, Y = bessel_jy_real(600, torch.tensor([126.0], **F64))
    assert torch.isfinite(Y).all() and bool(Y[-1] < -1e100)
    k0 = torch.tensor([2 * np.pi / 500.0], **F64)
    eps = torch.tensor([3.9**2 + 0.1j, 1.45**2], **C128)
    for r0, n_max in (([[7500.0, 1e4]], 500), ([[7500.0, 1e4]], None), ([[0.3, 0.5], [7500.0, 1e4]], None)):
        r = torch.tensor(r0, **F64, requires_grad=True)
        q = cyl.cross_sections(k0, r, eps, n_max=n_max, precision=precision)["q_sca"].sum()
        (g,) = torch.autograd.grad(q, r)
        assert torch.isfinite(g).all(), (r0, n_max, g)
        if n_max is None and r.shape[0] == 1:
            torch.testing.assert_close(g, g_forced, rtol=1e-10 if precision == "double" else 1e-3, atol=0)
        g_forced = g


def test_gradients_vs_finite_differences():
    k0 = 2 * torch.pi / torch.tensor([500.0, 700.0], **F64)

    def q(r, eps_re):
        return cyl.cross_sections(k0, r.view(1, 1), (eps_re + 0.3j).view(1, 1), 1.0)["q_sca"].sum()

    assert torch.autograd.gradcheck(
        q,
        (torch.tensor(90.0, **F64, requires_grad=True), torch.tensor(9.0, **F64, requires_grad=True)),
        eps=1e-6,
        atol=1e-7,
    )


def test_cylinder_class():
    k0 = 2 * torch.pi / torch.linspace(500.0, 900.0, 5)
    c = pmd.Cylinder(r_layers=[100.0], mat_layers=[pmd.materials.MatDatabase("Si")], mat_env=1.33)
    assert "cylinder" in repr(c)
    cs = c.get_cross_sections(k0)
    assert cs["q_sca_par"].shape == (5,)
    eps = pmd.materials.MatDatabase("Si").get_epsilon(wavelength=2 * torch.pi / k0)
    ref = cyl.cross_sections(k0, [100.0], eps.view(1, -1), 1.33**2)
    torch.testing.assert_close(cs["q_sca"], ref["q_sca"][0])
    ang = c.get_angular_scattering(k0[2], torch.linspace(0, torch.pi, 7))
    assert ang["i_par"].shape == (7,)
    mc = c.get_mie_coefficients(k0)
    assert mc["b_n"].shape == (int(mc["n_max"]) + 1, 5)
    # autograd through the class
    r = torch.tensor([80.0], requires_grad=True)
    pmd.Cylinder(r_layers=r, mat_layers=[3.5]).get_cross_sections(k0)["q_sca"].sum().backward()
    assert torch.isfinite(r.grad).all() and r.grad.abs() > 0
    # core-shell through the class == functional API
    cs2 = pmd.Cylinder(r_layers=[50.0, 80.0], mat_layers=[3.5, 1.5]).get_cross_sections(k0)
    ref2 = cyl.cross_sections(k0, [50.0, 80.0], [3.5**2, 1.5**2], 1.0)
    torch.testing.assert_close(cs2["q_ext_perp"], ref2["q_ext_perp"][0])
    assert "multilayer" in repr(pmd.Cylinder(r_layers=[50.0, 80.0], mat_layers=[3.5, 1.5]))
    with pytest.raises(ValueError):
        cyl.cross_sections(k0, [80.0, 50.0], [4.0, 2.0])  # radii must increase
    with pytest.raises(NotImplementedError):
        c.get_nearfields(k0, torch.zeros(1, 3))
    with pytest.raises(ValueError):
        cyl.cross_sections(k0, [50.0], [4.0], 1.0 + 0.1j)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cylinder_cuda():
    k0 = 2 * torch.pi / torch.tensor([500.0, 700.0], **F64)
    r = torch.tensor([[60.0], [150.0]], **F64)
    eps = torch.tensor([[12 + 0.2j], [4.0 + 0j]], **C128)
    cpu = cyl.cross_sections(k0, r, eps, 1.44)
    gpu = cyl.cross_sections(k0.cuda(), r.cuda(), eps.cuda(), 1.44)
    assert gpu["q_sca"].device.type == "cuda"
    torch.testing.assert_close(gpu["q_sca"].cpu(), cpu["q_sca"])
    c = pmd.Cylinder(r_layers=[100.0], mat_layers=[pmd.materials.MatDatabase("Si")], device="cuda")
    assert c.get_cross_sections(k0.cuda())["q_ext"].device.type == "cuda"


def test_python_number_inputs_keep_double_precision():
    """Python floats / lists became float32 before (relative errors ~1e-8)."""
    k0 = 2 * torch.pi / torch.tensor([600.0], **F64)
    r = torch.tensor([80.3], **F64)
    eps = torch.tensor([12.3 + 0.1j], **C128)
    ref = pmd.multishell.cross_sections(k0, r, eps, torch.tensor(1.77, **F64))["q_sca"]
    num = pmd.multishell.cross_sections(k0, r, eps, 1.77)["q_sca"]
    lst = pmd.multishell.cross_sections(k0, [80.3], [12.3 + 0.1j], 1.77)["q_sca"]
    torch.testing.assert_close(num, ref, rtol=1e-15, atol=0)
    torch.testing.assert_close(lst, ref, rtol=1e-15, atol=0)
    p = pmd.Particle(r_layers=[80.3], mat_layers=[3.5], mat_env=1.33)
    assert p.r_layers.dtype == torch.float64


# =============================================================================
# multilayer cylinders
# =============================================================================
def _ref_multilayer(n, k0, radii, n_layers, n_env, pol, lib):
    """Scattering coefficient of order n from the full linear system (J, Y per layer).

    `lib`: (J, J', Y, Y', H, H') callables; ``pol="par"`` gives b_n, ``"perp"`` a_n.
    """
    J, Jp, Y, Yp, H, Hp, zeros, solve = lib
    w = (lambda nl: nl) if pol == "par" else (lambda nl: 1 / nl)
    L = len(radii)
    M = zeros(2 * L, 2 * L)
    rhs = zeros(2 * L, 1)
    for i in range(L):
        z = k0 * n_layers[i] * radii[i]
        if i == 0:
            M[0, 0] += J(n, z)
            M[1, 0] += w(n_layers[0]) * Jp(n, z)
        else:
            c = 2 * i - 1
            M[2 * i, c] += J(n, z)
            M[2 * i + 1, c] += w(n_layers[i]) * Jp(n, z)
            M[2 * i, c + 1] += Y(n, z)
            M[2 * i + 1, c + 1] += w(n_layers[i]) * Yp(n, z)
        if i < L - 1:
            z = k0 * n_layers[i + 1] * radii[i]
            c = 2 * i + 1
            M[2 * i, c] -= J(n, z)
            M[2 * i + 1, c] -= w(n_layers[i + 1]) * Jp(n, z)
            M[2 * i, c + 1] -= Y(n, z)
            M[2 * i + 1, c + 1] -= w(n_layers[i + 1]) * Yp(n, z)
        else:
            z = k0 * n_env * radii[i]
            M[2 * i, 2 * L - 1] += H(n, z)
            M[2 * i + 1, 2 * L - 1] += w(n_env) * Hp(n, z)
            rhs[2 * i] = J(n, z)
            rhs[2 * i + 1] = w(n_env) * Jp(n, z)
    return complex(solve(M, rhs)[2 * L - 1])


SCIPY_LIB = (
    sp.jv, sp.jvp, sp.yv, sp.yvp, sp.hankel1, sp.h1vp,
    lambda a, b: np.zeros((a, b), complex),
    lambda M, r: np.linalg.solve(M, r)[:, 0],
)

# (radii nm, refractive indices, n_env, wavelength nm)
ML_CASES = [
    ([50.0, 80.0], [3.5 + 0.01j, 1.45], 1.0, 600.0),
    ([30.0, 60.0, 90.0], [0.2 + 3.5j, 1.5, 4.0 + 0.1j], 1.33, 700.0),
    ([200.0, 300.0, 310.0, 500.0], [3.5, 2.0 + 0.5j, 1.2, 2.5], 1.0, 450.0),
    ([5.0, 10.0], [1.5, 3.0], 1.0, 800.0),
]


def _ml(k0, radii, n_layers, n_env):
    return cyl.mie_coefficients(
        torch.tensor([k0], **F64), torch.tensor(radii, **F64),
        torch.tensor(np.array(n_layers) ** 2, **C128), n_env**2,
    )


def test_complex_bessel_building_blocks_vs_scipy():
    rng = np.random.default_rng(1)
    m = rng.uniform(1.2, 4, 200) + 1j * np.concatenate(
        [np.zeros(50), rng.uniform(0, 0.3, 75), rng.uniform(0.3, 5, 75)]
    )
    x1 = rng.uniform(0.05, 15, 200)
    x2 = x1 * rng.uniform(1.01, 2.5, 200)
    z1, z2 = m * x1, m * x2
    R, _, _, _, DH2 = cyl_jh_ratio_n(25, torch.tensor(z1), torch.tensor(z2))
    for n in (0, 1, 4, 25):
        np.testing.assert_allclose(DH2[n].numpy(), sp.h1vp(n, z2) / sp.hankel1(n, z2), rtol=1e-13)
        ref = (sp.jv(n, z1) / sp.hankel1(n, z1)) / (sp.jv(n, z2) / sp.hankel1(n, z2))
        np.testing.assert_allclose(R[n].numpy(), ref, rtol=1e-10)
    # small |z| (Neumann series branch) and large Im z (continued fraction)
    z = torch.tensor([1e-5 + 0j, 0.01 + 0.005j, 0.5 + 1.5j, 1.9 + 0.1j, 3 + 40j, 50 + 80j], **C128)
    DH = cyl_DH_n(3, z)
    zs = z.numpy()
    for n in range(4):
        np.testing.assert_allclose(DH[n].numpy(), sp.h1vp(n, zs) / sp.hankel1(n, zs), rtol=1e-13)


@pytest.mark.parametrize("radii, n_layers, n_env, wl", ML_CASES)
def test_multilayer_coefficients_vs_scipy(radii, n_layers, n_env, wl):
    k0 = 2 * np.pi / wl
    mc = _ml(k0, radii, n_layers, n_env)
    b, a = mc["b_n"][:, 0, 0].numpy(), mc["a_n"][:, 0, 0].numpy()
    for n in range(len(b)):
        b_ref = _ref_multilayer(n, k0, radii, n_layers, n_env, "par", SCIPY_LIB)
        a_ref = _ref_multilayer(n, k0, radii, n_layers, n_env, "perp", SCIPY_LIB)
        assert abs(b[n] - b_ref) < 1e-12 * max(abs(b[0]), 1e-30), (n, b[n], b_ref)
        assert abs(a[n] - a_ref) < 1e-12 * max(abs(a[0]), abs(a[1])), (n, a[n], a_ref)


@pytest.mark.parametrize(
    "radii, n_layers, n_env, wl",
    [
        ([300.0, 1500.0], [1.5, 0.05 + 4.0j], 1.0, 400.0),  # thick Ag-like shell, Im z ~ 94
        ([400.0, 401.0, 700.0], [3.5, 0.2 + 3.5j, 1.45], 1.0, 600.0),  # 1 nm metal film
        ([2.0, 800.0], [0.3 + 3j, 3.5], 1.0, 500.0),  # tiny metal core in thick Si
    ],
)
def test_multilayer_coefficients_vs_mpmath(radii, n_layers, n_env, wl):
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 80
    lib = (
        lambda n, z: mp.besselj(n, z), lambda n, z: mp.besselj(n, z, derivative=1),
        lambda n, z: mp.bessely(n, z), lambda n, z: mp.bessely(n, z, derivative=1),
        lambda n, z: mp.besselj(n, z) + 1j * mp.bessely(n, z),
        lambda n, z: mp.besselj(n, z, 1) + 1j * mp.bessely(n, z, 1),
        mp.matrix, mp.lu_solve,
    )
    k0 = 2 * np.pi / wl
    mc = _ml(k0, radii, n_layers, n_env)
    b, a = mc["b_n"][:, 0, 0].numpy(), mc["a_n"][:, 0, 0].numpy()
    args = (mp.mpf(k0), [mp.mpf(r) for r in radii], [mp.mpc(c) for c in n_layers], mp.mpf(n_env))
    for n in (0, 1, len(b) // 3):
        b_ref = _ref_multilayer(n, *args, "par", lib)
        a_ref = _ref_multilayer(n, *args, "perp", lib)
        np.testing.assert_allclose(b[n], b_ref, rtol=1e-12)
        np.testing.assert_allclose(a[n], a_ref, rtol=1e-12)


def test_multilayer_same_material_is_homogeneous():
    k0 = 2 * torch.pi / torch.linspace(400, 1000, 7, **F64)
    hom = cyl.mie_coefficients(k0, [90.0], [12 + 0.3j])
    lay = cyl.mie_coefficients(k0, [20.0, 50.0, 90.0], [12 + 0.3j] * 3)
    torch.testing.assert_close(lay["b_n"], hom["b_n"], rtol=0, atol=1e-14)
    torch.testing.assert_close(lay["a_n"], hom["a_n"], rtol=0, atol=1e-14)
    assert lay["m"].shape == (1, 3, 7) and lay["x_layers"].shape == (1, 3, 7)


def test_multilayer_vs_treams():
    treams = pytest.importorskip("treams")
    for radii, eps, eps_env, wl in [
        ([50.0, 80.0], [12 + 0.1j, 2.1], 1.0, 600.0),
        ([30.0, 60.0, 90.0], [-10 + 1j, 2.25, 16 + 0.4j], 1.77, 700.0),
    ]:
        k0 = 2 * np.pi / wl
        cs = cyl.cross_sections(torch.tensor([k0], **F64), radii, eps, eps_env)
        tm = treams.TMatrixC.cylinder(
            [0.0], int(cs["n_max"]) + 5, k0, radii,
            [treams.Material(e) for e in eps] + [treams.Material(eps_env)],
        )
        np.testing.assert_allclose(cs["cs_ext"].item(), tm.xw_ext_avg, rtol=1e-6)
        np.testing.assert_allclose(cs["cs_sca"].item(), tm.xw_sca_avg, rtol=1e-6)


@pytest.mark.parametrize("precision, rtol", [("double", 1e-12), ("single", 1e-3)])
def test_multilayer_batch_energy_and_precision(precision, rtol):
    k0 = 2 * torch.pi / torch.linspace(400, 1000, 7, **F64)
    r = torch.tensor([[0.5, 1.0], [100.0, 150.0], [1500.0, 3000.0]], **F64)
    lossless = cyl.cross_sections(k0, r, [2.25, 12.0], 1.0, precision=precision)
    assert torch.isfinite(lossless["q_ext"]).all() and torch.isfinite(lossless["q_sca"]).all()
    assert (lossless["q_abs"].abs() < 10 * rtol * lossless["q_ext"]).all()
    ref = cyl.cross_sections(k0, r, [2.25, 12.0], 1.0)
    torch.testing.assert_close(lossless["q_ext"].double(), ref["q_ext"], rtol=rtol, atol=0)
    lossy = cyl.cross_sections(k0, r, [2.25 + 0.1j, -15 + 0.5j], 1.0, precision=precision)
    assert (lossy["q_abs_par"] > 0).all() and (lossy["q_abs_perp"] > 0).all()


def test_multilayer_gradcheck():
    k0 = torch.tensor([2 * np.pi / 550], **F64)
    r = torch.tensor([40.0, 70.0, 95.0], **F64, requires_grad=True)
    eps = torch.tensor([3 + 0.5j, 2.0, 9 + 0.2j], **C128, requires_grad=True)
    f = lambda r, e: cyl.cross_sections(k0, r, e, 1.33)["q_ext"]
    assert torch.autograd.gradcheck(f, (r, eps))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_multilayer_cuda():
    k0 = 2 * torch.pi / torch.tensor([500.0, 700.0], **F64)
    r = torch.tensor([[60.0, 70.0], [150.0, 400.0]], **F64)
    eps = torch.tensor([2.25 + 0j, -15 + 0.5j], **C128)
    cpu = cyl.cross_sections(k0, r, eps, 1.44)
    gpu = cyl.cross_sections(k0.cuda(), r.cuda(), eps.cuda(), 1.44)
    torch.testing.assert_close(gpu["q_sca"].cpu(), cpu["q_sca"])
