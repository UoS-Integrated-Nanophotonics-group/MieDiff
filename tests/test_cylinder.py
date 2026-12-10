# encoding=utf-8
"""2D Mie theory of infinite circular cylinders (`pymiediff.cylinder`)."""
import numpy as np
import pytest
import scipy.special as sp
import torch

import pymiediff as pmd
from pymiediff import cylinder as cyl
from pymiediff.special import (
    bessel_jy_real, cyl_D1_n, cyl_DH_n, cyl_h_ratio_n, cyl_j_ratio_n, cyl_jh_ratio_n,
)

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
    nf = c.get_nearfields(k0, torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 200.0]]))
    assert nf["E_t_par"].shape == (k0.shape[0], 2, 3)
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


def test_j_and_h_ratios_vs_scipy():
    """Order-by-order J ratios (Miller), H ratios (upward product); zeros of J_n stay local."""
    rng = np.random.default_rng(2)
    m = rng.uniform(1.2, 4, 150) + 1j * np.concatenate(
        [np.zeros(50), rng.uniform(0, 0.3, 50), rng.uniform(0.3, 5, 50)]
    )
    x2 = rng.uniform(0.05, 25, 150)
    z1, z2 = m * x2 * rng.uniform(0.05, 0.99, 150), m * x2
    PJ, PJd = cyl_j_ratio_n(30, torch.tensor(z1), torch.tensor(z2), derivative=True)
    PH = cyl_h_ratio_n(30, torch.tensor(z2), torch.tensor(z1))
    for n in (0, 1, 7, 30):
        # relative to |J_n(z2)| / max|J, Y|(z2): near-zeros of J_n(z2) amplify the error
        cond = np.hypot(np.abs(sp.jv(n, z2)), np.abs(sp.yv(n, z2))) / np.abs(sp.jv(n, z2))
        ref = sp.jv(n, z1) / sp.jv(n, z2)
        assert np.max(np.abs(PJ[n].numpy() / ref - 1) / cond) < 1e-12
        ref = sp.jvp(n, z1) / sp.jv(n, z2)
        assert np.max(np.abs(PJd[n].numpy() / ref - 1) / cond) < 1e-12
        ref = sp.hankel1(n, z2) / sp.hankel1(n, z1)
        np.testing.assert_allclose(PH[n].numpy(), ref, rtol=1e-12)
    zeros = [2.404825557695773, 3.831705970207512, 5.135622301840683]  # J_0, J_1, J_2
    z2 = torch.tensor(zeros, **C128)
    PJ = cyl_j_ratio_n(5, 0.6 * z2, z2)
    for i, z in enumerate(zeros):
        for n in range(6):
            if n != i:
                ref = sp.jv(n, 0.6 * z) / sp.jv(n, z)
                np.testing.assert_allclose(PJ[n, i].item(), ref, rtol=1e-13)


@pytest.mark.parametrize("zero", [2.404825557695773, 3.831705970207512])
@pytest.mark.parametrize("n_shell", [1.5, 2.0 + 1e-3j])
def test_multilayer_at_bessel_zero(zero, n_shell):
    """m x of a lossless shell exactly at a zero of J_n: no pole in the recursion (was O(1) error)."""
    wl = 600.0
    k0 = 2 * np.pi / wl
    r2 = zero / (k0 * np.real(n_shell))
    radii, n_layers = [0.6 * r2, r2], [3.5 + 0.01j, n_shell]
    mc = _ml(k0, radii, n_layers, 1.0)
    for n in range(int(mc["n_max"]) + 1):
        b_ref = _ref_multilayer(n, k0, radii, n_layers, 1.0, "par", SCIPY_LIB)
        a_ref = _ref_multilayer(n, k0, radii, n_layers, 1.0, "perp", SCIPY_LIB)
        assert abs(mc["b_n"][n, 0, 0].item() - b_ref) < 1e-13
        assert abs(mc["a_n"][n, 0, 0].item() - a_ref) < 1e-13


# =============================================================================
# near fields
# =============================================================================
def _ref_nearfields(pos, k0, radii, n_layers, n_env, pol):
    """Total E and Z0*H (Cartesian) from the full linear system per order (J, Y basis), scipy."""
    L = len(radii)
    rho, phi = np.hypot(pos[:, 0], pos[:, 2]), np.arctan2(pos[:, 0], pos[:, 2])
    reg = np.searchsorted(np.array(radii), rho, side="left")
    n_reg = np.array(list(n_layers) + [n_env])[reg]
    w = k0 * n_reg * rho
    w_fac = (lambda nl: nl) if pol == "par" else (lambda nl: 1 / nl)
    n_max = int(cyl.mie_coefficients(
        torch.tensor([k0], **F64), torch.tensor(radii, **F64),
        torch.tensor(np.array(n_layers) ** 2, **C128), n_env**2)["n_max"]) + 15
    s_f = s_r = s_d = 0
    for n in range(n_max + 1):
        M = np.zeros((2 * L, 2 * L), complex)
        rhs = np.zeros(2 * L, complex)
        for i in range(L):
            for side, (nl, sign) in enumerate(((n_layers[i], 1), (n_layers[i + 1] if i < L - 1 else None, -1))):
                if nl is None:
                    z = k0 * n_env * radii[i]
                    M[2 * i, 2 * L - 1] += sp.hankel1(n, z)
                    M[2 * i + 1, 2 * L - 1] += w_fac(n_env) * sp.h1vp(n, z)
                    rhs[2 * i], rhs[2 * i + 1] = sp.jv(n, z), w_fac(n_env) * sp.jvp(n, z)
                    continue
                z = k0 * nl * radii[i]
                lay = i + side
                cols = [0] if lay == 0 else [2 * lay - 1, 2 * lay]
                fns = [(sp.jv, sp.jvp)] if lay == 0 else [(sp.jv, sp.jvp), (sp.yv, sp.yvp)]
                for c, (f, fp) in zip(cols, fns):
                    M[2 * i, c] += sign * f(n, z)
                    M[2 * i + 1, c] += sign * w_fac(nl) * fp(n, z)
        sol = np.linalg.solve(M, rhs)
        f = np.zeros(len(rho), complex)
        fd = np.zeros(len(rho), complex)
        for q in range(len(rho)):
            l = reg[q]
            if l == L:
                f[q] = sp.jv(n, w[q]) - sol[-1] * sp.hankel1(n, w[q])
                fd[q] = sp.jvp(n, w[q]) - sol[-1] * sp.h1vp(n, w[q])
            elif l == 0:
                f[q], fd[q] = sol[0] * sp.jv(n, w[q]), sol[0] * sp.jvp(n, w[q])
            else:
                cj, cy = sol[2 * l - 1], sol[2 * l]
                f[q] = cj * sp.jv(n, w[q]) + cy * sp.yv(n, w[q])
                fd[q] = cj * sp.jvp(n, w[q]) + cy * sp.yvp(n, w[q])
        c = (1.0 if n == 0 else 2.0) * 1j**n
        s_f = s_f + c * f * np.cos(n * phi)
        s_r = s_r + c * n * f * np.sin(n * phi)
        s_d = s_d + c * fd * np.cos(n * phi)
    zero = np.zeros_like(s_f)
    if pol == "par":  # E_y; Z0 H_rho = (i n / w) sum n f sin, Z0 H_phi = i n sum f' cos
        E = (zero, s_f, zero)
        H = (1j * n_reg / w * s_r, zero, 1j * n_reg * s_d)
    else:  # Z0 H_y = n_env sum f cos; E = i curl(Z0 H) / (k0 eps)
        H = (zero, n_env * s_f, zero)
        E = (-1j * n_env / (n_reg * w) * s_r, zero, -1j * n_env / n_reg * s_d)
    sn, cs = np.sin(phi), np.cos(phi)
    cart = lambda v: np.stack([v[0] * sn + v[2] * cs, v[1], v[0] * cs - v[2] * sn], -1)
    return cart(E), cart(H)


NF_CASES = [
    ([80.0], [3.5 + 0.05j], 1.0, 600.0),
    ([60.0, 100.0], [3.5 + 0.1j, 1.45], 1.33, 600.0),
    ([50.0, 70.0], [1.5, 0.3 + 3.0j], 1.0, 550.0),
    ([40.0, 90.0, 150.0], [0.2 + 3.5j, 1.5, 4.0 + 0.1j], 1.0, 700.0),
    ([100.0, 101.0, 160.0], [3.5, 0.2 + 3.5j, 1.45], 1.0, 600.0),  # 1 nm metal film
]


def _nf(radii, n_layers, n_env, wl, pos, **kw):
    return cyl.nearfields(
        torch.tensor([2 * np.pi / wl], **F64), torch.tensor(pos, **F64),
        torch.tensor(radii, **F64), torch.tensor(np.array(n_layers) ** 2, **C128), n_env**2, **kw,
    )


@pytest.mark.parametrize("radii, n_layers, n_env, wl", NF_CASES)
def test_nearfields_vs_linear_system(radii, n_layers, n_env, wl):
    rng = np.random.default_rng(4)
    R = radii[-1]
    rr = np.concatenate([rng.uniform(1e-3, 1.6 * R, 40), np.array(radii) * (1 - 1e-9),
                         np.array(radii) * (1 + 1e-9)])
    ph = rng.uniform(-np.pi, np.pi, len(rr))
    pos = np.stack([rr * np.sin(ph), rng.uniform(-5, 5, len(rr)), rr * np.cos(ph)], -1)
    f = _nf(radii, n_layers, n_env, wl, pos)
    for pol in ("par", "perp"):
        E, H = _ref_nearfields(pos, 2 * np.pi / wl, radii, n_layers, n_env, pol)
        np.testing.assert_allclose(f["E_t_" + pol][0, 0].numpy(), E, rtol=0, atol=1e-12 * np.abs(E).max())
        np.testing.assert_allclose(f["H_t_" + pol][0, 0].numpy(), H, rtol=0, atol=1e-12 * np.abs(H).max())
        # incident + scattered outside, internal field = E_s inside
        inside = rr <= R
        Es, Ei = f["E_s_" + pol][0, 0].numpy(), f["E_i_" + pol][0, 0].numpy()
        np.testing.assert_allclose(Es[inside], E[inside], rtol=0, atol=1e-12 * np.abs(E).max())
        np.testing.assert_allclose((Es + Ei)[~inside], E[~inside], rtol=0, atol=1e-12 * np.abs(E).max())


@pytest.mark.parametrize(
    "radii, n_layers, n_env, wl",
    [
        ([60.0, 100.0], [3.5 + 0.1j, 1.45], 1.33, 600.0),
        ([300.0, 1500.0], [1.5, 0.05 + 4.0j], 1.0, 400.0),  # thick Ag-like shell, Im z ~ 94
        ([2.0, 800.0], [0.3 + 3j, 3.5], 1.0, 500.0),  # tiny metal core in thick Si
        ([3000.0, 5000.0], [3.9 + 0.02j, 1.45], 1.0, 500.0),  # x ~ 63
    ],
)
def test_nearfields_maxwell_interfaces_and_flux(radii, n_layers, n_env, wl):
    """Independent of the series: curl equations, interface conditions, Poynting flux = cross sections."""
    k0 = 2 * np.pi / wl
    R = radii[-1]
    rng = np.random.default_rng(5)
    # Maxwell: curl E = i k0 (Z0 H), curl (Z0 H) = -i k0 eps E, by central differences
    rr = rng.uniform(0.05 * R, 1.8 * R, 30)
    rr = rr[np.min(np.abs(rr[:, None] - np.array(radii)[None]), 1) > 0.02 * R]
    ph = rng.uniform(-np.pi, np.pi, len(rr))
    p0 = np.stack([rr * np.sin(ph), 0 * rr, rr * np.cos(ph)], -1)
    eps = np.array(list(np.array(n_layers) ** 2) + [n_env**2])[np.searchsorted(np.array(radii), rr)]
    h = 1e-3
    sh = {key: _nf(radii, n_layers, n_env, wl, p0 + d) for key, d in
          (("x+", [h, 0, 0]), ("x-", [-h, 0, 0]), ("z+", [0, 0, h]), ("z-", [0, 0, -h]), ("0", [0, 0, 0]))}
    for pol in ("par", "perp"):
        for a, b, fac in (("E_t_", "H_t_", 1j * k0), ("H_t_", "E_t_", -1j * k0 * eps[:, None])):
            F = {key: v[a + pol][0, 0].numpy() for key, v in sh.items()}
            dx, dz = (F["x+"] - F["x-"]) / (2 * h), (F["z+"] - F["z-"]) / (2 * h)
            curl = np.stack([-dz[:, 1], dz[:, 0] - dx[:, 2], dx[:, 1]], -1)
            rhs = fac * sh["0"][b + pol][0, 0].numpy()
            assert np.abs(curl - rhs).max() < 1e-7 * np.abs(rhs).max()
    # interfaces: tangential E, all of H (mu = 1) and eps E_normal continuous
    phs = np.linspace(-np.pi, np.pi, 9)
    rhat = np.stack([np.sin(phs), 0 * phs, np.cos(phs)], -1)
    for i, ri in enumerate(radii):
        fi = _nf(radii, n_layers, n_env, wl, ri * (1 - 1e-12) * rhat)
        fo = _nf(radii, n_layers, n_env, wl, ri * (1 + 1e-12) * rhat)
        e_in, e_out = n_layers[i] ** 2, (n_layers[i + 1] ** 2 if i + 1 < len(radii) else n_env**2)
        for pol in ("par", "perp"):
            Ei, Eo = fi["E_t_" + pol][0, 0].numpy(), fo["E_t_" + pol][0, 0].numpy()
            Hi, Ho = fi["H_t_" + pol][0, 0].numpy(), fo["H_t_" + pol][0, 0].numpy()
            sc = max(np.abs(Ei).max(), np.abs(Eo).max())
            tan = lambda V: V - (V * rhat).sum(-1, keepdims=True) * rhat
            assert np.abs(tan(Ei) - tan(Eo)).max() < 1e-8 * sc
            assert np.abs(Hi - Ho).max() < 1e-8 * np.abs(Ho).max()
            assert np.abs(e_in * (Ei * rhat).sum(-1) - e_out * (Eo * rhat).sum(-1)).max() < 1e-8 * abs(e_out) * sc
    # Poynting flux through a circle: scattering and absorption per unit length
    phs = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    rhat = np.stack([np.sin(phs), 0 * phs, np.cos(phs)], -1)
    rho0 = 1.5 * R
    fc = _nf(radii, n_layers, n_env, wl, rho0 * rhat)
    cs = cyl.cross_sections(torch.tensor([k0], **F64), torch.tensor(radii, **F64),
                            torch.tensor(np.array(n_layers) ** 2, **C128), n_env**2)

    def flux(E, H):
        return (np.real(np.cross(E, np.conj(H))) * rhat).sum(-1).mean() * 2 * np.pi * rho0 / n_env

    for pol in ("par", "perp"):
        g = lambda key: fc[key + "_" + pol][0, 0].numpy()
        c_ext = float(cs["cs_ext_" + pol])
        assert abs(flux(g("E_s"), g("H_s")) - float(cs["cs_sca_" + pol])) < 1e-12 * c_ext
        assert abs(-flux(g("E_t"), g("H_t")) - float(cs["cs_abs_" + pol])) < 1e-12 * c_ext


def test_nearfields_gradcheck_chunks_batch_precision():
    k0 = 2 * torch.pi / torch.tensor([550.0, 700.0], **F64)
    pos = torch.tensor([[10.0, 0, 5.0], [40.0, 1, -50.0], [-70.0, 0, 30.0], [0.0, 0, 140.0]], **F64)

    def q(r_core, r_out, eps_re, pos):
        r = torch.stack([r_core, r_out])
        eps = torch.stack([eps_re + 0.3j, torch.tensor(1.45**2 + 0j)])
        f = cyl.nearfields(k0, pos, r, eps)
        return torch.cat([(f["E_t_par"].abs() ** 2).sum(-1).flatten(),
                          (f["H_t_perp"].abs() ** 2).sum(-1).flatten()])

    args = (torch.tensor(50.0, **F64, requires_grad=True), torch.tensor(80.0, **F64, requires_grad=True),
            torch.tensor(9.0, **F64, requires_grad=True), pos.clone().requires_grad_())
    assert torch.autograd.gradcheck(q, args, eps=1e-6, atol=1e-6, rtol=1e-5)

    r = torch.tensor([[50.0, 80.0], [30.0, 120.0]], **F64, requires_grad=True)
    eps = torch.tensor([9 + 0.3j, 1.45**2])
    P = torch.randn(60, 3, generator=torch.Generator().manual_seed(0), **F64) * 100
    full = cyl.nearfields(k0, P, r, eps)
    chunked = cyl.nearfields(k0, P, r, eps, chunk_size=17)
    for key in full:
        torch.testing.assert_close(chunked[key], full[key], rtol=0, atol=1e-14)
    g1 = torch.autograd.grad(full["E_t_perp"].abs().sum(), r)[0]
    g2 = torch.autograd.grad(chunked["E_t_perp"].abs().sum(), r)[0]
    torch.testing.assert_close(g1, g2)
    alone = cyl.nearfields(k0, P, r[1].detach(), eps)
    for key in full:
        torch.testing.assert_close(full[key][1].detach(), alone[key][0], rtol=0, atol=1e-13)
    single = cyl.nearfields(k0, P, r.detach(), eps, precision="single")
    assert single["E_t_par"].dtype == torch.complex64
    for key in full:
        torch.testing.assert_close(single[key].to(torch.complex128), full[key].detach(), rtol=0, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_nearfields_cuda():
    k0 = 2 * torch.pi / torch.tensor([600.0], **F64)
    r, eps = torch.tensor([50.0, 80.0], **F64), torch.tensor([9 + 0.3j, 1.45**2])
    P = torch.randn(50, 3, **F64) * 100
    cpu = cyl.nearfields(k0, P, r, eps)
    gpu = cyl.nearfields(k0.cuda(), P.cuda(), r.cuda(), eps.cuda())
    for key in cpu:
        torch.testing.assert_close(gpu[key].cpu(), cpu[key], rtol=0, atol=1e-12)
