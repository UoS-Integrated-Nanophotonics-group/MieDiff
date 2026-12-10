# encoding=utf-8
"""2D Mie theory of infinite circular cylinders (`pymiediff.cylinder`)."""
import numpy as np
import pytest
import scipy.special as sp
import torch

import pymiediff as pmd
from pymiediff import cylinder as cyl
from pymiediff.special import bessel_jy_real, cyl_D1_n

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
    by n_max = 600 at x ~ 126) and for thin cylinders in a batch with thick ones.
    """
    J, Y = bessel_jy_real(600, torch.tensor([126.0], **F64))
    assert torch.isfinite(Y).all() and bool(Y[-1] < -1e100)
    k0 = torch.tensor([2 * np.pi / 500.0], **F64)
    eps = torch.tensor([3.9**2 + 0.1j], **C128)
    for r0, n_max in (([[1e4]], 600), ([[1e4]], None), ([[0.5], [1e4]], None)):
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
    with pytest.raises(NotImplementedError):
        pmd.Cylinder(r_layers=[50.0, 80.0], mat_layers=[3.5, 1.5])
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
